"""Local, deterministic moist-column model in Cartesian world coordinates."""
import math
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F
from .config import CONVECTIVE_KINDS, GROUND_FOG_KINDS, ICE_KINDS, STRATOCUMULUS_KINDS, WAVE_KINDS


class Weather:
    """A seeded lattice sampled in metres. Cropping never changes its statistics."""

    def __init__(self, scene, device):
        self.scene = scene
        self.device = device
        rng = np.random.default_rng(scene.seed)
        tiles = rng.standard_normal((8, 384, 384), dtype=np.float32)
        self.tiles = torch.as_tensor(
            np.pad(tiles, ((0, 0), (2, 2), (2, 2)), mode="wrap"), device=device
        )
        self.phase = rng.uniform(-180, 180, (128, 2)).tolist()
        self.angle = math.radians(scene.wind_deg)

    def noise(self, x, y, length, i, aspect=1.0, turn=0.0):
        a = self.angle + turn
        c, s = math.cos(a), math.sin(a)
        u = (c * x + s * y) / (length * aspect) + self.phase[i][0]
        v = (c * y - s * x) / length + self.phase[i][1]
        xy = torch.stack((u, v), -1).remainder_(384).add_(2.5).mul_(2 / 388).sub_(1)
        return (
            F.grid_sample(self.tiles[i % 8][None, None], xy[None], mode="bicubic", align_corners=False)[
                0, 0
            ]
            * 1.16
        )

    def _cell_distances(self, u, v, scale, channel):
        """Return (d1, gap) Voronoi distances in world units without allocating global grids."""
        u, v = u / scale + self.phase[channel][0], v / scale + self.phase[channel][1]
        x, y = u.floor().long(), v.floor().long()
        d1 = torch.full_like(u, 10.0)
        d2 = d1
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                ix, iy = (x + i) % 384 + 2, (y + j) % 384 + 2
                dx = u - x - i - 0.5 - 0.46 * torch.erf(self.tiles[channel % 8, iy, ix] * 0.707)
                dy = v - y - j - 0.5 - 0.46 * torch.erf(self.tiles[(channel + 1) % 8, iy, ix] * 0.707)
                d = dx.square() + dy.square()
                d2, d1 = torch.minimum(d2, torch.maximum(d1, d)), torch.minimum(d1, d)
        r1 = d1.sqrt()
        return r1, d2.sqrt() - r1

    def cells(self, u, v, scale, channel):
        """Plump, convex rounded cloud puffs that separate cleanly rather than forming interior grooves."""
        r1, _ = self._cell_distances(u, v, scale, channel)
        return 1.95 * torch.exp(-2.45 * r1.square()) - 1.05

    def drivers(self, p, x, y):
        """Mesoscale moist sector, thermal convergence, turbulence, wind perturbation."""
        sc = self.scene.scale_factor
        r = p.cell
        n = self.noise
        # Shared across heights, with downwind displacement of the moist sector.
        a = self.angle + p.turn
        c, s = math.cos(a), math.sin(a)
        drift = p.base * 0.14
        broad = n(x - c * drift, y - s * drift, 760 * sc, 0, 1.35)
        broad = 0.78 * broad + 0.47 * n(x, y, 335 * sc, 1, 1.8, 0.24)
        h = (
            44
            if p.kind
            in ("veil", "thin", "cirrus", "cirrocumulus", "cirrostratus", "anvil", "ribbon", "waves", "lee_waves", "altostratus")
            else 16
        )
        dx = (
            n(x, y, 0.92 * r, h, 1.28)
            + 0.44 * n(x, y, 0.34 * r, h + 1, 1.05, 0.62)
            + 0.18 * n(x, y, 0.14 * r, h + 11, 1.0, -0.45)
        )
        dy = (
            n(x, y, 1.04 * r, h + 2, 1.22)
            + 0.44 * n(x, y, 0.36 * r, h + 3, 1.05, -0.71)
            + 0.18 * n(x, y, 0.15 * r, h + 12, 1.0, 0.52)
        )
        bend = 0.10 if p.kind == "cellular" else 0.13
        X, Y = x + bend * r * dx, y + bend * r * dy
        patch = n(X, Y, 1.7 * r, h + 4, 1.6, p.turn)
        curl = n(X, Y, 0.30 * r, h + 5, 1.3, 0.35)
        rough = 0.68 * n(X, Y, 0.145 * r, h + 6, 1.3) + 0.40 * n(x, y, 0.067 * r, h + 7, 1.2, 0.4)
        local = n(X, Y, 0.54 * r, h + 8, p.aspect, p.turn)
        moist = 0.68 * broad + 0.50 * patch
        lift = 0.56 * patch + 0.70 * local + 0.25 * curl

        if p.kind in ("cellular", "floccus", "stratus", "thin", "veil", "streets"):
            u = (c * X + s * Y) / p.aspect
            v = c * Y - s * X
            large = self.cells(u, v, r, 74)
            small = self.cells(u + 0.09 * r * curl, v, 0.44 * r, 77)
            cells = 1.35 * large + 0.50 * small + 0.25 * curl
            lanes = n(X, Y, 0.63 * r, h + 9, 4.2, p.turn)
            if p.kind == "cellular":
                moist = 0.95 * moist + 0.16 * lanes + 0.19 * cells
                lift = 0.26 * patch + 0.28 * lanes + 0.19 * local + 0.81 * cells
            elif p.kind == "streets":
                moist = 0.67 * moist + 0.67 * lanes
                lift = 0.67 * lanes + 0.54 * local + 0.58 * cells
            elif p.kind == "floccus":
                moist = 0.64 * moist + 0.40 * cells
                lift = 0.38 * patch + 0.84 * cells
            else:
                moist = 0.79 * moist + 0.25 * lanes + (0.14 if p.kind == "veil" else 0.27) * cells
                lift = 0.48 * lift + 0.43 * cells + 0.2 * lanes
        elif p.kind == "open_cell":
            u = (c * X + s * Y) / p.aspect
            v = c * Y - s * X
            _, gap = self._cell_distances(u, v, 2.35 * r, 74)
            wall_w = 0.24 + 0.06 * torch.sigmoid(broad)
            wall = torch.exp(-((gap / wall_w).clamp_min(0.0)) ** 1.45)
            turret = self.cells(u + 0.14 * r * curl, v, 0.44 * r, 77)
            sub_turret = self.cells(u, v + 0.12 * r * dx, 0.24 * r, 79)
            bead = 0.62 * turret + 0.38 * sub_turret + 0.34 * local
            moist = 0.36 * moist + 1.12 * wall + 0.42 * bead - 0.56
            lift = 0.25 * patch + 1.05 * wall + 0.88 * bead - 0.46 + 0.24 * curl
        elif p.kind == "waves":
            # Realistic atmospheric gravity waves (Altocumulus / Stratocumulus Undulatus):
            # Coherent, gently curving wave trains (~550-750 m wavelength) with asymmetric
            # nonlinear crests, clear/thin troughs, and nested cross-wave convective pillows.
            u = c * x + s * y
            v = c * y - s * x
            meander = 0.62 * r * n(x, y, 5.4 * r, 64, 1.4, p.turn) + 0.16 * r * dy
            wv = v + meander
            chirp = 1.0 + 0.15 * torch.tanh(n(x, y, 6.8 * r, 65, 1.2, p.turn))
            wavelength = 2.15 * r * chirp
            phase = 2.0 * math.pi * (wv / wavelength + 0.08 * torch.sin(u / (6.5 * r) + self.phase[66][0] * 0.05))
            # Asymmetric gravity-wave crest: fuller sunlit ridges, cleaner troughs
            crest = 0.82 * torch.cos(phase) + 0.22 * torch.cos(2.0 * phase - 0.38)
            # Cross-wave billow nodules breaking along the crests (prevents rigid bars)
            along_break = n(X, Y, 1.15 * r, 67, 1.85, p.turn + 0.06)
            pillows = self.cells(u / 1.45 + 0.14 * r * curl, wv, 0.92 * r, 76)
            sub_billow = self.cells(u / 1.15, wv + 0.10 * r * dx, 0.44 * r, 78)
            # Organic mesoscale wave-packet envelope
            env_field = 0.62 * broad + 0.44 * patch + 0.22 * along_break
            packet = torch.sigmoid(1.35 * env_field + 0.30)
            moist = packet * (0.86 * crest + 0.36 * pillows + 0.18 * sub_billow + 0.34 * env_field + 0.22) - 0.30
            lift = packet * (0.98 * crest + 0.48 * pillows + 0.26 * sub_billow + 0.20 * along_break + 0.16 * curl)
        elif p.kind == "lee_waves":
            # Orographic lenticular lee waves: curved, almond/lens-shaped stacked crests
            # with bright sunlit tops, smooth aerodynamic leading edges, and clear sky troughs.
            u = c * x + s * y
            v = c * y - s * x
            arc = 0.85 * r * n(x, y, 4.8 * r, 64, 1.45, p.turn) + 0.12 * r * dy
            wv = v + arc
            wavelength = 2.25 * r * (1.0 + 0.14 * torch.tanh(n(x, y, 6.2 * r, 65, 1.25, p.turn)))
            phase = 2.0 * math.pi * (wv / wavelength + 0.14 * torch.sin(u / (4.2 * r) + self.phase[66][0] * 0.05))
            # Asymmetric lenticular ridge + along-crest almond lens pinch
            foil = 0.92 * torch.cos(phase) + 0.26 * torch.cos(2.0 * phase - 0.48)
            almond = 0.55 + 0.45 * torch.cos(2.0 * math.pi * (u + 0.45 * r * dx) / (4.6 * r))
            lens_env = torch.sigmoid(1.55 * (0.55 * broad + 0.48 * patch + 0.35 * n(X, Y, 1.6 * r, 67, 2.4, p.turn)) + 0.22)
            streak = n(X, Y, 0.68 * r, 68, 3.0, p.turn)
            moist = lens_env * (1.08 * foil * (0.62 + 0.55 * almond) + 0.26 * streak + 0.26) - 0.34
            lift = lens_env * (1.22 * foil * (0.58 + 0.62 * almond) + 0.30 * streak + 0.14 * curl)
        elif p.kind == "altocumulus":
            # Mid-level mackerel-sky / altocumulus stratiformis: regular cellular globules
            # with weak wave-band alignment and narrow clear fissures between cloudlets.
            u = (c * X + s * Y) / p.aspect
            v = c * Y - s * X
            globules = self.cells(u + 0.10 * r * curl, v, 0.74 * r, 75)
            sub_glob = self.cells(u, v + 0.08 * r * dx, 0.38 * r, 78)
            weak_band = 0.34 * torch.cos(2.0 * math.pi * (v + 0.4 * r * dy) / (2.7 * r))
            sector = torch.sigmoid(1.15 * broad + 0.55 * patch + 0.22)
            moist = sector * (0.78 * globules + 0.34 * sub_glob + weak_band + 0.34) - 0.38 + 0.24 * broad
            lift = sector * (0.94 * globules + 0.46 * sub_glob + 0.30 * weak_band + 0.22 * curl)
        elif p.kind == "altostratus":
            # Mid-level undulating altostratus opacus/translucidus veil with broad soft waves.
            u = c * X + s * Y
            v = c * Y - s * X
            swell = 0.42 * torch.cos(2.0 * math.pi * (v + 0.65 * r * dy) / (3.4 * r))
            sheet = n(X, Y, 2.2 * r, h + 8, 2.0, p.turn)
            wisp = n(X, Y, 0.85 * r, h + 9, 2.8, p.turn + 0.1)
            moist = 0.56 * broad + 0.42 * sheet + 0.32 * swell + 0.22 * wisp + 0.22
            lift = 0.42 * swell + 0.36 * sheet + 0.28 * wisp + 0.16 * curl
        elif p.kind == "stratocumulus":
            # Stratocumulus Perlucidus: plump, softly convex cloud pillows separated by
            # genuine translucent/clear gaps (one smooth dome per puff, no interior ravines).
            u = (c * X + s * Y) / p.aspect
            v = c * Y - s * X
            r1, _ = self._cell_distances(u + 0.10 * r * dx, v + 0.10 * r * dy, 1.25 * r, 74)
            pillow = 2.05 * torch.exp(-2.35 * r1.square()) - 1.08
            sub_puff = self.cells(u + 0.08 * r * curl, v, 0.68 * r, 77)
            macro = n(x, y, 3.6 * r, h + 8, 1.25, p.turn)
            soft = n(X, Y, 1.35 * r, h + 9, 1.5, p.turn)
            moist = 0.44 * macro + 0.30 * broad + 1.05 * pillow + 0.24 * sub_puff + 0.18 * soft
            lift = 1.02 * pillow + 0.26 * sub_puff + 0.18 * soft + 0.10 * curl
        elif p.kind == "stratocumulus_sheet":
            # Continuous undulating Stratocumulus Opacus deck: broad connected marine sheet
            # with pronounced 3D billow ridges and translucent thin valleys (never a flat slab).
            u = (c * X + s * Y) / p.aspect
            v = c * Y - s * X
            macro = n(x, y, 3.8 * r, h + 8, 1.35, p.turn)
            slab = self.cells(u + 0.12 * r * dx, v, 1.55 * r, 74)
            billow = self.cells(u + 0.10 * r * curl, v + 0.10 * r * dy, 0.72 * r, 77)
            drift = n(X, Y, 1.50 * r, h + 9, 2.0, p.turn)
            moist = 0.62 * macro + 0.40 * broad + 0.54 * slab + 0.34 * billow + 0.24 * drift + 0.22
            lift = 0.64 * slab + 0.62 * billow + 0.28 * drift + 0.22 * curl
        elif p.kind == "stratocumulus_rolls":
            # Stratocumulus Radiatus: meandering broad parallel cloud rolls with clean clear lanes
            # and rounded 3D cross-roll billows along each roll crest.
            u = c * x + s * y
            v = c * y - s * x
            meander = 0.72 * r * n(x, y, 5.0 * r, 64, 1.35, p.turn) + 0.16 * r * dy
            roll_phase = 2.0 * math.pi * (v + meander) / (2.35 * r)
            roll_wave = 0.85 * torch.cos(roll_phase) + 0.18 * torch.cos(2.0 * roll_phase)
            broad_cell = self.cells((c * X + s * Y) / 1.35, c * Y - s * X, 1.18 * r, 74)
            sub_cell = self.cells((c * X + s * Y) / 1.15, c * Y - s * X + 0.10 * r * curl, 0.56 * r, 77)
            macro = n(x, y, 3.8 * r, h + 8, 1.3, p.turn)
            soft = n(X, Y, 1.20 * r, h + 9, 2.0, p.turn)
            moist = 0.48 * macro + 0.34 * broad + 0.74 * roll_wave + 0.46 * broad_cell + 0.22 * sub_cell + 0.18 * soft - 0.06
            lift = 0.78 * roll_wave + 0.66 * broad_cell + 0.38 * sub_cell + 0.22 * soft + 0.20 * curl
        elif p.kind == "broken_stratocumulus":
            # Broken Stratocumulus rafts: well-separated multi-scale cloud islands (40-60% cov)
            # with bright domed interiors, thin translucent rims, and clear ground between rafts.
            u = (c * X + s * Y) / p.aspect
            v = c * Y - s * X
            macro = n(x, y, 3.5 * r, h + 8, 1.25, p.turn)
            raft = self.cells(u + 0.11 * r * dx, v, 1.48 * r, 74)
            lobe = self.cells(u, v + 0.11 * r * curl, 0.68 * r, 77)
            sub_lobe = self.cells(u + 0.08 * r * dy, v, 0.34 * r, 79)
            edge_soft = n(X, Y, 1.15 * r, h + 9, 1.65, p.turn)
            moist = 0.66 * macro + 0.44 * broad + 0.68 * raft + 0.34 * lobe + 0.18 * sub_lobe + 0.20 * edge_soft - 0.24
            lift = 0.68 * raft + 0.58 * lobe + 0.34 * sub_lobe + 0.24 * edge_soft + 0.20 * curl
        elif p.kind == "stratocumulus_lenticularis":
            # Smooth, sculpted domed stratocumulus pillows with layered contour-like thickness.
            u = (c * X + s * Y) / p.aspect
            v = c * Y - s * X
            r1, gap = self._cell_distances(u, v, 1.72 * r, 74)
            pillow = torch.exp(-2.1 * r1.square()) * 1.85 - 0.68
            ripple = 0.32 * torch.cos(2.0 * math.pi * (v + 0.38 * r * dy) / (2.5 * r))
            macro = n(x, y, 3.6 * r, h + 8, 1.5, p.turn)
            moist = 0.54 * macro + 0.36 * broad + 0.84 * pillow + 0.30 * ripple - 0.08
            lift = 0.92 * pillow + 0.40 * ripple + 0.20 * local + 0.12 * curl
        elif p.kind == "stratocumulus_castellanus":
            # Stratocumulus deck sprouting tall localized convective turrets (strong 3D relief).
            u = (c * X + s * Y) / p.aspect
            v = c * Y - s * X
            deck = self.cells(u + 0.10 * r * dx, v, 1.55 * r, 74)
            turret = self.cells(u + 0.13 * r * curl, v, 0.56 * r, 77)
            cap_bub = self.cells(u, v + 0.10 * r * dy, 0.28 * r, 79)
            macro = n(x, y, 3.4 * r, h + 8, 1.25, p.turn)
            moist = 0.58 * macro + 0.42 * broad + 0.60 * deck + 0.46 * turret + 0.22 * cap_bub - 0.14
            lift = 0.52 * deck + 0.96 * turret + 0.52 * cap_bub + 0.24 * patch + 0.26 * curl
        elif p.kind == "stratocumulus_cumulogenitus":
            # Spreading, flattening late-afternoon cumulus shelves merging into irregular Sc decks:
            # dense lingering convective cores surrounded by ragged, thinning horizontal shelves.
            u = (c * X + s * Y) / p.aspect
            v = c * Y - s * X
            shelf = self.cells(u + 0.14 * r * dx, v, 1.68 * r, 74)
            core = self.cells(u + 0.10 * r * curl, v, 0.64 * r, 77)
            shred = n(X, Y, 0.88 * r, h + 9, 2.2, p.turn)
            macro = n(x, y, 3.2 * r, h + 8, 1.4, p.turn)
            moist = 0.60 * macro + 0.42 * broad + 0.62 * shelf + 0.36 * core + 0.30 * shred - 0.16
            lift = 0.44 * shelf + 0.88 * core + 0.32 * shred + 0.22 * curl
        elif p.kind == "congestus":
            # Deep towering cumulus congestus: sparse, intense convective cores with multi-bubble tops.
            u = (c * X + s * Y) / p.aspect
            v = c * Y - s * X
            tower_cell = self.cells(u, v, 1.35 * r, 74)
            turrets = self.cells(u + 0.11 * r * curl, v, 0.52 * r, 77)
            sub_bubble = self.cells(u, v + 0.10 * r * dy, 0.26 * r, 79)
            core = 0.68 * broad + 0.58 * patch + 0.86 * tower_cell
            moist = 0.76 * core + 0.36 * turrets + 0.18 * sub_bubble - 0.32
            lift = 0.94 * tower_cell + 0.72 * turrets + 0.38 * sub_bubble + 0.35 * patch + 0.26 * curl
        elif p.kind == "ribbon":
            u = c * x + s * y
            v = c * y - s * x
            band = torch.cos((v + 0.85 * r * dy) / (4.6 * r) + self.phase[68][0] * 0.05)
            wisp = n(X, Y, 0.72 * r, h + 9, 3.2, p.turn)
            moist = 0.62 * moist + 0.78 * band + 0.30 * wisp - 0.16
            lift = 0.42 * band + 0.44 * wisp + 0.28 * curl
        elif p.kind == "uniform_mist":
            # Relatively uniform whole-domain 3D ground mist with gentle mesoscale breathing
            # and subtle volumetric billows (no harsh clear cutouts or blotchy ripples).
            gentle = n(x, y, 2600 * sc, 52, 1.25, p.turn)
            veil = n(X, Y, 1.9 * r, 53, 1.6, p.turn + 0.15)
            micro = n(X, Y, 0.58 * r, 54, 1.4, p.turn - 0.1)
            moist = 0.26 * gentle + 0.18 * broad + 0.12 * veil + 0.06 * micro
            lift = 0.24 * gentle + 0.18 * veil + 0.10 * micro + 0.05 * curl
        elif p.kind == "radiation_fog":
            # Shallow nocturnal radiation fog: continuous pooling near ground with thicker
            # low-lying pockets and wispy upper wisps dissolving into clear air above.
            pool = n(x, y, 1400 * sc, 52, 1.35, p.turn)
            bank = n(X, Y, 1.25 * r, 53, 1.75, p.turn + 0.12)
            wisp = n(X, Y, 0.42 * r, 54, 2.0, p.turn - 0.14)
            moist = 0.52 * pool + 0.38 * broad + 0.34 * bank + 0.16 * wisp + 0.10
            lift = 0.28 * pool + 0.32 * bank + 0.18 * wisp + 0.10 * curl
        elif p.kind == "mist":
            wisp = n(X, Y, 1.35 * r, h + 9, 2.5, p.turn)
            fine_w = n(X, Y, 0.45 * r, h + 10, 2.0, p.turn + 0.18)
            moist = 0.62 * broad + 0.42 * patch + 0.36 * wisp + 0.16 * fine_w
            lift = 0.28 * patch + 0.34 * wisp + 0.16 * curl
        elif p.kind == "advection":
            u = c * x + s * y
            v = c * y - s * x
            front = 0.26 * u - 0.82 * v + 1.45 * r * broad + 0.65 * r * dx
            bank = torch.tanh(front / (2.35 * r))
            plumes = n(X, Y, 1.25 * r, h + 9, 4.1, p.turn)
            streaks = n(X, Y, 0.42 * r, h + 10, 3.5, p.turn - 0.12)
            moist = 0.88 * bank + 0.48 * plumes + 0.22 * streaks + 0.22 * patch
            lift = 0.48 * plumes + 0.34 * local + 0.18 * curl
        elif p.kind == "valley":
            u = c * x + s * y + 0.36 * r * dx
            v = c * y - s * x
            scale_v = 1100.0 * sc
            bed = v - 0.78 * scale_v * torch.sin(u / (1.35 * scale_v) + 0.65) - 0.48 * scale_v * torch.sin(
                u / (0.64 * scale_v)
            ) - 0.32 * r * dy
            width = (0.52 + 0.18 * torch.tanh(broad + 0.4 * patch)) * scale_v
            basin = torch.exp(-0.5 * (bed / width).square())
            for offset_u, sign_d in ((-2.2, 1.0), (-0.45, -1.0), (1.65, 1.0)):
                pu = u - offset_u * scale_v
                dy_t = sign_d * (0.92 * pu + 0.28 * scale_v * torch.sin(pu / (0.48 * scale_v)) + 0.24 * r * dx)
                gate_l = torch.sigmoid((pu + 0.25 * scale_v) / (0.22 * scale_v))
                gate_r = torch.sigmoid((3.1 * scale_v - pu) / (0.35 * scale_v))
                tongue = gate_l * gate_r * torch.exp(-0.5 * ((bed - dy_t) / (0.66 * width)).square())
                basin = torch.maximum(basin, 0.88 * tongue)
            wisp = n(X, Y, 0.65 * r, h + 9, 2.4, p.turn)
            moist = 1.52 * basin * (0.86 + 0.24 * broad + 0.16 * wisp) - 0.68 + 0.18 * patch
            lift = 0.58 * basin + 0.25 * local + 0.14 * curl
        elif p.kind == "cirrus":
            across = n(x, y, 2.4 * r, 60, 1.6, p.turn)
            X, Y = x - s * 0.53 * r * across, y + c * 0.53 * r * across
            fibres = 0.66 * n(X, Y, 0.36 * r, 61, 8.0, p.turn) + 0.38 * n(
                X, Y, 0.106 * r, 62, 12.0, p.turn
            )
            moist = 0.60 * broad + 0.43 * patch + 0.53 * fibres
            lift, rough = fibres, 0.48 * n(X, Y, 0.078 * r, 63, 7.0, p.turn)
        elif p.kind == "cirrocumulus":
            # High-altitude ice mackerel ripples: fine crisp cloudlets arranged in delicate wave bands.
            u = (c * X + s * Y) / p.aspect
            v = c * Y - s * X
            ripples = 0.46 * torch.cos(2.0 * math.pi * (v + 0.32 * r * dy) / (2.1 * r))
            beads = self.cells(u + 0.08 * r * curl, v, 0.62 * r, 75)
            fibres = n(X, Y, 0.32 * r, 61, 4.8, p.turn)
            env_cc = torch.sigmoid(1.25 * (0.60 * broad + 0.45 * patch) + 0.15)
            moist = env_cc * (0.64 * beads + 0.44 * ripples + 0.28 * fibres + 0.24) - 0.34
            lift = env_cc * (0.72 * beads + 0.50 * ripples + 0.22 * fibres)
            rough = 0.38 * n(X, Y, 0.12 * r, 63, 4.5, p.turn)
        elif p.kind == "cirrostratus":
            # Broad continuous translucent high-altitude ice sheet with faint fibrous striations.
            fibres = 0.52 * n(X, Y, 0.62 * r, 61, 5.5, p.turn) + 0.32 * n(X, Y, 0.22 * r, 62, 7.5, p.turn)
            moist = 0.54 * broad + 0.32 * patch + 0.30 * fibres + 0.36
            lift, rough = 0.45 * fibres + 0.25 * broad, 0.34 * n(X, Y, 0.16 * r, 63, 5.0, p.turn)
        elif p.kind == "anvil":
            # Outflow anvil shield: dense convective core spreading downwind into fibrous ice fan.
            u_up = x - c * (0.65 * r)
            v_up = y - s * (0.65 * r)
            core = n(u_up, v_up, 1.85 * r, 60, 1.25, p.turn)
            plume = n(X, Y, 1.15 * r, 61, 3.6, p.turn)
            fibres = 0.58 * n(X, Y, 0.34 * r, 62, 7.2, p.turn) + 0.34 * n(X, Y, 0.14 * r, 63, 9.0, p.turn)
            moist = 0.66 * broad + 0.62 * core + 0.52 * plume + 0.34 * fibres
            lift = 0.58 * core + 0.44 * plume + 0.32 * fibres
            rough = 0.42 * n(X, Y, 0.12 * r, 64, 6.0, p.turn)
        return moist, lift, rough, dx, dy


@dataclass
class Volume:
    beta: torch.Tensor  # (z, y, x), bottom first, extinction at 550 nm in 1/m
    left: float  # centre of first voxel
    top: float
    ds: float
    profile: object

    @property
    def dz(self):
        return self.profile.depth / self.beta.shape[0]


def saturation(temp, pressure, ice=False):
    """Saturation mixing ratio in g/kg, temperature in Celsius, pressure in hPa."""
    a, b = (22.46, 272.62) if ice else (17.62, 243.12)
    e = 6.112 * torch.exp(a * temp / (temp + b))
    return 622 * e / (pressure - e)


def adjust(vapour, liquid, temp, pressure, ice=False):
    """Local phase exchange including the first-order latent heat feedback."""
    qs = saturation(temp, pressure, ice)
    latent = 2.82 if ice else 2.49
    slope = (saturation(temp + 0.1, pressure, ice) - qs) * 10.0
    change = (vapour - qs) / (1.0 + latent * slope)
    change = torch.minimum(vapour, torch.maximum(-liquid, change))
    return vapour - change, liquid + change, temp + latent * change


def evolve(weather, p, x, y, ds):
    """Semi-Lagrangian advection with prescribed thermals and buoyancy feedback.

    Moisture perturbations are in g/kg. This is a driven local model, not LES.
    """
    cfg = weather.scene
    n = cfg.levels
    f = ((torch.arange(n, device=x.device) + 0.5) / n)[:, None, None]
    z = p.base + f * p.depth
    amount = cfg.cloud_amount
    m, lift, rough, dx, dy = weather.drivers(p, x, y)
    if p.kind == "haze":
        aod = (0.035 + 0.87 * amount**1.6) * torch.exp(0.39 * m + 0.12 * lift + 0.036 * rough - 0.085)
        shape = torch.exp(-2.8 * f)
        return aod * (shape / shape.mean()) / p.depth
    if p.kind == "uniform_mist":
        # Continuous, whole-domain 3D ground-hugging mist:
        # - Significantly denser (lower transparency) close to the ground (f -> 0)
        #   via a two-scale boundary-layer exponential gradient (~7-10x denser at ground than top)
        # - Spatially undulating inversion top z_top(x, y) + 3D height-varying billows
        #   so it has true 3D volumetric distribution rather than a flat 2D sheet.
        base_tau = 0.07 + 0.36 * (amount**1.12)
        mod_2d = torch.exp((0.36 * m + 0.14 * lift + 0.05 * rough).clamp(-0.48, 0.55))
        # Spatially varying inversion top (0.68..1.05 of depth) and gentle 3D internal eddies
        z_top = 0.82 + 0.18 * torch.tanh(0.85 * m + 0.55 * lift)
        f_eff = (f / z_top.clamp_min(0.45)).clamp_min(0.0)
        # Two-scale vertical decay: dense surface inversion layer + soft elevated mist halo
        vertical = (0.72 * torch.exp(-4.6 * f_eff) + 0.28 * torch.exp(-1.55 * f_eff)) * torch.sigmoid(
            (1.02 - f_eff) * 14.0
        )
        # Subtle 3D volumetric undulation across altitude so upper mist drifts organically
        phase_3d = f * 3.8
        eddy_3d = 1.0 + 0.16 * (f.clamp(0.0, 1.0) ** 0.7) * torch.tanh(
            0.7 * (dx * torch.cos(phase_3d) + dy * torch.sin(phase_3d)) + 0.35 * rough
        )
        raw_3d = vertical * eddy_3d.clamp_min(0.45)
        # Normalize per-column mean to preserve exact horizontal tau calibration (world-invariant)
        norm_col = raw_3d.mean(dim=0, keepdim=True).clamp_min(1e-6)
        return (base_tau * mod_2d) * (raw_3d / norm_col) / p.depth
    ice = p.kind in ICE_KINDS
    fog = p.kind in GROUND_FOG_KINDS
    deep = p.kind in CONVECTIVE_KINDS
    sc_family = p.kind in STRATOCUMULUS_KINDS
    wave_family = p.kind in WAVE_KINDS
    a = weather.angle + p.turn
    c, s = math.cos(a), math.sin(a)
    dz = p.depth / n
    pressure = 1013.0 * torch.exp(-z / 8200)
    env = 16.0 - 0.0065 * z
    if fog:
        env = 9.0 + 1.6 * f
    phase = f * 4.1
    swirl = dx * torch.cos(phase) + dy * torch.sin(phase)
    instability = lift + 0.28 * rough + 0.19 * swirl + 0.20 * m
    top = None
    bot = None
    if p.kind == "cellular":
        top = (
            0.181 + 0.052 * torch.sigmoid(2.5 * lift) + 0.58 * torch.sigmoid(5.0 * (instability - 1.93))
        )
        source = 0.73 * torch.tanh(2.45 * (m + 0.12)) + 0.29 * lift + 0.085 * rough
        profile = 0.30 - 4.55 * (f - top).clamp_min(0.0) - 3.7 * (0.10 - f).clamp_min(0.0)
    elif p.kind == "congestus":
        top = 0.18 + 0.74 * torch.sigmoid(3.2 * (instability - 0.82))
        source = 0.74 * m + 1.02 * lift + 0.22 * rough
        profile = -0.18 - 4.6 * (f - top).clamp_min(0.0) - 4.2 * (0.12 - f).clamp_min(0.0)
    elif deep:
        top = 0.22 + 0.54 * torch.sigmoid(3.5 * (instability - 0.96))
        source = 0.72 * m + 0.91 * lift + 0.18 * rough
        profile = -0.12 - 5.0 * (f - top).clamp_min(0.0) - 4.1 * (0.18 - f).clamp_min(0.0)
    elif sc_family:
        # True 3D domed stratocumulus: spatially varying cloud-top relief top(x, y)
        # and gentle LCL base undulation bot(x, y) eliminate flat equal-thickness slabs
        # and generate strong 3D sunlit-dome vs. shadowed-crevice contrast.
        if p.kind == "stratocumulus_castellanus":
            # Flat Sc deck (~0.36) with tall localized convective turrets shooting up to 0.94!
            top = 0.24 + 0.22 * torch.sigmoid(2.4 * m) + 0.50 * torch.sigmoid(4.2 * (instability - 0.78))
            bot = 0.09 + 0.04 * torch.tanh(0.6 * m)
            source = 0.78 * m + 0.76 * lift + 0.18 * rough
            profile = 0.16 - 4.8 * (f - top).clamp_min(0.0) - 4.4 * (bot - f).clamp_min(0.0)
        elif p.kind == "stratocumulus_lenticularis":
            # Smooth aerodynamic domed pillows with layered vertical taper
            top = 0.26 + 0.58 * torch.sigmoid(2.8 * (lift + 0.45 * m - 0.15))
            bot = 0.16 + 0.08 * torch.sigmoid(-1.8 * lift)
            source = 0.84 * m + 0.62 * lift + 0.10 * rough
            profile = 0.20 - 4.4 * (f - top).clamp_min(0.0) - 4.0 * (bot - f).clamp_min(0.0)
        elif p.kind == "stratocumulus_cumulogenitus":
            # Thick lingering convective cores + thinner spreading horizontal shelves
            top = 0.22 + 0.26 * torch.sigmoid(2.2 * m) + 0.42 * torch.sigmoid(3.6 * (instability - 0.55))
            bot = 0.11 + 0.05 * torch.tanh(-0.5 * lift)
            source = 0.80 * m + 0.66 * lift + 0.16 * rough
            profile = 0.18 - 4.6 * (f - top).clamp_min(0.0) - 4.0 * (bot - f).clamp_min(0.0)
        else:
            # Closed-cell, sheet, rolls, broken Sc: pronounced 3D billow domes (0.28..0.88)
            top = 0.20 + 0.70 * torch.sigmoid(2.6 * (0.75 * lift + 0.45 * m - 0.10))
            bot = 0.11 + 0.05 * torch.tanh(-0.7 * m)
            source = 0.82 * m + 0.58 * lift + 0.15 * rough
            profile = 0.22 - 4.5 * (f - top).clamp_min(0.0) - 4.2 * (bot - f).clamp_min(0.0)
    elif wave_family:
        # 3D undulating gravity-wave cloud: ridge altitude & thickness rise on crests, dip in troughs!
        crest_pos = torch.sigmoid(2.4 * lift)
        z_mid = 0.30 + 0.36 * crest_pos
        half_thick = 0.14 + 0.26 * crest_pos
        top = (z_mid + half_thick).clamp(0.25, 0.94)
        bot = (z_mid - half_thick).clamp(0.06, 0.60)
        source = 0.84 * m + 0.78 * lift + 0.14 * rough
        profile = 0.22 - 4.6 * (f - top).clamp_min(0.0) - 4.2 * (bot - f).clamp_min(0.0)
    elif p.kind in ("veil", "ribbon", "cirrostratus", "altostratus"):
        z_mid = 0.44 + 0.12 * torch.tanh(0.7 * lift)
        source = 0.65 * m + 0.26 * lift + 0.12 * rough
        profile = 0.30 - 2.3 * (f - z_mid).square()
    elif p.kind == "anvil":
        top = 0.46 + 0.42 * torch.sigmoid(2.4 * (lift + 0.4 * m))
        source = 0.78 * m + 0.38 * lift + 0.14 * rough
        profile = 0.24 - 3.6 * (f - top).clamp_min(0.0) - 2.8 * (0.24 - f).clamp_min(0.0)
    elif p.kind == "radiation_fog":
        # Strong ground-hugging nocturnal radiation fog: steepest density near z=0
        z_top = 0.38 + 0.46 * torch.sigmoid(2.0 * (m + 0.4 * lift))
        source = 1.05 * m + 0.28 * lift + 0.08 * rough
        profile = 0.44 - 2.8 * f - 3.8 * (f - z_top).clamp_min(0.0)
    elif fog:
        source = 1.12 * m + 0.30 * lift + 0.075 * rough
        profile = (0.32 if p.kind == "mist" else 0.38) - 2.15 * f
    elif p.kind in ("altocumulus", "cirrocumulus"):
        top = 0.28 + 0.52 * torch.sigmoid(3.0 * (lift + 0.35 * m - 0.15))
        bot = 0.14 + 0.06 * torch.tanh(-0.5 * lift)
        source = 0.82 * m + 0.70 * lift + 0.16 * rough
        profile = 0.18 - 4.4 * (f - top).clamp_min(0.0) - 3.8 * (bot - f).clamp_min(0.0)
    else:
        # stratus, wispy, floccus, thin, cirrus: add gentle 3D top undulation so nothing is a flat slab
        top = 0.32 + 0.44 * torch.sigmoid(2.4 * (lift + 0.35 * m))
        source = 0.88 * m + 0.55 * lift + 0.16 * rough
        profile = 0.16 - 3.8 * (f - top).clamp_min(0.0) - 3.0 * (0.14 - f).clamp_min(0.0)

    forcing = p.bias + source + 1.52 * (amount - 0.5) + profile + 0.13 * swirl
    amp = {
        "fog": 0.118,
        "mist": 0.036,
        "radiation_fog": 0.056,
        "advection": 0.068,
        "valley": 0.058,
        "thin": 0.205,
        "veil": 0.125,
        "ribbon": 0.165,
        "waves": 0.48,
        "lee_waves": 0.52,
        "altocumulus": 0.38,
        "altostratus": 0.14,
        "stratocumulus": 0.46,
        "stratocumulus_sheet": 0.42,
        "stratocumulus_rolls": 0.48,
        "broken_stratocumulus": 0.52,
        "stratocumulus_lenticularis": 0.48,
        "stratocumulus_castellanus": 0.52,
        "stratocumulus_cumulogenitus": 0.48,
        "congestus": 0.52,
        "cirrus": 0.052,
        "cirrocumulus": 0.064,
        "cirrostratus": 0.034,
        "anvil": 0.088,
        "floccus": 0.28,
        "stratus": 0.34,
        "wispy": 0.215,
        "cellular": 0.245,
        "open_cell": 0.42,
    }.get(p.kind, 0.43)
    if p.kind == "cellular":
        forcing = forcing + 1.70 * (instability - 1.62).clamp_min(0.0)
    if p.kind in ("mist", "advection", "valley", "radiation_fog"):
        forcing = 0.42 * F.softplus((forcing + 0.35) / 0.42) - 0.18
    if p.kind in ("cirrostratus", "altostratus"):
        forcing = 0.45 * F.softplus((forcing + 0.40) / 0.45) - 0.10
    elif not fog and not ice:
        # Smooth organic edge feathering: gently rounds the condensation onset near forcing ~ 0
        # so thin cloud skirts feather continuously into clear sky while dense cores remain solid.
        forcing = torch.where(
            forcing > -0.65,
            0.26 * F.softplus((forcing + 0.16) / 0.26) - 0.14,
            forcing,
        )
    forcing = forcing - (f - 0.84).clamp_min(0.0) * 6.5
    vap = (saturation(env, pressure, ice) + amp * forcing).clamp_min(0.0)
    vap, liquid, temp = adjust(vap, torch.zeros_like(vap), env, pressure, ice)
    h, w = x.shape
    extent = lambda k: (torch.arange(k, device=x.device) + 0.5) * (2 / k) - 1
    zz, yy, xx = torch.meshgrid(extent(n), extent(h), extent(w), indexing="ij")
    dt = min(
        4.0,
        0.78 * ds / (1.0 + abs(cfg.shear) * 0.5 + 0.12 * cfg.wind_speed),
        0.8 * dz / max(0.2, p.lift),
    )
    cross = 0.105 * cfg.wind_speed
    u = (f - 0.5) * cfg.shear * c + cross * dy.tanh()
    v = (f - 0.5) * cfg.shear * s - cross * dx.tanh()
    gx, gy = xx - u * (2 * dt / (w * ds)), yy - v * (2 * dt / (h * ds))
    cap = torch.sin(math.pi * f)
    drive = p.lift * cap * torch.tanh(0.92 * instability - 0.28)
    vert = drive
    for _ in range(cfg.steps):
        grid = torch.stack((gx, gy, zz - vert * (2 * dt / p.depth)), -1)
        state = torch.stack((vap, liquid, temp - env))
        carried = F.grid_sample(
            state[None], grid[None], mode="bilinear", padding_mode="border", align_corners=False
        )[0]
        diff = F.avg_pool3d(carried[None], 3, stride=1, padding=1, count_include_pad=False)[0]
        vap, liquid, perturb = torch.lerp(carried, diff, 0.075).unbind()
        temp = env + 0.97 * perturb - (0.024 if fog else 0.0033) * dt * vert
        vap, liquid, temp = adjust(vap, liquid, temp, pressure, ice)
        buoyancy = 9.81 * ((temp - env) / (env + 273.15) - 0.001 * liquid)
        vert = (0.78 * vert + 0.22 * drive + dt * cap * buoyancy).clamp(-p.lift, 1.3 * p.lift)
    density = pressure * 100 / (287.05 * (temp + 273.15))
    if deep:
        lid = torch.sigmoid((top - f) * 20.0)
        base = torch.sigmoid((f - 0.092) * 33.0)
        liquid = liquid * base * lid
    elif (sc_family or wave_family) and top is not None and bot is not None:
        # Clean domed cloud top and undulating LCL base for genuine 3D thickness relief
        lid = torch.sigmoid((top - f) * 16.0)
        base = torch.sigmoid((f - bot) * 22.0)
        liquid = liquid * base * lid
    water = 0.001 * liquid * density
    radius = p.radius_um * 1e-6 * (1.0 + 0.14 * torch.tanh(lift))
    return 1.5 * water / ((917.0 if ice else 1000.0) * radius)


def volume(weather, p, bounds):
    """Generate a local volume plus a domain of dependence for integration."""
    cfg = weather.scene
    ds = cfg.grid_m * (1.75 if p.kind in ("cirrus", "cirrostratus", "anvil", "haze") else 1.0)
    left, top, right, bottom = bounds
    pad = 2 * cfg.steps + 3
    x0, y0 = math.floor(left / ds) - pad, math.floor(top / ds) - pad
    w = math.ceil(right / ds) + pad - x0 + 1
    h = math.ceil(bottom / ds) + pad - y0 + 1
    y, x = torch.meshgrid(
        (torch.arange(h, device=weather.device) + y0) * ds,
        (torch.arange(w, device=weather.device) + x0) * ds,
        indexing="ij",
    )
    beta = evolve(weather, p, x, y, ds)
    beta = beta[:, pad - 2 : 2 - pad, pad - 2 : 2 - pad].contiguous()
    beta.mul_(p.loading * cfg.strength)
    return Volume(beta, (x0 + pad - 2) * ds, (y0 + pad - 2) * ds, ds, p)
