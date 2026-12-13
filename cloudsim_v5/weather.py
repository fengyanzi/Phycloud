"""Local, deterministic moist-column model in Cartesian world coordinates."""
import math
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F
from .config import CONVECTIVE_KINDS, GROUND_FOG_KINDS, ICE_KINDS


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
        """Voronoi competition only locates moisture convergence, not opacity."""
        r1, gap = self._cell_distances(u, v, scale, channel)
        return 1.1 - 1.75 * r1 - 1.22 * torch.exp(-gap * 9.0)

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
        h = 16 if p.kind not in ("veil", "thin", "cirrus", "cirrostratus", "anvil", "ribbon", "waves") else 44
        dx = n(x, y, 0.78 * r, h, 1.38) + 0.35 * n(x, y, 0.24 * r, h + 1, 1.0, 0.6)
        dy = n(x, y, 0.93 * r, h + 2, 1.25) + 0.36 * n(x, y, 0.26 * r, h + 3, 1.0, -0.71)
        bend = 0.114 if p.kind == "cellular" else 0.196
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
            # Realistic Stratocumulus/Altocumulus Undulatus:
            # Broad, soft, undulating mesoscale cloud swells (~1.4-1.9 km wavelength)
            # emerging smoothly from a patchy mid-level deck — avoids narrow cotton-rope stripes.
            u = c * x + s * y
            v = c * y - s * x
            slow_bend = 0.95 * r * n(x, y, 6.2 * r, 64, 1.25, p.turn) + 0.18 * r * dy
            wv = v + slow_bend
            chirp = 1.0 + 0.12 * torch.tanh(n(x, y, 7.5 * r, 65, 1.15, p.turn))
            wavelength = 3.45 * r * chirp
            phase = 2.0 * math.pi * (wv / wavelength + 0.12 * torch.sin(u / (8.5 * r) + self.phase[66][0] * 0.05))
            # Soft broad undulation (gentle sinusoidal thickness swell, not a sharp binary bar)
            swell = 0.78 * torch.cos(phase) - 0.14 * torch.cos(2.0 * phase)
            # Broad rounded cloud pillows nested along the swells
            pillows = self.cells(u / 1.35, v + 0.16 * r * dy, 1.15 * r, 76)
            sub_soft = n(X, Y, 1.35 * r, 67, 2.2, p.turn + 0.08)
            # Mesoscale moisture patchiness keeps swells soft and organically bounded
            deck_env = 0.68 * broad + 0.46 * patch + 0.26 * sub_soft
            packet = torch.sigmoid(1.15 * deck_env + 0.25)
            moist = packet * (0.62 * swell + 0.42 * pillows + 0.48 * deck_env + 0.34) - 0.26
            lift = packet * (0.68 * swell + 0.48 * pillows + 0.24 * sub_soft + 0.14 * curl)
        elif p.kind == "altocumulus":
            # Mid-level mackerel-sky / altocumulus stratiformis: regular cellular globules
            # with weak wave-band alignment and narrow clear fissures between cloudlets.
            u = (c * X + s * Y) / p.aspect
            v = c * Y - s * X
            globules = self.cells(u + 0.10 * r * curl, v, 0.72 * r, 75)
            sub_glob = self.cells(u, v + 0.08 * r * dx, 0.38 * r, 78)
            weak_band = 0.32 * torch.cos(2.0 * math.pi * (v + 0.4 * r * dy) / (2.8 * r))
            sector = torch.sigmoid(1.15 * broad + 0.55 * patch + 0.25)
            moist = sector * (0.78 * globules + 0.34 * sub_glob + weak_band + 0.38) - 0.36 + 0.25 * broad
            lift = sector * (0.92 * globules + 0.44 * sub_glob + 0.28 * weak_band + 0.20 * curl)
        elif p.kind == "stratocumulus":
            # Large-scale closed-cell stratocumulus (~1.2-2.4 km broad rounded plates with narrow fissures).
            u = (c * X + s * Y) / p.aspect
            v = c * Y - s * X
            _, gap = self._cell_distances(u, v, 2.15 * r, 74)
            # Closed cells: bright broad interior plates, narrow darker/clear boundaries at small gap.
            plate = torch.tanh(gap / 0.24) * 1.45 - 0.55
            billow = self.cells(u + 0.14 * r * curl, v, 0.95 * r, 77)
            macro = n(x, y, 4.2 * r, h + 8, 1.3, p.turn)
            soft = n(X, Y, 1.45 * r, h + 9, 1.8, p.turn)
            moist = 0.62 * macro + 0.42 * broad + 0.68 * plate + 0.28 * billow + 0.22 * soft + 0.16
            lift = 0.56 * plate + 0.42 * billow + 0.24 * soft + 0.18 * curl
        elif p.kind == "stratocumulus_sheet":
            # Vast marine/continental stratocumulus opacus sheet (2-4.5 km broad undulating slabs).
            u = (c * X + s * Y) / p.aspect
            v = c * Y - s * X
            macro = n(x, y, 4.6 * r, h + 8, 1.35, p.turn)
            slab = self.cells(u + 0.12 * r * dx, v, 1.85 * r, 74)
            sub_slab = self.cells(u, v + 0.12 * r * dy, 0.92 * r, 77)
            drift = n(X, Y, 1.85 * r, h + 9, 2.1, p.turn)
            moist = 0.72 * macro + 0.48 * broad + 0.46 * slab + 0.24 * sub_slab + 0.28 * drift + 0.38
            lift = 0.48 * slab + 0.34 * sub_slab + 0.28 * drift + 0.16 * curl
        elif p.kind == "stratocumulus_rolls":
            # Broad mesoscale stratocumulus rolls (1.6-2.6 km wavelength, wide rounded slabs, soft breaks).
            u = c * x + s * y
            v = c * y - s * x
            bend = 0.85 * r * n(x, y, 5.8 * r, 64, 1.35, p.turn) + 0.16 * r * dy
            roll_wave = torch.cos(2.0 * math.pi * (v + bend) / (2.75 * r))
            broad_cell = self.cells((c * X + s * Y) / 1.45, c * Y - s * X, 1.55 * r, 74)
            macro = n(x, y, 4.5 * r, h + 8, 1.3, p.turn)
            soft = n(X, Y, 1.35 * r, h + 9, 2.2, p.turn)
            moist = 0.58 * macro + 0.40 * broad + 0.56 * roll_wave + 0.44 * broad_cell + 0.24 * soft + 0.14
            lift = 0.58 * roll_wave + 0.52 * broad_cell + 0.26 * soft + 0.18 * curl
        elif p.kind == "broken_stratocumulus":
            # Large flat-bottomed stratocumulus rafts (1.4-3.2 km across) separated by clear gaps.
            u = (c * X + s * Y) / p.aspect
            v = c * Y - s * X
            macro = n(x, y, 4.2 * r, h + 8, 1.25, p.turn)
            raft = self.cells(u + 0.10 * r * dx, v, 1.75 * r, 74)
            lobe = self.cells(u, v + 0.10 * r * curl, 0.82 * r, 77)
            edge_soft = n(X, Y, 1.30 * r, h + 9, 1.7, p.turn)
            moist = 0.78 * macro + 0.52 * broad + 0.54 * raft + 0.26 * lobe + 0.22 * edge_soft - 0.08
            lift = 0.54 * raft + 0.38 * lobe + 0.24 * edge_soft + 0.16 * curl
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
            # Relatively uniform, whole-domain gentle ground mist with soft large-scale breathing
            # and fine translucent airlight texture (no harsh clear-vs-opaque cutouts).
            gentle = n(x, y, 2200 * sc, 52, 1.3, p.turn)
            veil = n(X, Y, 1.6 * r, 53, 1.9, p.turn + 0.15)
            micro = n(X, Y, 0.48 * r, 54, 1.5, p.turn - 0.1)
            moist = 0.32 * gentle + 0.22 * broad + 0.16 * veil + 0.08 * micro
            lift = 0.14 * veil + 0.10 * micro + 0.06 * curl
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
        # Continuous, whole-domain translucent ground mist: smooth optical depth everywhere
        # with gentle large-scale moisture breathing and shallow boundary-layer decay.
        base_tau = 0.06 + 0.34 * (amount**1.15)
        mod = torch.exp((0.46 * m + 0.16 * lift + 0.08 * rough).clamp(-0.65, 0.75))
        # Subtle vertical profile concentrated near the ground (0..140 m)
        shape = torch.exp(-1.65 * f) * torch.sigmoid((0.96 - f) * 18.0)
        return (base_tau * mod) * (shape / shape.mean()) / p.depth
    ice = p.kind in ICE_KINDS
    fog = p.kind in GROUND_FOG_KINDS
    deep = p.kind in CONVECTIVE_KINDS
    a = weather.angle + p.turn
    c, s = math.cos(a), math.sin(a)
    dz = p.depth / n
    pressure = 1013.0 * torch.exp(-z / 8200)
    env = 16.0 - 0.0065 * z
    if fog:
        env = 9.0 + 1.4 * f
    phase = f * 4.1
    swirl = dx * torch.cos(phase) + dy * torch.sin(phase)
    instability = lift + 0.28 * rough + 0.19 * swirl + 0.20 * m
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
    elif p.kind in ("veil", "ribbon", "cirrostratus"):
        source = 0.65 * m + 0.23 * lift + 0.12 * rough
        profile = 0.34 - 2.0 * (f - 0.46).square()
    elif p.kind == "anvil":
        source = 0.78 * m + 0.34 * lift + 0.14 * rough
        profile = 0.28 - 2.4 * (f - 0.62).square()
    elif fog:
        source = 1.12 * m + 0.30 * lift + 0.075 * rough
        profile = (0.32 if p.kind == "mist" else 0.38) - 1.85 * f
    elif p.kind == "waves":
        # Lenticular/undulatus wave layer: thin, peaked near mid-inversion with tapered flanks.
        source = 0.86 * m + 0.68 * lift + 0.14 * rough
        profile = 0.22 - 4.2 * (f - 0.48).square()
    elif p.kind == "altocumulus":
        source = 0.82 * m + 0.66 * lift + 0.16 * rough
        profile = 0.16 - 3.6 * (f - 0.44).square()
    elif p.kind in ("stratocumulus", "stratocumulus_sheet", "stratocumulus_rolls", "broken_stratocumulus"):
        source = 0.90 * m + 0.44 * lift + 0.12 * rough
        profile = 0.26 - 3.0 * (f - 0.48).square()
    else:
        source = 0.9 * m + 0.55 * lift + 0.16 * rough
        profile = 0.13 - 2.8 * (f - 0.42).square()
    forcing = p.bias + source + 1.52 * (amount - 0.5) + profile + 0.13 * swirl
    amp = {
        "fog": 0.118,
        "mist": 0.036,
        "advection": 0.068,
        "valley": 0.058,
        "thin": 0.205,
        "veil": 0.125,
        "ribbon": 0.165,
        "waves": 0.24,
        "altocumulus": 0.26,
        "stratocumulus": 0.34,
        "stratocumulus_sheet": 0.32,
        "stratocumulus_rolls": 0.34,
        "broken_stratocumulus": 0.36,
        "congestus": 0.52,
        "cirrus": 0.052,
        "cirrostratus": 0.034,
        "anvil": 0.088,
        "floccus": 0.28,
        "stratus": 0.38,
        "wispy": 0.215,
        "cellular": 0.245,
        "open_cell": 0.42,
    }.get(p.kind, 0.43)
    if p.kind == "cellular":
        forcing = forcing + 1.70 * (instability - 1.62).clamp_min(0.0)
    if p.kind in ("mist", "advection", "valley"):
        forcing = 0.42 * F.softplus((forcing + 0.35) / 0.42) - 0.18
    if p.kind == "cirrostratus":
        forcing = 0.45 * F.softplus((forcing + 0.40) / 0.45) - 0.10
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
