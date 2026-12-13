"""Local, deterministic moist-column model in Cartesian world coordinates."""
import math
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F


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

    def cells(self, u, v, scale, channel):
        """Voronoi competition only locates moisture convergence, not opacity."""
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
        gap = d2.sqrt() - d1.sqrt()
        return 1.1 - 1.75 * d1.sqrt() - 1.22 * torch.exp(-gap * 9.0)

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
        h = 16 if p.kind not in ("veil", "thin", "cirrus") else 44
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
                # Saturated shared base. Only a subset of competing plumes break
                # through the inversion and grow tall turrets.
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
        if p.kind == "cirrus":
            # Thin strands advected along the upper-wind direction.
            across = n(x, y, 2.4 * r, 60, 1.6, p.turn)
            X, Y = x - s * 0.53 * r * across, y + c * 0.53 * r * across
            fibres = 0.66 * n(X, Y, 0.36 * r, 61, 8.0, p.turn) + 0.38 * n(
                X, Y, 0.106 * r, 62, 12.0, p.turn
            )
            moist = 0.60 * broad + 0.43 * patch + 0.53 * fibres
            lift, rough = fibres, 0.48 * n(X, Y, 0.078 * r, 63, 7.0, p.turn)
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
    ice = p.kind == "cirrus"
    fog = p.kind == "fog"
    deep = p.kind in ("heads", "cumulus", "streets", "cellular")
    a = weather.angle + p.turn
    c, s = math.cos(a), math.sin(a)
    dz = p.depth / n
    pressure = 1013.0 * torch.exp(-z / 8200)
    env = 16.0 - 0.0065 * z
    if fog:
        env = 9.0 + 1.4 * f
    # A different phase at each height breaks vertical extrusion. The field is
    # spatially correlated between levels and tilted by shear during advection.
    phase = f * 4.1
    swirl = dx * torch.cos(phase) + dy * torch.sin(phase)
    instability = lift + 0.28 * rough + 0.19 * swirl + 0.20 * m
    if p.kind == "cellular":
        top = (
            0.181 + 0.052 * torch.sigmoid(2.5 * lift) + 0.58 * torch.sigmoid(5.0 * (instability - 1.93))
        )
        source = 0.73 * torch.tanh(2.45 * (m + 0.12)) + 0.29 * lift + 0.085 * rough
        profile = 0.30 - 4.55 * (f - top).clamp_min(0.0) - 3.7 * (0.10 - f).clamp_min(0.0)
    elif deep:
        top = 0.22 + 0.54 * torch.sigmoid(3.5 * (instability - 0.96))
        source = 0.72 * m + 0.91 * lift + 0.18 * rough
        profile = -0.12 - 5.0 * (f - top).clamp_min(0.0) - 4.1 * (0.18 - f).clamp_min(0.0)
    elif p.kind == "veil":
        source = 0.65 * m + 0.23 * lift + 0.12 * rough
        profile = 0.34 - 2.0 * (f - 0.46).square()
    elif fog:
        source = 1.12 * m + 0.30 * lift + 0.075 * rough
        profile = 0.38 - 1.85 * f
    else:
        source = 0.9 * m + 0.55 * lift + 0.16 * rough
        profile = 0.13 - 2.8 * (f - 0.42).square()
    # Weak anomalies represent shallow condensate, stronger ones wet plumes.
    forcing = p.bias + source + 1.52 * (amount - 0.5) + profile + 0.13 * swirl
    amp = {
        "fog": 0.118,
        "thin": 0.205,
        "veil": 0.125,
        "cirrus": 0.052,
        "floccus": 0.28,
        "stratus": 0.38,
        "wispy": 0.215,
        "cellular": 0.245,
    }.get(p.kind, 0.43)
    if p.kind == "cellular":
        forcing = forcing + 1.70 * (instability - 1.62).clamp_min(0.0)
    # Dry air at the inversion entrains into cloud edges.
    forcing = forcing - (f - 0.84).clamp_min(0.0) * 6.5
    vap = (saturation(env, pressure, ice) + amp * forcing).clamp_min(0.0)
    vap, liquid, temp = adjust(vap, torch.zeros_like(vap), env, pressure, ice)
    h, w = x.shape
    extent = lambda k: (torch.arange(k, device=x.device) + 0.5) * (2 / k) - 1
    zz, yy, xx = torch.meshgrid(extent(n), extent(h), extent(w), indexing="ij")
    # Integrate in a translating frame. Only vertical shear and turbulent
    # velocities remain in the horizontal transport.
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
        # Turbulent exchange mixes neighbouring water anomalies before phase change.
        diff = F.avg_pool3d(carried[None], 3, stride=1, padding=1, count_include_pad=False)[0]
        vap, liquid, perturb = torch.lerp(carried, diff, 0.075).unbind()
        temp = env + 0.97 * perturb - (0.024 if fog else 0.0033) * dt * vert
        vap, liquid, temp = adjust(vap, liquid, temp, pressure, ice)
        buoyancy = 9.81 * ((temp - env) / (env + 273.15) - 0.001 * liquid)
        vert = (0.78 * vert + 0.22 * drive + dt * cap * buoyancy).clamp(-p.lift, 1.3 * p.lift)
    density = pressure * 100 / (287.05 * (temp + 273.15))
    # Q_ext ~= 2. Bulk spherical-equivalent effective radius for ice.
    if deep:
        # Occupied fraction of each partly cloudy voxel tapers near the lid.
        lid = torch.sigmoid((top - f) * 20.0)
        base = torch.sigmoid((f - 0.092) * 33.0)
        liquid = liquid * base * lid
    water = 0.001 * liquid * density
    radius = p.radius_um * 1e-6 * (1.0 + 0.14 * torch.tanh(lift))
    return 1.5 * water / ((917.0 if ice else 1000.0) * radius)


def volume(weather, p, bounds):
    """Generate a local volume plus a domain of dependence for integration."""
    cfg = weather.scene
    ds = cfg.grid_m * (1.75 if p.kind in ("cirrus", "haze") else 1.0)
    left, top, right, bottom = bounds
    # One advection stencil and one diffusion stencil per integration step.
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
