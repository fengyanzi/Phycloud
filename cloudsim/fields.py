"""Optical-thickness fields for individual cloud / haze layers (v3)."""
import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F

from .noise import powerlaw_noise
from .ops import gaussian_blur, warp


@dataclass
class LayerSpec:
    """Geometry and optics of one horizontally extended scattering layer.

    Lengths are in pixels of the output image. For ``kind="cloud"`` the layer
    is thresholded to ``coverage`` and ``tau`` sets the upper quantile of the
    550 nm optical thickness inside it. For ``kind="haze"`` the layer covers
    the moist sector, ``tau`` is its nominal optical thickness and ``variability`` the
    log-normal spread of the slowly varying field.
    """

    name: str
    kind: str = "cloud"            # "cloud" | "haze"
    coverage: float = 0.5          # fraction of the canvas covered by the layer
    tau: float = 10.0
    variability: float = 0.3       # haze only
    shape_slope: float = 3.5       # spectral slope of the coverage field (smooth bodies)
    outer_scale: float = 1024.0    # size of the largest cloud systems
    anisotropy: float = 1.0        # >1: bodies elongated along ``angle``
    angle: float = 0.0             # radians
    warp_px: float = 40.0          # large-scale edge distortion
    warp_scale: float = 256.0
    detail_warp_px: float = 8.0    # small-scale billows / fibres along edges
    detail_warp_scale: float = 48.0
    edge_width: float = 0.5        # thickening length inside the edge (field std units)
    edge_power: float = 1.0        # >1 gives wispy translucent fringes before dense core
    edge_noise: float = 0.0        # fine turbulence added before thresholding (frays edges)
    edge_noise_scale: float = 64.0
    cluster_scale: float = 0.0     # >0: multi-scale convective cluster envelope (v3 cumulus)
    cluster_strength: float = 0.0  # weight of macro cluster modulation
    cell_scale: float = 0.0        # >0: individual puffy convective cell scale (px)
    shadow_darkness: float = 1.0   # >1 deepens direct shadow extinction for crisp shadows
    shadow_sharpness: float = 1.0  # >1 reduces diffuse shadow blur to keep crisp silhouette
    texture_sigma: float = 0.4     # log-normal in-cloud variability
    texture_scale: float = 512.0
    texture_slope: float = 2.5
    texture_anisotropy: float = 1.0
    fiber_spread: float = 0.0      # radians; spatial wandering of the fibre direction
    smooth_px: float = 2.0         # removes sub-resolution noise from tau
    radiative_smooth_px: float = 16.0  # multiple-scattering smoothing of reflected light
    g: float = 0.85                # scattering asymmetry (water 0.85, ice ~0.75)
    angstrom: float = 0.0          # tau(lambda) ~ lambda^-angstrom
    tint: tuple = (1.0, 1.0, 1.0)  # linear RGB multiplier of the layer body colour
    altitude_px: float = 600.0     # height above ground, drives shadow displacement
    thickness_px: float = 0.0      # vertical extent used for 3-D shading (0 = flat)
    relief_contrast: float = 0.6   # 0 = flat-lit body, 1 = full turret self-shadowing
    self_shadow: float = 0.4       # max darkening in inter-turret crevices
    bump_amp: float = 0.0          # cauliflower turrets on the cloud top (relative height)
    bump_scale: float = 64.0
    forward_blur_px: float = 6.0   # small-angle forward-scatter halo of the ground
    casts_shadow: bool = True
    airlight: tuple = (0.6, 0.66, 0.76)  # haze only: path radiance at infinite depth
    adjacency: float = 0.3         # haze only: share of scattered ground light
    adjacency_px: float = 32.0
    extra: dict = field(default_factory=dict)
    haze_patchiness: float = 0.0   # haze only: localisation of sparse banks (0 = full field)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["tint"] = list(self.tint)
        d["airlight"] = list(self.airlight)
        return d


def _quantile(x: torch.Tensor, q: float) -> torch.Tensor:
    flat = x.flatten()
    step = max(1, flat.numel() // 2_000_000)
    return torch.quantile(flat[::step], q)


MAX_STRAIN = 0.6


def _displacement(noise, amp: float, scale: float):
    """Smooth displacement field whose local strain stays below MAX_STRAIN."""
    dx, dy = noise(3.5, scale), noise(3.5, scale)
    strain = torch.stack([*torch.gradient(dx), *torch.gradient(dy)]).abs().amax(0)
    limit = MAX_STRAIN / torch.quantile(strain.flatten()[::97], 0.99).clamp_min(1e-6)
    amp = min(amp, float(limit))
    return dx * amp, dy * amp


def _curved_fibres(spec: LayerSpec, shape, generator, device, n: int = 7) -> torch.Tensor:
    """Anisotropic texture whose fibre direction drifts smoothly across the canvas."""
    local = spec.fiber_spread * powerlaw_noise(shape, 3.5, max(shape), 1.0, 0.0, generator, device)
    offsets = torch.linspace(-2.5, 2.5, n).tolist()
    step = offsets[1] - offsets[0]
    num = torch.zeros(shape, device=device)
    norm = torch.zeros(shape, device=device)
    for off in offsets:
        delta = off * spec.fiber_spread
        fib = powerlaw_noise(shape, spec.texture_slope, spec.texture_scale, spec.texture_anisotropy,
                             spec.angle + delta, generator, device)
        wgt = torch.exp(-0.5 * ((local - delta) / (step * spec.fiber_spread)) ** 2)
        num += wgt * fib
        norm += wgt * wgt
    tex = num / norm.sqrt().clamp_min(1e-6)
    return (tex - tex.mean()) / tex.std()


def _convective_cumulus_field(spec: LayerSpec, shape, noise, generator, device):
    """Coalesced multi-cloud field with a flat-topped cluster pedestal (v3).

    Why adding a Gaussian macro field ``w * macro + (1 - w) * puffs`` previously failed
    for stratocumulus (`stratus`) and large connected clouds:
    - A Gaussian ``macro`` field peaks at ``+2.2`` in the geometric center of the cluster.
      Adding it linearly floods all the valleys between individual clouds in the center of
      the cluster into one giant, thick, flat slab (while starving clouds on the flanks)!
    - In nature, the mesoscale cluster envelope acts as a **flat-topped spatial gate / pedestal**:
      it suppresses clouds in the clear-sky corridors (`macro < 0`), but plateaus to a flat
      baseline inside the convective cluster zone (`macro > 0`).
    - On top of that flat pedestal, individual convective cloud puffs (`380-560 px`) and
      cotton billows (`170-220 px` & `65-95 px`) rise to their own natural peaks (`云核`)
      and dip down into semi-transparent cotton saddles (`depth ~ 0.1-0.35`) or clear gaps
      between connected clouds (`多个云朵连在一起`)!
    """
    is_stratus = (spec.name == "stratus") or (spec.coverage >= 0.36)
    macro_scale = spec.cluster_scale if spec.cluster_scale > 0 else spec.outer_scale * 1.35
    c_scale = spec.cell_scale if spec.cell_scale > 0 else spec.outer_scale * 0.50

    # 1. Flat-topped mesoscale cluster pedestal:
    #    Strongly negative in clear-sky corridors (separating the scene into 2-5 cloud groups),
    #    but saturates via `tanh` to a flat ceiling inside each cluster so it NEVER floods the
    #    valleys between connected clouds into one giant central slab!
    macro_raw = powerlaw_noise(shape, 3.45, macro_scale, 1.35 if is_stratus else 1.50, spec.angle, generator, device)
    bay_scale = c_scale * (0.90 if is_stratus else 0.95)
    bay = powerlaw_noise(shape, 3.20, bay_scale, 1.25, spec.angle - 0.48, generator, device)
    macro_carved = macro_raw - 0.45 * (bay - 0.20).clamp_min(0.0)
    macro_carved = (macro_carved - macro_carved.mean()) / macro_carved.std().clamp_min(1e-6)

    # Flat-topped inside positive cluster zones (`<= +0.42`), deep drop in negative clear-sky zones
    pedestal = 0.42 * torch.tanh(1.6 * macro_carved) - 0.75 * (-macro_carved - 0.10).clamp_min(0.0)

    # 2. Individual cloud puffs (`云朵`, proportional to `c_scale` so GSD/resolution scaling
    #    zooms clouds self-similarly across all scales) + convective billows:
    if is_stratus:
        p1 = powerlaw_noise(shape, 3.22, c_scale * 0.96, 1.25, spec.angle + 0.38, generator, device)
        p2 = powerlaw_noise(shape, 3.10, c_scale * 0.68, 1.18, spec.angle - 0.62, generator, device)
    else:
        p1 = powerlaw_noise(shape, 3.25, c_scale * 1.04, 1.40, spec.angle + 0.40, generator, device)
        p2 = powerlaw_noise(shape, 3.10, c_scale * 0.72, 1.30, spec.angle - 0.65, generator, device)

    billow_lg = powerlaw_noise(shape, 2.88, max(28.0, c_scale * 0.32), 1.22, spec.angle + 0.30, generator, device)
    billow_md = powerlaw_noise(shape, 2.45, max(14.0, c_scale * 0.14), 1.15, spec.angle - 0.50, generator, device)

    puffs = 0.44 * p1 + 0.30 * p2 + 0.18 * billow_lg + 0.08 * billow_md
    puffs = (puffs - puffs.mean()) / puffs.std().clamp_min(1e-6)

    smooth_body = pedestal + 0.82 * puffs
    smooth_body = (smooth_body - smooth_body.mean()) / smooth_body.std().clamp_min(1e-6)

    # 3. Fractal cotton tearing across cloud borders AND inter-cloud saddle bridges
    edge_band = torch.exp(-0.5 * ((smooth_body - 0.25) / 0.68) ** 2)
    tear_med = powerlaw_noise(shape, 2.65, max(24.0, c_scale * 0.25), 1.28, spec.angle + 0.85, generator, device)
    tear_fine = powerlaw_noise(shape, 2.20, max(10.0, c_scale * 0.09), 1.15, 0.0, generator, device)
    edge_tear = 0.62 * tear_med + 0.38 * tear_fine
    base = smooth_body + (0.28 * edge_band + 0.08) * edge_tear
    base = (base - base.mean()) / base.std().clamp_min(1e-6)

    # Co-aligned sub-puff relief field `cells` (100% phase-aligned with `puffs`)
    cells = 0.55 * p1 + 0.45 * p2 + 0.40 * billow_lg + 0.20 * billow_md
    cells = (cells - cells.mean()) / cells.std().clamp_min(1e-6)
    return base, cells


def _flocculent_thin_field(spec: LayerSpec, shape, generator, device):
    """Scattered optically thin cotton tufts (絮状薄云).

    Cumulus and stratus sit on a flat-topped cluster pedestal so neighbouring
    puffs coalesce into a deck. Floccus does the opposite: a peaked patch gate
    only permits small groups, and an explicit gap field drops the saddles
    between tufts below the coverage threshold.
    """
    c_scale = spec.cell_scale if spec.cell_scale > 0 else max(48.0, spec.outer_scale * 0.18)
    macro_scale = spec.cluster_scale if spec.cluster_scale > 0 else c_scale * 3.4

    macro = powerlaw_noise(shape, 3.35, macro_scale, 1.12, spec.angle, generator, device)
    gate = torch.tanh(1.25 * macro)

    p1 = powerlaw_noise(shape, 3.15, c_scale * 1.00, 1.18, spec.angle + 0.40, generator, device)
    p2 = powerlaw_noise(shape, 2.95, c_scale * 0.58, 1.10, spec.angle - 0.75, generator, device)
    billow = powerlaw_noise(shape, 2.55, max(12.0, c_scale * 0.30), 1.08, spec.angle + 0.25, generator, device)
    fine = powerlaw_noise(shape, 2.15, max(8.0, c_scale * 0.12), 1.05, 0.0, generator, device)

    puffs = 0.56 * p1 + 0.30 * p2 + 0.10 * billow + 0.04 * fine
    puffs = (puffs - puffs.mean()) / puffs.std().clamp_min(1e-6)

    # Light gap carving: separate neighbouring tufts without shredding each one into specks.
    gap = powerlaw_noise(shape, 3.15, c_scale * 1.05, 1.08, spec.angle + 1.15, generator, device)
    body = 0.28 * gate + 1.15 * puffs - 0.22 * (gap - 0.20).clamp_min(0.0)
    body = (body - body.mean()) / body.std().clamp_min(1e-6)

    edge_band = torch.exp(-0.5 * ((body - 0.10) / 0.62) ** 2)
    tear = 0.70 * billow + 0.30 * fine
    if spec.edge_noise > 0:
        fray = powerlaw_noise(shape, 2.40, max(spec.edge_noise_scale, 8.0), 1.05, spec.angle + 0.6, generator, device)
        tear = tear + 0.35 * spec.edge_noise * fray
    base = body + (0.22 * edge_band + 0.04) * tear
    base = (base - base.mean()) / base.std().clamp_min(1e-6)

    cells = 0.62 * p1 + 0.38 * p2 + 0.22 * billow
    cells = (cells - cells.mean()) / cells.std().clamp_min(1e-6)
    return base, cells


def _smoothstep(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return x.square() * (3.0 - 2.0 * x)


def _street_banks(spec, shape, eddy, cell, bias, viewport):
    """Moist sector, wind-aligned banks and exposure of their fronts."""
    # A long, wind-aligned moisture anomaly sets the axis of several broken
    # streets. Displace only that organising field so local cells can grow
    # across the edges of neighbouring rolls.
    roll = eddy(4.4, spec.cluster_scale, spec.anisotropy)
    dx, dy = _displacement(eddy, spec.warp_px, spec.warp_scale)
    roll = warp(roll, dx, dy)
    # Convergence lines meander with the same displacement as the roll.
    # Their spacing and strength wander, and below they terminate at the
    # dry sector or merge where a mature complex spans two adjacent lines.
    spacing = max(4.0, spec.cluster_scale)
    sin_a, cos_a = math.sin(spec.angle), math.cos(spec.angle)
    x = torch.arange(shape[1], device=roll.device, dtype=roll.dtype)
    y = torch.arange(shape[0], device=roll.device, dtype=roll.dtype)[:, None]
    crosswind = (y + dy) * cos_a - (x + dx) * sin_a
    convergence = torch.cos(2.0 * math.pi * (crosswind / spacing + 0.16 * roll))
    roll = 0.79 * roll + 0.63 * convergence
    # Moisture varies across the scene even at small cloud scales. Calibrate
    # the wet sector in the output frame, then let individual rolls develop
    # inside it. Off-frame condensate remains available for shadow projection.
    view = roll if viewport is None else roll[viewport]
    sector_length = max(1.05 * min(view.shape), 1.75 * spec.outer_scale)
    moisture = eddy(4.2, sector_length, 1.55, 0.27)
    if bias is not None:
        moisture = moisture + bias
    sample = moisture if viewport is None else moisture[viewport]
    coverage = max(0.0, min(1.0, spec.coverage))
    onset = _quantile(sample, 1.0 - coverage)
    humidity = (moisture - onset) / sample.std(unbiased=False).clamp_min(0.15)
    sector = _smoothstep((humidity + 0.82) / 1.55)

    # Roll convergence joins several cells into a bank where the larger
    # complex is growing. Windward and leeward boundaries have different
    # widths. Stronger rolls keep their direction across neighbouring cells.
    complex_lift = eddy(3.8, 4.3 * cell, 1.30, 0.38)
    lift = 0.85 * roll + (0.38 + spec.cluster_strength) * complex_lift + 0.90 * sector - 0.52
    gy, gx = torch.gradient(lift)
    wind_slope = cos_a * gx + sin_a * gy
    front = torch.sigmoid(2.4 * cell * wind_slope)
    width = 1.42 - 0.88 * front
    band = _smoothstep(0.50 + (lift + 0.18) / width)
    bank = sector * band
    maturity = bank * _smoothstep((0.85 * complex_lift + 0.46 * roll + 1.30 * sector - 0.28) / 1.95)
    return bank, maturity, front


def _thermal_clusters(shape, cell, generator, device):
    """Splat irregular families of finite, overlapping domes on a coarse canvas."""
    pitch = max(3.0, 0.72 * cell)
    samples = min(24, math.ceil(pitch))
    rows, cols = (math.ceil(length / pitch) for length in shape)
    count = (rows + 2) * (cols + 2)

    def draw():
        return torch.rand(count, 1, 1, generator=generator, device=device)

    axis = (torch.arange(3 * samples, device=device) + 0.5) / samples - 1.5
    offset_x = axis[None, None, :] - 0.90 * (draw() - 0.5)
    offset_y = axis[None, :, None] - 0.90 * (draw() - 0.5)
    size = 0.33 + 0.35 * draw()
    vigor = 0.35 + 0.90 * draw()
    patches = 0.0
    for lobe in range(3):
        angle = 2.0 * math.pi * draw()
        along = offset_x * torch.cos(angle) + offset_y * torch.sin(angle)
        across = offset_y * torch.cos(angle) - offset_x * torch.sin(angle)
        reach = 0.0 if lobe == 0 else size * (0.28 + 0.65 * draw())
        radius = size if lobe == 0 else size * (0.42 + 0.36 * draw())
        distance_sq = ((along - reach) / radius).square() + (across / (radius * (0.68 + 0.34 * draw()))).square()
        patches = patches + vigor * (1.0 - distance_sq).clamp_min(0.0).square()

    canvas = F.fold(patches.flatten(1).T.unsqueeze(0), ((rows + 4) * samples, (cols + 4) * samples),
                    kernel_size=3 * samples, stride=samples)
    interior = canvas[..., 2 * samples : (rows + 2) * samples, 2 * samples : (cols + 2) * samples]
    raster = F.interpolate(interior, size=(round(rows * pitch), round(cols * pitch)), mode="bilinear", align_corners=False)
    return raster[0, 0, :shape[0], :shape[1]]


def _competing_caps(shape, pitch, generator, device):
    """Finite domes with a notch where neighbouring updrafts meet."""
    pitch = max(3.0, pitch)
    rows, cols = (math.ceil(length / pitch) for length in shape)
    height, width = (min(length, math.ceil(14 * length / pitch)) for length in shape)
    props = torch.rand(rows + 2, cols + 2, 4, device=device, generator=generator)
    xpos = (torch.arange(width, device=device) + 0.5) * (shape[1] / width / pitch)
    ypos = (torch.arange(height, device=device) + 0.5) * (shape[0] / height / pitch)
    col = xpos.long().clamp_max(cols - 1)
    row = ypos.long().clamp_max(rows - 1)
    local_x = xpos - col
    local_y = (ypos - row)[:, None]
    highest = torch.zeros(height, width, device=device)
    second = torch.zeros_like(highest)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            params = props[(row + 1 + dy)[:, None], col + 1 + dx]
            radius = 0.57 + 0.46 * params[..., 2]
            offset_x = (local_x - dx - 0.06 - 0.88 * params[..., 0]) / radius
            offset_y = (local_y - dy - 0.06 - 0.88 * params[..., 1]) / radius
            peak = (0.69 + 0.40 * params[..., 3]) * (1.0 - offset_x.square() - offset_y.square()).clamp_min(0).square()
            second = torch.maximum(second, torch.minimum(highest, peak))
            highest = torch.maximum(highest, peak)
    notch = torch.exp(-((highest - second) / 0.19).square()) * _smoothstep(second / 0.38)
    relief = highest * (1.0 - 0.52 * notch)
    return F.interpolate(relief[None, None], size=shape, mode="bilinear", align_corners=False)[0, 0]


def _street_fringe_depth(spec, tau, interior, cell, front, meander, debris, fray):
    """Feed short, crisp cumulus wisps from selected flanks of the thick columns."""
    depth = tau / max(spec.tau, 1e-6)
    leeward = 1.0 - gaussian_blur(front, 0.05 * cell)
    drift = cell * (0.06 + 0.12 * leeward)
    shear = 0.045 * cell * torch.tanh(meander)
    wind_x, wind_y = math.cos(spec.angle), math.sin(spec.angle)
    dx = -wind_x * drift - wind_y * shear
    dy = -wind_y * drift + wind_x * shear
    parent = _smoothstep((depth - 0.48) / 0.44)
    release = _smoothstep((0.55 * meander + 0.72 * debris + 0.30) / 1.25)
    root = gaussian_blur(parent * (0.18 + 0.82 * release), 0.055 * cell)
    neck = warp(root, 0.5 * dx, 0.5 * dy)
    tip = warp(root, dx, dy)
    attached = torch.maximum(root, torch.minimum(tip, 1.55 * neck))
    foothold = _smoothstep(attached / 0.36)
    humid = _smoothstep((0.68 * debris + 0.24 * fray + 0.25 * meander + 0.45) / 1.45)
    remnants = _smoothstep((debris + 0.22 * fray - 0.28) / 1.40)
    retention = 0.03 + 0.40 * remnants + foothold * (0.35 + 0.45 * humid)
    fringe = tau * retention + spec.tau * 0.20 * attached * (0.30 + 0.70 * humid)
    exposed = (1.0 - 0.50 * interior) * (1.0 - _smoothstep((depth - 0.16) / 0.42))
    return torch.lerp(tau, fringe, exposed)


def _street_optical_depth(spec, shape, generator, device, bias, viewport):
    """Separate material paths; only the organising bank and wind are shared."""
    def eddy(slope, length, stretch=1.0, turn=0.0):
        return powerlaw_noise(shape, slope, max(2.0, length), stretch, spec.angle + turn, generator, device)

    cell = max(3.0, spec.cell_scale or 0.06 * min(shape))
    bank, maturity, front = _street_banks(spec, shape, eddy, cell, bias, viewport)
    growth = _smoothstep((eddy(4.6, 3.2 * cell, 1.25) + 0.80) / 1.65)
    billows = eddy(3.6, 0.55 * cell, 1.12, -0.45)
    meander = eddy(4.1, 1.15 * cell, 1.35, 0.30)
    debris = eddy(2.85, 0.30 * cell, 1.28, 0.26)
    fray = eddy(2.2, 0.10 * cell)
    heads = warp(_thermal_clusters(shape, cell, generator, device),
                 cell * (0.085 * meander + 0.042 * debris + 0.015 * fray),
                 cell * (0.080 * billows + 0.025 * fray))
    updraft = bank * (0.28 + 0.72 * growth) * (0.42 + 0.58 * maturity)
    heads = (-torch.expm1(-1.75 * heads)) * updraft
    condensate = torch.sigmoid(2.10 * billows + 1.45 * debris + 0.65 * fray - 0.15)
    core = heads * (0.38 + 1.85 * condensate)

    ribbon = eddy(4.1, 0.62 * cell, spec.anisotropy)
    ribbon = warp(ribbon, -math.sin(spec.angle) * 0.055 * cell * meander,
                  math.cos(spec.angle) * 0.055 * cell * meander)
    ridge = _smoothstep((ribbon + 0.42 * billows + 0.28 * debris - 0.22) / 1.55)
    bands = 0.42 * bank * (1.0 - 0.85 * growth) * (0.30 + 0.70 * maturity) * ridge * (0.25 + 0.85 * condensate)

    tufts = _smoothstep((debris + 0.40 * fray - 0.45) / 1.45)
    pockets = bank.sqrt() * _smoothstep((meander + 0.40) / 1.45)
    fragments = 0.14 * pockets * tufts * (1.0 - 0.78 * heads)

    source = heads + 0.45 * bands
    drift = 0.10 * cell
    skirt = gaussian_blur(source, 0.065 * cell)
    lee = warp(skirt, -drift * math.cos(spec.angle), -drift * math.sin(spec.angle))
    skirt = (0.05 * skirt + 0.11 * lee) * (1.10 - 0.40 * front) * (0.20 + 1.15 * condensate)
    path = core + bands + fragments + skirt
    crowns = 0.60 * billows + 0.82 * debris + 0.48 * fray + 0.90 * heads
    excess = (path - 0.21).clamp_min(0.0)
    interior = _smoothstep(excess / 0.44)
    caps = _competing_caps(shape, 0.34 * cell, generator, device)
    buds = _competing_caps(shape, 0.15 * cell, generator, device)
    flank = caps.clamp_max(1.0)
    flank = 4.0 * flank * (1.0 - flank)
    packing = _smoothstep((billows + 0.45 * debris + 0.85) / 1.95)
    child_weight = 0.38 * flank + 0.62 * packing * (0.35 + 0.65 * caps)
    caps = caps + child_weight * (buds - 0.44)
    caps = warp(caps, cell * (0.028 * billows + 0.014 * fray),
                cell * (0.025 * meander + 0.016 * debris))
    shoulders = torch.sigmoid(1.15 * debris - 0.35 * billows + 0.70 * fray)
    summit = 0.70 * caps + 0.30 * shoulders
    cap_fill = _smoothstep((summit - 0.12) / 0.68)
    path = path + (1.95 * cap_fill - 0.84) * excess.square() / (excess + 0.09)
    crowns = torch.lerp(crowns, 2.85 * (summit - 0.40) + 0.52 * fray, interior)
    tau = gaussian_blur(spec.tau * path, spec.smooth_px)
    return _street_fringe_depth(spec, tau, interior, cell, front, meander, debris, fray), crowns


def _soft_dome_caps(shape, pitch, angle, generator, device, notch_strength=0.32, aniso=1.25):
    """Overlapping rounded cloudlet domes with soft U-shaped crevices (no sharp Voronoi cracks)."""
    pitch = max(3.0, pitch)
    rows, cols = (math.ceil(length / pitch) for length in shape)
    height, width = (min(length, math.ceil(16 * length / pitch)) for length in shape)
    props = torch.rand(rows + 2, cols + 2, 5, device=device, generator=generator)
    xpos = (torch.arange(width, device=device) + 0.5) * (shape[1] / width / pitch)
    ypos = (torch.arange(height, device=device) + 0.5) * (shape[0] / height / pitch)
    col = xpos.long().clamp_max(cols - 1)
    row = ypos.long().clamp_max(rows - 1)
    local_x = xpos - col
    local_y = (ypos - row)[:, None]
    c, s = math.cos(angle), math.sin(angle)
    highest = torch.zeros(height, width, device=device)
    second = torch.zeros_like(highest)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            params = props[(row + 1 + dy)[:, None], col + 1 + dx]
            radius = 0.62 + 0.42 * params[..., 2]
            rx = local_x - dx - 0.06 - 0.88 * params[..., 0]
            ry = local_y - dy - 0.06 - 0.88 * params[..., 1]
            # Slightly elongate domes along the flow angle with per-dome aspect jitter
            along = (rx * c + ry * s) / (radius * (aniso * (0.85 + 0.30 * params[..., 4])))
            across = (-rx * s + ry * c) / radius
            peak = (0.65 + 0.45 * params[..., 3]) * (1.0 - along.square() - across.square()).clamp_min(0.0).pow(1.65)
            second = torch.maximum(second, torch.minimum(highest, peak))
            highest = torch.maximum(highest, peak)
    # Soft U-shaped saddle where two domes meet: bright rounded centers, narrow dark crevices
    relief = (highest - notch_strength * second).clamp_min(0.0)
    return F.interpolate(relief[None, None], size=shape, mode="bilinear", align_corners=False)[0, 0]


def _cellular_deck_field(spec, shape, generator, device, ascent, gate):
    """Tightly packed, plump flocculent cloudlets organized in meandering convective rows."""
    cell = max(3.0, spec.cell_scale)
    angle = spec.angle
    c, s = math.cos(angle), math.sin(angle)

    def noise(slope, scale, aniso=1.0, turn=0.0):
        return powerlaw_noise(shape, slope, max(2.0, scale), aniso, angle + turn, generator, device)

    # 1. Mesoscale moisture sector & meandering convective rolls/rows
    moisture = 0.78 * noise(4.3, spec.outer_scale, 1.45) + 0.55 * ascent
    meander_across = noise(4.2, 4.2 * cell, 1.4)
    meander_along = noise(4.2, 4.8 * cell, 1.6)
    phase_jitter = noise(3.7, 2.8 * cell, 1.2, 0.35)

    x = torch.arange(shape[1], device=device, dtype=moisture.dtype)
    y = torch.arange(shape[0], device=device, dtype=moisture.dtype)[:, None]
    crosswind = (y * c - x * s) + 0.95 * cell * meander_across
    roll_wave = torch.cos(2.0 * math.pi * (crosswind / (1.45 * cell) + 0.30 * phase_jitter))
    roll_noise = noise(4.0, 2.5 * cell, 2.65, 0.12)
    lanes = 0.36 * roll_wave + 0.64 * roll_noise
    lanes = (lanes - lanes.mean()) / lanes.std().clamp_min(1e-6)

    sector = gate(moisture + 0.24 * lanes, 1.75)

    # 2. Tightly packed, overlapping cloudlet domes + secondary sub-lobes
    dome_lg = _soft_dome_caps(shape, 0.80 * cell, angle, generator, device, notch_strength=0.38, aniso=1.22)
    dome_sm = _soft_dome_caps(shape, 0.38 * cell, angle + 0.45, generator, device, notch_strength=0.26, aniso=1.15)
    puffs = 0.78 * dome_lg + 0.22 * dome_sm * (0.35 + 0.65 * dome_lg)

    # Domain-warp domes so rows and crevices curve organically (never grid-like)
    billow_warp = noise(3.2, 0.65 * cell, 1.2, -0.3)
    wx = cell * (0.24 * (c * meander_along - s * meander_across) + 0.07 * billow_warp)
    wy = cell * (0.24 * (s * meander_along + c * meander_across) + 0.07 * noise(3.2, 0.65 * cell, 1.2, 0.5))
    puffs = warp(puffs, wx, wy)

    # 3. Internal cotton/cauliflower texture & natural brightness modulation across the deck
    billow = noise(3.0, 0.44 * cell, 1.22, 0.32)
    wisps = noise(2.6, 0.18 * cell, 1.15, -0.45)
    fray = noise(2.2, 0.075 * cell, 1.10, 0.20)

    # Rows modulate puff vigor: packed chains along roll crests, narrower dark lanes between rows.
    # Keep row modulation tied to actual domes (no periodic wave lines in thin outskirts).
    row_vigor = 0.52 + 0.48 * torch.sigmoid(1.45 * lanes + 0.45 * moisture)
    macro_vigor = 0.76 + 0.34 * torch.tanh(0.65 * moisture + 0.30 * lanes)
    dome_body = (puffs * row_vigor * macro_vigor).clamp_min(0.0)

    # Continuous 3D-like dome profile (plump rounded crowns curving down to dark crevices)
    tex_mod = (1.0 + 0.17 * billow + 0.08 * wisps + 0.03 * fray).clamp(0.55, 1.50)
    base_film = 0.08 * torch.sigmoid(1.2 * moisture) * _smoothstep((puffs - 0.04) / 0.30)
    deck = (dome_body.pow(1.28) * 1.22 + base_film) * tex_mod
    return gaussian_blur(spec.tau * sector * deck, spec.smooth_px)


def _mixed_cloud_field(spec, shape, generator, device, bias, viewport):
    def noise(slope, scale, aniso=1.0, turn=0.0):
        return powerlaw_noise(shape, slope, scale, aniso, spec.angle + turn, generator, device)

    def gate(base, width):
        sample = base if viewport is None else base[viewport]
        onset = _quantile(sample, 1.0 - spec.coverage)
        return _smoothstep(0.5 + (base - onset) / width)

    ascent = 0.0 if bias is None else bias
    if spec.name == "flow_veil":
        broad = noise(4.5, spec.outer_scale, spec.anisotropy)
        folds = noise(3.8, spec.texture_scale, 1.65)
        gauze = noise(3.1, 0.32 * spec.texture_scale, 1.35, -0.55)
        mottle = noise(2.65, max(12.0, 0.58 * spec.cell_scale), 1.25, 0.35)
        strand = noise(2.25, max(5.0, 0.18 * spec.cell_scale), 1.20, -0.40)
        micro = noise(2.05, max(3.0, 0.065 * spec.cell_scale), 1.10, 0.20)

        sheet = gate(0.76 * broad + 0.38 * folds + 0.20 * gauze + 0.40 * ascent, 2.45)

        # Subtle, organic cellular/mottled undulations inside the veil
        soft_cells = _soft_dome_caps(shape, max(6.0, 0.78 * spec.cell_scale), spec.angle, generator, device, notch_strength=0.30, aniso=1.25)
        soft_cells = warp(soft_cells, 0.20 * spec.cell_scale * folds, 0.20 * spec.cell_scale * gauze)
        soft_cells = (soft_cells - soft_cells.mean()) / soft_cells.std().clamp_min(1e-6)

        # Emerging faint-to-medium wispy cloudlets + fine fractal detail across the veil
        tuft_signal = 0.52 * soft_cells + 0.36 * mottle + 0.22 * strand + 0.14 * gauze
        emerging_tufts = _smoothstep((tuft_signal - 0.05) / 1.35)
        detail_tex = torch.tanh(0.42 * folds + 0.36 * gauze + 0.34 * mottle + 0.26 * strand + 0.15 * micro)
        cell_ripple = 0.14 * torch.tanh(0.85 * soft_cells + 0.35 * mottle)
        column = 0.22 + 0.22 * sheet + cell_ripple + 0.18 * detail_tex + 0.42 * emerging_tufts * (0.58 + 0.42 * torch.sigmoid(mottle + strand))
        diffuse = 0.07 * torch.sigmoid(broad + 0.30 * gauze + 0.20 * mottle)
        return {"tau": gaussian_blur(spec.tau * (sheet * column + diffuse), spec.smooth_px)}

    if spec.name == "cellular_bank":
        return {"tau": _cellular_deck_field(spec, shape, generator, device, ascent, gate)}

    cell = max(3.0, spec.cell_scale)
    drift = noise(4.3, 2.5 * cell, 1.35)
    body = noise(3.5, 0.88 * cell, 1.20, 0.42)
    lift = gate(0.78 * drift + 0.42 * body + 0.65 * ascent, 1.55)
    billow = noise(2.9, 0.36 * cell, 1.18, -0.38)
    wisps = noise(2.5, 0.14 * cell, 1.25, 0.25)
    fray = noise(2.15, 0.055 * cell)
    thermals = warp(_thermal_clusters(shape, 1.05 * cell, generator, device),
                    0.07 * cell * wisps, 0.07 * cell * billow)
    body_w = 0.58 * body + 0.52 * (thermals - thermals.mean()) / thermals.std().clamp_min(1e-6)
    crown = body_w + 0.42 * billow + 0.20 * wisps + 0.09 * fray
    excess = crown + 0.20 * drift - 0.98 - 0.72 * (1.0 - lift)
    core = _smoothstep(excess / 1.42)
    skirt = _smoothstep((excess + 0.65) / 1.35)
    vigour = torch.sigmoid(1.45 * crown + 0.55 * drift - 1.05)

    # Cauliflower turret domes for crisp 3D sunlit/shaded relief on dense cumulus cores
    caps = _competing_caps(shape, 0.36 * cell, generator, device)
    buds = _competing_caps(shape, 0.16 * cell, generator, device)
    turrets = warp(0.68 * caps + 0.32 * buds, 0.04 * cell * billow, 0.04 * cell * wisps)
    turrets = (turrets - turrets.mean()) / turrets.std().clamp_min(1e-6)
    depth = lift * (0.14 * skirt + core * (0.58 + 0.58 * vigour) * (0.84 + 0.22 * torch.tanh(turrets)))
    tau = gaussian_blur(spec.tau * depth, spec.smooth_px)
    cells = 0.58 * turrets + 0.46 * billow + 0.26 * wisps + 0.16 * fray + 0.28 * body_w
    return {"tau": tau, "cells": cells, "updraft": lift * vigour}


def layer_fields(spec: LayerSpec, shape, generator: torch.Generator, device, bias=None, *, viewport=None) -> dict:
    """Optical thickness (and internal sub-clump field) of ``spec`` on a canvas of ``shape``.

    ``bias`` is an optional unit-variance synoptic field added to the cloud shape
    before the coverage threshold. Mixed scenes use it so every layer belongs to
    the same ascent region. For streets, ``viewport`` is a pair of slices
    selecting the output pixels used to calibrate coverage on a padded canvas.
    """
    if spec.kind == "cloud" and spec.name in ("flow_veil", "cellular_bank", "scattered_heads"):
        return _mixed_cloud_field(spec, shape, generator, device, bias, viewport)
    tau, cells = _layer_tau_and_cells(spec, shape, generator, device, bias=bias, viewport=viewport)
    fields = {"tau": tau}
    if cells is not None:
        fields["cells"] = cells
    return fields


def layer_tau(spec: LayerSpec, shape, generator: torch.Generator, device, bias=None, *, viewport=None) -> torch.Tensor:
    """Return the 550 nm optical thickness map of ``spec`` on a canvas of ``shape``."""
    return layer_fields(spec, shape, generator, device, bias=bias, viewport=viewport)["tau"]


def _layer_tau_and_cells(spec: LayerSpec, shape, generator: torch.Generator, device, bias=None, viewport=None):
    def noise(slope, scale, aniso=1.0):
        return powerlaw_noise(shape, slope, scale, aniso, spec.angle, generator, device)

    if spec.kind == "cloud" and spec.name == "streets":
        return _street_optical_depth(spec, shape, generator, device, bias, viewport)

    cells = None
    if spec.kind == "cloud" and spec.name == "floccus":
        base, cells = _flocculent_thin_field(spec, shape, generator, device)
    elif spec.kind == "cloud" and (spec.cluster_scale > 0 or spec.cell_scale > 0):
        base, cells = _convective_cumulus_field(spec, shape, noise, generator, device)
    else:
        base = noise(spec.shape_slope, spec.outer_scale, spec.anisotropy)
        if spec.edge_noise > 0:
            base = base + spec.edge_noise * noise(2.4, spec.edge_noise_scale)

    if spec.fiber_spread > 0 and spec.texture_anisotropy > 1:
        texture = _curved_fibres(spec, shape, generator, device)
    else:
        texture = noise(spec.texture_slope, spec.texture_scale, spec.texture_anisotropy)

    tensors = [base, texture] if cells is None else [base, texture, cells]
    stack = torch.stack(tensors)
    for amp, scale in ((spec.warp_px, spec.warp_scale), (spec.detail_warp_px, spec.detail_warp_scale)):
        if amp > 0:
            stack = warp(stack, *_displacement(noise, amp, scale))
    if cells is None:
        base, texture = stack.unbind(0)
    else:
        base, texture, cells = stack.unbind(0)

    # Shared synoptic bias is applied after each layer's own warp so the ascent
    # region stays in the same image pixels for every layer. Renormalising keeps
    # the coverage threshold meaningful; the layer's own field still supplies puffs,
    # fibres and cells.
    if bias is not None:
        b = bias.to(device=base.device, dtype=base.dtype)
        if spec.name == "cirrus":
            # Carry the curved ice fibres through the edge of the moist sector.
            # Otherwise the coverage mask cuts them all off at the same contour.
            base = 0.74 * base + 0.46 * texture
        base = base + b
        base = (base - base.mean()) / base.std().clamp_min(1e-6)
        if cells is not None:
            cells = cells + b
            cells = (cells - cells.mean()) / cells.std().clamp_min(1e-6)

    s = spec.texture_sigma
    if spec.kind == "haze":
        v = spec.variability
        tau = torch.exp(v * base - 0.5 * v * v) * torch.exp(s * texture - 0.5 * s * s)
        if spec.name == "fog":
            # Condensation favours local moisture maxima. The quadratic onset
            # gives the bank a long, dilute fringe with a zero slope at clear air.
            moisture = gaussian_blur(0.65 * base + 0.35 * texture, max(1.0, 0.040 * spec.outer_scale))
            h, w = shape
            center = moisture[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
            onset = _quantile(center, 1.0 - spec.coverage)
            excess = ((moisture - onset + 0.55) / 1.42).clamp_min(0.0)
            tau = tau * (-torch.expm1(-excess.square()))
        elif spec.haze_patchiness > 0:
            # A broad bank shares the density field's moisture peaks. Its
            # tapered fringe joins genuinely clear air at low amounts.
            p = spec.haze_patchiness
            h, w = shape
            central = base[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
            onset = _quantile(central, 0.50 * p)
            bank = ((base - onset) / 0.95).clamp(0.0, 1.0)
            bank = bank.square() * (3.0 - 2.0 * bank)
            tau = tau * (1.0 - min(1.0, 3.0 * p) * (1.0 - bank))
        return gaussian_blur(spec.tau * tau, spec.smooth_px), None

    h_c, w_c = base.shape
    center_base = base[h_c // 4 : 3 * h_c // 4, w_c // 4 : 3 * w_c // 4]
    threshold = _quantile(center_base, 1.0 - min(max(spec.coverage, 1e-3), 1.0))
    depth = (base - threshold).clamp_min(0.0)

    if cells is not None:
        # Unified, continuous optical-depth thickening from feathery cotton skirt to
        # individual cloud-puff cores (no pasted two-tone islands!):
        # Because `base` is built on a flat-topped cluster pedestal (`pedestal`), `depth`
        # peaks at the center of EACH constituent cloud puff (`p1, p2`) and dips into a
        # shallow saddle between connected clouds—so a single continuous curve of `depth`
        # and co-aligned `cells` naturally gives each connected cloud its own bright core
        # and a soft semi-transparent cotton bridge between clouds!
        skirt = (1.0 - torch.exp(-depth / max(spec.edge_width, 1.0))) ** max(1.18, spec.edge_power * 0.72)
        d_onset = 0.15 + 0.35 * max(0.0, float(spec.coverage) - 0.45)
        deep_body = (1.0 - torch.exp(-0.95 * (depth - d_onset).clamp_min(0.0) / max(spec.edge_width, 1.0))) ** 1.28
        ridge_mod = (0.60 + 0.40 * (cells + 0.35).clamp_min(0.0)).clamp(0.35, 1.55)
        core = 0.28 * skirt + 0.72 * (deep_body * ridge_mod)
        tau = gaussian_blur(core * torch.exp(s * texture - 0.5 * s * s), spec.smooth_px)
        inside = tau[core > 1e-3]
        is_stratus = (spec.name == "stratus") or (spec.coverage >= 0.36)
        q_norm = 0.93 if is_stratus else (0.94 if spec.tau >= 14.0 else 0.96)
        scale = _quantile(inside, q_norm) if inside.numel() > 100 else tau.max()
        return spec.tau * tau / scale.clamp_min(1e-6), cells
    else:
        core = (1.0 - torch.exp(-depth / spec.edge_width)).clamp_min(0.0)
        if spec.edge_power != 1.0:
            core = core ** spec.edge_power
        tau = gaussian_blur(core * torch.exp(s * texture - 0.5 * s * s), spec.smooth_px)
        inside = tau[core > 1e-3]
        scale = _quantile(inside, 0.96) if inside.numel() > 100 else tau.max()
        return spec.tau * tau / scale.clamp_min(1e-6), None


def cloud_top_height(spec: LayerSpec, tau: torch.Tensor, bumps: torch.Tensor | None = None) -> torch.Tensor:
    """Cloud-top relief in pixels: thicker columns and internal convective domes reach higher."""
    rel = (tau / max(float(spec.tau), 1e-3)).clamp(0.0, 1.2) ** 0.40
    if bumps is not None:
        interior = 1.0 - torch.exp(-tau / 3.0)
        amp = max(spec.bump_amp, 0.45)
        rel = rel + amp * interior * bumps
    return gaussian_blur(rel * spec.thickness_px, 2.2)
