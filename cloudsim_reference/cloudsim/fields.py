"""Optical-thickness fields for individual cloud and haze layers."""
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
    cluster_scale: float = 0.0     # >0: multi-scale convective cluster envelope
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


def _curved_fibres(spec: LayerSpec, shape, generator, device, n: int = 7, scale_mul: float = 1.0,
                   slope_offset: float = 0.0, aniso_mul: float = 1.0, angle_offset: float = 0.0) -> torch.Tensor:
    """Anisotropic texture whose fibre direction drifts smoothly across the canvas."""
    spread = max(spec.fiber_spread, 0.08)
    local = spread * powerlaw_noise(shape, 3.6, max(shape) * 0.85, 1.0, 0.0, generator, device)
    offsets = torch.linspace(-2.2, 2.2, n).tolist()
    step = offsets[1] - offsets[0]
    num = torch.zeros(shape, device=device)
    norm = torch.zeros(shape, device=device)
    slope = max(1.8, spec.texture_slope + slope_offset)
    t_scale = max(6.0, spec.texture_scale * scale_mul)
    t_aniso = max(1.5, spec.texture_anisotropy * aniso_mul)
    base_angle = spec.angle + angle_offset
    for off in offsets:
        delta = off * spread
        fib = powerlaw_noise(shape, slope, t_scale, t_aniso, base_angle + delta, generator, device)
        wgt = torch.exp(-0.5 * ((local - delta) / max(step * spread, 1e-4)) ** 2)
        num += wgt * fib
        norm += wgt * wgt
    tex = num / norm.sqrt().clamp_min(1e-6)
    return (tex - tex.mean()) / tex.std().clamp_min(1e-6)


def _cirrus_fibrous_field(spec: LayerSpec, shape, generator, device):
    """High-altitude ice cloud with sweeping jet-stream plumes and feathered fallstreak wisps."""
    c, s = math.cos(spec.angle), math.sin(spec.angle)
    span = float(min(shape))

    # 1. Macro jet-stream plume envelope with clear-sky corridors between bands
    plume_main = powerlaw_noise(shape, 3.65, spec.outer_scale, spec.anisotropy, spec.angle, generator, device)
    plume_carve = powerlaw_noise(shape, 3.35, 0.52 * spec.outer_scale, max(1.6, 0.75 * spec.anisotropy),
                                 spec.angle - 0.28, generator, device)
    plume = plume_main - 0.34 * (plume_carve - 0.15).clamp_min(0.0)
    plume = (plume - plume.mean()) / plume.std().clamp_min(1e-6)

    # 2. Coherent primary fibre ribbons + finer wind-sheared fallstreak filaments (uncinus / fibratus)
    ribbons = _curved_fibres(spec, shape, generator, device, n=7, scale_mul=1.0, slope_offset=0.16, aniso_mul=0.88)
    filaments = _curved_fibres(spec, shape, generator, device, n=5, scale_mul=0.42, slope_offset=-0.10,
                               aniso_mul=1.12, angle_offset=0.22)
    # Along-fibre density modulation so streaks break into natural tufts & hooked heads rather than rigid parallel lines
    tuft_mod = powerlaw_noise(shape, 3.25, 0.28 * span, 1.35, spec.angle + 0.65, generator, device)

    # Asymmetric head-to-tail tapering along the flow direction (compact ice heads -> feathery virga tails)
    gy, gx = torch.gradient(gaussian_blur(plume, max(4.0, 0.025 * span)))
    along_grad = c * gx + s * gy
    head_boost = 0.16 * torch.tanh(0.06 * span * along_grad)

    # Couple fibres directly into the coverage field so individual ice streaks extend naturally
    # past the plume boundary into feathery mares'-tail tips instead of stopping at an oval contour.
    streak_bundle = 0.64 * ribbons + 0.26 * filaments + 0.22 * tuft_mod
    streak_bundle = (streak_bundle - streak_bundle.mean()) / streak_bundle.std().clamp_min(1e-6)

    base = 0.64 * plume + head_boost + (0.34 + 0.14 * torch.sigmoid(plume)) * streak_bundle
    base = (base - base.mean()) / base.std().clamp_min(1e-6)

    # Smooth sweeping S-curve + mesoscale eddy meander so plumes curve organically
    bend = powerlaw_noise(shape, 4.1, 0.90 * span, 1.4, spec.angle, generator, device)
    meander = powerlaw_noise(shape, 3.6, 0.36 * span, 1.5, spec.angle - 0.35, generator, device)
    stretch = powerlaw_noise(shape, 3.9, 0.72 * span, 1.8, spec.angle + 0.35, generator, device)
    arc_amp = max(spec.warp_px, 0.065 * span)
    dx = -s * arc_amp * (0.82 * bend + 0.36 * meander) + c * (0.45 * arc_amp) * stretch
    dy = c * arc_amp * (0.82 * bend + 0.36 * meander) + s * (0.45 * arc_amp) * stretch
    tex = 0.56 * ribbons + 0.34 * filaments + 0.18 * tuft_mod
    tex = (tex - tex.mean()) / tex.std().clamp_min(1e-6)
    base, tex = warp(torch.stack([base, tex]), dx, dy).unbind(0)
    return base, tex


def _convective_cumulus_field(spec: LayerSpec, shape, noise, generator, device):
    """Coalesced multi-cloud field with a flat-topped cluster pedestal.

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

    # Co-aligned sub-puff relief field `cells` (phase-aligned with `puffs` + rounded turret domes
    # with gentle U-shaped notches where neighbouring cloud puffs coalesce)
    domes = _competing_caps(shape, max(24.0, c_scale * 0.48), generator, device)
    domes = (domes - domes.mean()) / domes.std().clamp_min(1e-6)
    cells = 0.48 * p1 + 0.36 * p2 + 0.32 * billow_lg + 0.16 * billow_md + 0.30 * domes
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


def _organic_cellular_mosaic(shape, pitch: float, angle: float, aniso: float, generator, device):
    """Rayleigh-Bénard cellular convection mosaic: plump rounded updraft cells separated by narrow downdraft lanes.

    Computes smooth, jittered nearest- and second-nearest updraft cell distances `(d1, d2)`
    so `d2 - d1` forms crisp intercellular downdraft channels while `1 - d1^2` forms
    plump convective domes. Subsequent multi-scale turbulent eddy warping curves all lanes
    organically so cells look like natural marine/continental closed-cell stratocumulus
    rather than straight-edged polygons.
    """
    pitch = max(8.0, float(pitch))
    rows, cols = (math.ceil(length / pitch) for length in shape)
    # Sample at ~18 px per cell (up to native resolution) so intercellular lanes stay crisp
    height, width = (min(length, max(64, math.ceil(18.0 * length / pitch))) for length in shape)

    props = torch.rand(rows + 3, cols + 3, 5, device=device, generator=generator)
    xpos = (torch.arange(width, device=device) + 0.5) * (shape[1] / width / pitch)
    ypos = (torch.arange(height, device=device) + 0.5) * (shape[0] / height / pitch)
    col = xpos.long().clamp_max(cols - 1)
    row = ypos.long().clamp_max(rows - 1)
    local_x = xpos - col
    local_y = (ypos - row)[:, None]

    c, s = math.cos(angle), math.sin(angle)
    d1 = torch.full((height, width), 1e4, device=device)
    d2 = torch.full((height, width), 1e4, device=device)
    v1 = torch.ones((height, width), device=device)

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            p = props[(row + 1 + dy)[:, None], col + 1 + dx]
            # Strong jitter in [0.10, 0.90] breaks regular lattice alignment while avoiding degenerate twin points
            jx = dx + 0.10 + 0.80 * p[..., 0]
            jy = dy + 0.10 + 0.80 * p[..., 1]
            rx = local_x - jx
            ry = local_y - jy
            stretch = aniso * (0.88 + 0.24 * p[..., 4])
            along = (rx * c + ry * s) / stretch
            across = -rx * s + ry * c
            # Per-cell size variation gives an organic mix of larger and smaller neighbour cells
            cell_rad = 0.86 + 0.28 * p[..., 2]
            dist = torch.sqrt(along.square() + across.square() + 1e-4) / cell_rad
            vigor = 0.72 + 0.42 * p[..., 3]

            better = dist < d1
            d2 = torch.where(better, d1, torch.minimum(d2, dist))
            d1 = torch.where(better, dist, d1)
            v1 = torch.where(better, vigor, v1)

    # Narrow downdraft channel between adjacent cells (`gap -> 0` on cell boundaries, `-> 1` inside cell)
    gap = (d2 - d1).clamp_min(0.0)
    lane = 1.0 - torch.exp(-((gap / 0.21) ** 1.65))
    # Rounded, flat-crowned convective cell body
    dome = v1 * (1.0 - (0.78 * d1).square()).clamp_min(0.0).pow(0.72)
    cell_body = lane * (0.32 + 0.78 * dome)
    crest = dome - 0.55 * (1.0 - lane)

    packed = torch.stack([cell_body, lane, crest])[None]
    up = F.interpolate(packed, size=shape, mode="bilinear", align_corners=False)[0]
    return up[0], up[1], up[2]


def _streamline_roll_cells(
    shape,
    pitch: float,
    angle: float,
    bend_v: torch.Tensor,
    slip_u: torch.Tensor,
    org_map: torch.Tensor,
    generator: torch.Generator,
    device,
):
    """Unified streamline-aligned segmented roll and closed-cell cushion field.

    Instead of intersecting two unrelated grids (sine stripes times a random mosaic), every convective
    cushion lives on a single gently curving boundary-layer streamline coordinate `(u, v)`:
    * Where roll organization `org_map -> 1`, cushions lock onto curving streamline ridges
      (`v = j + 0.5`) with independent row phase offsets, forming meandering segmented rolls
      with deeper inter-roll furrows and shallower intra-roll creases.
    * Where `org_map -> 0`, cross-roll jitter widens and the two crease scales equalize,
      relaxing into tightly packed rounded pebble cells.
    """
    pitch = max(8.0, float(pitch))
    h, w = shape
    # Evaluate on a ~20 px-per-cell grid (up to native size) for crisp lanes and fast GPU execution
    gh = min(h, max(96, math.ceil(20.0 * h / pitch)))
    gw = min(w, max(96, math.ceil(20.0 * w / pitch)))

    if (gh, gw) != (h, w):
        pack_in = torch.stack([bend_v, slip_u, org_map])[None]
        bv, su, org = F.interpolate(pack_in, size=(gh, gw), mode="bilinear", align_corners=False)[0].unbind(0)
    else:
        bv, su, org = bend_v, slip_u, org_map

    yy = (torch.arange(gh, device=device, dtype=torch.float32)[:, None] + 0.5) * (h / gh)
    xx = (torch.arange(gw, device=device, dtype=torch.float32)[None, :] + 0.5) * (w / gw)
    ca, sa = math.cos(angle), math.sin(angle)

    pitch_u = 1.04 * pitch
    pitch_v = 0.90 * pitch
    u = (xx * ca + yy * sa) / pitch_u + su
    v = (-xx * sa + yy * ca) / pitch_v + bv

    v_min = math.floor(float(v.min().item())) - 3
    u_min = math.floor(float(u.min().item())) - 4
    v_rel = v - v_min
    u_rel = u - u_min

    n_rows = max(8, math.ceil(float(v_rel.max().item())) + 6)
    n_cols = max(8, math.ceil(float(u_rel.max().item())) + 8)

    row_shift = torch.rand(n_rows, device=device, generator=generator)
    props = torch.rand(n_rows, n_cols, 5, device=device, generator=generator)

    iv0 = v_rel.floor().long().clamp(1, n_rows - 3)
    d1 = torch.full((gh, gw), 1e4, device=device)
    d2_any = torch.full((gh, gw), 1e4, device=device)
    j_best = torch.zeros((gh, gw), dtype=torch.long, device=device)
    vig_best = torch.ones((gh, gw), device=device)

    # Pass 1: find nearest cushion center `(j_best, d1)` and overall second-nearest `d2_any`
    cand_list = []
    for dv in (-1, 0, 1):
        jv = (iv0 + dv).clamp(0, n_rows - 1)
        u_shifted = u_rel + row_shift[jv]
        iu0 = u_shifted.floor().long().clamp(1, n_cols - 3)
        for du in (-1, 0, 1):
            iu = (iu0 + du).clamp(0, n_cols - 1)
            p = props[jv, iu]
            # Cross-roll jitter tightens in roll sectors (`org->1`) and relaxes in pebble sectors (`org->0`)
            jitter_v = (0.07 + 0.35 * (1.0 - org)) * (2.0 * p[..., 0] - 1.0)
            jitter_u = (0.24 + 0.14 * (1.0 - org)) * (2.0 * p[..., 1] - 1.0)
            vc = jv.float() + 0.5 + jitter_v
            uc = iu.float() + 0.5 + jitter_u

            dv_c = v_rel - vc
            du_c = (u_shifted - uc) / (1.02 + 0.18 * org + 0.16 * (p[..., 4] - 0.5))
            rad = 0.88 + 0.24 * p[..., 2]
            dist = torch.sqrt(du_c.square() + dv_c.square() + 1e-4) / rad
            vigor = 0.78 + 0.34 * p[..., 3]
            cand_list.append((jv, dist, vigor))

            better = dist < d1
            d2_any = torch.where(better, d1, torch.minimum(d2_any, dist))
            d1 = torch.where(better, dist, d1)
            j_best = torch.where(better, jv, j_best)
            vig_best = torch.where(better, vigor, vig_best)

    # Pass 2: separate inter-roll furrow distance (`jv != j_best`) vs intra-roll segment crease (`jv == j_best`)
    d2_inter = torch.full((gh, gw), 1e4, device=device)
    for jv, dist, _ in cand_list:
        d2_inter = torch.where(jv != j_best, torch.minimum(d2_inter, dist), d2_inter)

    gap_inter = (d2_inter - d1).clamp_min(0.0)
    gap_any = (d2_any - d1).clamp_min(0.0)

    # Soft, velvety downdraft creases (NO harsh black outlines, NO continuous brain-like worms!):
    # Inter-roll furrow has a soft dark-grey floor (`~0.11`) and gentle shoulder (`0.27`);
    # Intra-roll segmentation (`intra_floor ~ 0.16 - 0.24`) pinches every roll clearly into individual plump cushions!
    lane_inter = 0.10 + 0.90 * (1.0 - torch.exp(-((gap_inter / 0.27) ** 1.45)))
    lane_pebble = 0.11 + 0.89 * (1.0 - torch.exp(-((gap_any / 0.25) ** 1.45)))
    intra_floor = 0.12 + 0.16 * (org ** 1.10)
    lane_seg = intra_floor + (1.0 - intra_floor) * (1.0 - torch.exp(-((gap_any / 0.24) ** 1.45)))

    lanes = torch.lerp(lane_pebble, torch.minimum(lane_inter, lane_seg), org)

    # Plump, rounded pebble/cushion crown (`d1 -> 0` at center, soft convex falloff into creases)
    dome = vig_best * (1.0 - (0.78 * d1).square()).clamp_min(0.0).pow(0.72)
    pillow_body = lanes * (0.28 + 0.78 * dome)
    crest = 1.20 * dome - 0.60 * (1.0 - lanes)

    if (gh, gw) != (h, w):
        up = F.interpolate(
            torch.stack([pillow_body, lanes, crest, d1, vig_best])[None],
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )[0]
        return up[0], up[1], up[2], up[3], up[4]
    return pillow_body, lanes, crest, d1, vig_best


def _undulatus_cellular_field(spec, shape, generator, device, ascent, gate, viewport=None):
    """Large-sheet Stratocumulus undulatus bank with a DENSE CONSOLIDATED END & DISSIPATING ZONE.

    Physical spatial architecture (NOT uniform global scattered specks!):
    1. Macroscopic synoptic sheet (`coverage ~ 38% - 82%`) organized along a sweeping moisture gradient:
       * **Dense End (密集端)**: Plump cushions coalesce into a thick, consolidated cloud sheet where
         inter-cell furrows partially fill in, optical depth builds up, and bright overshooting cumulus
         clusters (`scattered_heads`) erupt on top of the deepest updrafts.
       * **Cellular Mid-Deck (波状软云枕主体)**: Gently curving segmented rolls & rounded pebble cushions
         separated by soft dark-grey creases with smooth directional sunlight relief.
       * **Dissipating Zone (消散区 -> 晴空)**: Closed cells progressively pull apart into open/broken
         semi-transparent cloudlets and misty vapor remnants, fading organically into clear sky!
    """
    c_scale = max(8.0, spec.cell_scale)
    o_scale = max(64.0, spec.outer_scale)
    angle = spec.angle
    h, w = shape

    def noise(slope, scale, aniso=1.0, turn=0.0):
        return powerlaw_noise(shape, slope, max(4.0, scale), aniso, angle + turn, generator, device)

    # 1. Macroscopic sheet envelope with a clear Dense End -> Dissipating Fringe axis
    grad_angle = float(spec.extra.get("grad_angle", angle + 0.5 * math.pi))
    if viewport is not None:
        vy, vx = viewport
        cy = 0.5 * (vy.start + vy.stop)
        cx = 0.5 * (vx.start + vx.stop)
        span = float(min(vy.stop - vy.start, vx.stop - vx.start))
    else:
        cy, cx, span = 0.5 * h, 0.5 * w, float(min(h, w))

    yy = (torch.arange(h, device=device, dtype=torch.float32)[:, None] - cy) / max(span, 1.0)
    xx = (torch.arange(w, device=device, dtype=torch.float32)[None, :] - cx) / max(span, 1.0)
    ramp = xx * math.cos(grad_angle) + yy * math.sin(grad_angle)

    macro_bank = noise(4.05, 1.15 * o_scale, 1.32, 0.15)
    bay_indent = noise(3.45, 0.48 * o_scale, 1.18, -0.45)
    synoptic = 1.30 * ramp + 0.85 * macro_bank + 0.30 * bay_indent + 0.28 * ascent
    syn_vp = synoptic if viewport is None else synoptic[viewport]
    synoptic = (synoptic - syn_vp.mean()) / syn_vp.std().clamp_min(1e-6)

    syn_sample = synoptic if viewport is None else synoptic[viewport]
    cov = min(max(float(spec.coverage), 0.08), 0.96)
    onset = _quantile(syn_sample, 1.0 - cov)
    # `maturity`: < -0.42 clear sky | [-0.42, 0.28] dissipating zone | [0.28, 0.70] cellular body | > 0.70 dense end!
    maturity = synoptic - onset

    # 2. Gentle, sweeping synoptic streamline arc (large radius of curvature—NEVER brain-like squiggles!)
    bend_lg = noise(4.45, max(120.0, 10.5 * c_scale), 1.35, 0.10)
    bend_md = noise(3.95, max(64.0, 5.2 * c_scale), 1.20, -0.25)
    slip_lg = noise(4.10, max(80.0, 6.5 * c_scale), 1.25, 0.35)
    bend_v = 0.88 * bend_lg + 0.22 * bend_md
    slip_u = 0.42 * slip_lg

    org_raw = noise(3.95, max(88.0, 6.8 * c_scale), 1.15, 0.35)
    org_map = (0.10 + 0.76 * torch.sigmoid(1.75 * (org_raw + 0.10))).clamp(0.05, 0.88)

    pillow_body, lanes, cell_crest, d1_field, vig_field = _streamline_roll_cells(
        shape, 0.98 * c_scale, angle, bend_v, slip_u, org_map, generator, device
    )

    sub_caps = _competing_caps(shape, max(7.0, 0.46 * c_scale), generator, device)
    sub_caps = gaussian_blur(sub_caps, max(1.0, 0.025 * c_scale))
    sub_caps = (sub_caps - sub_caps.mean()) / sub_caps.std().clamp_min(1e-6)

    velvet_lg = noise(3.20, max(10.0, 0.52 * c_scale), 1.12, 0.20)
    velvet_md = noise(2.78, max(5.0, 0.22 * c_scale), 1.06, -0.35)
    dissip_noise = noise(2.95, max(14.0, 0.85 * c_scale), 1.22, 0.30)

    dx1, dy1 = _displacement(lambda sl, sc: noise(max(sl, 3.30), sc, 1.10), 0.105 * c_scale, max(20.0, 1.65 * c_scale))
    dx2, dy2 = _displacement(lambda sl, sc: noise(max(sl, 2.90), sc, 1.04, 0.5), 0.045 * c_scale, max(7.0, 0.42 * c_scale))
    pillow_body, lanes, cell_crest, d1_field, vig_field, sub_caps, velvet_lg, velvet_md, dissip_noise = warp(
        torch.stack([pillow_body, lanes, cell_crest, d1_field, vig_field, sub_caps, velvet_lg, velvet_md, dissip_noise]),
        dx1 + dx2,
        dy1 + dy2,
    ).unbind(0)

    # 3. Continuous morphological evolution from DENSE END -> CELLULAR BODY -> DISSIPATING ZONE:
    # (a) Dense consolidated end (`consolidation -> 1`): cushions swell & coalesce into a thick, cohesive bank
    consolidation = _smoothstep((maturity + 0.18 * velvet_lg - 0.52) / 1.05)
    lanes_dense = torch.lerp(lanes, 0.72 + 0.28 * lanes, 0.84 * consolidation)
    dome_dense = vig_field * (1.0 - ((0.78 - 0.22 * consolidation) * d1_field).square()).clamp_min(0.0).pow(0.68)
    consolidated_body = lanes_dense * (0.30 + 0.78 * dome_dense)

    # (b) Dissipating fringe (`survive` tapers 1 -> 0 across a wide natural breakup zone):
    #     Weaker cushions evaporate first while stronger ones shrink into spaced, translucent dissolving puffs + mist wisps!
    survive = _smoothstep((maturity + 0.24 * dissip_noise + 0.44) / 0.82)
    shrink_rad = 0.78 + 1.05 * (1.0 - survive)
    dissip_dome = vig_field * (1.0 - (shrink_rad * d1_field).square()).clamp_min(0.0).pow(0.85)
    cell_keep = _smoothstep((vig_field + 0.14 * dissip_noise - (1.06 - 0.52 * survive)) / 0.26)
    broken_cells = lanes * (0.18 + 0.85 * dissip_dome) * cell_keep
    # Soft semi-transparent vapor remnants trailing between dissolving cells in the dissipating zone
    mist_remnant = 0.30 * survive * (1.0 - 0.75 * survive) * _smoothstep((dissip_noise + 0.45 * velvet_lg + 0.35) / 1.55)

    body_blend = torch.lerp(broken_cells + mist_remnant, consolidated_body, _smoothstep((survive - 0.38) / 0.52))

    # Optical thickness gradient: rich & opaque-leaning at the dense end, soft mid-grey across cellular deck, translucent at fringe
    dense_boost = 1.0 + 1.55 * (consolidation ** 1.20)
    sub_dome = 0.85 + 0.21 * torch.sigmoid(1.25 * sub_caps)
    velvet_tex = torch.exp(0.14 * velvet_lg + 0.09 * velvet_md - 0.012).clamp(0.74, 1.32)

    deck = (survive ** 1.15) * body_blend * dense_boost * sub_dome * velvet_tex
    smooth_s = max(1.15, min(2.05, 0.017 * c_scale))
    tau = gaussian_blur(spec.tau * deck, smooth_s)

    # Smooth co-aligned 3D cushion relief for directional sunlight shading
    cells = gaussian_blur(0.74 * cell_crest + 0.26 * sub_caps + 0.10 * velvet_md, max(1.1, 0.015 * c_scale))
    cells = (cells - cells.mean()) / cells.std().clamp_min(1e-6)

    # Strict Dense-End anchor mask for `scattered_heads`: positive ONLY inside the dense consolidated end,
    # strongly negative (-3.5) across the dissipating zone & clear sky so NO stray cumulus specks appear globally!
    dense_zone = 1.75 * _smoothstep((maturity - 0.42) / 0.88) - 3.50 * (1.0 - _smoothstep((maturity - 0.12) / 0.52))
    return tau, cells, dense_zone


def _flocculent_cumulus_tufts(spec, shape, generator, device, ascent, viewport, is_veil: bool):
    """Coherent flocculent cumulus puffs and overshooting cauliflower clusters.

    Key physical mechanisms:
    1. Coherent multi-lobed cloud clusters (1-2 pillow widths across, NOT tiny isolated white specs!)
       built on smooth thermal pedestals so bright cores hold together naturally while borders fray into
       feathery cotton wisps (`veil_cumulus`) or lacy coral-fleece florets (`cellular_cumulus`).
    2. Wide, watery semi-transparent cotton skirt in `veil_cumulus` so puffs dissolve seamlessly into the mist;
       warm rising crown pedestal in `cellular_cumulus` so overshooting tufts grow organically out of cell tops.
    """
    cell = max(8.0, spec.cell_scale)
    angle = spec.angle

    def noise(slope, scale, aniso=1.0, turn=0.0):
        return powerlaw_noise(shape, slope, max(3.5, scale), aniso, angle + turn, generator, device)

    # 1. Coherent multi-lobed cumulus clusters + fine perimeter buds
    primary_thermals = _thermal_clusters(shape, (1.18 if is_veil else 1.12) * cell, generator, device)
    primary_thermals = gaussian_blur(primary_thermals, max(1.5, 0.035 * cell))
    sister_buds = _competing_caps(shape, max(7.0, (0.46 if is_veil else 0.40) * cell), generator, device)
    micro_floc = _competing_caps(shape, max(4.5, 0.19 * cell), generator, device)

    group_scale = (2.8 if is_veil else 3.8) * cell
    group_env = noise(3.80, group_scale, 1.15 if is_veil else 1.35, 0.20)
    vigor_env = noise(3.50, 1.80 * cell, 1.10, -0.55)
    puff_mod = noise(3.25, 0.85 * cell, 1.08, -0.35)
    floc_tex = noise(2.75, max(5.5, 0.30 * cell), 1.06, 0.40)
    wisp_tex = noise(2.42, max(3.6, 0.13 * cell), 1.04, -0.25)

    dx1, dy1 = _displacement(lambda sl, sc: noise(max(sl, 2.95), sc, 1.08), 0.20 * cell, max(14.0, 1.05 * cell))
    dx2, dy2 = _displacement(lambda sl, sc: noise(max(sl, 2.65), sc, 1.04, 0.5), 0.082 * cell, max(6.0, 0.36 * cell))
    dx3, dy3 = _displacement(lambda sl, sc: noise(max(sl, 2.40), sc, 1.02, -0.4), 0.032 * cell, max(3.8, 0.15 * cell))
    primary_thermals, sister_buds, micro_floc, vigor_env, puff_mod, floc_tex, wisp_tex = warp(
        torch.stack([primary_thermals, sister_buds, micro_floc, vigor_env, puff_mod, floc_tex, wisp_tex]),
        dx1 + dx2 + dx3,
        dy1 + dy2 + dy3,
    ).unbind(0)

    therm_norm = (primary_thermals - primary_thermals.mean()) / primary_thermals.std().clamp_min(1e-6)
    bud_norm = (sister_buds - sister_buds.mean()) / sister_buds.std().clamp_min(1e-6)
    floc_norm = (micro_floc - micro_floc.mean()) / micro_floc.std().clamp_min(1e-6)

    if is_veil:
        active_gate = 0.38 * group_env + 0.22 * ascent - 0.52 * (-group_env - 0.18).clamp_min(0.0)
        embryo = 0.74 * therm_norm + 0.28 * bud_norm + 0.22 * puff_mod + active_gate
    else:
        # Strict anchoring to the DENSE END (`ascent` carries `dense_zone`, which is < -2 outside the dense core!):
        # Bright cumulus blooms ONLY atop the dense consolidated end—ZERO scattered specks in dissipating/clear zones!
        active_gate = 0.45 * group_env + 1.15 * ascent - 0.85 * (-group_env + 0.02).clamp_min(0.0)
        embryo = 0.68 * therm_norm + 0.32 * bud_norm + 0.20 * puff_mod + active_gate

    embryo = (embryo - embryo.mean()) / embryo.std().clamp_min(1e-6)

    # Shred ONLY the perimeter (`embryo` near threshold) so cloud interiors stay plump & connected (zero tiny specs!)
    sample_e = embryo if viewport is None else embryo[viewport]
    q_cov = min(max(spec.coverage * (1.85 if is_veil else 1.75), 1e-3), 0.18)
    e_thr = _quantile(sample_e, 1.0 - q_cov)

    interior_lock = _smoothstep((embryo - e_thr - 0.22) / 0.55)
    perimeter_band = torch.exp(-0.5 * ((embryo - e_thr) / 0.52) ** 2)
    edge_floc = 0.44 * bud_norm + 0.30 * floc_norm + 0.34 * floc_tex + 0.22 * wisp_tex
    sculpted = embryo + (0.46 * perimeter_band * (1.0 - 0.55 * interior_lock) + 0.08 * interior_lock) * edge_floc

    sample_s = sculpted if viewport is None else sculpted[viewport]
    onset = _quantile(sample_s, 1.0 - q_cov)
    pos = (sculpted - onset).clamp_min(0.0)

    vigor = 0.36 + 1.05 * (torch.sigmoid(1.20 * vigor_env + 0.40 * puff_mod) ** 1.65)
    eff = pos * vigor

    if is_veil:
        # Wide, soft feathery mist-cotton transition (`wisp_skirt`) blending into the mist veil.
        wisp_skirt = (1.0 - torch.exp(-eff / 0.44)) ** 1.25
        fluff_body = (1.0 - torch.exp(-(eff - 0.24).clamp_min(0.0) / 0.54)) ** 1.28
        raw_core = (1.0 - torch.exp(-(eff - 0.66).clamp_min(0.0) / 0.52)) ** 1.28
        creamy_core = gaussian_blur(raw_core, max(1.2, 0.018 * cell)) * (pos > 0.01).float()
        core_mask = (creamy_core / 0.50).clamp(0.0, 1.0)
        fringe_mod = torch.exp((1.0 - 0.72 * core_mask) * (0.20 * floc_tex + 0.14 * wisp_tex) + 0.08 * puff_mod).clamp(0.64, 1.48)
        depth = (0.20 * wisp_skirt + 0.36 * fluff_body + 0.60 * creamy_core) * fringe_mod
        blur_h = max(0.95, min(1.65, 0.011 * cell))
    else:
        # Coherent cauliflower floret body with a lacy fringe emerging from cellular crowns.
        wisp_skirt = (1.0 - torch.exp(-eff / 0.42)) ** 1.30
        fluff_body = (1.0 - torch.exp(-(eff - 0.22).clamp_min(0.0) / 0.48)) ** 1.25
        raw_core = (1.0 - torch.exp(-(eff - 0.58).clamp_min(0.0) / 0.46)) ** 1.24
        creamy_core = gaussian_blur(raw_core, max(0.9, 0.013 * cell)) * (pos > 0.01).float()
        floret_lobes = 0.80 + 0.34 * torch.sigmoid(1.35 * (0.58 * bud_norm + 0.42 * floc_tex))
        core_mask = (creamy_core / 0.55).clamp(0.0, 1.0)
        fringe_mod = torch.exp((1.0 - 0.65 * core_mask) * (0.22 * floc_tex + 0.16 * wisp_tex) + 0.08 * puff_mod).clamp(0.62, 1.52)
        depth = (0.14 * wisp_skirt + 0.42 * fluff_body + 0.76 * creamy_core) * floret_lobes * fringe_mod
        blur_h = max(0.55, min(1.05, 0.007 * cell))

    tau = gaussian_blur(spec.tau * depth, blur_h)
    cells = gaussian_blur(0.54 * bud_norm + 0.30 * floc_tex + 0.16 * puff_mod, max(0.85, 0.010 * cell))
    cells = (cells - cells.mean()) / cells.std().clamp_min(1e-6)
    return {"tau": tau, "cells": cells, "updraft": _smoothstep(eff / 0.85)}


def _mixed_cloud_field(spec, shape, generator, device, bias, viewport):
    def noise(slope, scale, aniso=1.0, turn=0.0):
        return powerlaw_noise(shape, slope, max(4.0, scale), aniso, spec.angle + turn, generator, device)

    def gate(base, width):
        sample = base if viewport is None else base[viewport]
        onset = _quantile(sample, 1.0 - spec.coverage)
        return _smoothstep(0.5 + (base - onset) / width)

    ascent = 0.0 if bias is None else bias
    if spec.name == "flow_veil":
        # Continuous, softly mottled grey-white mist veil: dissolved mist puffs in moister
        # sectors and smoother undulation elsewhere, without gritty high-frequency grain.
        o_scale = max(32.0, spec.outer_scale)
        c_scale = max(12.0, spec.cell_scale)

        broad = noise(3.90, o_scale, spec.anisotropy)
        medium_undul = noise(3.45, 0.38 * o_scale, 1.12, 0.28)

        # Soft, half-melted mist puffs (smoothed at mist diffusion scale so they look like vapor, not pebbles)
        mottle_puffs = _competing_caps(shape, max(12.0, 0.92 * c_scale), generator, device)
        mottle_puffs = gaussian_blur(mottle_puffs, max(2.2, 0.065 * c_scale))
        mottle_puffs = (mottle_puffs - mottle_puffs.mean()) / mottle_puffs.std().clamp_min(1e-6)

        floc_lg = noise(3.30, 1.25 * c_scale, 1.10, -0.32)
        floc_md = noise(3.05, max(9.0, 0.52 * c_scale), 1.06, 0.42)

        dx1, dy1 = _displacement(lambda sl, sc: noise(max(sl, 3.3), sc, 1.10), 0.20 * c_scale, max(28.0, 2.2 * c_scale))
        dx2, dy2 = _displacement(lambda sl, sc: noise(max(sl, 3.1), sc, 1.04, 0.5), 0.06 * c_scale, max(12.0, 0.75 * c_scale))
        broad, medium_undul, mottle_puffs, floc_lg, floc_md = warp(
            torch.stack([broad, medium_undul, mottle_puffs, floc_lg, floc_md]),
            dx1 + dx2,
            dy1 + dy2,
        ).unbind(0)

        sheet_env = gate(0.76 * broad + 0.30 * medium_undul + 0.26 * ascent, 2.50)

        # Spatially varying soft curdling: faint clusters of mist cloudlets in upper/moist zones, smooth mist elsewhere
        curdle_zone = _smoothstep((medium_undul + 0.50 * broad + 0.25) / 1.95)
        curdle_blobs = _smoothstep((0.56 * mottle_puffs + 0.44 * floc_lg - 0.08) / 1.65)

        mist_wave = torch.exp(0.13 * floc_lg + 0.08 * floc_md - 0.012).clamp(0.74, 1.34)
        veil_body = (0.58 + 0.22 * _smoothstep((medium_undul + 0.7) / 2.0) + 0.30 * curdle_zone * curdle_blobs) * mist_wave
        ambient_base = 0.22 * _smoothstep((broad + 1.25) / 2.60)

        # Vapor-scale diffusion smoothing (~2.2 - 3.8 px) yields authentic silky mist (`grad ~ 0.004`, `beta ~ 3.4`)
        smooth_v = max(2.0, min(4.0, 0.028 * c_scale))
        tau = gaussian_blur(spec.tau * (sheet_env * veil_body + ambient_base), smooth_v)
        return {"tau": tau}

    if spec.name == "cellular_bank":
        tau, cells, dense_zone = _undulatus_cellular_field(spec, shape, generator, device, ascent, gate, viewport=viewport)
        return {"tau": tau, "cells": cells, "dense_zone": dense_zone}

    is_veil = spec.extra.get("parent_recipe", "") == "veil_cumulus"
    return _flocculent_cumulus_tufts(spec, shape, generator, device, ascent, viewport, is_veil)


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
    is_cirrus = spec.kind == "cloud" and spec.name == "cirrus"
    if is_cirrus:
        base, texture = _cirrus_fibrous_field(spec, shape, generator, device)
    elif spec.kind == "cloud" and spec.name == "floccus":
        base, cells = _flocculent_thin_field(spec, shape, generator, device)
    elif spec.kind == "cloud" and (spec.cluster_scale > 0 or spec.cell_scale > 0):
        base, cells = _convective_cumulus_field(spec, shape, noise, generator, device)
    else:
        base = noise(spec.shape_slope, spec.outer_scale, spec.anisotropy)
        if spec.edge_noise > 0:
            base = base + spec.edge_noise * noise(2.4, spec.edge_noise_scale)

    if not is_cirrus:
        if spec.fiber_spread > 0 and spec.texture_anisotropy > 1:
            texture = _curved_fibres(spec, shape, generator, device)
        else:
            texture = noise(spec.texture_slope, spec.texture_scale, spec.texture_anisotropy)

    tensors = [base, texture] if cells is None else [base, texture, cells]
    warp_steps = ((spec.detail_warp_px, spec.detail_warp_scale),) if is_cirrus else (
        (spec.warp_px, spec.warp_scale),
        (spec.detail_warp_px, spec.detail_warp_scale),
    )
    stack = torch.stack(tensors)
    for amp, scale in warp_steps:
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
            base = 0.82 * base + 0.26 * texture + 0.78 * b
        else:
            base = base + b
        base = (base - base.mean()) / base.std().clamp_min(1e-6)
        if cells is not None:
            cells = cells + b
            cells = (cells - cells.mean()) / cells.std().clamp_min(1e-6)

    s = spec.texture_sigma
    if spec.kind == "haze":
        v = spec.variability
        tau = torch.exp(v * base - 0.5 * v * v) * torch.exp(s * texture - 0.5 * s * s)
        if spec.haze_patchiness > 0:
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
