"""CloudSim-Reference aligned 3D cloud morphology, synoptic mixed coupling & volumetric dome builder (v9.0).

Brings the macroscopic clumping, spatial distribution, flat-topped cluster pedestals,
multi-scale power-law puff hierarchy, quantile-calibrated coverage, skirt-to-core
optical-depth profile, synoptic multi-layer coupling, and directional silky thin-haze
veil of ``cloudsim_reference`` into true 3D volumetric clouds with:
- Broad, flat-ish undulating LCL bases;
- Height-coupled horizontal dome contraction + 3D multi-lobe curl displacement so side
  profiles form rounded, stepped cauliflower domes (zero vertical curtains or flat slabs);
- Support-coupled tower heights so small puffs stay plump while wide updraft cores rise
  into bulbous convective turrets;
- Shared synoptic ascent/moisture coupling and downwind anvil/veil outflow bridging so
  mixed thin-haze + thick-cloud scenes match real satellite imagery.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F

MAX_STRAIN = 0.60

# Regimes handled by the cloudsim_reference-aligned 3D morphology generator
REF_MORPH_KINDS = frozenset((
    "cumulus",
    "congestus",
    "broken_stratocumulus",
    "stratocumulus",
    "stratus",
    "stratocumulus_castellanus",
    "stratocumulus_cumulogenitus",
    "wispy",
    "floccus",
    "altocumulus",
    "cirrocumulus",
    "thin",
    "veil",
    "cirrus",
))

# Optically thin / misty / silky-veil regimes that benefit from dedicated thin-channel
# quantization and smooth airlight shading when mixed with dense convective clouds.
THIN_MIST_KINDS = frozenset((
    "haze",
    "mist",
    "uniform_mist",
    "radiation_fog",
    "advection",
    "valley",
    "thin",
    "veil",
    "ribbon",
    "cirrus",
    "cirrostratus",
))

_ASCENT_WEIGHT = {
    "cumulus": 0.72,
    "congestus": 0.76,
    "heads": 0.74,
    "wispy": 0.68,
    "floccus": 0.66,
    "stratus": 0.62,
    "stratocumulus": 0.64,
    "broken_stratocumulus": 0.68,
    "stratocumulus_castellanus": 0.70,
    "stratocumulus_cumulogenitus": 0.68,
    "thin": 0.72,
    "veil": 0.76,
    "cirrus": 1.15,
    "haze": 0.58,
    "mist": 0.64,
    "uniform_mist": 0.55,
    "radiation_fog": 0.52,
}


def _smoothstep(x: torch.Tensor) -> torch.Tensor:
    t = x.clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _quantile(x: torch.Tensor, q: float) -> torch.Tensor:
    flat = x.flatten()
    step = max(1, flat.numel() // 500_000)
    return torch.quantile(flat[::step], q)


def _gaussian_blur_2d(field: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma < 0.35:
        return field
    r = max(1, int(math.ceil(2.5 * sigma)))
    t = torch.arange(-r, r + 1, device=field.device, dtype=field.dtype)
    k = torch.exp(-0.5 * (t / sigma).square())
    k = k / k.sum()
    x = field[None, None]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return x[0, 0]


def _shift_2d(field: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
    return torch.roll(field, shifts=(int(round(dy)), int(round(dx))), dims=(0, 1))


def _powerlaw_2d(
    shape: tuple[int, int],
    slope: float,
    outer_scale: float | None,
    anisotropy: float,
    angle: float,
    gen: torch.Generator,
    device,
) -> torch.Tensor:
    """Zero-mean, unit-variance 2D Fourier power-law field (k^-(slope+1)/2)."""
    h, w = shape
    white = torch.randn((h, w), generator=gen, device=device, dtype=torch.float32)
    spec = torch.fft.rfft2(white)
    fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32).view(-1, 1)
    fx = torch.fft.rfftfreq(w, device=device, dtype=torch.float32).view(1, -1)
    c, s = math.cos(angle), math.sin(angle)
    along = fx * c + fy * s
    across = -fx * s + fy * c
    k2 = (along * anisotropy) ** 2 + across ** 2
    k0 = 0.0 if not outer_scale or outer_scale <= 0 else 1.0 / float(outer_scale)
    amp = (k2 + k0 * k0).clamp_min(1e-12) ** (-(slope + 1.0) / 4.0)
    amp[0, 0] = 0.0
    field = torch.fft.irfft2(spec * amp, s=(h, w))
    field = field - field.mean()
    return field / field.std().clamp_min(1e-8)


def _warp_2d(fields: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    """Bilinear coordinate warp for a [C, H, W] stack."""
    _, h, w = fields.shape
    ys = torch.arange(h, device=fields.device, dtype=fields.dtype)[:, None] + dy
    xs = torch.arange(w, device=fields.device, dtype=fields.dtype)[None, :] + dx
    gx = xs * (2.0 / max(1, w - 1)) - 1.0
    gy = ys * (2.0 / max(1, h - 1)) - 1.0
    grid = torch.stack([gx, gy], dim=-1)[None]
    return F.grid_sample(fields[None], grid, mode="bilinear", padding_mode="border", align_corners=True)[0]


def _displacement_2d(noise_fn, amp: float, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Strain-limited smooth displacement field (diffeomorphic, no folding)."""
    dx, dy = noise_fn(3.5, scale), noise_fn(3.5, scale)
    strain = torch.stack([*torch.gradient(dx), *torch.gradient(dy)]).abs().amax(0)
    q99 = torch.quantile(strain.flatten()[::37], 0.99).clamp_min(1e-6)
    eff_amp = min(float(amp), float(MAX_STRAIN / q99))
    return dx * eff_amp, dy * eff_amp


def _competing_caps_2d(shape: tuple[int, int], pitch: float, gen: torch.Generator, device) -> torch.Tensor:
    """Finite overlapping domes with U-shaped notches where neighbouring updrafts meet."""
    h, w = shape
    pitch = max(3.0, float(pitch))
    rows, cols = math.ceil(h / pitch), math.ceil(w / pitch)
    gh = min(h, max(32, math.ceil(14.0 * h / pitch)))
    gw = min(w, max(32, math.ceil(14.0 * w / pitch)))
    props = torch.rand((rows + 2, cols + 2, 4), generator=gen, device=device, dtype=torch.float32)
    xpos = (torch.arange(gw, device=device, dtype=torch.float32) + 0.5) * (w / gw / pitch)
    ypos = (torch.arange(gh, device=device, dtype=torch.float32) + 0.5) * (h / gh / pitch)
    col = xpos.long().clamp_max(cols - 1)
    row = ypos.long().clamp_max(rows - 1)
    local_x = xpos - col
    local_y = (ypos - row)[:, None]
    highest = torch.zeros((gh, gw), device=device, dtype=torch.float32)
    second = torch.zeros_like(highest)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            params = props[(row + 1 + dy)[:, None], col + 1 + dx]
            radius = 0.57 + 0.46 * params[..., 2]
            ox = (local_x - dx - 0.06 - 0.88 * params[..., 0]) / radius
            oy = (local_y - dy - 0.06 - 0.88 * params[..., 1]) / radius
            peak = (0.69 + 0.40 * params[..., 3]) * (1.0 - ox.square() - oy.square()).clamp_min(0.0).square()
            second = torch.maximum(second, torch.minimum(highest, peak))
            highest = torch.maximum(highest, peak)
    notch = torch.exp(-((highest - second) / 0.19).square()) * _smoothstep(second / 0.38)
    relief = highest * (1.0 - 0.52 * notch)
    out = F.interpolate(relief[None, None], size=shape, mode="bilinear", align_corners=False)[0, 0]
    return (out - out.mean()) / out.std().clamp_min(1e-6)


def _curved_fibres_2d(
    shape: tuple[int, int],
    angle: float,
    t_scale: float,
    t_slope: float,
    t_aniso: float,
    spread: float,
    gen: torch.Generator,
    device,
    n: int = 7,
) -> torch.Tensor:
    local = spread * _powerlaw_2d(shape, 3.6, max(shape) * 0.85, 1.0, 0.0, gen, device)
    offsets = torch.linspace(-2.2, 2.2, n).tolist()
    step = offsets[1] - offsets[0]
    num = torch.zeros(shape, device=device, dtype=torch.float32)
    norm = torch.zeros(shape, device=device, dtype=torch.float32)
    for off in offsets:
        delta = off * spread
        fib = _powerlaw_2d(shape, t_slope, max(6.0, t_scale), max(1.5, t_aniso), angle + delta, gen, device)
        wgt = torch.exp(-0.5 * ((local - delta) / max(step * spread, 1e-4)) ** 2)
        num += wgt * fib
        norm += wgt * wgt
    tex = num / norm.sqrt().clamp_min(1e-6)
    return (tex - tex.mean()) / tex.std().clamp_min(1e-6)


def _noise3d_multi(
    nz: int,
    ny: int,
    nx: int,
    scales: tuple[tuple[int, int, int, float], ...],
    gen: torch.Generator,
    device,
) -> torch.Tensor:
    """Fast multi-octave smooth 3D trilinear noise (zero-mean, unit-std)."""
    acc = torch.zeros((nz, ny, nx), device=device, dtype=torch.float32)
    w_sum = 0.0
    for dz_div, dy_div, dx_div, wt in scales:
        sz = max(3, nz // dz_div)
        sy = max(6, ny // dy_div)
        sx = max(6, nx // dx_div)
        grid = torch.randn((1, 1, sz, sy, sx), generator=gen, device=device, dtype=torch.float32)
        acc = acc + wt * F.interpolate(grid, size=(nz, ny, nx), mode="trilinear", align_corners=False)[0, 0]
        w_sum += wt * wt
    return acc / max(1e-6, math.sqrt(w_sum))


# ---------------------------------------------------------------------------
# Synoptic & downwind outflow coupling for mixed thin+thick scenes
# (ported from cloudsim_reference/cloudsim/couple.py into 3D world space)
# ---------------------------------------------------------------------------

def build_mixed_coupling_2d(
    layer_list,
    shape: tuple[int, int],
    seed: int,
    device,
    *,
    wind_deg: float = 28.0,
    ds: float = 16.0,
) -> dict:
    """Build a shared synoptic ascent & moisture field for multi-layer mixed scenes.

    Every layer in a mixed weather system shares one smooth mesoscale ascent field
    (shifted downwind with altitude gap), so thick convective clouds occupy the
    ascent cores while thin veils/mist wrap naturally around their shoulders and
    downwind outflow corridors.
    """
    if len(layer_list) < 2:
        return {"biases": [None] * len(layer_list), "moist": None, "wind": math.radians(wind_deg)}

    rng = np.random.default_rng(int(seed) + 104729)
    # Use a deterministic prevailing wind angle anchored by wind_deg + small seed jitter
    wind = math.radians(float(wind_deg)) + float(rng.uniform(-0.35, 0.35))
    gen = torch.Generator(device=device).manual_seed(int(seed) + 104729)
    span = float(min(shape))

    ascent = _powerlaw_2d(shape, 3.45, 0.52 * span, 1.42, wind, gen, device)
    ascent = _gaussian_blur_2d(ascent, max(4.0, 0.018 * span))
    ascent = (ascent - ascent.mean()) / ascent.std().clamp_min(1e-6)

    non_ground = [p.base for p in layer_list if p.base > 0]
    anchor = min(non_ground) if non_ground else min(p.base for p in layer_list)

    biases = []
    for p in layer_list:
        dz_m = max(0.0, float(p.base) - float(anchor))
        # Downwind shear shift in voxels (clamped so high cirrus doesn't wrap excessively)
        dist_vox = min(0.28 * span, 0.14 * dz_m / max(ds, 1.0))
        dx_v = dist_vox * math.cos(wind)
        dy_v = dist_vox * math.sin(wind)
        shifted = _shift_2d(ascent, dx_v, dy_v)
        if dist_vox > 4.0:
            shifted = _gaussian_blur_2d(shifted, min(32.0, 0.25 * dist_vox))
            shifted = (shifted - shifted.mean()) / shifted.std().clamp_min(1e-6)
        weight = _ASCENT_WEIGHT.get(p.kind, 0.65)
        biases.append(weight * shifted)

    moist = torch.sigmoid(1.35 * ascent)
    moist = _gaussian_blur_2d(moist, max(6.0, 0.042 * span))
    return {"biases": biases, "moist": moist, "wind": wind, "ascent": ascent}


def _anvil_outflow_2d(
    low_tau: torch.Tensor,
    low_cells: torch.Tensor | None,
    low_tau_ref: float,
    dz_m: float,
    wind: float,
    ds: float,
    shape: tuple[int, int],
) -> torch.Tensor:
    """Stretch active convective towers downwind into silky sheared outflow filaments."""
    rel = (low_tau / max(low_tau_ref, 1e-3)).clamp(0.0, 1.0)
    if low_cells is not None:
        turrets = rel * (0.45 + 0.55 * torch.sigmoid(1.45 * low_cells))
    else:
        turrets = rel
    span = float(min(shape))
    dist_vox = min(0.26 * span, max(8.0, 0.16 * abs(dz_m) / max(ds, 1.0)))
    dx_step = 0.25 * dist_vox * math.cos(wind)
    dy_step = 0.25 * dist_vox * math.sin(wind)
    blur_s = max(1.6, 0.014 * span)
    stream = torch.zeros_like(turrets)
    parcel = _gaussian_blur_2d(turrets, blur_s)
    for step in range(1, 5):
        parcel = _shift_2d(parcel, dx_step, dy_step)
        parcel = _gaussian_blur_2d(parcel, max(1.2, 0.85 * blur_s))
        stream = stream + (0.42 * (0.74 ** (step - 1))) * parcel
    return stream.clamp(0.0, 1.0)


def apply_mixed_outflow_2d(
    layers_2d: list[dict],
    coupling: dict,
    *,
    ds: float = 16.0,
) -> None:
    """Couple 2D optical depths across layers (downwind thin-veil bridge + moisture modulation).

    Each item in ``layers_2d`` has keys: ``p``, ``tau``, ``cells``, ``tau_ref``, ``is_thin``.
    Mutates ``item["tau"]`` in place before 3D extrusion.
    """
    moist = coupling.get("moist")
    if moist is None or len(layers_2d) < 2:
        return
    wind = float(coupling.get("wind", 0.0))
    shape = tuple(layers_2d[0]["tau"].shape)

    thick_layers = [it for it in layers_2d if not it["is_thin"]]
    thin_layers = [it for it in layers_2d if it["is_thin"]]

    # 1. Downwind sheared outflow from thick convective/stratocumulus cores into thin/veil/cirrus
    for low in thick_layers:
        for up in thin_layers:
            if up["p"].kind in ("thin", "veil", "cirrus", "cirrostratus", "ribbon"):
                dz_m = max(180.0, float(up["p"].base) - float(low["p"].base))
                outflow = _anvil_outflow_2d(
                    low["tau"], low.get("cells"), low["tau_ref"], dz_m, wind, ds, shape
                )
                up_tau = up["tau"]
                up_ref = max(up["tau_ref"], 0.4)
                tex_mask = 1.0 - torch.exp(-2.4 * up_tau / up_ref)
                if up["p"].kind == "cirrus":
                    up["tau"] = up_tau * (1.0 + 0.22 * outflow) + up_ref * 0.16 * outflow * tex_mask
                else:
                    bridge = up_ref * 0.26 * outflow * (0.28 + 0.72 * tex_mask)
                    up["tau"] = up_tau + bridge

    # 2. Gentle synoptic moisture thickening on ground-hugging haze / mist layers
    factor = 0.78 + 0.44 * moist
    factor = factor / factor.mean().clamp_min(1e-6)
    for it in thin_layers:
        if it["p"].kind in ("haze", "mist", "uniform_mist", "radiation_fog", "advection", "valley"):
            it["tau"] = it["tau"] * factor


def _streaky_veil_2d(
    kind: str,
    shape: tuple[int, int],
    amount: float,
    strength: float,
    seed: int,
    device,
    *,
    bias_offset: float = 0.0,
    shape_bias: torch.Tensor | None = None,
    wind_angle: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Silky directional streaky thin haze / mist veil aligned to real satellite imagery.

    Combines cloudsim_reference's ``flow_veil`` vapor-scale smoothness with gentle
    curved wind-aligned streaks (``_curved_fibres_2d``) so thin haze/veil looks
    gossamer and atmospheric rather than noisy or blobby.
    """
    h, w = shape
    S = float(min(h, w))
    rng = np.random.default_rng(int(seed))
    gen = torch.Generator(device=device).manual_seed(int(seed))
    amt = float(np.clip(amount, 0.0, 1.0))
    angle = float(wind_angle) if wind_angle is not None else float(rng.uniform(0.0, math.pi))

    is_ground_haze = kind in ("haze", "uniform_mist", "mist", "radiation_fog", "advection", "valley")
    if is_ground_haze:
        cov = float(np.clip(0.55 + 0.38 * amt + 0.14 * bias_offset, 0.18, 0.98))
        base_tau = 0.28 + 0.78 * amt if kind in ("haze", "uniform_mist") else (0.35 + 1.15 * amt)
        tau_ref = strength * base_tau
    else:
        # thin / veil
        cov = float(np.clip(0.28 + 0.56 * amt + 0.16 * bias_offset, 0.08, 0.94))
        tau_ref = strength * (0.55 + 2.35 * (amt ** 1.20))

    o_scale = float(rng.uniform(0.75, 1.25)) * S
    c_scale = float(rng.uniform(0.18, 0.30)) * S
    aniso = float(rng.uniform(1.8, 2.8))

    broad = _powerlaw_2d(shape, 3.85, o_scale, aniso, angle, gen, device)
    med_undul = _powerlaw_2d(shape, 3.40, 0.42 * o_scale, 1.35, angle + 0.22, gen, device)

    # Silky curved wind-drawn streaks (captures the sweeping gossamer bands in real satellite views)
    ribbons = _curved_fibres_2d(shape, angle, 0.36 * S, 2.85, 4.4, 0.26, gen, device, n=6)
    wisps = _curved_fibres_2d(shape, angle + 0.16, 0.18 * S, 2.65, 5.0, 0.22, gen, device, n=5)
    streak = 0.65 * ribbons + 0.35 * wisps
    streak = (streak - streak.mean()) / streak.std().clamp_min(1e-6)

    # Gentle diffeomorphic flow bend so streaks curve organically
    bend = _powerlaw_2d(shape, 4.0, 0.85 * S, 1.3, angle, gen, device)
    c_a, s_a = math.cos(angle), math.sin(angle)
    arc_amp = 0.055 * S
    dx = -s_a * arc_amp * bend
    dy = c_a * arc_amp * bend
    broad, med_undul, streak = _warp_2d(torch.stack([broad, med_undul, streak]), dx, dy).unbind(0)

    ascent = 0.0 if shape_bias is None else shape_bias
    envelope_sig = 0.68 * broad + 0.30 * med_undul + 0.36 * ascent
    envelope_sig = (envelope_sig - envelope_sig.mean()) / envelope_sig.std().clamp_min(1e-6)
    onset = _quantile(envelope_sig, 1.0 - cov)
    sheet_env = _smoothstep(0.5 + (envelope_sig - onset) / 2.35)

    # Combine broad silky veil + directional streaky wisps + faint ambient mist floor
    streak_mod = (0.58 + 0.42 * _smoothstep((streak + 0.85) / 2.15))
    if is_ground_haze:
        ambient = 0.28 * _smoothstep((broad + 1.35) / 2.65)
        raw_veil = sheet_env * (0.62 + 0.38 * streak_mod) + ambient
    else:
        ambient = 0.08 * _smoothstep((broad + 0.90) / 2.40) * streak_mod
        raw_veil = (sheet_env ** 1.15) * (0.38 + 0.62 * streak_mod) + ambient

    # Vapor-scale diffusion smoothing yields authentic silky mist with zero gritty grain
    smooth_v = max(1.6, min(3.8, 0.0055 * S))
    tau_norm = _gaussian_blur_2d(raw_veil, smooth_v)
    inside = tau_norm[tau_norm > 1e-3]
    sc_norm = _quantile(inside, 0.95) if inside.numel() > 64 else tau_norm.max()
    tau_2d = tau_ref * tau_norm / sc_norm.clamp_min(1e-6)
    cells_2d = streak
    return tau_2d, cells_2d, tau_ref


def _convective_or_stratus_2d(
    kind: str,
    shape: tuple[int, int],
    amount: float,
    strength: float,
    seed: int,
    device,
    bias_offset: float = 0.0,
    shape_bias: torch.Tensor | None = None,
    wind_angle: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Generate (tau_2d, cells_2d, tau_ref) using cloudsim_reference's exact morphology."""
    if kind in ("thin", "veil", "haze", "uniform_mist", "mist", "radiation_fog", "advection", "valley"):
        return _streaky_veil_2d(
            kind,
            shape,
            amount,
            strength,
            seed,
            device,
            bias_offset=bias_offset,
            shape_bias=shape_bias,
            wind_angle=wind_angle,
        )

    h, w = shape
    S = float(min(h, w))
    rng = np.random.default_rng(int(seed))
    gen = torch.Generator(device=device).manual_seed(int(seed))
    amt = float(np.clip(amount, 0.0, 1.0))
    angle = float(wind_angle) if wind_angle is not None else float(rng.uniform(0.0, math.pi))

    def noise(slope, scale, aniso=1.0, turn=0.0):
        return _powerlaw_2d(shape, slope, max(3.0, scale), aniso, angle + turn, gen, device)

    is_stratus = kind in (
        "broken_stratocumulus",
        "stratocumulus",
        "stratus",
        "stratocumulus_castellanus",
        "stratocumulus_cumulogenitus",
    )
    is_wispy = kind == "wispy"
    is_floccus = kind in ("floccus", "altocumulus", "cirrocumulus")
    is_cirrus = kind == "cirrus"
    is_congestus = kind == "congestus"

    if is_cirrus:
        cov = float(np.clip(0.20 + 0.68 * amt + 0.18 * bias_offset, 0.04, 0.94))
        tau_ref = strength * (0.72 + 4.05 * (amt ** 1.32))
        outer_scale = float(rng.uniform(0.75, 1.30)) * S
        aniso = float(rng.uniform(2.0, 3.2))
        plume_main = _powerlaw_2d(shape, 3.65, outer_scale, aniso, angle, gen, device)
        plume_carve = _powerlaw_2d(shape, 3.35, 0.52 * outer_scale, max(1.6, 0.75 * aniso), angle - 0.28, gen, device)
        plume = plume_main - 0.34 * (plume_carve - 0.15).clamp_min(0.0)
        plume = (plume - plume.mean()) / plume.std().clamp_min(1e-6)
        ribbons = _curved_fibres_2d(shape, angle, 0.34 * S, 2.55, 5.2, 0.34, gen, device, n=7)
        filaments = _curved_fibres_2d(shape, angle + 0.22, 0.15 * S, 2.35, 6.2, 0.30, gen, device, n=5)
        tuft_mod = _powerlaw_2d(shape, 3.25, 0.28 * S, 1.35, angle + 0.65, gen, device)
        streak = 0.64 * ribbons + 0.26 * filaments + 0.22 * tuft_mod
        streak = (streak - streak.mean()) / streak.std().clamp_min(1e-6)
        base = 0.64 * plume + (0.34 + 0.14 * torch.sigmoid(plume)) * streak
        if shape_bias is not None:
            base = base + 0.55 * shape_bias
        base = (base - base.mean()) / base.std().clamp_min(1e-6)
        tex = 0.56 * ribbons + 0.34 * filaments + 0.18 * tuft_mod
        tex = (tex - tex.mean()) / tex.std().clamp_min(1e-6)
        bend = _powerlaw_2d(shape, 4.1, 0.90 * S, 1.4, angle, gen, device)
        meander = _powerlaw_2d(shape, 3.6, 0.36 * S, 1.5, angle - 0.35, gen, device)
        c, s = math.cos(angle), math.sin(angle)
        arc_amp = 0.08 * S
        dx = -s * arc_amp * (0.82 * bend + 0.36 * meander)
        dy = c * arc_amp * (0.82 * bend + 0.36 * meander)
        base, tex = _warp_2d(torch.stack([base, tex]), dx, dy).unbind(0)
        thr = _quantile(base, 1.0 - cov)
        depth = (base - thr).clamp_min(0.0)
        core = (1.0 - torch.exp(-depth / 1.85)).clamp_min(0.0) ** 1.35
        tau = _gaussian_blur_2d(core * torch.exp(0.50 * tex - 0.125), max(0.5, 0.002 * S))
        inside = tau[core > 1e-3]
        sc_norm = _quantile(inside, 0.96) if inside.numel() > 64 else tau.max()
        tau_2d = tau_ref * tau / sc_norm.clamp_min(1e-6)
        cells_2d = (tex - tex.mean()) / tex.std().clamp_min(1e-6)
        return tau_2d, cells_2d, tau_ref

    if is_floccus:
        is_ac = kind == "altocumulus"
        is_cc = kind == "cirrocumulus"
        cov = float(np.clip((0.18 if is_ac else 0.10) + 0.40 * amt + 0.16 * bias_offset, 0.04, 0.82))
        tau_ref = strength * ((4.5 + 8.5 * amt) if is_ac else (1.4 + 5.8 * (amt ** 1.20)))
        c_scale = float(rng.uniform(0.10, 0.16) if is_cc else rng.uniform(0.14, 0.22)) * S
        macro_scale = c_scale * 3.6
        macro = noise(3.35, macro_scale, 1.22 if is_ac else 1.12)
        gate = torch.tanh(1.25 * macro)
        p1 = noise(3.15, c_scale, 1.24 if is_ac else 1.16, 0.40)
        p2 = noise(2.95, 0.58 * c_scale, 1.12, -0.75)
        billow = noise(2.55, max(6.0, 0.30 * c_scale), 1.08, 0.25)
        fine = noise(2.15, max(3.5, 0.12 * c_scale), 1.05, 0.0)
        puffs = 0.56 * p1 + 0.30 * p2 + 0.10 * billow + 0.04 * fine
        puffs = (puffs - puffs.mean()) / puffs.std().clamp_min(1e-6)
        wave_term = 0.0
        if is_ac or is_cc:
            yy_g = torch.arange(h, device=device, dtype=torch.float32)[:, None]
            xx_g = torch.arange(w, device=device, dtype=torch.float32)[None, :]
            v_rot = -xx_g * math.sin(angle) + yy_g * math.cos(angle)
            wave_term = 0.28 * torch.cos(2.0 * math.pi * v_rot / max(8.0, 2.2 * c_scale))
        gap = noise(3.15, 1.05 * c_scale, 1.08, 1.15)
        body = 0.32 * gate + 1.12 * puffs + wave_term - 0.24 * (gap - 0.18).clamp_min(0.0)
        if shape_bias is not None:
            body = body + 0.48 * shape_bias
        body = (body - body.mean()) / body.std().clamp_min(1e-6)
        edge_band = torch.exp(-0.5 * ((body - 0.10) / 0.62) ** 2)
        base = body + (0.22 * edge_band + 0.04) * (0.70 * billow + 0.30 * fine)
        base = (base - base.mean()) / base.std().clamp_min(1e-6)
        domes = _competing_caps_2d(shape, max(6.0, 0.55 * c_scale), gen, device)
        cells = 0.52 * p1 + 0.32 * p2 + 0.20 * billow + 0.32 * domes
        cells = (cells - cells.mean()) / cells.std().clamp_min(1e-6)
        tex = noise(2.65, S / 6.5, 1.0)
        dx1, dy1 = _displacement_2d(noise, 0.022 * S, S / 5.0)
        dx2, dy2 = _displacement_2d(noise, 0.007 * S, S / 16.0)
        base, tex, cells = _warp_2d(torch.stack([base, tex, cells]), dx1 + dx2, dy1 + dy2).unbind(0)
        thr = _quantile(base, 1.0 - cov)
        depth = (base - thr).clamp_min(0.0)
        skirt = (1.0 - torch.exp(-depth / 1.25)) ** 1.22
        deep_b = (1.0 - torch.exp(-0.95 * (depth - 0.18).clamp_min(0.0) / 1.25)) ** 1.28
        ridge = (0.60 + 0.40 * (cells + 0.35).clamp_min(0.0)).clamp(0.35, 1.55)
        core = 0.30 * skirt + 0.70 * (deep_b * ridge)
        tau = _gaussian_blur_2d(core * torch.exp(0.28 * tex - 0.04), max(0.45, 0.0018 * S))
        inside = tau[core > 1e-3]
        sc_norm = _quantile(inside, 0.96) if inside.numel() > 64 else tau.max()
        return tau_ref * tau / sc_norm.clamp_min(1e-6), cells, tau_ref

    # Convective cumulus / broken_stratocumulus / stratocumulus / wispy
    if is_wispy:
        cov = float(np.clip(0.09 + 0.36 * amt + 0.16 * bias_offset, 0.04, 0.78))
        tau_ref = strength * (6.0 + 6.0 * amt)
        macro_scale = float(rng.uniform(1.05, 1.50)) * S
        c_scale = float(rng.uniform(0.24, 0.36)) * S
        edge_width, edge_power, tex_sigma = 1.25, 1.90, 0.38
    elif is_stratus:
        base_cov = 0.14 + 0.48 * amt if kind == "broken_stratocumulus" else (0.24 + 0.50 * amt)
        cov = float(np.clip(base_cov + 0.18 * bias_offset, 0.06, 0.88))
        tau_ref = strength * (16.5 + 7.5 * amt)
        macro_scale = float(rng.uniform(0.85, 1.18)) * S
        c_scale = float(rng.uniform(0.28, 0.40)) * S
        edge_width, edge_power, tex_sigma = 1.08, 1.75, 0.35
    else:
        cov = float(np.clip(0.08 + 0.36 * amt + 0.16 * bias_offset, 0.04, 0.78))
        tau_ref = strength * ((21.0 + 10.0 * amt) if is_congestus else (16.5 + 8.5 * amt))
        macro_scale = float(rng.uniform(1.10, 1.60)) * S
        c_scale = float(rng.uniform(0.26, 0.40)) * S
        edge_width, edge_power, tex_sigma = 1.10, 1.80, 0.36

    # 1. Flat-topped mesoscale cluster pedestal (carves clear corridors, never floods valleys!)
    macro_raw = noise(3.45, macro_scale, 1.32 if is_stratus else 1.48, 0.0)
    bay = noise(3.20, c_scale * (0.90 if is_stratus else 0.95), 1.25, -0.48)
    macro_carved = macro_raw - 0.45 * (bay - 0.20).clamp_min(0.0)
    macro_carved = (macro_carved - macro_carved.mean()) / macro_carved.std().clamp_min(1e-6)
    pedestal = 0.42 * torch.tanh(1.6 * macro_carved) - 0.75 * (-macro_carved - 0.10).clamp_min(0.0)

    # 2. Individual cloud puffs + convective billows across 4 scales
    if is_stratus:
        p1 = noise(3.22, c_scale * 0.96, 1.25, 0.38)
        p2 = noise(3.10, c_scale * 0.68, 1.18, -0.62)
    else:
        p1 = noise(3.25, c_scale * 1.04, 1.40, 0.40)
        p2 = noise(3.10, c_scale * 0.72, 1.30, -0.65)
    billow_lg = noise(2.88, max(12.0, c_scale * 0.32), 1.22, 0.30)
    billow_md = noise(2.45, max(5.0, c_scale * 0.14), 1.15, -0.50)

    puffs = 0.44 * p1 + 0.30 * p2 + 0.18 * billow_lg + 0.08 * billow_md
    puffs = (puffs - puffs.mean()) / puffs.std().clamp_min(1e-6)

    smooth_body = pedestal + 0.82 * puffs
    if shape_bias is not None:
        smooth_body = smooth_body + 0.52 * shape_bias
    smooth_body = (smooth_body - smooth_body.mean()) / smooth_body.std().clamp_min(1e-6)

    # 3. Fractal cotton tearing on borders & inter-cloud saddle bridges
    edge_band = torch.exp(-0.5 * ((smooth_body - 0.25) / 0.68) ** 2)
    tear_med = noise(2.65, max(10.0, c_scale * 0.25), 1.28, 0.85)
    tear_fine = noise(2.20, max(4.0, c_scale * 0.09), 1.15, 0.0)
    tear_bud = noise(2.05, max(3.0, 0.009 * S), 1.06, 0.35)
    edge_tear = 0.48 * tear_med + 0.28 * tear_fine + 0.24 * tear_bud
    base = smooth_body + (0.38 * edge_band + 0.10) * edge_tear
    base = (base - base.mean()) / base.std().clamp_min(1e-6)

    # 4. Co-aligned sub-puff relief field `cells` with competing domes & U-notches
    domes = _competing_caps_2d(shape, max(10.0, c_scale * 0.46), gen, device)
    cells = 0.46 * p1 + 0.34 * p2 + 0.32 * billow_lg + 0.16 * billow_md + 0.34 * domes
    cells = (cells - cells.mean()) / cells.std().clamp_min(1e-6)

    # 5. Internal log-normal texture + 2-stage strain-limited diffeomorphic warp
    tex = noise(2.55, S / 4.2, 1.0, 0.0)
    warp_px = 0.044 * S
    det_px = 0.015 * S
    dx1, dy1 = _displacement_2d(noise, warp_px, S / 3.8)
    dx2, dy2 = _displacement_2d(noise, det_px, S / 14.5)
    base, tex, cells = _warp_2d(torch.stack([base, tex, cells]), dx1 + dx2, dy1 + dy2).unbind(0)

    # 6. Quantile coverage threshold + continuous skirt-to-core optical depth profile
    thr = _quantile(base, 1.0 - cov)
    depth = (base - thr).clamp_min(0.0)
    skirt = (1.0 - torch.exp(-depth / max(edge_width, 1.0))) ** max(1.18, edge_power * 0.72)
    d_onset = 0.15 + 0.35 * max(0.0, cov - 0.45)
    deep_body = (1.0 - torch.exp(-0.95 * (depth - d_onset).clamp_min(0.0) / max(edge_width, 1.0))) ** 1.28
    ridge_mod = (0.60 + 0.40 * (cells + 0.35).clamp_min(0.0)).clamp(0.35, 1.55)
    core = 0.28 * skirt + 0.72 * (deep_body * ridge_mod)

    tau = _gaussian_blur_2d(core * torch.exp(tex_sigma * tex - 0.5 * tex_sigma * tex_sigma), max(0.4, 0.0014 * S))
    inside = tau[core > 1e-3]
    q_norm = 0.93 if is_stratus else (0.94 if tau_ref >= 14.0 else 0.96)
    sc_norm = _quantile(inside, q_norm) if inside.numel() > 64 else tau.max()
    tau_2d = tau_ref * tau / sc_norm.clamp_min(1e-6)
    return tau_2d, cells, tau_ref


def extrude_2d_to_3d_layer(
    kind: str,
    tau_2d: torch.Tensor,
    cells_2d: torch.Tensor,
    tau_ref: float,
    *,
    nx: int,
    ny: int,
    nz: int,
    ds: float,
    depth: float,
    seed: int,
    device,
) -> torch.Tensor:
    """Extrude a 2D optical-depth + cell-relief field into a true 3D volumetric beta(z, y, x)."""
    dz = depth / nz
    z = (torch.arange(nz, device=device, dtype=torch.float32)[:, None, None] + 0.5) * dz
    f = z / depth

    gen3 = torch.Generator(device=device).manual_seed(int(seed) + 9173)
    yy = torch.arange(ny, device=device, dtype=torch.float32)[:, None] * ds
    xx = torch.arange(nx, device=device, dtype=torch.float32)[None, :] * ds
    lx, ly = nx * ds, ny * ds
    edge_dist = torch.minimum(torch.minimum(xx, lx - ds - xx), torch.minimum(yy, ly - ds - yy))
    edge_warp = _powerlaw_2d((ny, nx), 3.4, max(8.0, 0.20 * min(ny, nx)), 1.0, 0.0, gen3, device)

    is_ground_haze = kind in ("haze", "uniform_mist", "mist", "radiation_fog", "advection", "valley")
    if is_ground_haze:
        # Gentle boundary fade for continuous ground mist/haze without hard box edges
        taper = _smoothstep((edge_dist - 8.0) / 140.0)
        tau_2d = (tau_2d * taper).clamp_min(0.0)
        # Ground-hugging exponential vertical decay (denser near surface, silky inversion top)
        inv_wave = _powerlaw_2d((ny, nx), 3.6, max(12.0, 0.25 * min(ny, nx)), 1.0, 0.0, gen3, device)
        h_scale = (0.34 + 0.08 * torch.tanh(0.7 * inv_wave)).clamp(0.18, 0.52)
        z_prof = torch.exp(-f / h_scale[None]) * _smoothstep((1.0 - f) / 0.18)
        z_norm = (z_prof.sum(dim=0) * dz).clamp_min(1e-6)
        beta = (tau_2d[None] * z_prof / z_norm[None]).clamp_min(0.0)
        return beta

    taper = _smoothstep((edge_dist + 85.0 * torch.tanh(0.65 * edge_warp) - 20.0) / 220.0)
    taper = taper * (edge_dist / max(ds * 1.5, 24.0)).clamp(0.0, 1.0)
    tau_2d = (tau_2d * taper).clamp_min(0.0)

    # Multi-scale horizontal puff support (meters-invariant via ds)
    sig_sm = max(1.2, 75.0 / ds)
    sig_md = max(2.2, 185.0 / ds)
    sig_lg = max(4.0, 380.0 / ds)
    sup_sm = _gaussian_blur_2d(tau_2d, sig_sm)
    sup_md = _gaussian_blur_2d(tau_2d, sig_md)
    sup_lg = _gaussian_blur_2d(tau_2d, sig_lg)
    broad_gate = 1.0 - torch.exp(-sup_lg / max(0.18 * tau_ref, 0.6))
    mid_gate = 1.0 - torch.exp(-sup_md / max(0.24 * tau_ref, 0.7))
    local_gate = 1.0 - torch.exp(-sup_sm / max(0.30 * tau_ref, 0.7))

    is_flat_sheet = kind in ("cirrus", "thin", "veil", "cirrocumulus")
    is_congestus = kind == "congestus"
    is_stratus = kind in (
        "broken_stratocumulus",
        "stratocumulus",
        "stratus",
        "stratocumulus_castellanus",
        "stratocumulus_cumulogenitus",
    )

    if is_flat_sheet:
        rel_h = 0.26 + 0.34 * local_gate + 0.16 * mid_gate * torch.sigmoid(1.2 * cells_2d)
        lcl_frac = 0.24 if kind == "cirrus" else 0.18
        min_thick_frac = 0.14
        max_thick_frac = 0.52
        contract_amp = 0.24
        curl_amp_m = 42.0
    elif is_congestus:
        shoulder = 0.24 * mid_gate + 0.18 * local_gate
        tower_core = (broad_gate.pow(1.45) * mid_gate) * (0.55 + 0.45 * torch.sigmoid(1.55 * cells_2d))
        rel_h = shoulder + 0.72 * tower_core
        lcl_frac = 0.06
        min_thick_frac = 0.07
        max_thick_frac = 0.84
        contract_amp = 0.78
        curl_amp_m = 135.0
    elif is_stratus:
        rel_h = 0.22 * local_gate + 0.32 * mid_gate + 0.28 * (broad_gate * torch.sigmoid(1.35 * cells_2d))
        lcl_frac = 0.09
        min_thick_frac = 0.10
        max_thick_frac = 0.72
        contract_amp = 0.62
        curl_amp_m = 95.0
    else:
        rel_h = 0.22 * local_gate + 0.34 * mid_gate + 0.34 * (broad_gate.pow(1.15) * torch.sigmoid(1.45 * cells_2d))
        lcl_frac = 0.08
        min_thick_frac = 0.09
        max_thick_frac = 0.78
        contract_amp = 0.68
        curl_amp_m = 105.0

    rel_h = _gaussian_blur_2d(rel_h, max(1.0, 32.0 / ds))
    q99 = float(rel_h.quantile(0.992).item()) if rel_h.max() > 0 else 1.0
    rel_h = (rel_h / max(0.55, q99)).clamp(0.0, 1.0)

    lcl_wave = _powerlaw_2d((ny, nx), 3.6, max(12.0, 0.28 * min(ny, nx)), 1.0, 0.0, gen3, device)
    z_lcl = (lcl_frac * depth + 0.045 * depth * torch.tanh(0.75 * lcl_wave)).clamp(0.03 * depth, 0.36 * depth)
    min_thick = max(2.2 * dz, min_thick_frac * depth)
    max_thick = max(min_thick + dz, max_thick_frac * depth)
    col_thick = (min_thick + (max_thick - min_thick) * rel_h).clamp_max((0.95 * depth - z_lcl).clamp_min(min_thick))

    h_col = (z - z_lcl[None]) / col_thick[None].clamp_min(dz)
    h_clamped = h_col.clamp(0.0, 1.0)

    n3_x = _noise3d_multi(nz, ny, nx, ((3, 12, 12, 0.55), (2, 6, 6, 0.30), (2, 3, 3, 0.15)), gen3, device)
    n3_y = _noise3d_multi(nz, ny, nx, ((3, 12, 12, 0.55), (2, 6, 6, 0.30), (2, 3, 3, 0.15)), gen3, device)
    lobe_3d = _noise3d_multi(
        nz, ny, nx, ((3, 10, 10, 0.46), (2, 5, 5, 0.28), (2, 3, 3, 0.16), (2, 2, 2, 0.10)), gen3, device
    )

    disp_w = (0.15 + 0.85 * h_clamped.pow(0.85)) * (curl_amp_m / ds)
    shear_vox = (2.6 if kind in ("cirrus", "thin", "veil") else 1.4) * (nx / 256.0) * (f - 0.25).clamp_min(0.0)
    xs_n = torch.linspace(-1.0, 1.0, nx, device=device, dtype=torch.float32)[None, None, :].expand(nz, ny, nx)
    ys_n = torch.linspace(-1.0, 1.0, ny, device=device, dtype=torch.float32)[None, :, None].expand(nz, ny, nx)
    gx_3d = xs_n + (disp_w * n3_x - shear_vox) * (2.0 / max(1, nx - 1))
    gy_3d = ys_n + (disp_w * n3_y) * (2.0 / max(1, ny - 1))
    grid_3d = torch.stack([gx_3d, gy_3d], dim=-1)

    pack_2d = torch.stack([tau_2d, sup_md, cells_2d], dim=0)[None].expand(nz, -1, -1, -1)
    samp = F.grid_sample(pack_2d, grid_3d, mode="bilinear", padding_mode="zeros", align_corners=True)
    tau_z = samp[:, 0]
    sup_z = samp[:, 1]
    cells_z = samp[:, 2]

    d_norm = (tau_z / max(0.45 * tau_ref, 0.5)).clamp(0.0, 1.6)
    s_norm = (sup_z / max(0.32 * tau_ref, 0.4)).clamp(0.0, 1.5)
    interior_score = 0.58 * d_norm + 0.34 * s_norm + 0.16 * torch.tanh(0.8 * cells_z) + 0.24 * lobe_3d
    cut_z = contract_amp * (h_clamped.pow(1.45))
    dome_mask = _smoothstep((interior_score - cut_z) / 0.24)

    base_g = torch.sigmoid(h_col * 11.0)
    top_g = torch.sigmoid((1.0 - h_col + 0.16 * lobe_3d) * 8.0)
    belly = 0.48 + 0.52 * torch.sin(math.pi * h_clamped).clamp_min(0.0).pow(0.55)
    vol_mod = torch.exp(((0.14 if is_flat_sheet else 0.28) * lobe_3d).clamp(-0.55, 0.55))

    rho_3d = (tau_z * dome_mask * base_g * top_g * belly * vol_mod).clamp_min(0.0)

    col_int = rho_3d.sum(dim=0) * dz
    soft_floor = max(0.18, 0.06 * tau_ref)
    col_gain = (tau_2d / (col_int + soft_floor)).clamp(0.0, 3.2)
    beta = rho_3d * col_gain[None]

    if not is_flat_sheet:
        bud = _noise3d_multi(nz, ny, nx, ((2, 4, 4, 0.62), (2, 2, 2, 0.38)), gen3, device)
        shell = (4.0 * dome_mask * (1.0 - dome_mask)).clamp(0.0, 1.0)
        bud_amp = 0.56 if is_stratus else 0.74
        core_amp = 0.16
        beta = beta * (1.0 + bud_amp * shell * bud + core_amp * dome_mask * bud).clamp(0.12, 1.85)

    cur_mean = float((beta.sum(dim=0) * dz).mean().item())
    tgt_mean = float(tau_2d.mean().item())
    if cur_mean > 1e-6 and tgt_mean > 1e-6:
        beta = beta * min(1.85, tgt_mean / cur_mean)

    return beta.clamp_min(0.0)


def build_ref_3d_layer(
    kind: str,
    *,
    nx: int,
    ny: int,
    nz: int,
    ds: float,
    depth: float,
    amount: float,
    strength: float,
    seed: int,
    device,
    bias_offset: float = 0.0,
    shape_bias: torch.Tensor | None = None,
    wind_angle: float | None = None,
) -> torch.Tensor:
    """Build a true 3D sculptural cloud volume beta(z, y, x) aligned to cloudsim_reference."""
    tau_2d, cells_2d, tau_ref = _convective_or_stratus_2d(
        kind,
        (ny, nx),
        amount,
        strength,
        seed,
        device,
        bias_offset=bias_offset,
        shape_bias=shape_bias,
        wind_angle=wind_angle,
    )
    return extrude_2d_to_3d_layer(
        kind,
        tau_2d,
        cells_2d,
        tau_ref,
        nx=nx,
        ny=ny,
        nz=nz,
        ds=ds,
        depth=depth,
        seed=seed,
        device=device,
    )
