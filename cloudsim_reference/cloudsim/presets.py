"""Randomised parameter sets for the main cloud and haze regimes.

Supports two orthogonal physical control axes for every cloud/haze regime:
1. ``cloud_amount`` (continuous in ``[0, 1]`` or tiered ``"low" | "medium" | "high"``):
   controls cloud cover fraction and optical thickness from sparse/light to dense/heavy.
2. ``scale_factor`` (continuous float or tiered ``"small" | "medium" | "large"``):
   adapts cloud spatial scales to different satellite ground resolutions (GSD), zooming
   clouds out (`0.30x`, wide-swath small clouds) or in (`3.00x`, close-up giant clouds).
"""
import dataclasses
import math

import numpy as np

from .fields import LayerSpec
from .render import Illumination

BASE_CLOUD_TYPES = ("haze", "fog", "thin", "cirrus", "cumulus", "wispy", "stratus", "floccus", "streets")

MIXED_RECIPES = (
    "haze_cumulus_cirrus",   # 轻霾 + 浓密淡积云 + 高空冰晶卷云
    "thin_cumulus",          # 中低空薄层云 + 浓密淡积云 (高低水云叠置)
    "haze_stratus_cirrus",   # 轻霾 + 成片层积云 + 高空冰晶卷云
    "wispy_thin_cirrus",     # 消散态碎积云 + 中低空薄层云 + 高空冰晶卷云
    "veil_cumulus",          # 连绵成片薄云幕 + 零星圆润亮积云团
    "cellular_cumulus",      # 紧密闭合胞状云垄毯 + 局部穿透亮积云簇
)

CLOUD_TYPES = (*BASE_CLOUD_TYPES, *MIXED_RECIPES)

AMOUNT_TIERS = {
    "low": 0.15,      # 少云 / 轻度档
    "medium": 0.50,   # 中云 / 中度档
    "high": 0.85,     # 多云 / 重度档
}

SCALE_TIERS = {
    "small": 0.30,    # 广域低分视角 (缩小 0.3x 云体)
    "medium": 1.00,   # 标准视角 (1.0x 标准大小)
    "large": 3.00,    # 高分特写视角 (放大 3.0x 云体)
}

# Shadow offsets are sampled as a fraction of S; the canvas margin must exceed them.
MARGIN_FRAC = 0.42


def _u(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi))


def resolve_amount(rng: np.random.Generator, cloud_amount: float | str | tuple | list | None = None) -> float:
    """Resolve ``cloud_amount`` to a continuous float in ``[0.0, 1.0]``.

    - ``None`` or ``"random"``: samples uniformly in ``[0.0, 1.0]``.
    - ``"low" | "medium" | "high"``: maps to ``AMOUNT_TIERS``.
    - ``(lo, hi)`` tuple/list: samples uniformly in ``[lo, hi]``.
    - ``float``: clipped to ``[0.0, 1.0]``.
    """
    if cloud_amount is None or cloud_amount == "random":
        return _u(rng, 0.0, 1.0)
    if isinstance(cloud_amount, (tuple, list)) and len(cloud_amount) == 2:
        return _u(rng, float(cloud_amount[0]), float(cloud_amount[1]))
    if isinstance(cloud_amount, str):
        if cloud_amount not in AMOUNT_TIERS:
            raise ValueError(f"unknown cloud_amount tier {cloud_amount!r}; choose from {tuple(AMOUNT_TIERS)}")
        return AMOUNT_TIERS[cloud_amount]
    return float(np.clip(cloud_amount, 0.0, 1.0))


def resolve_scale(rng: np.random.Generator, scale_factor: float | str | tuple | list | None = None) -> float:
    """Resolve ``scale_factor`` to a positive spatial multiplier (1.0 = the reference ground sampling).

    - ``None`` or ``"random"``: samples log-uniformly in ``[0.30, 3.00]``.
    - ``"small" | "medium" | "large"``: maps to ``SCALE_TIERS`` (`0.30, 1.00, 3.00`).
    - ``(lo, hi)`` tuple/list: samples log-uniformly in ``[lo, hi]``.
    - ``float``: clipped to ``[0.25, 3.50]``.
    """
    if scale_factor is None or scale_factor == "random":
        return float(math.exp(_u(rng, math.log(0.30), math.log(3.00))))
    if isinstance(scale_factor, (tuple, list)) and len(scale_factor) == 2:
        lo, hi = max(0.25, float(scale_factor[0])), min(3.50, float(scale_factor[1]))
        return float(math.exp(_u(rng, math.log(lo), math.log(hi))))
    if isinstance(scale_factor, str):
        if scale_factor not in SCALE_TIERS:
            raise ValueError(f"unknown scale_factor tier {scale_factor!r}; choose from {tuple(SCALE_TIERS)}")
        return SCALE_TIERS[scale_factor]
    return float(np.clip(scale_factor, 0.25, 3.50))


def scale_layer_spec(
    spec: LayerSpec,
    scale: float,
    illum: Illumination,
    S: int,
    cloud_amount: float | None = None,
    recipe: str | None = None,
) -> LayerSpec:
    """Scale all spatial wavelengths of ``spec`` by ``scale`` to match ground resolution (GSD)."""
    extra = dict(spec.extra)
    if cloud_amount is not None:
        extra["cloud_amount"] = round(float(cloud_amount), 4)
    extra["scale_factor"] = round(float(scale), 4)
    if recipe is not None:
        extra["recipe"] = recipe
    if abs(scale - 1.0) < 1e-4:
        return dataclasses.replace(spec, extra=extra)
    max_alt = (MARGIN_FRAC - 0.04) * S / max(math.tan(math.radians(illum.sun_zenith_deg)), 0.15)
    return dataclasses.replace(
        spec,
        outer_scale=spec.outer_scale * scale,
        cluster_scale=spec.cluster_scale * scale,
        cell_scale=spec.cell_scale * scale,
        warp_px=spec.warp_px * scale,
        warp_scale=spec.warp_scale * scale,
        detail_warp_px=spec.detail_warp_px * scale,
        detail_warp_scale=spec.detail_warp_scale * scale,
        edge_noise_scale=spec.edge_noise_scale * scale,
        texture_scale=spec.texture_scale * scale,
        bump_scale=spec.bump_scale * scale,
        thickness_px=spec.thickness_px * (scale ** 0.75),
        altitude_px=min(spec.altitude_px * (scale ** 0.45), max_alt),
        adjacency_px=spec.adjacency_px * scale,
        extra=extra,
    )


def sample_illumination(rng: np.random.Generator) -> Illumination:
    return Illumination(
        sun_zenith_deg=_u(rng, 25.0, 55.0),
        sun_azimuth_deg=_u(rng, 0.0, 360.0),
        sky_fraction=_u(rng, 0.12, 0.22),
        sky_color=(_u(rng, 0.84, 0.92), _u(rng, 0.94, 0.99), _u(rng, 1.04, 1.14)),
        cloud_white=_u(rng, 1.02, 1.14),
        cloud_ambient=_u(rng, 0.44, 0.56),
    )


def _altitude(rng, illum: Illumination, S: int, lo: float, hi: float) -> float:
    """Altitude (px) whose shadow displacement is a fraction [lo, hi] of S."""
    disp = _u(rng, lo, hi) * S
    return disp / math.tan(math.radians(illum.sun_zenith_deg))


def haze(rng, illum, S, strength=1.0, cloud_amount=None, scale_factor=None) -> list[LayerSpec]:
    """Fine-mode boundary-layer aerosol haze (mild cool grey, Angstrom ~ 0.9–1.25).

    Low amounts confine the aerosol to broad moist patches with clear gaps.
    """
    amt = resolve_amount(rng, cloud_amount)
    sc = resolve_scale(rng, scale_factor)
    fogginess = _u(rng, 0.0, 0.25)
    level = _u(rng, 0.88, 1.02)
    cool_grey = np.array([0.68, 0.72, 0.77])
    white_grey = np.array([0.76, 0.77, 0.79])
    airlight = tuple(float(v) for v in level * ((1 - fogginess) * cool_grey + fogginess * white_grey))
    # Within the bank: amt=0 -> ~4.5% opacity; amt=0.15 (low) -> ~8.5% opacity;
    # amt=0.50 (med) -> ~34% opacity; amt=0.85 (high) -> ~60% opacity.
    tau_base = 0.042 + 1.05 * (amt ** 1.62)
    spec = LayerSpec(
        name="haze", kind="haze", haze_patchiness=0.0,
        tau=strength * tau_base,
        variability=_u(rng, 0.16, 0.34),
        shape_slope=3.5, outer_scale=_u(rng, 0.9, 2.0) * S,
        warp_px=0.02 * S, warp_scale=S / 3, detail_warp_px=0.0,
        texture_sigma=_u(rng, 0.05, 0.10), texture_scale=S / 4, texture_slope=3.0,
        smooth_px=4.0,
        g=0.70, angstrom=_u(rng, 0.90, 1.22),
        airlight=airlight, adjacency=_u(rng, 0.20, 0.35), adjacency_px=_u(rng, 8, 28) * S / 2048,
        casts_shadow=False,
    )
    return [scale_layer_spec(spec, sc, illum, S, cloud_amount=amt)]


def fog(rng, illum, S, strength=1.0, cloud_amount=None, scale_factor=None) -> list[LayerSpec]:
    """Coarse-droplet uniform radiation/advection fog (neutral white, Angstrom ~ 0.0–0.10).

    Spreads as an even, milky blanket across the scene with only very gentle,
    broad-scale breathing—strictly smoother and more uniform than ``haze``.
    """
    amt = resolve_amount(rng, cloud_amount)
    sc = resolve_scale(rng, scale_factor)
    fogginess = _u(rng, 0.86, 1.0)
    level = _u(rng, 0.94, 1.05)
    cool_grey = np.array([0.68, 0.72, 0.77])
    white_grey = np.array([0.79, 0.80, 0.81])
    airlight = tuple(float(v) for v in level * ((1 - fogginess) * cool_grey + fogginess * white_grey))
    # Full-frame uniform veil: amt=0 -> ~4.7% opacity; amt=0.15 (low) -> ~10% opacity;
    # amt=0.50 (med) -> ~35% opacity; amt=0.85 (high) -> ~61% opacity.
    tau_base = 0.048 + 1.15 * (amt ** 1.58)
    spec = LayerSpec(
        name="fog", kind="haze", coverage=1.0, haze_patchiness=0.0,
        tau=strength * tau_base,
        variability=_u(rng, 0.025, 0.055),
        shape_slope=4.2, outer_scale=_u(rng, 1.8, 3.2) * S,
        warp_px=0.0, warp_scale=S / 2, detail_warp_px=0.0,
        texture_sigma=_u(rng, 0.005, 0.012), texture_scale=S / 2.5, texture_slope=3.6,
        smooth_px=10.0,
        g=0.78, angstrom=_u(rng, 0.0, 0.10),
        airlight=airlight, adjacency=_u(rng, 0.30, 0.45), adjacency_px=_u(rng, 16, 40) * S / 2048,
        casts_shadow=False,
    )
    return [scale_layer_spec(spec, sc, illum, S, cloud_amount=amt)]


def thin(rng, illum, S, strength=1.0, cloud_amount=None, scale_factor=None) -> list[LayerSpec]:
    """Semi-transparent mid/low cloud sheets (thin altostratus / stratocumulus) with cellular puffs.

    ``cloud_amount`` simultaneously adjusts both spatial coverage (`cov`) AND optical
    thickness / opacity (`tau_base`), starting from ~7%–9% at the low end.
    """
    amt = resolve_amount(rng, cloud_amount)
    sc = resolve_scale(rng, scale_factor)
    cov = 0.16 + 0.70 * amt
    # Simultaneously modulate opacity (`tau`) with `cloud_amount`:
    # amt=0.15 (low) -> tau ~ 1.25 (sheer translucent veil, ~8% cloud frac / ~5% opacity);
    # amt=0.50 (med) -> tau ~ 3.15 (moderate semi-transparent sheet, ~36% cloud frac / ~18% opacity);
    # amt=0.85 (high) -> tau ~ 5.80 (dense milky cloud sheet, ~65% cloud frac / ~42% opacity)
    tau_base = 0.80 + 6.10 * (amt ** 1.38)
    spec = LayerSpec(
        name="thin",
        coverage=cov, tau=strength * tau_base,
        shape_slope=_u(rng, 3.1, 3.6), outer_scale=_u(rng, 0.5, 1.1) * S,
        cluster_scale=_u(rng, 0.9, 1.5) * S, cluster_strength=_u(rng, 0.42, 0.54),
        cell_scale=_u(rng, 0.16, 0.28) * S,
        warp_px=_u(rng, 0.02, 0.04) * S, warp_scale=S / 2,
        detail_warp_px=0.005 * S, detail_warp_scale=S / 18,
        edge_noise=_u(rng, 0.12, 0.22), edge_noise_scale=S / _u(rng, 12, 20),
        edge_width=_u(rng, 0.9, 1.6), edge_power=1.2,
        texture_sigma=_u(rng, 0.28, 0.45), texture_scale=S / 4, texture_slope=_u(rng, 2.3, 2.8),
        smooth_px=2.0, radiative_smooth_px=0.006 * S,
        g=0.85, tint=(1.0, 1.0, 1.0),
        altitude_px=_altitude(rng, illum, S, 0.04, 0.16),
        forward_blur_px=_u(rng, 3, 9) * S / 2048,
    )
    return [scale_layer_spec(spec, sc, illum, S, cloud_amount=amt)]


def cirrus(rng, illum, S, strength=1.0, cloud_amount=None, scale_factor=None) -> list[LayerSpec]:
    """High ice cloud: sweeping fibrous plumes and wind-sheared fallstreak wisps.

    ``cloud_amount`` simultaneously adjusts both spatial coverage (`cov`) AND optical
    thickness / opacity (`tau_base`), starting from ~7%–9% at the low end.
    """
    amt = resolve_amount(rng, cloud_amount)
    sc = resolve_scale(rng, scale_factor)
    cov = 0.20 + 0.70 * amt
    # Simultaneously modulate opacity (`tau`) with `cloud_amount`:
    # amt=0.15 (low) -> tau ~ 1.05 (faint gossamer ice wisps, ~8% cloud frac / ~5% opacity);
    # amt=0.50 (med) -> tau ~ 2.35 (distinct fibrous streaks, ~34% cloud frac / ~16% opacity);
    # amt=0.85 (high) -> tau ~ 4.05 (dense, bright ice-crystal canopy, ~62% cloud frac / ~36% opacity)
    tau_base = 0.72 + 4.05 * (amt ** 1.32)
    spec = LayerSpec(
        name="cirrus",
        coverage=cov, tau=strength * tau_base,
        shape_slope=3.4, outer_scale=_u(rng, 0.75, 1.40) * S,
        anisotropy=_u(rng, 2.0, 3.3), angle=_u(rng, 0.0, math.pi),
        warp_px=_u(rng, 0.065, 0.115) * S, warp_scale=0.80 * S,
        detail_warp_px=0.016 * S, detail_warp_scale=0.20 * S,
        edge_width=_u(rng, 1.45, 2.35), edge_power=_u(rng, 1.20, 1.50),
        shadow_darkness=_u(rng, 0.28, 0.45), shadow_sharpness=_u(rng, 0.65, 0.90),
        texture_sigma=_u(rng, 0.44, 0.64), texture_scale=0.34 * S,
        texture_slope=_u(rng, 2.30, 2.68), texture_anisotropy=_u(rng, 4.4, 7.2),
        fiber_spread=_u(rng, 0.24, 0.44),
        smooth_px=1.5 * S / 2048, radiative_smooth_px=3.5 * S / 2048,
        g=0.75, tint=(1.0, 1.0, 1.0),
        altitude_px=_altitude(rng, illum, S, 0.22, 0.35),
        forward_blur_px=_u(rng, 2, 6) * S / 2048,
    )
    return [scale_layer_spec(spec, sc, illum, S, cloud_amount=amt)]


def cumulus(rng, illum, S, strength=1.0, cloud_amount=None, scale_factor=None) -> list[LayerSpec]:
    """Dense fair-weather cumulus: continuous or tiered ``cloud_amount`` and a spatial ``scale_factor``.

    Lower bound pulled down so ``amt = 0.0..0.15`` gives ~5%–9% cloud fraction.
    (Note: semi-transparent fractocumulus is now a dedicated preset ``wispy``.)
    """
    amt = resolve_amount(rng, cloud_amount)
    sc = resolve_scale(rng, scale_factor)
    tau_base = 16.5 + 8.5 * amt
    cov = 0.065 + 0.36 * amt
    spec = LayerSpec(
        name="cumulus",
        coverage=cov,
        tau=strength * tau_base,
        shape_slope=_u(rng, 3.0, 3.4),
        outer_scale=_u(rng, 0.85, 1.35) * S,
        cluster_scale=_u(rng, 1.15, 1.75) * S,
        cluster_strength=_u(rng, 0.48, 0.58),
        cell_scale=_u(rng, 0.28, 0.44) * S,
        anisotropy=_u(rng, 1.25, 1.55),
        angle=_u(rng, 0.0, math.pi),
        warp_px=_u(rng, 0.038, 0.058) * S,
        warp_scale=S / 3.5,
        detail_warp_px=_u(rng, 0.014, 0.022) * S,
        detail_warp_scale=S / 14,
        edge_width=_u(rng, 0.98, 1.28),
        edge_power=_u(rng, 1.65, 2.05),
        edge_noise=_u(rng, 0.38, 0.50),
        edge_noise_scale=S / _u(rng, 8, 14),
        shadow_darkness=_u(rng, 1.12, 1.36),
        shadow_sharpness=_u(rng, 2.2, 3.0),
        texture_sigma=_u(rng, 0.32, 0.45),
        texture_scale=S / 4.5,
        texture_slope=_u(rng, 2.3, 2.7),
        smooth_px=1.0 * S / 2048,
        radiative_smooth_px=_u(rng, 0.002, 0.004) * S,
        g=0.85,
        altitude_px=_altitude(rng, illum, S, 0.04, 0.11),
        thickness_px=_u(rng, 0.052, 0.088) * S,
        relief_contrast=_u(rng, 0.44, 0.58),
        self_shadow=_u(rng, 0.22, 0.32),
        bump_amp=_u(rng, 0.05, 0.08),
        bump_scale=S / _u(rng, 5, 8),
        forward_blur_px=_u(rng, 4, 8) * S / 2048,
    )
    return [scale_layer_spec(spec, sc, illum, S, cloud_amount=amt)]


def wispy(rng, illum, S, strength=1.0, cloud_amount=None, scale_factor=None) -> list[LayerSpec]:
    """Dissipating semi-transparent fractocumulus: wispy cotton clouds with crisp shadows.

    Lower bound pulled down so ``amt = 0.0..0.15`` gives ~5%–9% cloud fraction.
    """
    amt = resolve_amount(rng, cloud_amount)
    sc = resolve_scale(rng, scale_factor)
    cov = 0.08 + 0.37 * amt
    tau_base = 5.8 + 5.8 * amt
    spec = LayerSpec(
        name="wispy",
        coverage=cov,
        tau=strength * tau_base,
        shape_slope=_u(rng, 3.0, 3.4),
        outer_scale=_u(rng, 0.80, 1.25) * S,
        cluster_scale=_u(rng, 1.10, 1.65) * S,
        cluster_strength=_u(rng, 0.46, 0.56),
        cell_scale=_u(rng, 0.26, 0.40) * S,
        anisotropy=_u(rng, 1.25, 1.55),
        angle=_u(rng, 0.0, math.pi),
        warp_px=_u(rng, 0.038, 0.058) * S,
        warp_scale=S / 3.5,
        detail_warp_px=_u(rng, 0.014, 0.022) * S,
        detail_warp_scale=S / 14,
        edge_width=_u(rng, 1.15, 1.40),
        edge_power=_u(rng, 1.80, 2.15),
        edge_noise=_u(rng, 0.42, 0.52),
        edge_noise_scale=S / _u(rng, 8, 14),
        shadow_darkness=_u(rng, 2.0, 2.6),
        shadow_sharpness=_u(rng, 2.6, 3.4),
        texture_sigma=_u(rng, 0.35, 0.48),
        texture_scale=S / 4.5,
        texture_slope=_u(rng, 2.3, 2.7),
        smooth_px=1.0 * S / 2048,
        radiative_smooth_px=_u(rng, 0.0015, 0.003) * S,
        g=0.85,
        altitude_px=_altitude(rng, illum, S, 0.04, 0.11),
        thickness_px=_u(rng, 0.025, 0.045) * S,
        relief_contrast=_u(rng, 0.24, 0.36),
        self_shadow=_u(rng, 0.12, 0.18),
        bump_amp=_u(rng, 0.03, 0.06),
        bump_scale=S / _u(rng, 5, 8),
        forward_blur_px=_u(rng, 4, 8) * S / 2048,
    )
    return [scale_layer_spec(spec, sc, illum, S, cloud_amount=amt)]


def stratus(rng, illum, S, strength=1.0, cloud_amount=None, scale_factor=None) -> list[LayerSpec]:
    """Stratocumulus deck: coalesced multi-cloud clusters separated by clear-sky channels.

    Lower bound pulled down so ``amt = 0.0..0.15`` starts at ~6%–11% cloud fraction.
    """
    amt = resolve_amount(rng, cloud_amount)
    sc = resolve_scale(rng, scale_factor)
    cov = 0.08 + 0.50 * amt
    tau_base = 16.5 + 7.5 * amt
    spec = LayerSpec(
        name="stratus",
        coverage=cov, tau=strength * tau_base,
        shape_slope=_u(rng, 3.25, 3.50), outer_scale=_u(rng, 0.65, 0.95) * S,
        cluster_scale=_u(rng, 0.85, 1.20) * S, cluster_strength=_u(rng, 0.32, 0.42),
        cell_scale=_u(rng, 0.30, 0.42) * S,
        anisotropy=_u(rng, 1.15, 1.25), angle=_u(rng, 0.0, math.pi),
        warp_px=_u(rng, 0.036, 0.050) * S, warp_scale=S / 4.0,
        detail_warp_px=0.013 * S, detail_warp_scale=S / 15,
        edge_width=_u(rng, 1.00, 1.20), edge_power=1.75,
        edge_noise=_u(rng, 0.36, 0.44), edge_noise_scale=S / _u(rng, 8, 14),
        shadow_darkness=_u(rng, 1.12, 1.32), shadow_sharpness=_u(rng, 2.1, 2.7),
        texture_sigma=_u(rng, 0.32, 0.40), texture_scale=S / 4, texture_slope=_u(rng, 2.4, 2.8),
        smooth_px=1.1 * S / 2048, radiative_smooth_px=_u(rng, 0.002, 0.0035) * S,
        g=0.85,
        altitude_px=_altitude(rng, illum, S, 0.04, 0.12),
        thickness_px=_u(rng, 0.048, 0.084) * S,
        relief_contrast=_u(rng, 0.42, 0.56), self_shadow=_u(rng, 0.20, 0.30),
        bump_amp=_u(rng, 0.05, 0.08), bump_scale=S / _u(rng, 5, 8),
        forward_blur_px=_u(rng, 4, 9) * S / 2048,
    )
    return [scale_layer_spec(spec, sc, illum, S, cloud_amount=amt)]


def floccus(rng, illum, S, strength=1.0, cloud_amount=None, scale_factor=None) -> list[LayerSpec]:
    """Flocculent thin cloud: many small, separated, optically thin cotton tufts.

    Distinct from ``thin`` (a continuous semi-transparent sheet) and ``wispy``
    (larger dissipating fractocumulus with thick cores and sharp shadows).
    Lower bound pulled down so ``amt = 0.0..0.15`` stays near ~6%–10% cloud fraction.
    Core optical depth stays in the thin-cotton range (~1.8 / ~3.9 / ~6.5 at low / medium / high),
    below the tau>=14 opaque-core boost used by cumulus / stratus.
    """
    amt = resolve_amount(rng, cloud_amount)
    sc = resolve_scale(rng, scale_factor)
    cov = 0.06 + 0.32 * amt
    # amt=0.15 -> tau ~ 1.8; amt=0.50 -> ~3.9; amt=0.85 -> ~6.5.
    tau_base = 1.1 + 6.5 * (amt ** 1.20)
    spec = LayerSpec(
        name="floccus",
        coverage=cov,
        tau=strength * tau_base,
        shape_slope=_u(rng, 3.05, 3.35),
        outer_scale=_u(rng, 0.55, 0.85) * S,
        cluster_scale=_u(rng, 0.48, 0.78) * S,
        cluster_strength=_u(rng, 0.22, 0.34),
        cell_scale=_u(rng, 0.12, 0.20) * S,
        anisotropy=_u(rng, 1.08, 1.35),
        angle=_u(rng, 0.0, math.pi),
        warp_px=_u(rng, 0.016, 0.028) * S,
        warp_scale=S / 5.0,
        detail_warp_px=_u(rng, 0.005, 0.010) * S,
        detail_warp_scale=S / 18,
        edge_width=_u(rng, 1.15, 1.55),
        edge_power=_u(rng, 1.45, 1.85),
        edge_noise=_u(rng, 0.16, 0.28),
        edge_noise_scale=S / _u(rng, 12, 18),
        shadow_darkness=_u(rng, 0.55, 0.90),
        shadow_sharpness=_u(rng, 1.10, 1.55),
        texture_sigma=_u(rng, 0.22, 0.36),
        texture_scale=S / 7,
        texture_slope=_u(rng, 2.5, 2.9),
        smooth_px=1.8 * S / 2048,
        radiative_smooth_px=_u(rng, 0.0015, 0.0028) * S,
        g=0.84,
        tint=(1.0, 1.0, 1.0),
        altitude_px=_altitude(rng, illum, S, 0.025, 0.07),
        thickness_px=_u(rng, 0.010, 0.024) * S,
        relief_contrast=_u(rng, 0.18, 0.30),
        self_shadow=_u(rng, 0.05, 0.10),
        bump_amp=_u(rng, 0.015, 0.035),
        bump_scale=S / _u(rng, 12, 18),
        forward_blur_px=_u(rng, 2, 5) * S / 2048,
    )
    return [scale_layer_spec(spec, sc, illum, S, cloud_amount=amt)]


def streets(rng, illum, S, strength=1.0, cloud_amount=None, scale_factor=None) -> list[LayerSpec]:
    """Wind-aligned banks of compact heads, ribbons, loose tufts and thin veil."""
    amt = resolve_amount(rng, cloud_amount)
    sc = resolve_scale(rng, scale_factor)
    spec = LayerSpec(
        name="streets", coverage=0.15 + 0.68 * amt, tau=strength * (17.0 + 13.0 * amt),
        angle=_u(rng, 0.0, math.pi), anisotropy=_u(rng, 3.5, 4.8),
        outer_scale=_u(rng, 0.65, 1.05) * S, cluster_strength=_u(rng, 0.25, 0.40),
        cluster_scale=_u(rng, 0.14, 0.20) * S, cell_scale=_u(rng, 0.080, 0.115) * S,
        warp_px=_u(rng, 0.022, 0.045) * S, warp_scale=0.45 * S,
        smooth_px=0.00055 * S, radiative_smooth_px=0.0009 * S,
        g=0.85, shadow_darkness=_u(rng, 1.00, 1.35), shadow_sharpness=3.0,
        altitude_px=_altitude(rng, illum, S, 0.024, 0.047),
        thickness_px=_u(rng, 0.032, 0.055) * S,
        relief_contrast=0.92, self_shadow=0.72, forward_blur_px=0.002 * S,
    )
    return [scale_layer_spec(spec, sc, illum, S, cloud_amount=amt)]


def _scattered_composite(rng, illum, size, strength, amount, scale, recipe):
    template = streets(rng, illum, size, strength, cloud_amount=amount, scale_factor=1.0)[0]
    if recipe == "veil_cumulus":
        # Silky, softly mottled translucent grey-white mist veil plus a few discrete
        # flocculent cumulus puffs with bright cores and frayed cotton edges.
        veil_sc = scale if scale >= 1.0 else (scale ** 0.58)
        head_sc = scale if scale >= 1.0 else (scale ** 0.78)
        heads = dataclasses.replace(
            template,
            name="scattered_heads",
            anisotropy=_u(rng, 1.04, 1.18),
            coverage=(0.011 + 0.038 * amount) * (1.0 if scale >= 1.0 else (0.65 + 0.35 * scale)),
            cell_scale=_u(rng, 0.088, 0.132) * size * (head_sc / scale),
            tau=strength * (4.2 + 5.6 * amount),
            tint=(1.00, 1.00, 1.01),
            smooth_px=0.00045 * size,
            radiative_smooth_px=0.0009 * size,
            altitude_px=_altitude(rng, illum, size, 0.026, 0.048),
            thickness_px=0.018 * size,
            relief_contrast=0.30,
            self_shadow=0.14,
            shadow_darkness=_u(rng, 0.75, 1.05),
            shadow_sharpness=2.0,
            forward_blur_px=1.2 * size / 2048,
            extra={"parent_recipe": "veil_cumulus"},
        )
        sheet = LayerSpec(
            name="flow_veil",
            coverage=0.84 + 0.15 * amount,
            tau=strength * (0.34 + 0.52 * amount),
            tint=(0.82, 0.83, 0.85),
            angle=heads.angle - _u(rng, 0.15, 0.45),
            anisotropy=_u(rng, 1.05, 1.20),
            outer_scale=_u(rng, 0.90, 1.35) * size * (veil_sc / scale),
            texture_scale=_u(rng, 0.10, 0.16) * size,
            texture_slope=_u(rng, 3.05, 3.35),
            texture_anisotropy=_u(rng, 1.05, 1.20),
            cell_scale=_u(rng, 0.058, 0.088) * size * (veil_sc / scale),
            smooth_px=0.0009 * size,
            radiative_smooth_px=0.0012 * size,
            forward_blur_px=1.6 * size / 2048,
            altitude_px=0.48 * heads.altitude_px,
            casts_shadow=False,
        )
        layers = [sheet, heads]
    else:
        # Large-sheet Stratocumulus undulatus bank with a DENSE CONSOLIDATED END & DISSIPATING ZONE:
        # Coherent cloud sheet (`coverage ~ 38% - 84%`, NOT global scattered specks!) transitioning smoothly
        # from a thick consolidated dense end (topped locally by bright overshooting cumulus clusters)
        # across undulating cellular cushions into a semi-transparent dissipating zone and clear sky.
        cell_sc = scale if scale >= 1.0 else (scale ** 0.85)
        deck_alt = _altitude(rng, illum, size, 0.018, 0.032)
        head_alt = deck_alt + _altitude(rng, illum, size, 0.010, 0.018)
        grad_angle = _u(rng, 0.0, 2.0 * math.pi)
        heads = dataclasses.replace(
            template,
            name="scattered_heads",
            anisotropy=_u(rng, 1.05, 1.22),
            coverage=(0.010 + 0.040 * amount) * (1.0 if scale >= 1.0 else (0.72 + 0.28 * scale)),
            cell_scale=_u(rng, 0.095, 0.140) * size * (cell_sc / scale),
            tau=strength * (9.5 + 9.5 * amount),
            tint=(1.05, 1.05, 1.05),
            smooth_px=0.00040 * size,
            radiative_smooth_px=0.00080 * size,
            altitude_px=head_alt,
            thickness_px=0.022 * size,
            relief_contrast=0.38,
            self_shadow=0.20,
            shadow_darkness=_u(rng, 1.20, 1.55),
            shadow_sharpness=2.8,
            forward_blur_px=1.2 * size / 2048,
            extra={"parent_recipe": "cellular_cumulus"},
        )
        bank = LayerSpec(
            name="cellular_bank",
            coverage=0.38 + 0.46 * amount,
            tau=strength * (0.62 + 1.02 * amount),
            tint=(0.74, 0.75, 0.77),
            angle=heads.angle,
            anisotropy=_u(rng, 1.10, 1.28),
            outer_scale=_u(rng, 0.90, 1.35) * size,
            cell_scale=_u(rng, 0.066, 0.095) * size * (cell_sc / scale),
            smooth_px=0.00080 * size,
            radiative_smooth_px=0.0011 * size,
            altitude_px=deck_alt,
            thickness_px=0.026 * size,
            relief_contrast=0.56,
            self_shadow=0.32,
            shadow_darkness=_u(rng, 0.55, 0.80),
            shadow_sharpness=1.5,
            forward_blur_px=1.8 * size / 2048,
            casts_shadow=True,
            extra={"grad_angle": round(grad_angle, 4)},
        )
        layers = [bank, heads]
    return [scale_layer_spec(layer, scale, illum, size, cloud_amount=amount, recipe=recipe) for layer in layers]


def mixed(rng, illum, S, strength=1.0, cloud_amount=None, scale_factor=None, recipe: str | None = None) -> list[LayerSpec]:
    """Multi-layer meteorological composite sampled from ``MIXED_RECIPES``.

    The recipes only choose which vertical regimes are present. Placement and
    illumination are coupled afterwards (see ``cloudsim.couple`` and the cloud-top
    beam in ``render``): one synoptic ascent field, down-wind shear with height,
    soft stratiform flanks adjoining lower banks, and lower tops shaded by
    whatever cloud still stands over them.

    Lower bounds stay near ~6%–10% cloud fraction at ``amt = 0.15``.
    """
    amt = resolve_amount(rng, cloud_amount)
    sc = resolve_scale(rng, scale_factor)
    choice = recipe
    if choice is None:
        selector = np.random.Generator(rng.bit_generator.jumped())
        choice = MIXED_RECIPES[int(selector.integers(len(MIXED_RECIPES)))]
    if choice not in MIXED_RECIPES:
        raise ValueError(f"unknown mixed recipe {choice!r}; choose from {MIXED_RECIPES}")
    if choice in ("veil_cumulus", "cellular_cumulus"):
        return _scattered_composite(rng, illum, S, strength, amt, sc, choice)

    if choice == "haze_cumulus_cirrus":
        # 1. 轻霾 + 浓密淡积云 + 高空卷云
        hz = haze(rng, illum, S, 0.25 * strength, cloud_amount=amt, scale_factor=sc)
        cu = cumulus(rng, illum, S, 0.95 * strength, cloud_amount=amt, scale_factor=sc)
        cu[0] = dataclasses.replace(
            cu[0],
            coverage=0.04 + 0.25 * amt,
            tau=strength * (16.5 + 7.5 * amt),
            altitude_px=min(_altitude(rng, illum, S, 0.05, 0.09) * (sc ** 0.45), (MARGIN_FRAC - 0.04) * S / max(math.tan(math.radians(illum.sun_zenith_deg)), 0.15)),
        )
        ci = cirrus(rng, illum, S, 0.65 * strength, cloud_amount=amt, scale_factor=sc)
        ci[0] = dataclasses.replace(
            ci[0],
            coverage=0.10 + 0.52 * amt,
            tau=strength * (0.50 + 2.50 * (amt ** 1.35)),
            altitude_px=min(_altitude(rng, illum, S, 0.24, 0.34) * (sc ** 0.45), (MARGIN_FRAC - 0.04) * S / max(math.tan(math.radians(illum.sun_zenith_deg)), 0.15)),
        )
        layers = hz + cu + ci
    elif choice == "thin_cumulus":
        # 2. 中空半透明薄层云 + 低空浓密淡积云 (无底霾，高低双层水云叠置)
        cu = cumulus(rng, illum, S, 1.00 * strength, cloud_amount=amt, scale_factor=sc)
        cu[0] = dataclasses.replace(
            cu[0],
            coverage=0.045 + 0.25 * amt,
            tau=strength * (17.0 + 7.5 * amt),
            altitude_px=min(_altitude(rng, illum, S, 0.05, 0.09) * (sc ** 0.45), (MARGIN_FRAC - 0.04) * S / max(math.tan(math.radians(illum.sun_zenith_deg)), 0.15)),
        )
        th = thin(rng, illum, S, 0.70 * strength, cloud_amount=amt, scale_factor=sc)
        th[0] = dataclasses.replace(
            th[0],
            coverage=0.10 + 0.48 * amt,
            tau=strength * (0.55 + 3.50 * (amt ** 1.35)),
            altitude_px=min(_altitude(rng, illum, S, 0.14, 0.20) * (sc ** 0.45), (MARGIN_FRAC - 0.04) * S / max(math.tan(math.radians(illum.sun_zenith_deg)), 0.15)),
        )
        layers = cu + th
    elif choice == "haze_stratus_cirrus":
        # 3. 轻霾 + 成片层积云 + 高空冰晶卷云
        hz = haze(rng, illum, S, 0.22 * strength, cloud_amount=amt, scale_factor=sc)
        st = stratus(rng, illum, S, 0.95 * strength, cloud_amount=amt, scale_factor=sc)
        st[0] = dataclasses.replace(
            st[0],
            coverage=0.06 + 0.38 * amt,
            tau=strength * (16.5 + 6.5 * amt),
            altitude_px=min(_altitude(rng, illum, S, 0.05, 0.10) * (sc ** 0.45), (MARGIN_FRAC - 0.04) * S / max(math.tan(math.radians(illum.sun_zenith_deg)), 0.15)),
        )
        ci = cirrus(rng, illum, S, 0.60 * strength, cloud_amount=amt, scale_factor=sc)
        ci[0] = dataclasses.replace(
            ci[0],
            coverage=0.10 + 0.48 * amt,
            tau=strength * (0.50 + 2.30 * (amt ** 1.35)),
            altitude_px=min(_altitude(rng, illum, S, 0.24, 0.34) * (sc ** 0.45), (MARGIN_FRAC - 0.04) * S / max(math.tan(math.radians(illum.sun_zenith_deg)), 0.15)),
        )
        layers = hz + st + ci
    else:
        # 4. "wispy_thin_cirrus": 低空消散态半透明碎积云 + 中空薄云 + 高空卷云
        wi = wispy(rng, illum, S, 0.95 * strength, cloud_amount=amt, scale_factor=sc)
        wi[0] = dataclasses.replace(
            wi[0],
            coverage=0.05 + 0.27 * amt,
            tau=strength * (5.5 + 4.8 * amt),
            altitude_px=min(_altitude(rng, illum, S, 0.04, 0.09) * (sc ** 0.45), (MARGIN_FRAC - 0.04) * S / max(math.tan(math.radians(illum.sun_zenith_deg)), 0.15)),
        )
        th = thin(rng, illum, S, 0.60 * strength, cloud_amount=amt, scale_factor=sc)
        th[0] = dataclasses.replace(
            th[0],
            coverage=0.08 + 0.40 * amt,
            tau=strength * (0.55 + 2.70 * (amt ** 1.35)),
            altitude_px=min(_altitude(rng, illum, S, 0.13, 0.19) * (sc ** 0.45), (MARGIN_FRAC - 0.04) * S / max(math.tan(math.radians(illum.sun_zenith_deg)), 0.15)),
        )
        ci = cirrus(rng, illum, S, 0.60 * strength, cloud_amount=amt, scale_factor=sc)
        ci[0] = dataclasses.replace(
            ci[0],
            coverage=0.10 + 0.44 * amt,
            tau=strength * (0.50 + 2.20 * (amt ** 1.35)),
            altitude_px=min(_altitude(rng, illum, S, 0.24, 0.34) * (sc ** 0.45), (MARGIN_FRAC - 0.04) * S / max(math.tan(math.radians(illum.sun_zenith_deg)), 0.15)),
        )
        layers = wi + th + ci

    # Align layer orientations along a physically coherent veering wind profile
    # (surface/boundary-layer -> mid-level thin -> upper-level cirrus outflow).
    base_wind = next(
        (lyr.angle for lyr in layers if lyr.name in ("cumulus", "stratus", "wispy")),
        _u(rng, 0.0, math.pi),
    )
    veer_mid = _u(rng, 0.12, 0.30)
    veer_high = veer_mid + _u(rng, 0.10, 0.22)
    for lyr in layers:
        if lyr.name == "haze":
            lyr.angle = base_wind + _u(rng, -0.15, 0.15)
            lyr.anisotropy = max(lyr.anisotropy, 1.35)
        elif lyr.name == "thin":
            lyr.angle = base_wind + veer_mid
            lyr.anisotropy = 2.0
            lyr.texture_anisotropy = 1.6
        elif lyr.name == "cirrus":
            lyr.angle = base_wind + veer_high
        lyr.extra["cloud_amount"] = round(float(amt), 4)
        lyr.extra["scale_factor"] = round(float(sc), 4)
        lyr.extra["recipe"] = choice
    return layers


def super_all(rng, illum, S, strength=1.0, cloud_amount=None, scale_factor=None) -> list[LayerSpec]:
    """All 5 cloud/haze regimes simultaneously (compound multi-layer degradation)."""
    layers = haze(rng, illum, S, 0.75 * strength, cloud_amount=cloud_amount, scale_factor=scale_factor)
    st = stratus(rng, illum, S, 0.50 * strength, cloud_amount=cloud_amount, scale_factor=scale_factor)
    if cloud_amount is None:
        st[0].coverage = _u(rng, 0.42, 0.56)
    st[0].altitude_px = _altitude(rng, illum, S, 0.05, 0.11)
    cu = cumulus(rng, illum, S, 0.65 * strength, cloud_amount=cloud_amount, scale_factor=scale_factor)
    if cloud_amount is None:
        cu[0].coverage = _u(rng, 0.18, 0.28)
    cu[0].altitude_px = _altitude(rng, illum, S, 0.09, 0.16)
    th = thin(rng, illum, S, 0.65 * strength, cloud_amount=cloud_amount, scale_factor=scale_factor)
    th[0].altitude_px = _altitude(rng, illum, S, 0.15, 0.23)
    ci = cirrus(rng, illum, S, 0.75 * strength, cloud_amount=cloud_amount, scale_factor=scale_factor)
    ci[0].altitude_px = _altitude(rng, illum, S, 0.26, 0.38)
    return layers + st + cu + th + ci


def super_heavy(rng, illum, S, strength=1.0, cloud_amount=None, scale_factor=None) -> list[LayerSpec]:
    """Heavy 5-regime compound degradation."""
    layers = haze(rng, illum, S, 1.05 * strength, cloud_amount=cloud_amount, scale_factor=scale_factor)
    st = stratus(rng, illum, S, 0.75 * strength, cloud_amount=cloud_amount, scale_factor=scale_factor)
    if cloud_amount is None:
        st[0].coverage = _u(rng, 0.48, 0.64)
    st[0].altitude_px = _altitude(rng, illum, S, 0.05, 0.11)
    cu = cumulus(rng, illum, S, 0.85 * strength, cloud_amount=cloud_amount, scale_factor=scale_factor)
    if cloud_amount is None:
        cu[0].coverage = _u(rng, 0.22, 0.32)
    cu[0].altitude_px = _altitude(rng, illum, S, 0.09, 0.16)
    th = thin(rng, illum, S, 0.85 * strength, cloud_amount=cloud_amount, scale_factor=scale_factor)
    th[0].altitude_px = _altitude(rng, illum, S, 0.15, 0.23)
    ci = cirrus(rng, illum, S, 0.90 * strength, cloud_amount=cloud_amount, scale_factor=scale_factor)
    ci[0].altitude_px = _altitude(rng, illum, S, 0.26, 0.38)
    return layers + st + cu + th + ci


def super_extreme(rng, illum, S, strength=1.0, cloud_amount=None, scale_factor=None) -> list[LayerSpec]:
    """Extreme limit test: full-strength 5-regime stack."""
    layers = haze(rng, illum, S, 1.35 * strength, cloud_amount=cloud_amount, scale_factor=scale_factor)
    st = stratus(rng, illum, S, 1.00 * strength, cloud_amount=cloud_amount, scale_factor=scale_factor)
    if cloud_amount is None:
        st[0].coverage = _u(rng, 0.55, 0.72)
    st[0].altitude_px = _altitude(rng, illum, S, 0.05, 0.11)
    cu = cumulus(rng, illum, S, 1.00 * strength, cloud_amount=cloud_amount, scale_factor=scale_factor)
    if cloud_amount is None:
        cu[0].coverage = _u(rng, 0.25, 0.36)
    cu[0].altitude_px = _altitude(rng, illum, S, 0.09, 0.16)
    th = thin(rng, illum, S, 1.00 * strength, cloud_amount=cloud_amount, scale_factor=scale_factor)
    th[0].altitude_px = _altitude(rng, illum, S, 0.15, 0.23)
    ci = cirrus(rng, illum, S, 1.00 * strength, cloud_amount=cloud_amount, scale_factor=scale_factor)
    ci[0].altitude_px = _altitude(rng, illum, S, 0.26, 0.38)
    return layers + st + cu + th + ci


def haze_cumulus_cirrus(rng, illum, S, strength=1.0, cloud_amount=None, scale_factor=None) -> list[LayerSpec]:
    return mixed(rng, illum, S, strength, cloud_amount=cloud_amount, scale_factor=scale_factor, recipe="haze_cumulus_cirrus")


def thin_cumulus(rng, illum, S, strength=1.0, cloud_amount=None, scale_factor=None) -> list[LayerSpec]:
    return mixed(rng, illum, S, strength, cloud_amount=cloud_amount, scale_factor=scale_factor, recipe="thin_cumulus")


def haze_stratus_cirrus(rng, illum, S, strength=1.0, cloud_amount=None, scale_factor=None) -> list[LayerSpec]:
    return mixed(rng, illum, S, strength, cloud_amount=cloud_amount, scale_factor=scale_factor, recipe="haze_stratus_cirrus")


def wispy_thin_cirrus(rng, illum, S, strength=1.0, cloud_amount=None, scale_factor=None) -> list[LayerSpec]:
    return mixed(rng, illum, S, strength, cloud_amount=cloud_amount, scale_factor=scale_factor, recipe="wispy_thin_cirrus")


def veil_cumulus(rng, illum, S, strength=1.0, cloud_amount=None, scale_factor=None) -> list[LayerSpec]:
    return mixed(rng, illum, S, strength, cloud_amount=cloud_amount, scale_factor=scale_factor, recipe="veil_cumulus")


def cellular_cumulus(rng, illum, S, strength=1.0, cloud_amount=None, scale_factor=None) -> list[LayerSpec]:
    return mixed(rng, illum, S, strength, cloud_amount=cloud_amount, scale_factor=scale_factor, recipe="cellular_cumulus")


SUPER_TYPES = ("super_all", "super_heavy", "super_extreme")
PRESETS = {name: globals()[name] for name in (*CLOUD_TYPES, "mixed", *SUPER_TYPES)}
