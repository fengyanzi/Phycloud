"""Synoptic and column coupling for mixed multi-layer scenes.

Independent draws put each layer in its own random place. A mixed scene is one
weather system, so the layers have to share a circulation:

* One smooth ascent field biases every cloud shape before the coverage
  threshold. Low-coverage convective clouds take the cores; a higher-coverage
  deck spreads onto the shoulders; clear corridors line up.
* The bias for a higher layer is shifted along the prevailing wind by
  a fraction of the altitude gap, so ice outflow sits downstream of the towers
  instead of directly on top of them.
* Thin cloud spreads around the displaced flanks of low banks. High ice
  follows the shared moist sector and keeps its own fibrous structure.
* Boundary-layer haze only thickens gently in the same moist sector. It is not
  punched into cloud-shaped holes.

Shading of a lower cloud top by the direct beam of the layers above is applied
later, in ``render``.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .noise import powerlaw_noise
from .ops import gaussian_blur

# How strongly the shared ascent field pulls each morphology. Convective bases
# already contain the puffs, so the bias stays moderate. Cirrus identity lives
# in the fibre texture, so its large-scale mask can follow the (sheared) ascent.
_ASCENT_WEIGHT = {
    "cumulus": 0.72,
    "wispy": 0.68,
    "floccus": 0.66,
    "stratus": 0.62,
    "thin": 0.70,
    "cirrus": 1.25,
}

# Horizontal displacement per pixel of altitude gap (down-wind outflow).
_SHEAR_PER_ALT = 0.28


def begin_mixed_coupling(specs, shape, seed: int, device) -> dict:
    """Build the shared ascent field and a per-layer shape bias.

    The ascent field uses its own generator (``seed + 104729``) so it does not
    consume the noise stream that draws each layer's internal texture.
    """
    clouds = [spec for spec in specs if spec.kind == "cloud"]
    if len(clouds) < 2:
        return {"biases": [None] * len(specs), "moist": None}

    wind = _wind_angle(clouds)
    gen = torch.Generator(device=device).manual_seed(int(seed) + 104729)
    span = float(min(shape))
    ascent = powerlaw_noise(shape, 3.45, 0.48 * span, 1.35, wind, gen, device)
    ascent = gaussian_blur(ascent, max(6.0, 0.018 * span))
    ascent = (ascent - ascent.mean()) / ascent.std().clamp_min(1e-6)

    anchor = min(spec.altitude_px for spec in clouds)
    biases = []
    for spec in specs:
        if spec.kind != "cloud":
            biases.append(0.72 * ascent if spec.kind == "haze" else None)
            continue
        dz = max(0.0, float(spec.altitude_px) - anchor)
        dist = _SHEAR_PER_ALT * dz
        dx = dist * math.cos(wind)
        dy = dist * math.sin(wind)
        shifted = _shift(ascent, dx, dy)
        if dz > 8.0:
            shifted = gaussian_blur(shifted, min(48.0, 0.05 * dz))
            shifted = (shifted - shifted.mean()) / shifted.std().clamp_min(1e-6)
        weight = _ASCENT_WEIGHT.get(spec.name, 0.65)
        biases.append(weight * shifted)
        spec.extra["coupling"] = "synoptic-ascent"
        spec.extra["shear_angle_deg"] = round(math.degrees(wind) % 360.0, 2)
        spec.extra["shear_px"] = round(dist, 1)

    moist = torch.sigmoid(1.35 * ascent)
    moist = gaussian_blur(moist, max(8.0, 0.045 * span))
    return {"biases": biases, "moist": moist, "wind": wind}


def mixed_shape_bias(state, index, spec, layers):
    """Keep the ice veil over the broad weather system as it shifts downwind."""
    bias = state["biases"][index]
    if spec.name == "scattered_heads" and bias is not None:
        for lower, fields in layers:
            if lower.name == "cellular_bank":
                # Anchor bright cumulus clusters STRICTLY to the dense consolidated end (`dense_zone`)
                # of the large cellular sheet—never scattering specks into the dissipating zone or clear sky!
                bank_macro = gaussian_blur(fields["tau"] / max(lower.tau, 1e-6), max(2.0, 0.50 * lower.cell_scale))
                bank_macro = (bank_macro / 0.85).clamp(0.0, 1.4)
                puff_tops = fields["cells"] if "cells" in fields else 0.0
                dense_zone = fields.get("dense_zone")
                if dense_zone is not None:
                    return 0.30 * bias + 1.25 * dense_zone + 0.55 * bank_macro + 0.28 * puff_tops
                dry_suppress = 0.85 * (1.0 - (bank_macro / 0.30).clamp(0.0, 1.0))
                return 0.55 * bias + 0.65 * bank_macro + 0.30 * puff_tops - dry_suppress
            if lower.name == "flow_veil":
                # Embed soft cumulus puffs harmoniously inside and along the continuous veil sheet
                veil = gaussian_blur(fields["tau"] / max(lower.tau, 1e-6), max(2.0, 0.50 * lower.cell_scale))
                veil = (veil / 0.65).clamp(0.0, 1.0)
                return 0.80 * bias + 0.52 * veil
    if spec.name != "cirrus" or bias is None:
        return bias
    for lower, fields in layers:
        if lower.name not in ("cumulus", "wispy", "stratus"):
            continue
        column = 1.0 - torch.exp(-fields["tau"] / max(0.35 * lower.tau, 1e-3))
        # At ice-cloud height only the mesoscale system location matters;
        # use a broad footprint so cirrus flows across the whole system smoothly.
        footprint = gaussian_blur(column, max(4.0, 0.48 * lower.cell_scale))
        dist = _SHEAR_PER_ALT * (spec.altitude_px - lower.altitude_px)
        wind = state["wind"]
        footprint = _shift(footprint, dist * math.cos(wind), dist * math.sin(wind))
        return bias + 0.85 * (footprint - footprint.mean())
    return bias


def _drifting_condensate(released, deficit, dx, dy, cell):
    """Integrate surviving parcel ages on a mixing grid; no wraparound inflow."""
    factor = max(1, int(cell / 36))
    size = tuple(math.ceil(length / factor) for length in released.shape)
    parcel = F.interpolate(released[None, None], size=size, mode="area")
    steps = max(6, math.ceil(20 * math.hypot(dx, dy) / cell))
    survival = torch.exp((-2.2 / steps) * F.interpolate(deficit[None, None], size=size, mode="area"))
    height, width = released.shape
    grid = None
    if dx or dy:
        transform = released.new_tensor([[[1, 0, -2 * dx / (steps * width)], [0, 1, -2 * dy / (steps * height)]]])
        grid = F.affine_grid(transform, parcel.shape, align_corners=False)
    total = torch.zeros_like(parcel)
    spread = 0.055 * cell / (factor * math.sqrt(steps))
    for _ in range(steps):
        if grid is not None:
            parcel = F.grid_sample(parcel, grid, padding_mode="zeros", align_corners=False)
        parcel = gaussian_blur(parcel, spread) * survival
        total += parcel / steps
    return F.interpolate(total, size=released.shape, mode="bilinear", align_corners=False)[0, 0]


def _evolve_scattered_edges(spec, fields, clouds, state):
    """Closure for attached condensation, mixing loss and detrained liquid in column-depth units."""
    humidity_setting = spec.extra.setdefault("edge_humidity", 0.55)
    wind = state["wind"]
    offset = spec.extra.setdefault("outflow_cells", [0.65 * math.cos(wind), 0.65 * math.sin(wind)])
    spec.extra["coupling"] = "ascent-condensation-detrainment"
    if spec.tau <= 0:
        return
    tau = fields["tau"]
    rise = fields["updraft"]
    cell = max(3.0, spec.cell_scale)
    local = torch.sigmoid(fields["cells"])
    moist = 0.69 * state["moist"] + 0.31 * local
    bank = next(((layer, data) for layer, data in clouds if layer.name == "cellular_bank"), None)
    if bank is not None:
        lower, deck = bank
        supply = gaussian_blur(deck["tau"] / max(lower.tau, 1e-6), 0.28 * cell).clamp(0.0, 1.0)
        moist = 0.75 * moist + 0.25 * supply
    humidity = (moist + humidity_setting - 0.5).clamp(0.0, 1.0)
    dense = ((tau / spec.tau - 0.25) / 0.37).clamp(0.0, 1.0)
    edge = 1.0 - dense.square() * (3.0 - 2.0 * dense)
    parent = -torch.expm1(-tau / (0.23 * spec.tau))
    edge = edge * (1.0 - 0.70 * rise * parent)
    # Tight entrainment collar (`0.025 * cell` instead of wide `0.12 * cell` airbrush halo!)
    root = gaussian_blur(parent * (0.25 + 0.75 * rise), max(0.8, 0.025 * cell))
    growth = root * rise * humidity * edge
    attached = 0.22 * spec.tau * growth * (0.40 + 0.60 * local)
    if bank is not None:
        lifted = 0.06 * growth * deck["tau"]
        deck["tau"] = (deck["tau"] - lifted).clamp_min(0.0)
        attached = attached + lifted

    grad_y, grad_x = torch.gradient(gaussian_blur(parent, max(0.8, 0.045 * cell)))
    exiting = torch.sigmoid(-0.90 * cell * (grad_x * offset[0] + grad_y * offset[1]))
    is_veil = spec.extra.get("parent_recipe") == "veil_cumulus"
    erosion = 0.20 if is_veil else 0.24
    released = erosion * tau * edge * (0.20 + 0.45 * (1.0 - rise)) * (0.22 + 0.78 * exiting)
    deficit = (1.0 - humidity) * (1.35 - 0.55 * local)
    retained = (tau - released) * torch.exp((-0.34 if is_veil else -0.40) * deficit * (1.0 - rise) * edge)
    tail = _drifting_condensate(released, deficit, 0.55 * cell * offset[0], 0.55 * cell * offset[1], cell)
    tail_w = 0.22 if is_veil else 0.24
    smooth_end = max(0.35, min(0.70, 0.003 * cell))
    fields["tau"] = gaussian_blur(retained + 0.38 * attached + tail_w * edge * tail, smooth_end)


def _anvil_outflow(low_spec, low_fields, up_spec, wind: float) -> torch.Tensor:
    """Stretch active convective turrets downwind into sheared outflow filaments."""
    rel = (low_fields["tau"] / max(low_spec.tau, 1e-3)).clamp(0.0, 1.0)
    cells = low_fields.get("cells")
    if cells is not None:
        turrets = rel * (0.45 + 0.55 * torch.sigmoid(1.5 * cells))
    else:
        turrets = rel
    dz = max(1.0, float(up_spec.altitude_px) - float(low_spec.altitude_px))
    dist = _SHEAR_PER_ALT * dz
    dx_step = 0.25 * dist * math.cos(wind)
    dy_step = 0.25 * dist * math.sin(wind)
    cell = max(4.0, float(low_spec.cell_scale) or 48.0)
    stream = torch.zeros_like(turrets)
    parcel = gaussian_blur(turrets, max(1.5, 0.045 * cell))
    for step in range(1, 5):
        parcel = _shift(parcel, dx_step, dy_step)
        parcel = gaussian_blur(parcel, max(1.5, 0.035 * cell))
        stream = stream + (0.40 * (0.72 ** (step - 1))) * parcel
    return stream.clamp(0.0, 1.0)


def finish_mixed_coupling(layers, state: dict, mu0: float = 0.8) -> None:
    """Spread a translucent transition across lower banks and the middle deck."""
    if state.get("moist") is None:
        return

    clouds = [(spec, fields) for spec, fields in layers if spec.kind == "cloud"]
    for lower, low_fields in clouds:
        if lower.name == "scattered_heads":
            _evolve_scattered_edges(lower, low_fields, clouds, state)
            continue
        if lower.name not in ("cumulus", "wispy", "stratus", "floccus"):
            continue
        wind = state["wind"]
        for upper, up_fields in clouds:
            if upper.altitude_px <= lower.altitude_px:
                continue
            if upper.name == "thin":
                # Bridge mid-level thin cloud across the convective system using
                # sheared outflow filaments modulated by thin's own wispy texture.
                outflow = _anvil_outflow(lower, low_fields, upper, wind)
                upper_tau = up_fields["tau"]
                tex_mask = 1.0 - torch.exp(-2.5 * upper_tau / max(upper.tau, 1e-3))
                bridge = upper.tau * 0.28 * outflow * (0.20 + 0.80 * tex_mask)
                up_fields["tau"] = upper_tau + bridge
            elif upper.name == "cirrus":
                # Upper ice outflow inherits fine wind-sheared filaments from active
                # convective turrets below, modulated by cirrus's own fibre texture.
                outflow = _anvil_outflow(lower, low_fields, upper, upper.angle)
                upper_tau = up_fields["tau"]
                fibre_mask = 1.0 - torch.exp(-2.2 * upper_tau / max(upper.tau, 1e-3))
                up_fields["tau"] = upper_tau * (1.0 + 0.22 * outflow) + upper.tau * 0.16 * outflow * fibre_mask

    moist = state.get("moist")
    factor = 0.84 + 0.32 * moist
    factor = factor / factor.mean().clamp_min(1e-6)
    for spec, fields in layers:
        if spec.kind != "haze":
            continue
        fields["tau"] = fields["tau"] * factor
        spec.extra["coupling"] = "synoptic-moisture"


def _wind_angle(clouds) -> float:
    """Outflow direction. Cirrus fibres already follow the wind, so use that angle."""
    for name in ("cirrus", "thin", "stratus", "cumulus", "wispy", "floccus", "flow_veil", "cellular_bank"):
        for spec in clouds:
            if spec.name == name:
                return float(spec.angle)
    return 0.0


def _shift(field: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
    return torch.roll(field, shifts=(int(round(dy)), int(round(dx))), dims=(0, 1))
