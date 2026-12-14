"""Physically motivated cloud / haze synthesis for optical remote-sensing images."""
import numpy as np
import torch

from .couple import begin_mixed_coupling, finish_mixed_coupling, mixed_shape_bias
from .fields import LayerSpec, layer_fields
from .presets import (
    AMOUNT_TIERS,
    BASE_CLOUD_TYPES,
    CLOUD_TYPES,
    MARGIN_FRAC,
    MIXED_RECIPES,
    PRESETS,
    SCALE_TIERS,
    resolve_amount,
    resolve_scale,
    sample_illumination,
)
from .render import Illumination, render

__all__ = [
    "AMOUNT_TIERS",
    "BASE_CLOUD_TYPES",
    "CLOUD_TYPES",
    "Illumination",
    "LayerSpec",
    "MIXED_RECIPES",
    "SCALE_TIERS",
    "render",
    "synthesize",
]


@torch.no_grad()
def synthesize(
    clear: np.ndarray,
    cloud_type: str = "mixed",
    seed: int = 0,
    strength: float = 1.0,
    noise_dn: float | None = None,
    device: str = "cuda",
    cloud_amount: float | str | None = None,
    scale_factor: float | str | None = None,
    recipe: str | None = None,
    street_shading: float | None = None,
    edge_humidity: float | None = None,
    outflow_cells: tuple[float, float] | None = None,
) -> tuple[np.ndarray, dict, dict]:
    """Add a random cloud scene of ``cloud_type`` to an RGB uint8 image.

    Args:
        clear: RGB uint8 image of shape (H, W, 3).
        cloud_type: One of the 15 presets in ``CLOUD_TYPES`` (or legacy ``"mixed"``).
        seed: Random seed for reproducible synthesis.
        strength: Global optical depth multiplier.
        noise_dn: Sensor shot/read noise amplitude in DN [0, 255].
        device: PyTorch device (``"cuda"`` or ``"cpu"``).
        cloud_amount: Continuous float in ``[0, 1]`` or tier ``"low" | "medium" | "high"``
            controlling cloud cover and thickness from sparse to dense.
        scale_factor: Continuous float (``0.30..3.00``) or tier ``"small" | "medium" | "large"``
            controlling spatial cloud size for different ground resolutions (GSD).
        recipe: Optional recipe name in ``MIXED_RECIPES`` when ``cloud_type == "mixed"``.
        street_shading: For streets, cloud-top directional contrast from 0 (flat)
            to 1 (full relief). The preset default is 0.85.
        edge_humidity: Moisture control (0..1, default 0.55), not measured RH.
            Only for explicit veil_cumulus or cellular_cumulus recipes.
        outflow_cells: Relative drift of detached liquid (right, down) over its
            lifetime, in cell lengths, norm <= 1.5. Same recipes as edge_humidity.

    Returns the cloudy uint8 RGB image, auxiliary float maps (``opacity``,
    ``shadow``, ``tau``) and a JSON-serialisable record of all parameters.
    """
    if cloud_type not in PRESETS:
        raise ValueError(f"unknown cloud_type {cloud_type!r}; choose from {CLOUD_TYPES}")
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)

    h, w = clear.shape[:2]
    size = min(h, w)
    margin = int(np.ceil(MARGIN_FRAC * size))
    canvas = (h + 2 * margin, w + 2 * margin)

    illum = sample_illumination(rng)
    is_mixed = (cloud_type == "mixed") or (cloud_type in MIXED_RECIPES)
    active_recipe = cloud_type if cloud_type in MIXED_RECIPES else recipe
    kwargs = dict(cloud_amount=cloud_amount, scale_factor=scale_factor)
    if cloud_type == "mixed" and recipe is not None:
        kwargs["recipe"] = recipe
    specs = PRESETS[cloud_type](rng, illum, size, strength, **kwargs)
    if edge_humidity is not None or outflow_cells is not None:
        if active_recipe not in ("veil_cumulus", "cellular_cumulus"):
            raise ValueError("edge controls require veil_cumulus or cellular_cumulus")
        head = next(spec for spec in specs if spec.name == "scattered_heads")
        if edge_humidity is not None:
            if not 0.0 <= edge_humidity <= 1.0:
                raise ValueError("edge_humidity must be between 0 and 1")
            head.extra["edge_humidity"] = float(edge_humidity)
        if outflow_cells is not None:
            offset = np.asarray(outflow_cells, dtype=float)
            if offset.shape != (2,) or not np.isfinite(offset).all() or np.linalg.norm(offset) > 1.5:
                raise ValueError("outflow_cells must be a finite (right, down) vector of length <= 1.5")
            head.extra["outflow_cells"] = offset.tolist()
    if cloud_type == "streets" and street_shading is not None:
        if not 0.0 <= street_shading <= 1.0:
            raise ValueError("street_shading must be between 0 and 1")
        specs[0].relief_contrast = float(street_shading)
    if noise_dn is None:
        noise_dn = float(rng.uniform(0.5, 1.5))
    coupling = None
    if is_mixed:
        coupling = begin_mixed_coupling(specs, canvas, seed, device)
    layers = []
    viewport = (slice(margin, margin + h), slice(margin, margin + w))
    for index, spec in enumerate(specs):
        bias = None if coupling is None else mixed_shape_bias(coupling, index, spec, layers)
        layers.append((spec, layer_fields(spec, canvas, gen, device, bias=bias, viewport=viewport)))
    if coupling is not None:
        finish_mixed_coupling(layers, coupling, illum.mu0)

    image = torch.from_numpy(np.array(clear, copy=True)).to(device).permute(2, 0, 1).float() / 255.0
    out = render(image, layers, illum, margin, noise_dn, gen)

    cloudy = (out["cloudy"].permute(1, 2, 0) * 255.0).round().byte().cpu().numpy()
    aux = {k: out[k].float().cpu().numpy() for k in ("opacity", "shadow", "tau")}
    first_extra = specs[0].extra if specs else {}
    meta = {
        "cloud_type": cloud_type,
        "seed": seed,
        "strength": strength,
        "cloud_amount": first_extra.get("cloud_amount", cloud_amount),
        "scale_factor": first_extra.get("scale_factor", scale_factor),
        "noise_dn": noise_dn,
        "illumination": illum.to_dict(),
        "layers": [s.to_dict() for s in specs],
        "stats": {
            "mean_opacity": float(aux["opacity"].mean()),
            "cloud_fraction": float((aux["tau"] > 0.5).mean()),
            "shadow_fraction": float((aux["shadow"] > 0.2).mean()),
        },
    }
    if "recipe" in first_extra:
        meta["recipe"] = first_extra["recipe"]
    return cloudy, aux, meta
