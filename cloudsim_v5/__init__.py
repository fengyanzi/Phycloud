"""CloudSim v5. Standalone, metric cloud fields and supervised transfer."""
from dataclasses import asdict
import math
import numpy as np
import torch
from .config import CLOUD_TYPES, MIXED_RECIPES, Scene, profiles
from .weather import Weather
from .transport import display, linear, transfer, sigmas

__all__ = ["synthesize", "simulate", "iter_tiles", "Scene", "CLOUD_TYPES", "MIXED_RECIPES"]
__version__ = "8.5.0"


def _device(device):
    return ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device


def _slices(h, w, tile):
    for row in range(0, h, tile):
        for col in range(0, w, tile):
            yield slice(row, min(h, row + tile)), slice(col, min(w, col + tile))


def _check(clear):
    if (
        not isinstance(clear, np.ndarray)
        or clear.dtype != np.uint8
        or clear.ndim != 3
        or clear.shape[2] != 3
        or min(clear.shape[:2]) < 1
    ):
        raise ValueError("expected nonempty uint8 HWC RGB input")


def iter_tiles(clear, scene, cloud_type="mixed", recipe=None, device="auto", *, keys=None):
    """Yield (row slice, column slice, uint8 RGB, float32 maps) for bounded RAM.

    origin_m is the ground coordinate of the first pixel centre. x right, y down.
    Mono maps are HW, RGB maps HWC. All maps precede display encoding.
    """
    _check(clear)
    _, layers = profiles(scene, cloud_type, recipe)
    weather = Weather(scene, _device(device))
    if keys is not None:
        keys = tuple(keys)
    h, w = clear.shape[:2]
    pad = sum(math.ceil(3 * s) for s in sigmas(scene))
    # Limit the physical integration window even for coarse satellite pixels.
    tile = min(scene.tile, max(32, int(2600 / scene.gsd_m)))
    for rows, cols in _slices(h, w, tile):
        a, b = max(0, rows.start - pad), max(0, cols.start - pad)
        cut = np.ascontiguousarray(clear[a : rows.stop + pad, b : cols.stop + pad])
        with torch.no_grad():
            x = torch.tensor(cut, device=weather.device, dtype=torch.float32).permute(2, 0, 1) / 255.0
            left = scene.origin_m[0] + scene.gsd_m * b
            top = scene.origin_m[1] + scene.gsd_m * a
            labels = transfer(linear(x), weather, layers, left, top)
            rr, cc = slice(rows.start - a, rows.stop - a), slice(cols.start - b, cols.stop - b)
            img = display(labels["radiance"][:, rr, cc]).permute(1, 2, 0)
            img = (img * 255.0).round().byte().cpu().numpy()
            aux = {}
            for k in labels if keys is None else keys:
                v = labels[k][..., rr, cc]
                aux[k] = (v if v.ndim == 2 else v.permute(1, 2, 0)).contiguous().cpu().numpy()
            del labels, x
        yield rows, cols, img, aux


def metadata(scene, cloud_type, recipe):
    resolved, layers = profiles(scene, cloud_type, recipe)
    return {
        "version": __version__,
        "cloud_type": cloud_type,
        "recipe": resolved,
        "scene": asdict(scene),
        "layers": [asdict(p) for p in layers],
        "view": "nadir",
        "wavelengths_nm": [645, 555, 470],
        "units": "tau at 550 nm, RGB linear [relative], distances m, shadows fractional",
        "transport": "3D direct beam + two-stream diffuse closure",
    }


def simulate(clear, scene, cloud_type="mixed", recipe=None, device="auto", *, keys=None):
    """Assemble a scene in memory. Prefer iter_tiles for large full-label datasets."""
    _check(clear)
    meta = metadata(scene, cloud_type, recipe)
    h, w = clear.shape[:2]
    image = np.empty_like(clear)
    aux = {}
    for r, c, rgb, maps in iter_tiles(clear, scene, cloud_type, recipe, device, keys=keys):
        image[r, c] = rgb
        for name, field in maps.items():
            if name not in aux:
                aux[name] = np.empty((h, w) + field.shape[2:], dtype=np.float32)
            aux[name][r, c] = field
    meta["stats"] = {}
    for key in ("opacity", "shadow", "tau", "valid"):
        if key in aux:
            meta["stats"]["mean_" + key] = float(aux[key].mean(dtype=np.float64))
    return image, aux, meta


def synthesize(
    clear,
    cloud_type="mixed",
    seed=2035,
    strength=1.0,
    device="auto",
    cloud_amount=0.5,
    scale_factor=1.0,
    recipe=None,
    *,
    keys=None,
    **kwargs,
):
    """Convenience API. cloud_amount is moisture forcing, scale_factor scales cell pitch."""
    amount = {"low": 0.15, "medium": 0.5, "high": 0.85}.get(cloud_amount, cloud_amount)
    scale = {"small": 0.55, "medium": 1.0, "large": 2.0}.get(scale_factor, scale_factor)
    scene = Scene(
        seed=seed, cloud_amount=float(amount), scale_factor=float(scale), strength=strength, **kwargs
    )
    return simulate(clear, scene, cloud_type, recipe, device, keys=keys)
