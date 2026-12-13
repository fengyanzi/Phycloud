"""Training terms and independent numerical checks for v5 label tiles."""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .config import profiles
from .weather import Weather
from .transport import refine

TRAIN_KEYS = (
    "tau",
    "tau_sun",
    "t_up",
    "t_down",
    "t_detail",
    "irradiance",
    "path",
    "adjacency",
    "radiance",
    "valid",
)


def load_targets(path, device="cpu"):
    """Load one NPZ tile as a batch of 1, CHW, in float32, ready for losses."""
    with np.load(Path(path), allow_pickle=False) as f:
        result = {}
        for key in TRAIN_KEYS:
            x = torch.as_tensor(f[key], dtype=torch.float32, device=device)
            result[key] = (x[None] if x.ndim == 2 else x.permute(2, 0, 1))[None]
    return result


def compose(clear_linear, maps):
    return clear_linear * maps["t_detail"] * maps["irradiance"] + maps["adjacency"] + maps["path"]


def load_rays(path, device="cpu"):
    """Load independent anchor data. Stack the returned dictionaries along B."""
    with np.load(Path(path), allow_pickle=False) as f:
        return {
            k: torch.as_tensor(
                f[k], device=device, dtype=torch.long if k in ("row", "col") else torch.float32
            )[None]
            for k in f.files
        }


def transport_loss(
    pred, target, clear_linear, *, reference=None, weight=0.5, rays=None, ray_weight=0.25
):
    """Supervise selected physical heads, optionally with aligned external targets.

    Inputs are BCHW, with physically bounded predictions, clear_linear in [0,1].
    Missing quantities come from detached labels for a partial-head model.
    An independent reference overrides only its supplied quantities.
    """
    labels = {**target, **(reference or {})}
    names = set(TRAIN_KEYS) - {"valid", "radiance"}
    if not pred or not set(pred).issubset(names):
        raise ValueError(f"predict one or more physical maps from {sorted(names)}")
    terms = {}
    for key, x in pred.items():
        y = labels[key].detach()
        if x.shape != y.shape:
            raise ValueError(f"{key} shape {x.shape} differs from target {y.shape}")
        if key in ("tau", "tau_sun"):
            # log1p reduces the leverage of opaque cloud cores.
            terms[key] = F.l1_loss(torch.log1p(x.clamp_min(0)), torch.log1p(y)) + F.relu(-x).mean()
        else:
            terms[key] = F.l1_loss(x, y)
    if clear_linear.shape != labels["radiance"].shape:
        raise ValueError("clear_linear must match the radiance tile")
    # Use the *unclipped* model radiance. The valid mask is for losses against
    # displayed images, which cannot represent the full dynamic range.
    maps = {k: v.detach() for k, v in labels.items()}
    rgb = compose(clear_linear, {**maps, **pred})
    terms["closure"] = F.l1_loss(rgb, maps["radiance"])
    loss = sum(terms[k] for k in pred) / len(pred) + weight * terms["closure"]
    if rays is not None:
        direct = sorted(set(pred) & {"tau", "tau_sun", "t_up", "t_down"})
        if not direct:
            raise ValueError(
                "ray supervision requires a predicted optical depth or direct transmission"
            )
        batch = torch.arange(clear_linear.shape[0], device=clear_linear.device)[:, None]
        if rays["row"].shape[0] != len(batch):
            raise ValueError("one set of ray coordinates is required per tile")
        anchors = []
        for k in direct:
            estimate = pred[k].permute(0, 2, 3, 1)[batch, rays["row"], rays["col"]]
            expected = rays[k].detach()
            if k in ("tau", "tau_sun"):
                estimate = torch.log1p(estimate.squeeze(-1).clamp_min(0))
                expected = torch.log1p(expected)
            anchors.append(F.l1_loss(estimate, expected))
        terms["rays"] = torch.stack(anchors).mean()
        loss = loss + ray_weight * terms["rays"]
    return loss, terms


def check_tile(clear, cloudy, maps):
    """Independent NumPy reconstruction and label-domain checks before saving."""
    for name, data in maps.items():
        if not np.isfinite(data).all() or data.min() < -2e-5:
            raise ValueError(f"invalid values in {name}")
        if name in ("t_up", "t_down", "t_detail", "irradiance", "shadow", "opacity", "valid"):
            if data.max() > 1.00002:
                raise ValueError(f"{name} exceeds 1")
    if "tau_cloud" in maps:
        total = maps["tau_cloud"] + maps["tau_fog"] + maps["tau_haze"]
        if not np.allclose(total, maps["tau"], atol=2e-5):
            raise ValueError("optical depth partition failed")
    x = clear.astype(np.float32) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    y = compose(lin, maps)
    residual = float(np.max(np.abs(y - maps["radiance"])))
    enc = np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.maximum(y, 0.0) ** (1 / 2.4) - 0.055)
    dn = int(np.abs(np.rint(255 * enc.clip(0, 1)) - cloudy).max())
    if residual > 1e-5 or dn > 1:
        raise ValueError(f"radiance closure failed, linear {residual}, DN {dn}")
    return {"linear_max": residual, "dn_max": dn}


def reference_tau(v, x, y, slope):
    """Independent FP64 quadrature on the same physical extinction mesh.

    Split a ray at every horizontal voxel crossing and every z boundary.
    Bilinear beta restricted to a straight line is quadratic within each
    segment, so two-point Gauss-Legendre is exact for the discrete medium.
    """
    beta = v.beta.detach().cpu().numpy()
    sx, sy = slope
    a, b = v.profile.base, v.profile.base + v.profile.depth

    def integrate(x0, y0):
        edges = [np.linspace(a, b, len(beta) + 1)]
        for start, delta, base in ((x0, sx, v.left), (y0, sy, v.top)):
            if abs(delta) < 1e-12:
                continue
            ends = (start + np.array([a, b]) * delta - base) / v.ds
            line = np.arange(np.ceil(ends.min()), np.floor(ends.max()) + 1)
            edges.append((line * v.ds + base - start) / delta)
        z = np.unique(np.concatenate(edges).clip(a, b))
        half = np.diff(z) * 0.5
        mid = (z[:-1] + z[1:]) * 0.5

        def at(t):
            i = np.clip(((t - a) / v.dz).astype(int), 0, len(beta) - 1)
            u = (x0 + sx * t - v.left) / v.ds
            w = (y0 + sy * t - v.top) / v.ds
            j, k = np.floor(w).astype(int), np.floor(u).astype(int)
            if (
                j.min() < 0
                or k.min() < 0
                or j.max() + 1 >= beta.shape[1]
                or k.max() + 1 >= beta.shape[2]
            ):
                raise ValueError("reference ray left the mesh")
            fy, fx = w - j, u - k
            return (1 - fy) * ((1 - fx) * beta[i, j, k] + fx * beta[i, j, k + 1]) + fy * (
                (1 - fx) * beta[i, j + 1, k] + fx * beta[i, j + 1, k + 1]
            )

        d = half / np.sqrt(3.0)
        return np.sum(half * (at(mid - d) + at(mid + d))) * np.sqrt(1 + sx * sx + sy * sy)

    return np.array([integrate(float(xi), float(yi)) for xi, yi in zip(x, y)])


@torch.no_grad()
def audit_rays(scene, kind, recipe, rows, cols, maps, device, count=32):
    """Sparse direct-transmission references. Pixel coordinates are tile local."""
    _, layers = profiles(scene, kind, recipe)
    weather = Weather(scene, device)
    rng = np.random.default_rng([scene.seed, rows.start, cols.start])
    h, w = maps["tau"].shape
    idx = rng.choice(h * w, size=min(h * w, count), replace=False)
    rr, cc = np.unravel_index(idx, (h, w))
    x = scene.origin_m[0] + (cc + cols.start) * scene.gsd_m
    y = scene.origin_m[1] + (rr + rows.start) * scene.gsd_m
    anchors = {"row": rr, "col": cc}
    stats = {}
    for key, tname, slope in (("tau", "t_up", (0.0, 0.0)), ("tau_sun", "t_down", scene.slope)):
        tau = np.zeros(len(idx))
        spectral = np.zeros((len(idx), 3))
        for p in layers:
            bounds = []
            for coords, delta in zip((x, y), slope):
                dz = np.array([p.base, p.base + p.depth]) * delta
                bounds.extend((coords.min() + dz.min() - 1, coords.max() + dz.max() + 1))
            v = refine(weather, p, (bounds[0], bounds[2], bounds[1], bounds[3]))
            col = reference_tau(v, x, y, slope)
            tau += col
            spectral += col[:, None] * (np.array([645.0, 555.0, 470.0]) / 550.0) ** (-p.angstrom)
        anchors[key], anchors[tname] = tau, np.exp(-spectral)
        for name in (key, tname):
            err = np.abs(maps[name][rr, cc] - anchors[name])
            stats[name + "_mae"] = float(err.mean())
            stats[name + "_max"] = float(err.max())
    return anchors, stats
