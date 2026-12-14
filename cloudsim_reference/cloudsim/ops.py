"""Small tensor utilities: colour transfer functions, blur, warping."""
import math

import torch
import torch.nn.functional as F


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(1e-8) ** (1 / 2.4) - 0.055)


def soft_clip(x: torch.Tensor, knee: float = 0.8) -> torch.Tensor:
    """Sensor-like highlight roll-off: identity below ``knee``, asymptote at 1."""
    span = 1.0 - knee
    return torch.where(x < knee, x, knee + span * torch.tanh((x - knee) / span))


def _as4d(x: torch.Tensor):
    shape = x.shape
    return x.reshape(1, -1, shape[-2], shape[-1]), shape


def _separable_blur(x4: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    radius = min(radius, min(x4.shape[-2:]) - 1)
    t = torch.arange(-radius, radius + 1, device=x4.device, dtype=x4.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    c = x4.shape[1]
    x4 = F.pad(x4, (radius, radius, 0, 0), mode="reflect")
    x4 = F.conv2d(x4, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    x4 = F.pad(x4, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(x4, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian blur over the last two dims; large sigmas use a pyramid shortcut."""
    if sigma < 0.3:
        return x
    x4, shape = _as4d(x)
    h, w = shape[-2:]
    if sigma <= 16.0:
        out = _separable_blur(x4, sigma)
    else:
        factor = max(2, int(sigma // 8))
        small = F.avg_pool2d(x4, factor, ceil_mode=True)
        out = _separable_blur(small, sigma / factor)
        out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
    return out.reshape(shape)


def warp(x: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    """Sample ``x`` at (u + dx, v + dy); displacements are in pixels."""
    x4, shape = _as4d(x)
    h, w = shape[-2:]
    ys = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype)
    xs = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack((gx + dx * (2.0 / (w - 1)), gy + dy * (2.0 / (h - 1))), dim=-1)
    out = F.grid_sample(x4, grid[None], mode="bilinear", padding_mode="reflection", align_corners=True)
    return out.reshape(shape)


def crop(x: torch.Tensor, top: int, left: int, h: int, w: int) -> torch.Tensor:
    return x[..., top:top + h, left:left + w]
