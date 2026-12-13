"""Fourier-filtered random fields with cloud-like scaling statistics.

Cloud optical depth (and its logarithm) shows a 1-D power spectrum close to
``k^-5/3`` between the pixel scale and an outer "integral" scale where the
spectrum flattens (Cahalan et al. 1994; Davis et al. 1996; 3DCLOUD, Szczap
et al. 2014). A 2-D field with that 1-D slope is obtained by filtering white
noise with amplitude ``k^-(slope+1)/2``.
"""
import math

import torch


def powerlaw_noise(
    shape,
    slope: float = 5.0 / 3.0,
    outer_scale: float | None = None,
    anisotropy: float = 1.0,
    angle: float = 0.0,
    generator: torch.Generator | None = None,
    device="cpu",
) -> torch.Tensor:
    """Zero-mean, unit-variance Gaussian random field of size ``shape``.

    Args:
        slope: 1-D spectral slope; larger values give smoother fields.
        outer_scale: wavelength (px) above which the spectrum flattens.
        anisotropy: >1 elongates structures along ``angle`` (radians).
    """
    h, w = shape
    white = torch.randn(h, w, generator=generator, device=device)
    spec = torch.fft.rfft2(white)
    fy = torch.fft.fftfreq(h, device=device).view(-1, 1)
    fx = torch.fft.rfftfreq(w, device=device).view(1, -1)
    c, s = math.cos(angle), math.sin(angle)
    along = fx * c + fy * s
    across = -fx * s + fy * c
    k2 = (along * anisotropy) ** 2 + across ** 2
    k0 = 0.0 if not outer_scale else 1.0 / outer_scale
    amp = (k2 + k0 ** 2).clamp_min(1e-12) ** (-(slope + 1.0) / 4.0)
    amp[0, 0] = 0.0
    field = torch.fft.irfft2(spec * amp, s=(h, w))
    field = field - field.mean()
    return field / field.std().clamp_min(1e-8)
