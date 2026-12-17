"""Build an offline 3D multi-type cloud volume viewer from CloudSim v5/v7."""
from __future__ import annotations
import argparse
import base64
import gzip
import io
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from cloudsim_v5 import Scene, CLOUD_TYPES, MIXED_RECIPES
from cloudsim_v5.config import (
    CONVECTIVE_KINDS,
    GROUND_FOG_KINDS,
    GROUND_KINDS,
    ICE_KINDS,
    PROFILES,
    STRATOCUMULUS_KINDS,
    TYPE_LABELS,
    WAVE_KINDS,
    profiles,
)
from cloudsim_v5.weather import Weather, volume
from .ref_morph import (
    REF_MORPH_KINDS,
    THIN_MIST_KINDS,
    _convective_or_stratus_2d,
    apply_mixed_outflow_2d,
    build_mixed_coupling_2d,
    build_ref_3d_layer,
    extrude_2d_to_3d_layer,
)

ROOT = Path(__file__).resolve().parent
NX, NY, NZ = 768, 576, 64
DS, BASE, DEPTH = 16.0, 480.0, 640.0
LX, LY, DZ = NX * DS, NY * DS, DEPTH / NZ
SPACING = 2304.0
SCALE = 0.22

FRACTUS_KINDS = (
    STRATOCUMULUS_KINDS
    | WAVE_KINDS
    | frozenset(("cumulus", "streets", "cellular", "open_cell", "congestus", "altocumulus", "floccus"))
) - frozenset(("stratocumulus_lenticularis", "lee_waves"))


class RollWeather(Weather):
    """Decoupled boundary-layer roll forcing with along-wind convective intermittency.

    roll_amp controls cross-wind roll updraft modulation (0 disables rolls cleanly);
    roll_bias shifts mean moisture independently;
    intermittency breaks continuous streets into natural along-wind cloud clusters.
    """

    def __init__(
        self,
        scene,
        device,
        *,
        roll_amp=1.0,
        roll_bias=0.0,
        intermittency=0.72,
        spacing=SPACING,
    ):
        super().__init__(scene, device)
        self.roll_amp = float(roll_amp)
        self.roll_bias = float(roll_bias)
        self.intermittency = float(intermittency)
        self.spacing = float(spacing)

    def drivers(self, p, x, y):
        moist, lift, rough, dx, dy = super().drivers(p, x, y)
        if p.kind != "streets" or (self.roll_amp == 0.0 and self.roll_bias == 0.0):
            return moist + self.roll_bias, lift, rough, dx, dy
        n = self.noise
        a = self.angle + p.turn
        c, s = math.cos(a), math.sin(a)
        v = c * y - s * x
        # Meandering rolls with slow wavelength drift (avoids rigid parallel stripes).
        shift = 240.0 * n(x, y, 1850, 94, 2.3) + 92.0 * n(x, y, 620, 95, 2.7) + 34.0 * dy
        phase = 2.0 * math.pi * (v + shift) / self.spacing
        up = torch.exp(-1.72 * (1.0 + torch.cos(phase)))
        # Asymmetric mesoscale clustering + along-wind intermittent convective packets.
        meso = 0.65 * n(x, y, 2200, 99, 1.3) + 0.55 * n(x, y, 1050, 96, 1.35) + 0.42 * n(x, y, 460, 98, 1.2)
        gap_mod = 1.0 - self.intermittency * torch.sigmoid(-1.75 * (meso + 0.14))
        small = n(x, y, 175, 97, 1.15, 0.44)
        # Zero-mean centered roll forcing so roll_amp and roll_bias stay decoupled.
        roll_signal = (up * gap_mod - 0.34) * self.roll_amp
        moist = 0.54 * moist + 1.36 * roll_signal + 0.30 * meso + 0.22 * small + self.roll_bias
        lift = 0.50 * lift + 1.42 * roll_signal + 0.38 * meso + 0.44 * small
        return moist, lift, rough, dx, dy


def eddies(x, y, z, wavelength, seed, device, lx, ly, depth):
    """Smooth, seeded 3D value noise at a fixed world wavelength."""
    span = (lx, ly, depth)
    nx, ny, nz = (max(4, int(math.ceil(d / wavelength)) + 4) for d in span)
    values = torch.as_tensor(
        np.random.default_rng(seed).standard_normal((nz, ny, nx), dtype=np.float32),
        device=device,
    )
    coords = torch.stack(
        torch.broadcast_tensors(
            *((q / wavelength + 1.0) * (2.0 / (size - 1)) - 1.0 for q, size in zip((x, y, z), (nx, ny, nz)))
        ),
        dim=-1,
    )
    return F.grid_sample(values[None, None], coords[None], align_corners=True, padding_mode="border")[0, 0] * 1.7


def _fractal_3d(x, y, z, wavelengths, weights, seed, device, lx, ly, depth, ds):
    """Multi-octave 3D fractal turbulence down to voxel Nyquist scale."""
    acc = None
    w_sum = 0.0
    for idx, (wl, wt) in enumerate(zip(wavelengths, weights)):
        wl_eff = max(ds * 1.35, float(wl))
        term = eddies(x, y, z, wl_eff, seed + idx * 17, device, lx, ly, depth) * wt
        acc = term if acc is None else (acc + term)
        w_sum += wt * wt
    return acc / max(1e-6, math.sqrt(w_sum))


def _competing_caps_2d(ny: int, nx: int, pitch_vox: float, seed: int, device) -> torch.Tensor:
    """Finite overlapping convective domes with U-shaped notches where updrafts meet.

    Ported from cloudsim_reference/cloudsim/fields.py (_competing_caps) to give 3D
    cloud tops authentic cauliflower turret crowns and soft inter-puff saddles.
    """
    pitch = max(3.0, float(pitch_vox))
    rows = math.ceil(ny / pitch)
    cols = math.ceil(nx / pitch)
    gh = min(ny, max(32, math.ceil(12.0 * ny / pitch)))
    gw = min(nx, max(32, math.ceil(12.0 * nx / pitch)))
    rng = np.random.default_rng(int(seed))
    props = torch.as_tensor(rng.random((rows + 2, cols + 2, 4), dtype=np.float32), device=device)
    xpos = (torch.arange(gw, device=device, dtype=torch.float32) + 0.5) * (nx / gw / pitch)
    ypos = (torch.arange(gh, device=device, dtype=torch.float32) + 0.5) * (ny / gh / pitch)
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
    s_t = (second / 0.38).clamp(0.0, 1.0)
    s_smooth = s_t * s_t * (3.0 - 2.0 * s_t)
    notch = torch.exp(-((highest - second) / 0.19).square()) * s_smooth
    relief = highest * (1.0 - 0.52 * notch)
    out = F.interpolate(relief[None, None], size=(ny, nx), mode="bilinear", align_corners=False)[0, 0]
    return (out - out.mean()) / out.std().clamp_min(1e-6)


def _blur2d(field, sigma_vox):
    """Separable 2D Gaussian blur for smooth core/edge masks and humid halos."""
    if sigma_vox < 0.35:
        return field
    r = max(1, int(math.ceil(2.5 * sigma_vox)))
    t = torch.arange(-r, r + 1, device=field.device, dtype=field.dtype)
    k = torch.exp(-0.5 * (t / sigma_vox).square())
    k = k / k.sum()
    tmp = field[None, None]
    tmp = F.conv2d(F.pad(tmp, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    tmp = F.conv2d(F.pad(tmp, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return tmp[0, 0]


def _organic_taper(x, y, lx, ly, ds, seed, device, *, span=280.0, margin=18.0, jitter=115.0):
    """Noise-warped domain boundary taper so clouds never form a hard rectangular box."""
    edge = torch.minimum(torch.minimum(x, lx - ds - x), torch.minimum(y, ly - ds - y))
    z0 = torch.zeros((1, 1, 1), device=device, dtype=x.dtype)
    warp = (
        0.65 * eddies(x, y, z0, 920.0, seed + 701, device, lx, ly, 200.0)[0]
        + 0.35 * eddies(x, y, z0, 340.0, seed + 702, device, lx, ly, 200.0)[0]
    )
    inner_edge = (edge + jitter * torch.tanh(0.75 * warp) - margin) / span
    hard_guard = (edge / max(ds * 1.5, 22.0)).clamp(0.0, 1.0)
    fade = inner_edge.clamp(0.0, 1.0) * hard_guard
    return fade.square() * (3.0 - 2.0 * fade)


def _add_3d_fractus(
    field,
    tau_raw,
    core_mask,
    *,
    nx,
    ny,
    nz,
    ds,
    depth,
    seed,
    device,
    loading=1.0,
    strength=1.0,
):
    """Add crisp, hierarchical 3D semi-transparent fractus cloudlets in humid halos.

    Produces scattered multi-scale satellite fragments & wispy trails around main
    cloud complexes (rather than uniform foggy haze), staying zero inside thick cores.
    """
    if loading * strength <= 0.0:
        return field
    lx, ly, dz = nx * ds, ny * ds, depth / nz
    halo_sigma = max(1.4, min(7.5, 68.0 / ds))
    halo_val = _blur2d(tau_raw.clamp_max(12.0), halo_sigma).clamp_min(0.0)
    humid_env = (1.0 - torch.exp(-halo_val / 1.35)) * (1.0 - core_mask).pow(1.85)

    z = (torch.arange(nz, device=device)[:, None, None] + 0.5) * dz
    x = torch.arange(nx, device=device)[None, None, :] * ds
    f_z = z / depth
    # Lower-mid cloud belt vertical envelope (f ~ 0.14..0.54)
    z_env = torch.exp(-((f_z - 0.28) / 0.145).square())
    z_env = z_env / (z_env.sum() * dz).clamp_min(1e-6)

    for row in range(0, ny, 72):
        y = torch.arange(row, min(ny, row + 72), device=device)[None, :, None] * ds
        h_slice = humid_env[row : row + y.shape[1]][None]
        if float(h_slice.max()) < 1e-4:
            continue
        taper = _organic_taper(x, y, lx, ly, ds, seed + 17, device, span=260.0, margin=24.0, jitter=95.0)
        z0 = torch.zeros((1, 1, 1), device=device, dtype=x.dtype)
        # Diffeomorphic flow warp for organic wind-drawn semi-transparent fractus wisps
        fw_x = x + 18.0 * eddies(x, y, z0, 210.0, seed + 809, device, lx, ly, depth)
        fw_y = y + 18.0 * eddies(x, y, z0, 210.0, seed + 810, device, lx, ly, depth)
        patch_gate = torch.sigmoid(
            1.85 * eddies(fw_x, fw_y, z0, 360.0, seed + 811, device, lx, ly, depth) - 0.12
        )
        # Smooth multi-scale semi-transparent shreds (sub-voxel filaments added by 64^3 GPU detail)
        shred_sig = _fractal_3d(
            fw_x, fw_y, z, (130.0, 62.0, 32.0), (0.54, 0.36, 0.22), seed + 812, device, lx, ly, depth, ds
        )
        # Gentle softplus onset matches cloudsim_v5/transport.py feathery translucent cloudlets
        fractus_3d = (
            patch_gate
            * h_slice
            * taper
            * (0.32 * F.softplus((shred_sig - 0.50) / 0.26) - 0.018).clamp_min(0.0)
        )
        fractus_beta = 1.75 * loading * strength * fractus_3d * z_env
        field[:, row : row + y.shape[1]] += fractus_beta
    return field


def _domain_for_layers(layer_list, nz_default=40):
    """Choose physically appropriate vertical domain [base, base+depth] and nz."""
    if len(layer_list) == 1 and layer_list[0].kind == "streets":
        return BASE, DEPTH, nz_default
    low = min(p.base for p in layer_list)
    high = max(p.base + p.depth for p in layer_list)
    depth = max(80.0, high - low)
    if len(layer_list) == 1 and layer_list[0].kind in GROUND_FOG_KINDS:
        depth = max(depth, 180.0)
        return 0.0, depth, min(nz_default, 48)
    nz_use = max(nz_default, 56) if (len(layer_list) > 1 and depth > 1000.0) else nz_default
    return float(low), float(depth), nz_use


def _sculpt_convective(
    raw,
    *,
    nx,
    ny,
    nz,
    ds,
    depth,
    seed,
    device,
    roll_shift_amp=0.0,
    spacing=SPACING,
    tall_turret=False,
    loading=1.0,
    strength=1.0,
):
    """Sculpt fractal-realistic 3D convective cloud morphology directly into float32 beta.

    Restores multi-scale fractal cauliflower silhouettes lost to advection diffusion:
    - Optically dense, bright cauliflower-lobed cores with 3D turret relief;
    - Narrow (~15-25% width), intricately tattered semi-transparent outer margins;
    - Hierarchical scattered 3D fractus cloudlets in humid wakes and gaps.
    """
    lx, ly, dz = nx * ds, ny * ds, depth / nz
    field = torch.empty_like(raw)
    tau2d = raw.sum(0) * dz
    tau_smooth = _blur2d(tau2d, max(1.0, min(3.8, 34.0 / ds)))
    core_mask = (1.0 - torch.exp(-tau_smooth / 4.2)).clamp(0.0, 1.0)
    edge_mask = 1.0 - core_mask

    k_core = max(3, int(round(150.0 / ds)) | 1)
    k_broad = max(5, int(round(440.0 / ds)) | 1)
    sup_core = F.avg_pool2d(tau2d[None, None], k_core, 1, k_core // 2)[0, 0]
    sup_broad = F.avg_pool2d(tau2d[None, None], k_broad, 1, k_broad // 2)[0, 0]
    cluster_factor = 1.0 - torch.exp(-sup_broad / (2.4 if tall_turret else 3.0))
    core_factor = 1.0 - torch.exp(-sup_core / (1.6 if tall_turret else 2.0))
    base_reach = 0.30 if tall_turret else 0.24
    reach = (base_reach + 0.44 * cluster_factor + 0.26 * core_factor * cluster_factor).clamp(
        base_reach, 0.99 if tall_turret else 0.98
    )

    z = (torch.arange(nz, device=device)[:, None, None] + 0.5) * dz
    x = torch.arange(nx, device=device)[None, None, :] * ds
    f = z / depth
    z_lcl_base = 0.075 * depth
    beta_core = max(1e-4, 0.018 * loading * strength)
    caps_2d = (
        0.65 * _competing_caps_2d(ny, nx, max(4.0, 145.0 / ds), seed + 641, device)
        + 0.35 * _competing_caps_2d(ny, nx, max(3.0, 68.0 / ds), seed + 642, device)
    )

    for row in range(0, ny, 72):
        y = torch.arange(row, min(ny, row + 72), device=device)[None, :, None] * ds
        r_slice = reach[row : row + y.shape[1]][None]
        cm_slice = core_mask[row : row + y.shape[1]][None]
        em_slice = edge_mask[row : row + y.shape[1]][None]

        # Multi-scale 3D fractal displacement (breaks smooth blurred advection blobs into intricate silhouettes)
        wx_macro = _fractal_3d(x, y, z, (180.0, 88.0), (0.72, 0.36), seed + 501, device, lx, ly, depth, ds)
        wy_macro = _fractal_3d(x, y, z, (170.0, 82.0), (0.72, 0.36), seed + 531, device, lx, ly, depth, ds)
        wx_fine = _fractal_3d(x, y, z, (44.0, 22.0, 13.0), (0.58, 0.36, 0.20), seed + 561, device, lx, ly, depth, ds)
        wy_fine = _fractal_3d(x, y, z, (42.0, 21.0, 13.0), (0.58, 0.36, 0.20), seed + 591, device, lx, ly, depth, ds)

        lcl_wave = eddies(x, y, z[:1], 950.0, seed + 620, device, lx, ly, depth)[0]
        z_lcl = z_lcl_base + 12.0 * torch.tanh(lcl_wave * 0.65)

        macro_w = 0.38 + 0.62 * em_slice
        fine_w = 0.10 + 0.94 * em_slice
        roll_disp = (
            roll_shift_amp * torch.sin(2.0 * math.pi * y / spacing) * torch.sin(math.pi * f)
            if roll_shift_amp != 0.0
            else 0.0
        )
        xx = x - 86.0 * f + macro_w * (14.0 + 34.0 * f) * wx_macro + fine_w * 20.0 * wx_fine
        yy = y + roll_disp + macro_w * (14.0 + 32.0 * f) * wy_macro + fine_w * 19.0 * wy_fine

        # Cauliflower turret domes: 3D fractal buds + cloudsim_reference competing-caps with U-notches
        caps_slice = caps_2d[row : row + y.shape[1]][None]
        lobe_3d = (
            0.58 * _fractal_3d(x, y, z, (135.0, 64.0, 32.0), (0.62, 0.42, 0.22), seed + 640, device, lx, ly, depth, ds)
            + 0.42 * caps_slice
        )
        local_depth = (r_slice * depth).clamp_min(0.22 * depth)
        h_norm = ((z - z_lcl) / local_depth).clamp_min(0.0)
        dome_scale = 1.18 if tall_turret else 0.96
        dome_warp = dome_scale * (0.14 + 0.86 * h_norm.clamp(0.0, 1.0)) * 46.0 * lobe_3d
        zz = z_lcl + h_norm * (0.93 * depth) + dome_warp

        coord = torch.stack(
            [
                xx * (2.0 / max(ds, lx - ds)) - 1.0,
                yy * (2.0 / max(ds, ly - ds)) - 1.0,
                (zz - 0.5 * dz) * 2.0 / max(dz, depth - dz) - 1.0,
            ],
            dim=-1,
        )
        work = F.grid_sample(raw[None, None], coord[None], padding_mode="zeros", align_corners=True)[0, 0]

        taper = _organic_taper(x, y, lx, ly, ds, seed + 5, device, span=340.0, margin=20.0, jitter=140.0)
        base_gate = torch.sigmoid((z - z_lcl) / 13.0)
        cap_gate = torch.sigmoid((1.04 - h_norm + 0.16 * lobe_3d) * 6.2)

        # Continuous feathery semi-transparent outer skirt + silky creamy cauliflower core
        fbm_rim = _fractal_3d(x, y, z, (115.0, 54.0, 28.0), (0.48, 0.36, 0.24), seed + 670, device, lx, ly, depth, ds)
        # rim_mask covers the translucent skirt smoothly without hard cutoff
        rim_mask = torch.exp(-work / (0.85 * beta_core)) * (0.28 + 0.72 * em_slice)
        # Feathery modulation aligned with cloudsim_v5/transport.py (preserves gossamer semi-transparency)
        feather = torch.sigmoid(1.75 * (fbm_rim + 0.14)) * 1.38
        rim_carve = (1.0 - 0.78 * rim_mask) + 0.78 * rim_mask * feather

        # Creamy macro lobes inside cores (avoids coarse interior noise), rich texture on edges
        core_lobe = torch.exp((0.24 * lobe_3d * cm_slice + 0.15 * fbm_rim * em_slice).clamp(-0.62, 0.52))
        core_boost = 1.0 + 0.34 * (1.0 - rim_mask) * cm_slice

        # Gently taper upper flanks so convective towers narrow naturally toward cauliflower tops
        upper_erode = 1.0 - 0.24 * h_norm.clamp(0.0, 1.25).pow(1.45) * (0.25 + 0.75 * rim_mask)

        field[:, row : row + work.shape[1]] = (
            work * taper * base_gate * cap_gate * rim_carve * core_lobe * core_boost * upper_erode
        ).clamp_min(0.0)

    field = _add_3d_fractus(
        field,
        tau2d,
        core_mask,
        nx=nx,
        ny=ny,
        nz=nz,
        ds=ds,
        depth=depth,
        seed=seed,
        device=device,
        loading=loading,
        strength=strength,
    )
    return field


def _sculpt_stratocumulus(
    raw,
    *,
    nx,
    ny,
    nz,
    ds,
    depth,
    seed,
    device,
    kind="stratocumulus",
    loading=1.0,
    strength=1.0,
):
    """Sculpt 3D domed cauliflower relief and narrow tattered rims into stratocumulus beta.

    Produces bright optically thick billow-lobed cores with crisp 3D relief and narrow
    (~15-25%) fractal semi-transparent outer fringes + clustered 3D fractus cloudlets.
    """
    lx, ly, dz = nx * ds, ny * ds, depth / nz
    field = torch.empty_like(raw)
    tau2d = raw.sum(0) * dz
    tau_smooth = _blur2d(tau2d, max(1.1, min(4.2, 40.0 / ds)))
    core_mask = (1.0 - torch.exp(-tau_smooth / 4.8)).clamp(0.0, 1.0)
    edge_mask = 1.0 - core_mask

    k_core = max(3, int(round(180.0 / ds)) | 1)
    k_broad = max(5, int(round(520.0 / ds)) | 1)
    sup_core = F.avg_pool2d(tau2d[None, None], k_core, 1, k_core // 2)[0, 0]
    sup_broad = F.avg_pool2d(tau2d[None, None], k_broad, 1, k_broad // 2)[0, 0]

    is_cast = kind == "stratocumulus_castellanus"
    is_lent = kind == "stratocumulus_lenticularis"
    core_f = 1.0 - torch.exp(-sup_core / (2.2 if is_cast else 3.0))
    broad_f = 1.0 - torch.exp(-sup_broad / (3.2 if is_cast else 4.0))
    reach = (0.30 + 0.30 * broad_f + (0.40 if is_cast else 0.34) * core_f).clamp(0.28, 0.97)

    z = (torch.arange(nz, device=device)[:, None, None] + 0.5) * dz
    x = torch.arange(nx, device=device)[None, None, :] * ds
    f = z / depth
    z_lcl_base = 0.09 * depth
    amp_xy = 0.28 if is_lent else (0.58 if is_cast else 0.48)
    beta_core = max(1e-4, 0.017 * loading * strength)
    rim_strength = 0.40 if is_lent else 0.84
    caps_2d = (
        0.68 * _competing_caps_2d(ny, nx, max(4.0, 165.0 / ds), seed + 646, device)
        + 0.32 * _competing_caps_2d(ny, nx, max(3.0, 76.0 / ds), seed + 647, device)
    )

    for row in range(0, ny, 72):
        y = torch.arange(row, min(ny, row + 72), device=device)[None, :, None] * ds
        r_slice = reach[row : row + y.shape[1]][None]
        cm_slice = core_mask[row : row + y.shape[1]][None]
        em_slice = edge_mask[row : row + y.shape[1]][None]

        wx_macro = _fractal_3d(x, y, z, (200.0, 96.0), (0.72, 0.36), seed + 521, device, lx, ly, depth, ds)
        wy_macro = _fractal_3d(x, y, z, (190.0, 90.0), (0.72, 0.36), seed + 551, device, lx, ly, depth, ds)
        wx_fine = _fractal_3d(x, y, z, (48.0, 24.0, 14.0), (0.58, 0.36, 0.20), seed + 581, device, lx, ly, depth, ds)
        wy_fine = _fractal_3d(x, y, z, (46.0, 23.0, 14.0), (0.58, 0.36, 0.20), seed + 611, device, lx, ly, depth, ds)

        lcl_w = eddies(x, y, z[:1], 1100.0, seed + 625, device, lx, ly, depth)[0]
        z_lcl = z_lcl_base + 14.0 * torch.tanh(lcl_w * 0.65)

        macro_w = amp_xy * (0.36 + 0.64 * em_slice)
        fine_w = amp_xy * (0.10 + 0.94 * em_slice)
        xx = x - 44.0 * f + macro_w * (14.0 + 28.0 * f) * wx_macro + fine_w * 20.0 * wx_fine
        yy = y + macro_w * (14.0 + 26.0 * f) * wy_macro + fine_w * 18.0 * wy_fine

        caps_slice = caps_2d[row : row + y.shape[1]][None]
        lobe_3d = (
            0.60 * _fractal_3d(x, y, z, (155.0, 74.0, 36.0), (0.65, 0.40, 0.20), seed + 645, device, lx, ly, depth, ds)
            + 0.40 * caps_slice
        )
        local_depth = (r_slice * depth).clamp_min(0.26 * depth)
        h_norm = ((z - z_lcl) / local_depth).clamp_min(0.0)
        dome_amp = 0.72 if is_lent else (1.12 if is_cast else 0.92)
        dome_warp = dome_amp * (0.16 + 0.84 * h_norm.clamp(0.0, 1.0)) * 40.0 * lobe_3d
        zz = z_lcl + h_norm * (0.91 * depth) + dome_warp

        coord = torch.stack(
            [
                xx * (2.0 / max(ds, lx - ds)) - 1.0,
                yy * (2.0 / max(ds, ly - ds)) - 1.0,
                (zz - 0.5 * dz) * 2.0 / max(dz, depth - dz) - 1.0,
            ],
            dim=-1,
        )
        work = F.grid_sample(raw[None, None], coord[None], padding_mode="zeros", align_corners=True)[0, 0]

        taper = _organic_taper(x, y, lx, ly, ds, seed + 11, device, span=380.0, margin=22.0, jitter=160.0)
        base_gate = torch.sigmoid((z - z_lcl) / 15.0)
        cap_gate = torch.sigmoid((1.04 - h_norm + 0.14 * lobe_3d) * 5.8)

        fbm_rim = _fractal_3d(x, y, z, (120.0, 56.0, 30.0), (0.48, 0.36, 0.24), seed + 675, device, lx, ly, depth, ds)
        rim_mask = torch.exp(-work / (0.85 * beta_core)) * (0.26 + 0.74 * em_slice)
        feather = torch.sigmoid((1.45 if is_lent else 1.75) * (fbm_rim + 0.14)) * 1.36
        rim_carve = (1.0 - (0.36 if is_lent else 0.76) * rim_mask) + (0.36 if is_lent else 0.76) * rim_mask * feather

        core_lobe = torch.exp(((0.10 if is_lent else 0.20) * lobe_3d * cm_slice + (0.08 if is_lent else 0.14) * fbm_rim * em_slice).clamp(-0.60, 0.50))
        core_boost = 1.0 + 0.28 * (1.0 - rim_mask) * cm_slice

        field[:, row : row + work.shape[1]] = (
            work * taper * base_gate * cap_gate * rim_carve * core_lobe * core_boost
        ).clamp_min(0.0)

    if kind in FRACTUS_KINDS:
        field = _add_3d_fractus(
            field,
            tau2d,
            core_mask,
            nx=nx,
            ny=ny,
            nz=nz,
            ds=ds,
            depth=depth,
            seed=seed,
            device=device,
            loading=loading,
            strength=strength,
        )
    return field


def _sculpt_general(
    raw,
    *,
    nx,
    ny,
    nz,
    ds,
    depth,
    seed,
    device,
    is_ground=False,
    kind="",
    loading=1.0,
    strength=1.0,
):
    """3D shear/turbulence refinement for stratiform, wave, cirrus, and ground fog layers."""
    lx, ly, dz = nx * ds, ny * ds, depth / nz
    field = torch.empty_like(raw)
    tau2d = raw.sum(0) * dz
    tau_smooth = _blur2d(tau2d, max(1.1, min(4.2, 38.0 / ds)))
    core_mask = (1.0 - torch.exp(-tau_smooth / 4.8)).clamp(0.0, 1.0)
    edge_mask = 1.0 - core_mask

    z = (torch.arange(nz, device=device)[:, None, None] + 0.5) * dz
    x = torch.arange(nx, device=device)[None, None, :] * ds
    f = z / depth

    is_uniform = kind in ("uniform_mist", "haze")
    is_wave = kind in WAVE_KINDS
    is_ice = kind in ICE_KINDS
    if is_uniform:
        amp_xy, z_warp, shear_x = 0.14, 0.05, 12.0
    elif is_wave:
        amp_xy, z_warp, shear_x = 0.36, 0.09, 40.0
    elif is_ice:
        amp_xy, z_warp, shear_x = 0.56, 0.09, 92.0
    elif is_ground:
        amp_xy, z_warp, shear_x = 0.28, 0.07, 20.0
    else:
        amp_xy, z_warp, shear_x = 0.62, 0.11, 56.0

    beta_core = max(1e-4, 0.016 * loading * strength)
    use_feather = not is_ground and kind not in ("cirrostratus", "altostratus", "haze")
    rim_strength = 0.42 if kind in ("lee_waves", "veil") else 0.78

    for row in range(0, ny, 72):
        y = torch.arange(row, min(ny, row + 72), device=device)[None, :, None] * ds
        cm_slice = core_mask[row : row + y.shape[1]][None]
        em_slice = edge_mask[row : row + y.shape[1]][None]

        q = eddies(x, y, z, 165.0, seed + 500, device, lx, ly, depth)
        r = eddies(x, y, z, 74.0, seed + 501, device, lx, ly, depth)
        fine = eddies(x, y, z, max(ds * 1.15, 26.0), seed + 502, device, lx, ly, depth)
        w_scale = 1.0 if is_ground else (0.42 + 0.58 * em_slice)
        xx = x - shear_x * f + amp_xy * w_scale * (24.0 * q + 14.0 * r + 6.5 * fine)
        yy = y + amp_xy * w_scale * (22.0 * eddies(x, y, z, 150.0, seed + 503, device, lx, ly, depth) + 12.0 * eddies(x, y, z, 68.0, seed + 504, device, lx, ly, depth))
        z_warp_eff = z_warp * (f.clamp(0.0, 1.0) if is_ground else 1.0)
        zz = z + z_warp_eff * depth * (0.65 * q + 0.35 * r)
        coord = torch.stack(
            [
                xx * (2.0 / max(ds, lx - ds)) - 1.0,
                yy * (2.0 / max(ds, ly - ds)) - 1.0,
                (zz - 0.5 * dz) * 2.0 / max(dz, depth - dz) - 1.0,
            ],
            dim=-1,
        )
        work = F.grid_sample(raw[None, None], coord[None], padding_mode="zeros", align_corners=True)[0, 0]
        if is_uniform:
            edge = torch.minimum(torch.minimum(x, lx - ds - x), torch.minimum(y, ly - ds - y))
            fade = ((edge - 10.0) / 140.0).clamp(0.0, 1.0)
            taper = fade.square() * (3.0 - 2.0 * fade)
        else:
            taper = _organic_taper(x, y, lx, ly, ds, seed + 13, device, span=320.0, margin=18.0, jitter=120.0)
        top = ((depth - z) / max(24.0, 0.14 * depth)).clamp(0.0, 1.0)
        base_g = 1.0 if is_ground else (z / max(20.0, 0.10 * depth)).clamp(0.0, 1.0)

        if is_uniform or is_ground:
            gain_r = 0.04 if is_uniform else 0.07
            gain_f = 0.04 if is_uniform else 0.08
            gain = torch.exp(gain_r * r + gain_f * fine - 0.01)
            edge_mod = 1.0
        else:
            fbm_rim = 0.45 * q + 0.35 * r + 0.25 * fine
            rough_core = 0.08 * q + 0.05 * r
            rough_edge = 0.14 * q + 0.12 * r + 0.10 * fine
            gain = torch.exp((cm_slice * rough_core + em_slice * rough_edge - 0.01).clamp(-0.6, 0.5))
            if use_feather:
                rim_mask = torch.exp(-work / (0.85 * beta_core)) * (0.26 + 0.74 * em_slice)
                feather = torch.sigmoid(1.70 * (fbm_rim + 0.14)) * 1.36
                edge_mod = (1.0 - rim_strength * rim_mask) + rim_strength * rim_mask * feather
            else:
                edge_mod = 1.0

        field[:, row : row + work.shape[1]] = (work * taper * top * base_g * gain * edge_mod).clamp_min(0.0)

    if kind in FRACTUS_KINDS:
        field = _add_3d_fractus(
            field,
            tau2d,
            core_mask,
            nx=nx,
            ny=ny,
            nz=nz,
            ds=ds,
            depth=depth,
            seed=seed,
            device=device,
            loading=loading,
            strength=strength,
        )
    return field


@torch.no_grad()
def _generate_once(
    seed,
    device,
    amount,
    *,
    cloud_type="streets",
    nx=NX,
    ny=NY,
    nz=NZ,
    ds=DS,
    roll_amp=1.0,
    roll_bias=0.0,
    roll_shift_amp=0.0,
    intermittency=0.72,
    bias_offset=0.0,
):
    lx, ly = nx * ds, ny * ds
    wind_deg = 0.0 if cloud_type == "streets" else 18.0
    scale_factor = 1.55 if cloud_type == "streets" else 1.12
    cfg = Scene(
        seed=seed,
        grid_m=ds,
        levels=nz,
        steps=10,
        wind_deg=wind_deg,
        sun_zenith_deg=52.0,
        sun_azimuth_deg=335.0,
        gsd_m=ds,
        wind_speed=8.0 if cloud_type == "streets" else 5.5,
        shear=3.0 if cloud_type == "streets" else 2.0,
        cloud_amount=amount,
        scale_factor=scale_factor,
    )
    _, layer_list = profiles(cfg, cloud_type, None)
    base, depth, nz_use = _domain_for_layers(layer_list, nz_default=nz)
    dz = depth / nz_use
    cfg = replace(cfg, levels=nz_use)

    use_roll = cloud_type == "streets"
    weather = (
        RollWeather(
            cfg,
            device,
            roll_amp=roll_amp,
            roll_bias=roll_bias + bias_offset,
            intermittency=intermittency,
            spacing=SPACING,
        )
        if use_roll
        else Weather(cfg, device)
    )

    combined = torch.zeros((nz_use, ny, nx), device=device)
    combined_thin = torch.zeros((nz_use, ny, nx), device=device)
    primary_p = layer_list[0]
    is_multi = len(layer_list) > 1

    # Shared synoptic ascent & moisture coupling for mixed multi-layer scenes
    coupling = (
        build_mixed_coupling_2d(layer_list, (ny, nx), seed, device, wind_deg=cfg.wind_deg, ds=ds)
        if is_multi
        else {"biases": [None], "moist": None, "wind": None}
    )

    # Stage 1: For multi-layer scenes, generate 2D optical depths of ref_morph / thin-mist layers
    # under shared synoptic coupling, apply downwind outflow bridging, then extrude to 3D.
    ref_2d_items = []
    ref_2d_by_idx = {}
    for idx, p in enumerate(layer_list):
        if p.kind == "streets" and not is_multi:
            p_adj = replace(p, base=base, depth=depth, cell=386.0, aspect=1.22, lift=2.9, bias=-0.30 + bias_offset)
        else:
            p_adj = replace(p, bias=p.bias + bias_offset)
        if idx == 0:
            primary_p = p_adj

        use_ref_coupled = (p_adj.kind in REF_MORPH_KINDS) or (is_multi and p_adj.kind in THIN_MIST_KINDS and p_adj.kind != "cirrostratus" and p_adj.kind != "ribbon")
        if is_multi and use_ref_coupled:
            tau_2d, cells_2d, tau_ref = _convective_or_stratus_2d(
                p_adj.kind,
                (ny, nx),
                amount,
                cfg.strength * p_adj.loading,
                seed + 131 * idx,
                device,
                bias_offset=bias_offset,
                shape_bias=coupling["biases"][idx],
                wind_angle=coupling["wind"],
            )
            item = {
                "idx": idx,
                "p": p_adj,
                "tau": tau_2d,
                "cells": cells_2d,
                "tau_ref": tau_ref,
                "is_thin": p_adj.kind in THIN_MIST_KINDS,
            }
            ref_2d_items.append(item)
            ref_2d_by_idx[idx] = item

    if is_multi and len(ref_2d_items) >= 2:
        apply_mixed_outflow_2d(ref_2d_items, coupling, ds=ds)

    for idx, p in enumerate(layer_list):
        if p.kind == "streets" and not is_multi:
            p = replace(p, base=base, depth=depth, cell=386.0, aspect=1.22, lift=2.9, bias=-0.30 + bias_offset)
        else:
            p = replace(p, bias=p.bias + bias_offset)

        is_thin_layer = p.kind in THIN_MIST_KINDS

        if idx in ref_2d_by_idx:
            item = ref_2d_by_idx[idx]
            sculpted = extrude_2d_to_3d_layer(
                p.kind,
                item["tau"],
                item["cells"],
                item["tau_ref"],
                nx=nx,
                ny=ny,
                nz=nz_use,
                ds=ds,
                depth=p.depth if is_multi else depth,
                seed=seed + 131 * idx,
                device=device,
            )
        elif p.kind in REF_MORPH_KINDS:
            sculpted = build_ref_3d_layer(
                p.kind,
                nx=nx,
                ny=ny,
                nz=nz_use,
                ds=ds,
                depth=p.depth if is_multi else depth,
                amount=amount,
                strength=cfg.strength * p.loading,
                seed=seed + 131 * idx,
                device=device,
                bias_offset=bias_offset,
            )
        else:
            raw_layer = torch.empty((nz_use, ny, nx), device=device)
            xg = torch.arange(nx, device=device, dtype=torch.float32) * ds
            for row in range(0, ny, 96):
                h = min(96, ny - row)
                vol = volume(weather, p, (0.0, row * ds, (nx - 1) * ds, (row + h - 1) * ds))
                if abs(vol.ds - ds) < 1e-6 and vol.beta.shape[1] >= 2 + h and vol.beta.shape[2] >= 2 + nx:
                    raw_layer[:, row : row + h] = vol.beta[:, 2 : 2 + h, 2 : 2 + nx]
                else:
                    yg = (torch.arange(h, device=device, dtype=torch.float32) + row) * ds
                    yy_s, xx_s = torch.meshgrid(yg, xg, indexing="ij")
                    vh, vw = vol.beta.shape[-2:]
                    gx = (xx_s - vol.left) * (2.0 / max(1e-6, vol.ds * (vw - 1))) - 1.0
                    gy = (yy_s - vol.top) * (2.0 / max(1e-6, vol.ds * (vh - 1))) - 1.0
                    grid_xy = torch.stack((gx, gy), dim=-1)[None]
                    raw_layer[:, row : row + h] = F.grid_sample(
                        vol.beta[None], grid_xy, mode="bilinear", align_corners=True, padding_mode="border"
                    )[0]

            if p.kind in CONVECTIVE_KINDS:
                sculpted = _sculpt_convective(
                    raw_layer,
                    nx=nx,
                    ny=ny,
                    nz=nz_use,
                    ds=ds,
                    depth=p.depth if is_multi else depth,
                    seed=seed + 131 * idx,
                    device=device,
                    roll_shift_amp=roll_shift_amp if p.kind == "streets" else 0.0,
                    spacing=SPACING,
                    tall_turret=p.kind == "congestus",
                    loading=p.loading,
                    strength=cfg.strength,
                )
            elif p.kind in STRATOCUMULUS_KINDS:
                sculpted = _sculpt_stratocumulus(
                    raw_layer,
                    nx=nx,
                    ny=ny,
                    nz=nz_use,
                    ds=ds,
                    depth=p.depth if is_multi else depth,
                    seed=seed + 131 * idx,
                    device=device,
                    kind=p.kind,
                    loading=p.loading,
                    strength=cfg.strength,
                )
            else:
                sculpted = _sculpt_general(
                    raw_layer,
                    nx=nx,
                    ny=ny,
                    nz=nz_use,
                    ds=ds,
                    depth=p.depth if is_multi else depth,
                    seed=seed + 131 * idx,
                    device=device,
                    is_ground=p.kind in GROUND_KINDS,
                    kind=p.kind,
                    loading=p.loading,
                    strength=cfg.strength,
                )

        if not is_multi:
            combined = sculpted
            if is_thin_layer:
                combined_thin = sculpted
        else:
            z_world = base + (torch.arange(nz_use, device=device) + 0.5) * dz
            z_norm = (z_world - p.base) / p.depth
            in_layer = (z_norm >= 0.0) & (z_norm <= 1.0)
            if in_layer.any():
                z_idx = (z_norm[in_layer] * (nz_use - 1)).clamp(0, nz_use - 1)
                z0 = z_idx.floor().long()
                z1 = (z0 + 1).clamp_max(nz_use - 1)
                w1 = (z_idx - z0.float())[:, None, None]
                placed = sculpted[z0] * (1.0 - w1) + sculpted[z1] * w1
                # Preserve layer vertical optical depth when coarse dz undersamples a thin layer
                src_tau = (sculpted.sum(dim=0) * (p.depth / nz_use)).mean()
                dst_tau = (placed.sum(dim=0) * dz).mean()
                if float(src_tau) > 1e-6 and float(dst_tau) > 1e-6:
                    placed = placed * float(min(3.5, src_tau / dst_tau))
                combined[in_layer] += placed
                if is_thin_layer:
                    combined_thin[in_layer] += placed

    has_thin_mix = is_multi and float(combined_thin.max()) > 1e-5 and float((combined - combined_thin).max()) > 1e-5
    beta_thin_np = combined_thin.cpu().numpy() if has_thin_mix else None
    return combined.cpu().numpy(), cfg, primary_p, base, depth, nz_use, ds, layer_list, beta_thin_np


@torch.no_grad()
def generate(
    seed,
    device,
    amount,
    roll=True,
    *,
    cloud_type="streets",
    nx=NX,
    ny=NY,
    nz=NZ,
    ds=DS,
    roll_amp=None,
    roll_bias=0.0,
    roll_shift_amp=0.0,
    intermittency=0.72,
    target_fraction=None,
):
    eff_roll_amp = (1.0 if roll else 0.0) if roll_amp is None else float(roll_amp)
    bias_offset = 0.0
    if target_fraction is not None:
        lo, hi = -1.6, 1.6
        for _ in range(5):
            mid = 0.5 * (lo + hi)
            beta_try, _, _, _, depth_try, nz_try, _, _, _ = _generate_once(
                seed,
                device,
                amount,
                cloud_type=cloud_type,
                nx=max(64, nx // 2),
                ny=max(48, ny // 2),
                nz=min(24, nz),
                ds=ds * 2.0,
                roll_amp=eff_roll_amp,
                roll_bias=roll_bias,
                roll_shift_amp=roll_shift_amp,
                intermittency=intermittency,
                bias_offset=mid,
            )
            frac = float((beta_try.sum(0) * (depth_try / nz_try) > 0.5).mean())
            if frac < target_fraction:
                lo = mid
            else:
                hi = mid
        bias_offset = 0.5 * (lo + hi)

    return _generate_once(
        seed,
        device,
        amount,
        cloud_type=cloud_type,
        nx=nx,
        ny=ny,
        nz=nz,
        ds=ds,
        roll_amp=eff_roll_amp,
        roll_bias=roll_bias,
        roll_shift_amp=roll_shift_amp,
        intermittency=intermittency,
        bias_offset=bias_offset,
    )


def describe(
    beta,
    cfg,
    p,
    roll,
    *,
    cloud_type="streets",
    base=BASE,
    depth=DEPTH,
    ds=DS,
    roll_amp=1.0,
    roll_bias=0.0,
    roll_shift_amp=0.0,
    intermittency=0.72,
    layer_list=None,
    beta_thin=None,
):
    nz, ny, nx = beta.shape
    lx, ly, dz = nx * ds, ny * ds, depth / nz
    tau = beta.sum(0, dtype=np.float64) * dz
    avg = tau.mean(1)
    spec = abs(np.fft.rfft(avg))[1:]
    period = ly / (1 + int(np.argmax(spec))) if spec.size and spec.max() > 0 else ly
    is_fog = len(layer_list or [p]) == 1 and p.kind in GROUND_KINDS
    tint = (
        [0.85, 0.91, 0.98]
        if p.kind == "haze"
        else [0.91, 0.95, 0.99]
        if p.kind == "uniform_mist"
        else [0.92, 0.95, 0.98]
        if is_fog
        else [1.0, 0.996, 0.99]
    )
    title = TYPE_LABELS.get(cloud_type, cloud_type)
    if "+" in cloud_type:
        title = " + ".join(TYPE_LABELS.get(part.split("=")[0], part.split("=")[0]) for part in cloud_type.split("+"))
    scale_floor = 0.015 if is_fog else SCALE
    scale_val = max(scale_floor, float(beta.max()) * (1.05 if is_fog else 1.0))
    return dict(
        nx=int(nx),
        ny=int(ny),
        nz=int(nz),
        dx=float(ds),
        dz=float(dz),
        base=float(base),
        depth=float(depth),
        lx=float(lx),
        ly=float(ly),
        spacing=float(SPACING),
        scale=float(scale_val),
        seed=int(cfg.seed),
        cloudType=cloud_type,
        title=title,
        isFog=bool(is_fog),
        tint=tint,
        defaultVertScale=2.5 if is_fog else 1.0,
        fraction=float(np.mean(tau > 0.5)),
        tauMean=float(tau.mean()),
        pitchSpectrum=float(period),
        betaMax=float(beta.max()),
        roll=bool(roll),
        rollAmp=float(roll_amp),
        rollBias=float(roll_bias),
        rollShiftAmp=float(roll_shift_amp),
        intermittency=float(intermittency),
        hasThinChannel=bool(beta_thin is not None and float(np.max(beta_thin)) > 1e-5),
        scaleThin=float(max(0.012, float(np.max(beta_thin)) * 1.05)) if (beta_thin is not None and float(np.max(beta_thin)) > 1e-5) else 0.0,
        thinTint=[0.90, 0.94, 0.99],
        cfg=asdict(cfg),
        profile=asdict(p),
    )


def _encode_ground(image_path: Path | None, nx: int, ny: int) -> str:
    if image_path is None:
        return ""
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        target_ar = nx / ny
        if w / h > target_ar:
            nw = int(round(h * target_ar))
            left = (w - nw) // 2
            im = im.crop((left, 0, left + nw, h))
        else:
            nh = int(round(w / target_ar))
            top = (h - nh) // 2
            im = im.crop((0, top, w, top + nh))
        im = im.resize((min(1024, nx * 2), min(1024, ny * 2)), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=82, optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def encode_volume_buffers(data, meta, beta_thin=None, compresslevel: int = 6):
    quant = np.rint(np.sqrt(np.clip(data / meta["scale"], 0, 1)) * 255).astype(np.uint8)
    meta["tauMae"] = float(
        np.abs((quant.astype(np.float32) ** 2 * (meta["scale"] / 65025) - data).sum(0) * meta["dz"]).mean()
    )
    field_gz = gzip.compress(quant.tobytes(), compresslevel=compresslevel, mtime=0)
    thin_gz = b""
    if beta_thin is not None and meta.get("hasThinChannel") and meta.get("scaleThin", 0.0) > 0:
        q_thin = np.rint(np.sqrt(np.clip(beta_thin / meta["scaleThin"], 0, 1)) * 255).astype(np.uint8)
        thin_gz = gzip.compress(q_thin.tobytes(), compresslevel=compresslevel, mtime=0)
    return field_gz, thin_gz


def pack(data, meta, dest, ground_image: Path | None = None, beta_thin=None):
    field_gz, thin_gz = encode_volume_buffers(data, meta, beta_thin=beta_thin, compresslevel=7)
    payload = base64.b64encode(field_gz).decode()
    thin_payload = base64.b64encode(thin_gz).decode() if thin_gz else ""
    ground_b64 = _encode_ground(ground_image, meta["nx"], meta["ny"])
    template = (ROOT / "viewer.html").read_text(encoding="utf-8")
    template = template.replace("__APP__", (ROOT / "app.js").read_text(encoding="utf-8"))
    template = template.replace("__FRAG__", (ROOT / "volume.glsl").read_text(encoding="utf-8"))
    template = template.replace("__GROUND_DATA__", ground_b64)
    template = template.replace("__THIN_DATA__", thin_payload)
    dest.write_text(
        template.replace("__SCENE_JSON__", json.dumps(meta, ensure_ascii=False)).replace("__FIELD_DATA__", payload),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--type", dest="cloud_type", default="streets", help="preset name or '+' multi-layer recipe")
    parser.add_argument("--seed", type=int, default=2035)
    parser.add_argument("--amount", type=float, default=0.50)
    parser.add_argument("--nx", type=int, default=NX)
    parser.add_argument("--ny", type=int, default=NY)
    parser.add_argument("--nz", type=int, default=NZ)
    parser.add_argument("--dx", type=float, default=DS)
    parser.add_argument("--out", type=Path, default=Path("output/street3d"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-roll", action="store_true")
    parser.add_argument("--roll-amp", type=float, default=None, help="decoupled roll updraft amplitude")
    parser.add_argument("--roll-bias", type=float, default=0.0, help="decoupled mean moisture offset")
    parser.add_argument("--roll-shift", type=float, default=0.0, help="decoupled periodic lateral displacement (m)")
    parser.add_argument("--intermittency", type=float, default=0.72, help="along-wind cloud street break-up [0..1]")
    parser.add_argument("--target-fraction", type=float, default=None, help="match tau>0.5 coverage fraction")
    parser.add_argument("--ground-image", type=Path, default=None, help="optional RGB map embedded on ground plane")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0 = auto max)")
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--from-npz", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    beta_thin = None
    if args.from_npz:
        with np.load(args.from_npz, allow_pickle=False) as d:
            data, meta = d["beta"], json.loads(str(d["metadata"]))
            if "beta_thin" in d:
                beta_thin = d["beta_thin"]
    else:
        roll_amp = (0.0 if args.no_roll else 1.0) if args.roll_amp is None else args.roll_amp
        data, cfg, p, base, depth, nz_use, ds_use, layer_list, beta_thin = generate(
            args.seed,
            args.device,
            args.amount,
            roll=not args.no_roll,
            cloud_type=args.cloud_type,
            nx=args.nx,
            ny=args.ny,
            nz=args.nz,
            ds=args.dx,
            roll_amp=roll_amp,
            roll_bias=args.roll_bias,
            roll_shift_amp=args.roll_shift,
            intermittency=args.intermittency,
            target_fraction=args.target_fraction,
        )
        meta = describe(
            data,
            cfg,
            p,
            roll=roll_amp > 0.0,
            cloud_type=args.cloud_type,
            base=base,
            depth=depth,
            ds=ds_use,
            roll_amp=roll_amp,
            roll_bias=args.roll_bias,
            roll_shift_amp=args.roll_shift,
            intermittency=args.intermittency,
            layer_list=layer_list,
            beta_thin=beta_thin,
        )
        save_kwargs = {"beta": data, "metadata": json.dumps(meta, ensure_ascii=False)}
        if beta_thin is not None:
            save_kwargs["beta_thin"] = beta_thin
        np.savez_compressed(args.out / "streets.npz", **save_kwargs)
    if not args.data_only:
        html_name = "CloudStreets_3D.html" if meta.get("cloudType", "streets") == "streets" else f"PhyCloud3D_{meta['cloudType'].replace('+', '_')}.html"
        pack(data, meta, args.out / html_name, ground_image=args.ground_image, beta_thin=beta_thin)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
