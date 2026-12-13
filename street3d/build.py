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

ROOT = Path(__file__).resolve().parent
NX, NY, NZ = 768, 576, 40
DS, BASE, DEPTH = 16.0, 480.0, 640.0
LX, LY, DZ = NX * DS, NY * DS, DEPTH / NZ
SPACING = 2304.0
SCALE = 0.18


class RollWeather(Weather):
    """Decoupled boundary-layer roll forcing with along-wind convective intermittency.

    roll_amp controls cross-wind roll updraft modulation (0 disables rolls cleanly);
    roll_bias shifts mean moisture independently;
    intermittency breaks continuous streets into natural along-wind cloud trains.
    """

    def __init__(
        self,
        scene,
        device,
        *,
        roll_amp=1.0,
        roll_bias=0.0,
        intermittency=0.68,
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
        u = c * x + s * y
        v = c * y - s * x
        # Meandering rolls with slow wavelength drift (avoids rigid parallel stripes).
        shift = 215.0 * n(x, y, 1850, 94, 2.3) + 82.0 * n(x, y, 620, 95, 2.7) + 28.0 * dy
        phase = 2.0 * math.pi * (v + shift) / self.spacing
        up = torch.exp(-1.72 * (1.0 + torch.cos(phase)))
        # Along-wind intermittent convective packets break endless continuous streets.
        train = 0.62 * n(x, y, 1180, 96, 1.35) + 0.45 * n(x, y, 520, 98, 1.2)
        gap_mod = 1.0 - self.intermittency * torch.sigmoid(-1.55 * (train + 0.18))
        small = n(x, y, 195, 97, 1.12, 0.44)
        # Zero-mean centered roll forcing so roll_amp and roll_bias stay decoupled.
        roll_signal = (up * gap_mod - 0.34) * self.roll_amp
        moist = 0.56 * moist + 1.32 * roll_signal + 0.24 * train + 0.17 * small + self.roll_bias
        lift = 0.52 * lift + 1.38 * roll_signal + 0.34 * train + 0.38 * small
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


def _domain_for_layers(layer_list, nz_default=40):
    """Choose physically appropriate vertical domain [base, base+depth] and nz."""
    if len(layer_list) == 1 and layer_list[0].kind == "streets":
        return BASE, DEPTH, nz_default
    low = min(p.base for p in layer_list)
    high = max(p.base + p.depth for p in layer_list)
    depth = max(80.0, high - low)
    if len(layer_list) == 1 and layer_list[0].kind in GROUND_FOG_KINDS:
        depth = max(depth, 180.0)
        return 0.0, depth, min(nz_default, 32)
    nz_use = max(nz_default, 48) if (len(layer_list) > 1 and depth > 1000.0) else nz_default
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
):
    """Sculpt realistic 3D convective cloud morphology directly into float32 beta."""
    lx, ly, dz = nx * ds, ny * ds, depth / nz
    field = torch.empty_like(raw)
    tau2d = raw.sum(0) * dz
    k_core = max(3, int(round(160.0 / ds)) | 1)
    k_broad = max(5, int(round(480.0 / ds)) | 1)
    sup_core = F.avg_pool2d(tau2d[None, None], k_core, 1, k_core // 2)[0, 0]
    sup_broad = F.avg_pool2d(tau2d[None, None], k_broad, 1, k_broad // 2)[0, 0]
    cluster_factor = 1.0 - torch.exp(-sup_broad / (2.8 if tall_turret else 3.4))
    core_factor = 1.0 - torch.exp(-sup_core / (1.8 if tall_turret else 2.2))
    base_reach = 0.20 if tall_turret else 0.16
    reach = (base_reach + 0.55 * cluster_factor + 0.25 * core_factor * cluster_factor).clamp(
        base_reach, 0.99 if tall_turret else 0.98
    )
    core_ratio = (sup_core / (sup_broad + 0.35)).clamp(0.0, 1.5)

    z = (torch.arange(nz, device=device)[:, None, None] + 0.5) * dz
    x = torch.arange(nx, device=device)[None, None, :] * ds
    f = z / depth
    z_lcl_base = 0.075 * depth
    for row in range(0, ny, 72):
        y = torch.arange(row, min(ny, row + 72), device=device)[None, :, None] * ds
        r_slice = reach[row : row + y.shape[1]]
        cr_slice = core_ratio[row : row + y.shape[1]]

        def noise(length, i):
            return eddies(x, y, z, length, seed + 500 + i, device, lx, ly, depth)

        q = noise(146.0, 0)
        r = noise(74.0, 1)
        fine = noise(31.0, 2)
        lcl_wave = eddies(x, y, z[:1], 950.0, seed + 590, device, lx, ly, depth)[0]
        z_lcl = z_lcl_base + 14.0 * torch.tanh(lcl_wave * 0.7)

        xx = x - 96.0 * f + (8.0 + 38.0 * f) * q + 22.0 * r + 10.0 * fine
        roll_disp = (
            roll_shift_amp * torch.sin(2.0 * math.pi * y / spacing) * torch.sin(math.pi * f)
            if roll_shift_amp != 0.0
            else 0.0
        )
        yy = y + roll_disp + (12.0 + 34.0 * f) * noise(120.0, 3) + 18.0 * noise(62.0, 4) + 9.0 * noise(29.0, 5)

        local_depth = (r_slice * depth).clamp_min(0.14 * depth)
        h_norm = ((z - z_lcl) / local_depth).clamp_min(0.0)
        dome_scale = 1.18 if tall_turret else 1.0
        dome_warp = (
            dome_scale
            * (0.14 + 0.86 * h_norm.clamp(0.0, 1.0))
            * (48.0 * noise(118.0, 6) + 22.0 * noise(56.0, 7) + 10.0 * fine)
        )
        zz = z_lcl + h_norm * (0.92 * depth) + dome_warp

        coord = torch.stack(
            [
                xx * (2.0 / max(ds, lx - ds)) - 1.0,
                yy * (2.0 / max(ds, ly - ds)) - 1.0,
                (zz - 0.5 * dz) * 2.0 / max(dz, depth - dz) - 1.0,
            ],
            dim=-1,
        )
        work = F.grid_sample(raw[None, None], coord[None], padding_mode="zeros", align_corners=True)[0, 0]

        edge = torch.minimum(torch.minimum(x, lx - ds - x), torch.minimum(y, ly - ds - y))
        fade = ((edge - 24.0) / 310.0).clamp(0.0, 1.0)
        taper = fade.square() * (3.0 - 2.0 * fade)

        base_gate = torch.sigmoid((z - z_lcl) / 14.0)
        cap_gate = torch.sigmoid((1.04 - h_norm + 0.14 * q + 0.08 * r) * 6.5)

        flank_exposure = (1.18 - 0.55 * cr_slice).clamp(0.35, 1.25)
        upper_weight = h_norm.clamp(0.0, 1.25).pow(1.55)
        entrainment = (
            0.0014
            + upper_weight * flank_exposure * (0.0095 + 0.0042 * q + 0.0038 * r + 0.0030 * fine)
            + 0.0018 * (r + fine).clamp_min(0.0)
        ).clamp_min(0.0)
        billow_gain = torch.exp(0.16 * r + 0.22 * fine - 0.04)
        work = (work - entrainment).clamp_min(0.0) * taper * base_gate * cap_gate * billow_gain
        field[:, row : row + work.shape[1]] = work
    return field


def _sculpt_stratocumulus(raw, *, nx, ny, nz, ds, depth, seed, device, kind="stratocumulus"):
    """Sculpt 3D domed relief and wispy/ragged margins into stratocumulus float32 beta.

    Eliminates flat uniform-thickness sheets by coupling two-scale horizontal thickness
    support to spatially varying 3D billow domes, gentle LCL base undulation, and
    flank-selective dry-air entrainment carving.
    """
    lx, ly, dz = nx * ds, ny * ds, depth / nz
    field = torch.empty_like(raw)
    tau2d = raw.sum(0) * dz
    k_core = max(3, int(round(190.0 / ds)) | 1)
    k_broad = max(5, int(round(560.0 / ds)) | 1)
    sup_core = F.avg_pool2d(tau2d[None, None], k_core, 1, k_core // 2)[0, 0]
    sup_broad = F.avg_pool2d(tau2d[None, None], k_broad, 1, k_broad // 2)[0, 0]

    is_cast = kind == "stratocumulus_castellanus"
    is_lent = kind == "stratocumulus_lenticularis"
    core_f = 1.0 - torch.exp(-sup_core / (2.4 if is_cast else 3.2))
    broad_f = 1.0 - torch.exp(-sup_broad / (3.4 if is_cast else 4.2))
    # Variable 3D vertical reach (0.24..0.96) breaks equal-thickness slabs
    reach = (0.22 + 0.34 * broad_f + (0.42 if is_cast else 0.36) * core_f).clamp(0.22, 0.97)
    flank = (1.15 - 0.50 * (sup_core / (sup_broad + 0.40)).clamp(0.0, 1.4)).clamp(0.35, 1.25)

    z = (torch.arange(nz, device=device)[:, None, None] + 0.5) * dz
    x = torch.arange(nx, device=device)[None, None, :] * ds
    f = z / depth
    z_lcl_base = 0.09 * depth
    amp_xy = 0.30 if is_lent else (0.58 if is_cast else 0.48)
    for row in range(0, ny, 72):
        y = torch.arange(row, min(ny, row + 72), device=device)[None, :, None] * ds
        r_slice = reach[row : row + y.shape[1]]
        fl_slice = flank[row : row + y.shape[1]]

        def noise(length, i):
            return eddies(x, y, z, length, seed + 520 + i, device, lx, ly, depth)

        q = noise(170.0, 0)
        r = noise(80.0, 1)
        fine = noise(34.0, 2)
        lcl_w = eddies(x, y, z[:1], 1100.0, seed + 595, device, lx, ly, depth)[0]
        z_lcl = z_lcl_base + 16.0 * torch.tanh(lcl_w * 0.65)

        xx = x - 46.0 * f + amp_xy * ((10.0 + 30.0 * f) * q + 18.0 * r + 8.0 * fine)
        yy = y + amp_xy * ((10.0 + 28.0 * f) * noise(150.0, 3) + 16.0 * noise(70.0, 4) + 7.0 * noise(30.0, 5))

        local_depth = (r_slice * depth).clamp_min(0.18 * depth)
        h_norm = ((z - z_lcl) / local_depth).clamp_min(0.0)
        dome_amp = 0.85 if is_lent else (1.15 if is_cast else 1.0)
        dome_warp = dome_amp * (0.16 + 0.84 * h_norm.clamp(0.0, 1.0)) * (36.0 * noise(130.0, 6) + 18.0 * r + 8.0 * fine)
        zz = z_lcl + h_norm * (0.90 * depth) + dome_warp

        coord = torch.stack(
            [
                xx * (2.0 / max(ds, lx - ds)) - 1.0,
                yy * (2.0 / max(ds, ly - ds)) - 1.0,
                (zz - 0.5 * dz) * 2.0 / max(dz, depth - dz) - 1.0,
            ],
            dim=-1,
        )
        work = F.grid_sample(raw[None, None], coord[None], padding_mode="zeros", align_corners=True)[0, 0]

        edge = torch.minimum(torch.minimum(x, lx - ds - x), torch.minimum(y, ly - ds - y))
        fade = ((edge - 24.0) / 310.0).clamp(0.0, 1.0)
        taper = fade.square() * (3.0 - 2.0 * fade)

        base_gate = torch.sigmoid((z - z_lcl) / 16.0)
        cap_gate = torch.sigmoid((1.03 - h_norm + 0.14 * q + 0.08 * r) * 6.0)

        # Edge-selective entrainment carves ragged tendrils & billow clefts
        ent_scale = 0.45 if is_lent else 1.0
        upper_w = h_norm.clamp(0.0, 1.25).pow(1.4)
        entrainment = (
            ent_scale
            * (
                0.0008
                + upper_w * fl_slice * (0.0058 + 0.0032 * q + 0.0028 * r + 0.0024 * fine)
                + 0.0014 * (r + fine).clamp_min(0.0)
            )
        ).clamp_min(0.0)
        billow_gain = torch.exp((0.10 if is_lent else 0.15) * r + (0.12 if is_lent else 0.19) * fine - 0.03)
        field[:, row : row + work.shape[1]] = (
            (work - entrainment).clamp_min(0.0) * taper * base_gate * cap_gate * billow_gain
        )
    return field


def _sculpt_general(raw, *, nx, ny, nz, ds, depth, seed, device, is_ground=False, kind=""):
    """3D shear/turbulence refinement for stratiform, wave, cirrus, and ground fog layers."""
    lx, ly, dz = nx * ds, ny * ds, depth / nz
    field = torch.empty_like(raw)
    z = (torch.arange(nz, device=device)[:, None, None] + 0.5) * dz
    x = torch.arange(nx, device=device)[None, None, :] * ds
    f = z / depth

    is_uniform = kind in ("uniform_mist", "haze")
    is_wave = kind in WAVE_KINDS
    is_ice = kind in ICE_KINDS
    if is_uniform:
        amp_xy, z_warp, dil_base, shear_x = 0.16, 0.06, 0.0, 12.0
    elif is_wave:
        amp_xy, z_warp, dil_base, shear_x = 0.36, 0.11, 0.00045, 42.0
    elif is_ice:
        amp_xy, z_warp, dil_base, shear_x = 0.55, 0.10, 0.0003, 96.0
    elif is_ground:
        amp_xy, z_warp, dil_base, shear_x = 0.32, 0.08, 0.00035, 22.0
    else:
        amp_xy, z_warp, dil_base, shear_x = 0.68, 0.13, 0.00085, 60.0

    for row in range(0, ny, 72):
        y = torch.arange(row, min(ny, row + 72), device=device)[None, :, None] * ds

        def noise(length, i):
            return eddies(x, y, z, length, seed + 500 + i, device, lx, ly, depth)

        q = noise(160.0, 0)
        r = noise(76.0, 1)
        fine = noise(34.0, 2)
        xx = x - shear_x * f + amp_xy * (26.0 * q + 14.0 * r)
        yy = y + amp_xy * (24.0 * noise(140.0, 3) + 12.0 * noise(68.0, 4))
        # Preserve ground contact for uniform_mist/ground fog by scaling z_warp with altitude f
        z_warp_eff = z_warp * (f.clamp(0.0, 1.0) if is_ground else 1.0)
        zz = z + z_warp_eff * depth * (0.6 * q + 0.4 * r)
        coord = torch.stack(
            [
                xx * (2.0 / max(ds, lx - ds)) - 1.0,
                yy * (2.0 / max(ds, ly - ds)) - 1.0,
                (zz - 0.5 * dz) * 2.0 / max(dz, depth - dz) - 1.0,
            ],
            dim=-1,
        )
        work = F.grid_sample(raw[None, None], coord[None], padding_mode="zeros", align_corners=True)[0, 0]
        edge = torch.minimum(torch.minimum(x, lx - ds - x), torch.minimum(y, ly - ds - y))
        fade_span = 140.0 if is_uniform else 310.0
        fade = ((edge - (10.0 if is_uniform else 24.0)) / fade_span).clamp(0.0, 1.0)
        taper = fade.square() * (3.0 - 2.0 * fade)
        top = ((depth - z) / max(24.0, 0.14 * depth)).clamp(0.0, 1.0)
        base_g = 1.0 if is_ground else (z / max(20.0, 0.10 * depth)).clamp(0.0, 1.0)
        dil = dil_base * (1.0 + 0.5 * r + 0.4 * fine).clamp_min(0.0)
        gain_r = 0.05 if is_uniform else (0.08 if is_ground else 0.14)
        gain_f = 0.05 if is_uniform else (0.10 if is_ground else 0.16)
        field[:, row : row + work.shape[1]] = (work - dil).clamp_min(0.0) * taper * top * base_g * torch.exp(
            gain_r * r + gain_f * fine - 0.02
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
    intermittency=0.68,
    bias_offset=0.0,
):
    lx, ly = nx * ds, ny * ds
    wind_deg = 0.0 if cloud_type == "streets" else 18.0
    scale_factor = 1.85 if cloud_type == "streets" else 1.55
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
    primary_p = layer_list[0]
    for idx, p in enumerate(layer_list):
        if p.kind == "streets" and len(layer_list) == 1:
            p = replace(p, base=base, depth=depth, cell=386.0, aspect=1.22, lift=2.9, bias=-0.30 + bias_offset)
        else:
            p = replace(p, bias=p.bias + bias_offset)
        if idx == 0:
            primary_p = p

        # Compute each layer on its native vertical slice count then sample onto the exact world grid
        # (handles coarser 1.75*ds layers like cirrus/cirrostratus/anvil/haze cleanly without shape mismatch).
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
                depth=p.depth if len(layer_list) > 1 else depth,
                seed=seed + 131 * idx,
                device=device,
                roll_shift_amp=roll_shift_amp if p.kind == "streets" else 0.0,
                spacing=SPACING,
                tall_turret=p.kind == "congestus",
            )
        elif p.kind in STRATOCUMULUS_KINDS:
            sculpted = _sculpt_stratocumulus(
                raw_layer,
                nx=nx,
                ny=ny,
                nz=nz_use,
                ds=ds,
                depth=p.depth if len(layer_list) > 1 else depth,
                seed=seed + 131 * idx,
                device=device,
                kind=p.kind,
            )
        else:
            sculpted = _sculpt_general(
                raw_layer,
                nx=nx,
                ny=ny,
                nz=nz_use,
                ds=ds,
                depth=p.depth if len(layer_list) > 1 else depth,
                seed=seed + 131 * idx,
                device=device,
                is_ground=p.kind in GROUND_KINDS,
                kind=p.kind,
            )

        if len(layer_list) == 1:
            combined = sculpted
        else:
            z_world = base + (torch.arange(nz_use, device=device) + 0.5) * dz
            z_norm = (z_world - p.base) / p.depth
            in_layer = (z_norm >= 0.0) & (z_norm <= 1.0)
            if in_layer.any():
                z_idx = (z_norm[in_layer] * (nz_use - 1)).clamp(0, nz_use - 1)
                z0 = z_idx.floor().long()
                z1 = (z0 + 1).clamp_max(nz_use - 1)
                w1 = (z_idx - z0.float())[:, None, None]
                combined[in_layer] += sculpted[z0] * (1.0 - w1) + sculpted[z1] * w1

    return combined.cpu().numpy(), cfg, primary_p, base, depth, nz_use, ds, layer_list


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
    intermittency=0.68,
    target_fraction=None,
):
    eff_roll_amp = (1.0 if roll else 0.0) if roll_amp is None else float(roll_amp)
    bias_offset = 0.0
    if target_fraction is not None:
        lo, hi = -1.6, 1.6
        for _ in range(5):
            mid = 0.5 * (lo + hi)
            beta_try, _, _, _, depth_try, nz_try, _, _ = _generate_once(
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
    intermittency=0.68,
    layer_list=None,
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


def pack(data, meta, dest, ground_image: Path | None = None):
    quant = np.rint(np.sqrt(np.clip(data / meta["scale"], 0, 1)) * 255).astype(np.uint8)
    meta["tauMae"] = float(
        np.abs((quant.astype(np.float32) ** 2 * (meta["scale"] / 65025) - data).sum(0) * meta["dz"]).mean()
    )
    payload = base64.b64encode(gzip.compress(quant.tobytes(), compresslevel=7, mtime=0)).decode()
    ground_b64 = _encode_ground(ground_image, meta["nx"], meta["ny"])
    template = (ROOT / "viewer.html").read_text(encoding="utf-8")
    template = template.replace("__APP__", (ROOT / "app.js").read_text(encoding="utf-8"))
    template = template.replace("__FRAG__", (ROOT / "volume.glsl").read_text(encoding="utf-8"))
    template = template.replace("__GROUND_DATA__", ground_b64)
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
    parser.add_argument("--intermittency", type=float, default=0.68, help="along-wind cloud street break-up [0..1]")
    parser.add_argument("--target-fraction", type=float, default=None, help="match tau>0.5 coverage fraction")
    parser.add_argument("--ground-image", type=Path, default=None, help="optional RGB map embedded on ground plane")
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--from-npz", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    if args.from_npz:
        with np.load(args.from_npz, allow_pickle=False) as d:
            data, meta = d["beta"], json.loads(str(d["metadata"]))
    else:
        roll_amp = (0.0 if args.no_roll else 1.0) if args.roll_amp is None else args.roll_amp
        data, cfg, p, base, depth, nz_use, ds_use, layer_list = generate(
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
        )
        np.savez_compressed(args.out / "streets.npz", beta=data, metadata=json.dumps(meta, ensure_ascii=False))
    if not args.data_only:
        html_name = "CloudStreets_3D.html" if meta.get("cloudType", "streets") == "streets" else f"PhyCloud3D_{meta['cloudType'].replace('+', '_')}.html"
        pack(data, meta, args.out / html_name, ground_image=args.ground_image)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
