"""Offline stills from an unquantized street3d volume.

The web viewer stays a fast preview: 8-bit extinction, one precomputed sun
march, and a short primary ray. This command is the final frame. It integrates
the float32 field with a finer step and three scattering orders. Point it at
any CUDA device; an H200 is the same command with a larger GPU.

The PNG is for looking at. ``*_linear.npz`` is relative radiance, not a
Beer-Lambert training label. Those labels stay in ``street3d.labels``.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Same projection constant as street3d/volume.glsl (vertical half-angle atan(0.397)).
FOV_Y = 0.397
# Droplet single-scatter albedo in the visible. Higher orders reuse it.
ALBEDO = 0.98
# Relative sun illuminance chosen so a Lambert albedo-1 surface has radiance 1.
SUN_E = 3.14159265
# (extinction scale, asymmetry, energy weight). Weights sum to 1.
# Later orders see a smaller extinction, which is the diffused light that
# keeps a thick cloud white instead of black.
ORDERS = (
    (1.00, 0.82, 0.50),
    (0.40, 0.35, 0.30),
    (0.12, 0.00, 0.20),
)
SKY_RGB = (0.55, 0.68, 0.92)
SUN_RGB = (1.00, 0.96, 0.90)
GROUND_RGB = (0.012, 0.045, 0.055)


def load_ground_tensor(path: Path | None, lx_m: float, ly_m: float, device: str) -> torch.Tensor | None:
    if path is None:
        return None
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        target_ar = lx_m / max(1e-6, ly_m)
        if w / h > target_ar:
            nw = int(round(h * target_ar))
            left = (w - nw) // 2
            im = im.crop((left, 0, left + nw, h))
        else:
            nh = int(round(w / target_ar))
            top = (h - nh) // 2
            im = im.crop((0, top, w, top + nh))
        arr = np.asarray(im, dtype=np.float32) / 255.0
    # sRGB to linear, flip vertically so +y is north (matching volume.glsl guv.y)
    lin = np.power(np.clip(arr, 0.0, 1.0), 2.2)[::-1].copy()
    return torch.from_numpy(lin).permute(2, 0, 1).unsqueeze(0).to(device)


def load_volume(path: Path, device: str):
    with np.load(path, allow_pickle=False) as archive:
        beta = torch.from_numpy(np.asarray(archive["beta"], dtype=np.float32))
        meta = json.loads(str(archive["metadata"]))
    if beta.ndim != 3:
        raise ValueError("beta must be [z, y, x]")
    return beta.to(device), meta


def sun_vector(elevation_deg: float, azimuth_deg: float) -> list[float]:
    """Match app.js: azimuth clockwise from north (+y), elevation above the horizon."""
    a = np.deg2rad(elevation_deg)
    b = np.deg2rad(azimuth_deg)
    return [float(np.sin(b) * np.cos(a)), float(np.cos(b) * np.cos(a)), float(np.sin(a))]


def _basis(yaw_deg: float, pitch_deg: float):
    a = np.deg2rad(yaw_deg)
    e = np.deg2rad(pitch_deg)
    c, s = np.cos(a), np.sin(a)
    v, w = np.cos(e), np.sin(e)
    forward = [c * v, s * v, -w]
    right = [s, -c, 0.0]
    up = [c * w, s * w, v]
    return forward, right, up


def preset_view(meta: dict, name: str, width: int, height: int, vert_scale: float = 1.0) -> dict:
    """Cameras from street3d/app.js preset(), in the viewer's display frame."""
    lx = meta["lx"] / 1000.0
    ly = meta["ly"] / 1000.0
    base = meta["base"] / 1000.0
    top = (meta["base"] + meta["depth"]) / 1000.0
    span = max(lx, ly)
    mid_z = 0.5 * (base + top) * vert_scale
    aspect = width / height
    table = {
        "oblique": (22.0, 25.0, span * 0.77, [-lx * 0.07, -ly * 0.015, mid_z], False),
        "top": (90.0, 90.0, max(ly * 0.56, lx * 0.53 / aspect) / FOV_Y, [0.0, 0.0, mid_z], True),
        "along": (0.0, 6.5, span * 0.72, [0.0, 0.0, mid_z], False),
        "side": (90.0, 9.0, span * 0.64, [0.0, 0.0, mid_z], False),
        "base": (8.0, -8.0 if base > 0.1 else 8.0, span * 0.38, [0.0, ly * 0.11, mid_z], False),
        "near": (39.0, 15.0, span * 0.22, [lx * 0.13, ly * 0.13, mid_z], False),
    }
    if name not in table:
        raise SystemExit(f"unknown preset {name!r}; choose from {', '.join(table)}")
    yaw, pitch, distance, target, top = table[name]
    forward, right, up = _basis(yaw, pitch)
    eye = [target[i] + forward[i] * (-distance) for i in range(3)]
    sun = sun_vector(38.0, 335.0)
    return {
        "kind": "phycloud-view",
        "preset": name,
        "width": int(width),
        "height": int(height),
        "eye": eye,
        "forward": forward,
        "right": right,
        "up": up,
        "ortho": distance * FOV_Y if top else 0.0,
        "fovY": FOV_Y,
        "sun": sun,
        "elevation": 38.0,
        "azimuth": 335.0,
        "gain": 1.0,
        "vertScale": float(vert_scale),
        "cloudType": meta.get("cloudType"),
        "seed": meta.get("seed"),
    }


def _sample(field: torch.Tensor, pts_sw_m: torch.Tensor, dx: float, dy: float, dz: float, base_m: float):
    """Trilinear sample. field is [C,Z,Y,X]; points are meters from the southwest corner."""
    _, nz, ny, nx = field.shape
    qx = pts_sw_m[..., 0] / (nx * dx) * 2.0 - 1.0
    qy = pts_sw_m[..., 1] / (ny * dy) * 2.0 - 1.0
    qz = (pts_sw_m[..., 2] - base_m) / (nz * dz) * 2.0 - 1.0
    grid = torch.stack((qx, qy, qz), dim=-1).view(1, 1, 1, -1, 3)
    sampled = F.grid_sample(
        field[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    return sampled[0, :, 0, 0, :].transpose(0, 1)


def _shift2d(field: torch.Tensor, dx_vox: float, dy_vox: float) -> torch.Tensor:
    """out[y, x] = field[y + dy, x + dx], zero outside the grid."""
    ny, nx = field.shape
    ys = torch.arange(ny, device=field.device, dtype=field.dtype) + dy_vox
    xs = torch.arange(nx, device=field.device, dtype=field.dtype) + dx_vox
    gy = ((ys + 0.5) / ny) * 2.0 - 1.0
    gx = ((xs + 0.5) / nx) * 2.0 - 1.0
    grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")
    grid = torch.stack((grid_x, grid_y), dim=-1)[None]
    return F.grid_sample(
        field[None, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )[0, 0]


def sun_and_zenith_tau(beta: torch.Tensor, dx: float, dz: float, sun: torch.Tensor):
    """Optical depth from each voxel center to the sun, and straight up.

    Swept from the top of the grid downward, the same direction the preview
    worker uses, but on the unquantized extinction.
    """
    nz, ny, nx = beta.shape
    sun_z = torch.clamp(sun[2], min=0.08)
    shift_x = float((sun[0] / sun_z) * (dz / dx))
    shift_y = float((sun[1] / sun_z) * (dz / dx))
    tau_above = torch.zeros((ny, nx), device=beta.device, dtype=beta.dtype)
    tau_sun = torch.empty_like(beta)
    tau_up = torch.empty_like(beta)
    zenith_above = torch.zeros((ny, nx), device=beta.device, dtype=beta.dtype)
    for z in range(nz - 1, -1, -1):
        slant = beta[z] * (dz / sun_z)
        vertical = beta[z] * dz
        tau_sun[z] = tau_above + 0.5 * slant
        tau_up[z] = zenith_above + 0.5 * vertical
        tau_above = tau_above + slant
        zenith_above = zenith_above + vertical
        if z > 0:
            tau_above = _shift2d(tau_above, -shift_x, -shift_y)
    column = zenith_above
    return tau_sun, tau_up, column


def _hg(cos_theta: torch.Tensor, g: float) -> torch.Tensor:
    g2 = g * g
    return (1.0 - g2) / torch.pow(1.0 + g2 - 2.0 * g * cos_theta, 1.5).clamp_min(1e-4)


def _source(tau_sun: torch.Tensor, tau_up: torch.Tensor, cos_theta: torch.Tensor, n_orders: int = 3) -> torch.Tensor:
    """In-scattered relative radiance for one unit of scattering optical depth.

    Combines multi-order Henyey-Greenstein direct lobes with an energy-calibrated
    isotropic multiple-scattering diffuse reflectance term so optically thick
    sunlit cloud crowns reach neutral cotton-white (~0.90 sRGB) in nadir & oblique views.
    """
    sun = tau_sun.new_tensor(SUN_RGB) * SUN_E
    sky = tau_up.new_tensor(SKY_RGB) * (0.45 * SUN_E)
    acc = torch.zeros(tau_sun.shape[0], 3, device=tau_sun.device, dtype=tau_sun.dtype)
    for idx, (scale, asymmetry, weight) in enumerate(ORDERS[:n_orders]):
        # Blend directional HG lobe with isotropic multiple-scattering floor on higher orders
        hg_p = _hg(cos_theta, asymmetry) / (4.0 * np.pi)
        iso_p = 1.0 / (4.0 * np.pi)
        phase = hg_p if idx == 0 else (0.45 * hg_p + 0.55 * iso_p)
        # Multiple-scattering amplification preserves bright sunlit cloud tops (single-scatter albedo ~0.99)
        ms_gain = 1.0 if idx == 0 else (3.6 if idx == 1 else 4.8)
        sun_t = torch.exp(-tau_sun * scale)
        sky_t = torch.exp(-tau_up * scale)
        acc = acc + weight * ms_gain * (
            sun[None, :] * (phase * sun_t)[:, None] + sky[None, :] * (sky_t * iso_p)[:, None]
        )
    return acc


def _sky(direction: torch.Tensor, sun: torch.Tensor) -> torch.Tensor:
    cos_sun = torch.clamp(torch.sum(direction * sun, dim=-1), min=0.0)
    height = torch.clamp(direction[..., 2], min=0.0)
    col = torch.empty(*direction.shape[:-1], 3, device=direction.device, dtype=direction.dtype)
    horizon = direction.new_tensor((0.635, 0.797, 0.925))
    zenith = direction.new_tensor((0.119, 0.393, 0.728))
    night = direction.new_tensor((0.036, 0.19, 0.494))
    mix_h = 1.0 - torch.exp(-height * 4.6)
    col[:] = horizon * (1.0 - mix_h)[..., None] + zenith * mix_h[..., None]
    t = ((height - 0.2) / 0.8).clamp(0.0, 1.0)
    mix_n = t * t * (3.0 - 2.0 * t)
    col = col * (1.0 - mix_n)[..., None] + night * mix_n[..., None]
    glow = (
        0.25 * cos_sun.pow(11.0)
        + 0.48 * cos_sun.pow(135.0).clamp(max=1.0)
        + 2.0 * cos_sun.pow(3700.0).clamp(max=1.0)
    )
    warm = direction.new_tensor((1.0, 0.83, 0.59))
    return col + warm * glow[..., None]


def _aabb_hits(origin, direction, low, high):
    t0 = (low - origin) / direction
    t1 = (high - origin) / direction
    near = torch.minimum(t0, t1)
    far = torch.maximum(t0, t1)
    entry = torch.clamp(near.max(dim=-1).values, min=0.0)
    exit_ = far.min(dim=-1).values
    return entry, exit_


def render(beta, meta, view, *, step_m: float | None = None, batch: int = 2048, n_orders: int = 3, ground_image: Path | None = None):
    device = beta.device
    dx = float(meta["dx"])
    dz = float(meta["dz"])
    base_m = float(meta["base"])
    depth_m = float(meta["depth"])
    lx_m = float(meta["lx"])
    ly_m = float(meta["ly"])
    gain = float(view.get("gain", 1.0))
    vs = float(view.get("vertScale", 1.0))
    beta = beta * gain
    sun = torch.tensor(view["sun"], device=device, dtype=beta.dtype)
    sun = sun / sun.norm().clamp_min(1e-8)
    tau_sun, tau_up, column = sun_and_zenith_tau(beta, dx, dz, sun)
    field = torch.stack((beta, tau_sun, tau_up), dim=0)
    del beta, tau_sun, tau_up

    width = int(view["width"])
    height = int(view["height"])
    eye = torch.tensor(view["eye"], device=device, dtype=field.dtype)
    forward = torch.tensor(view["forward"], device=device, dtype=field.dtype)
    right = torch.tensor(view["right"], device=device, dtype=field.dtype)
    up = torch.tensor(view["up"], device=device, dtype=field.dtype)
    forward = forward / forward.norm()
    ortho = float(view.get("ortho") or 0.0)
    fov = float(view.get("fovY") or FOV_Y)

    screen_x = (2.0 * (torch.arange(width, device=device) + 0.5) - width) / height
    screen_y = (height - 1.0 - 2.0 * torch.arange(height, device=device)) / height
    sx, sy = torch.meshgrid(screen_x, screen_y, indexing="xy")
    side = right * sx[..., None] + up * sy[..., None]
    if ortho > 0.0:
        origins = eye + side * ortho
        dirs = forward.expand_as(origins).contiguous()
    else:
        origins = eye.expand(height, width, 3).contiguous()
        dirs = forward + side * fov
        dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    # Display frame stretches z by vertScale, matching the viewer.
    low = torch.tensor([-lx_m / 2000.0, -ly_m / 2000.0, base_m / 1000.0 * vs], device=device, dtype=field.dtype)
    high = torch.tensor(
        [lx_m / 2000.0, ly_m / 2000.0, (base_m + depth_m) / 1000.0 * vs],
        device=device,
        dtype=field.dtype,
    )
    step = float(step_m if step_m is not None else 0.45 * min(dx, dz))
    image = torch.zeros(height, width, 3, device=device, dtype=field.dtype)
    flat_o = origins.reshape(-1, 3)
    flat_d = dirs.reshape(-1, 3)
    # Physical direction used for the phase function (undo the display stretch).
    phys_dir = torch.stack((flat_d[:, 0], flat_d[:, 1], flat_d[:, 2] / vs), dim=-1)
    phys_dir = phys_dir / phys_dir.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    cos_all = torch.sum(phys_dir * sun, dim=-1)

    safe_d = torch.where(flat_d.abs() < 1e-8, flat_d.new_full(flat_d.shape, 1e-8), flat_d)
    entry, exit_ = _aabb_hits(flat_o, safe_d, low, high)
    hit = exit_ > entry

    # Metres of physical path per kilometre of display-space ray.
    phys_per_km = torch.linalg.norm(torch.stack((flat_d[:, 0], flat_d[:, 1], flat_d[:, 2] / vs), dim=-1), dim=-1)
    step_km = (step / 1000.0) / phys_per_km.clamp_min(1e-8)

    column = column.clamp_min(0.0)
    ground_tex = load_ground_tensor(ground_image, lx_m, ly_m, str(device))
    for start in range(0, flat_o.shape[0], batch):
        stop = min(flat_o.shape[0], start + batch)
        idx = torch.arange(start, stop, device=device)
        o = flat_o[idx]
        d = flat_d[idx]
        vol = hit[idx]
        t0 = entry[idx]
        t1 = torch.where(vol, exit_[idx], entry[idx])
        h = step_km[idx]
        transmittance = torch.ones(idx.shape[0], device=device, dtype=field.dtype)
        radiance = torch.zeros(idx.shape[0], 3, device=device, dtype=field.dtype)
        cos_theta = cos_all[idx]
        n_steps = 0
        if bool(vol.any()):
            span = torch.where(vol, t1 - t0, torch.zeros_like(t0))
            n_steps = int(math.ceil(min(4096.0, float(span.max() / h.min())))) + 1
            n_steps = max(1, min(n_steps, 4096))
        for chunk in range(0, n_steps, 64):
            count = min(64, n_steps - chunk)
            ks = torch.arange(chunk, chunk + count, device=device)
            t = t0[:, None] + (ks[None, :] + 0.5) * h[:, None]
            alive = t < t1[:, None]
            pos = o[:, None, :] + d[:, None, :] * t[..., None]
            z_phys_m = pos[..., 2] / vs * 1000.0
            x_sw = pos[..., 0] * 1000.0 + lx_m * 0.5
            y_sw = pos[..., 1] * 1000.0 + ly_m * 0.5
            pts = torch.stack((x_sw, y_sw, z_phys_m), dim=-1)
            sampled = _sample(field, pts.reshape(-1, 3), dx, dx, dz, base_m).reshape(idx.shape[0], count, 3)
            extinction = sampled[..., 0].clamp_min(0.0)
            optical = extinction * step
            scatter = _source(
                sampled[..., 1].reshape(-1).clamp_min(0.0),
                sampled[..., 2].reshape(-1).clamp_min(0.0),
                cos_theta.repeat_interleave(count),
                n_orders,
            )
            scatter = scatter.reshape(idx.shape[0], count, 3)
            # Outside the box grid_sample is 0, so those steps add nothing.
            tau_steps = optical * alive
            reached = torch.cumsum(tau_steps, dim=1)
            tau_before = reached - tau_steps
            t_step = transmittance[:, None] * torch.exp(-tau_before)
            weight = (1.0 - torch.exp(-tau_steps)) * alive
            radiance = radiance + (t_step[..., None] * weight[..., None] * ALBEDO * scatter).sum(dim=1)
            transmittance = transmittance * torch.exp(-tau_steps.sum(dim=1))
            if float(transmittance.max()) < 0.004:
                break
        # Ground plane at z = 0 in the display frame (sea level).
        goes_down = d[:, 2] < -1e-5
        t_ground = torch.where(goes_down, -o[:, 2] / d[:, 2].clamp(max=-1e-5), t1 + 1.0)
        on_ground = goes_down & ((~vol) | (t_ground > t0))
        if bool(on_ground.any()):
            gpos = o + d * t_ground[:, None]
            gx = (gpos[:, 0] * 1000.0 + lx_m * 0.5) / lx_m * 2.0 - 1.0
            gy = (gpos[:, 1] * 1000.0 + ly_m * 0.5) / ly_m * 2.0 - 1.0
            ggrid = torch.stack((gx, gy), dim=-1)[None, None]
            tau_g = F.grid_sample(
                column[None, None], ggrid, mode="bilinear", padding_mode="zeros", align_corners=False
            )[0, 0, 0]
            # Slanted shadow offset from cloud base to ground
            sh_x = gpos[:, 0] + (base_m / 1000.0) * sun[0] / torch.clamp(sun[2], min=0.08)
            sh_y = gpos[:, 1] + (base_m / 1000.0) * sun[1] / torch.clamp(sun[2], min=0.08)
            sgx = (sh_x * 1000.0 + lx_m * 0.5) / lx_m * 2.0 - 1.0
            sgy = (sh_y * 1000.0 + ly_m * 0.5) / ly_m * 2.0 - 1.0
            sgrid = torch.stack((sgx, sgy), dim=-1)[None, None]
            tau_s = F.grid_sample(
                column[None, None], sgrid, mode="bilinear", padding_mode="zeros", align_corners=False
            )[0, 0, 0].clamp_min(0.0)
            direct_t = 0.78 * torch.exp(-0.42 * tau_s) + 0.22 * torch.exp(-0.16 * tau_s)
            if ground_tex is not None:
                in_dom = (gx >= -1.0) & (gx <= 1.0) & (gy >= -1.0) & (gy <= 1.0)
                sampled_g = F.grid_sample(
                    ground_tex, ggrid, mode="bilinear", padding_mode="border", align_corners=False
                )[0, :, 0, :].transpose(0, 1)
                sky_irr = field.new_tensor((0.88, 0.96, 1.08))
                sun_irr = (1.0 - 0.18 * sky_irr) / 0.82
                irr = 0.18 * sky_irr[None, :] + 0.82 * sun_irr[None, :] * direct_t[:, None]
                lit_map = sampled_g * irr * (0.84 + 0.24 * torch.clamp(sun[2], min=0.0))
                sea_fallback = field.new_tensor(GROUND_RGB) * (direct_t[:, None] * torch.clamp(sun[2], min=0.0) * SUN_E / np.pi + 0.35)
                ground = torch.where(in_dom[:, None], lit_map, sea_fallback)
            else:
                direct = torch.exp(-tau_g.clamp_min(0.0)) * torch.clamp(sun[2], min=0.0)
                ground = field.new_tensor(GROUND_RGB) * (direct[:, None] * SUN_E / np.pi + 0.35)
            radiance = torch.where(on_ground[:, None], radiance + transmittance[:, None] * ground, radiance)
            transmittance = torch.where(on_ground, torch.zeros_like(transmittance), transmittance)
        # Rays that leave upward still see the sky.
        sky_dir = phys_dir[idx]
        radiance = radiance + transmittance[:, None] * _sky(sky_dir, sun)
        image.reshape(-1, 3)[idx] = radiance
    return image


def display_srgb(linear: torch.Tensor) -> np.ndarray:
    """Soft shoulder around 0.85, then sRGB, matching the viewer's display curve."""
    x = linear.clamp_min(0.0)
    knee = (x - 0.85).clamp_min(0.0)
    x = torch.minimum(x, x.new_full((), 0.85)) + 0.148 * (1.0 - torch.exp(-knee / 0.148))
    x = x.clamp(0.0, 1.0)
    srgb = torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(1e-8).pow(1.0 / 2.4) - 0.055)
    return (srgb.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume", type=Path, required=True, help="streets.npz with float32 beta")
    parser.add_argument("--out", type=Path, required=True, help="PNG path; a linear npz is written beside it")
    parser.add_argument("--view", type=Path, help="camera JSON from the web viewer's 出图 button")
    parser.add_argument("--preset", default="oblique", choices=("oblique", "top", "near", "along", "side", "base"))
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--height", type=int, default=0)
    parser.add_argument("--vert-scale", type=float, default=1.0)
    parser.add_argument("--gain", type=float, default=None)
    parser.add_argument("--step-m", type=float, default=0.0, help="physical step; default 0.45 of the smaller cell")
    parser.add_argument("--ground-image", type=Path, default=None, help="optional RGB map projected onto ground plane")
    parser.add_argument("--orders", type=int, default=3, choices=(1, 2, 3), help="multiple-scattering orders")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0 = auto max)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    beta, meta = load_volume(args.volume, args.device)
    if args.view:
        view = json.loads(args.view.read_text(encoding="utf-8"))
        if args.width:
            view["width"] = args.width
        if args.height:
            view["height"] = args.height
        if args.gain is not None:
            view["gain"] = args.gain
    else:
        width = args.width or 1280
        height = args.height or 720
        view = preset_view(meta, args.preset, width, height, args.vert_scale)
        if args.gain is not None:
            view["gain"] = args.gain
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    linear = render(beta, meta, view, step_m=args.step_m or None, n_orders=args.orders, ground_image=args.ground_image)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(display_srgb(linear), mode="RGB").save(args.out)
    sidecar = {
        "role": "visualization",
        "not_a_training_label": True,
        "volume": str(args.volume),
        "cloudType": meta.get("cloudType"),
        "seed": meta.get("seed"),
        "dx_m": meta.get("dx"),
        "dz_m": meta.get("dz"),
        "shape_zyx": list(beta.shape),
        "step_m": args.step_m or 0.45 * min(float(meta["dx"]), float(meta["dz"])),
        "orders": [list(item) for item in ORDERS],
        "view": view,
        "device": args.device,
    }
    linear_path = args.out.with_name(args.out.stem + "_linear.npz")
    np.savez_compressed(linear_path, rgb=linear.detach().float().cpu().numpy(), metadata=json.dumps(sidecar))
    args.out.with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    print(json.dumps({"png": str(args.out), "linear": str(linear_path), "device": args.device, "shape": list(linear.shape)}, indent=2))


if __name__ == "__main__":
    main()
