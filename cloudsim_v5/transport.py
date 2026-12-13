"""Nadir radiative transfer. Exact Beer terms are kept separate from closures."""
import math
import torch
import torch.nn.functional as F
from .config import GROUND_FOG_KINDS, ICE_KINDS, STRATOCUMULUS_KINDS, WAVE_KINDS
from .weather import Volume, volume


def linear(rgb):
    return torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def display(rgb):
    x = rgb.clamp(0.0, 1.0)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(1e-8) ** (1 / 2.4) - 0.055)


def grid(v, x, y):
    h, w = v.beta.shape[-2:]
    return torch.stack(
        ((x - v.left) * (2 / (v.ds * (w - 1))) - 1, (y - v.top) * (2 / (v.ds * (h - 1))) - 1), -1
    )


def sample(field, coords):
    return F.grid_sample(field[None, None], coords[None], align_corners=True, padding_mode="border")[
        0, 0
    ]


def refine(weather, p, bounds):
    """Resolve entrainment detail below the dynamical mesh, in WORLD coordinates.

    Physically decouples smooth multiple-scattered cloud cores from richly textured
    turbulent entrainment margins and humid-halo translucent fractus cloudlets.
    The same continuous extinction is used on view, illumination and shadow rays.
    All perturbations precede ray integration, none are painted on the final RGB.
    """
    ds = weather.scene.grid_m
    if p.kind in ("haze", "uniform_mist"):
        return volume(weather, p, bounds)
    a, b, c, d = bounds
    dx = ds / 2 if p.kind in ICE_KINDS else ds / 3
    left, top = math.floor(a / dx) - 1, math.floor(b / dx) - 1
    w = math.ceil(c / dx) - left + 2
    h = math.ceil(d / dx) - top + 2
    y, x = torch.meshgrid(
        (torch.arange(h, device=weather.device) + top) * dx,
        (torch.arange(w, device=weather.device) + left) * dx,
        indexing="ij",
    )
    n = weather.noise
    scale = min(1.55, max(0.65, p.cell / 168.0))
    aspect = 4.8 if p.kind in ICE_KINDS else (1.55 if p.kind in WAVE_KINDS else 1.22)

    # Fetch core volume with enough world halo for smooth core-mask & fractus-halo evaluation
    core = volume(weather, p, (a - 96, b - 96, c + 96, d + 96))
    # Compute smooth column optical depth on core grid to distinguish thick smooth cores
    # from thin turbulent entrainment margins (100% world-coordinate deterministic).
    tau_core_grid = core.beta.sum(0) * core.dz
    tau_smooth_grid = blur(tau_core_grid, max(1.2, min(4.5, 24.0 / core.ds)))
    g_base = grid(core, x, y)
    tau_local = sample(tau_smooth_grid, g_base).clamp_min(0.0)
    # core_mask: 0 at thin edges/gaps, -> 1 inside thick optically solid cores (tau >= ~8)
    core_mask = (1.0 - torch.exp(-tau_local / 5.5)).clamp(0.0, 1.0)
    edge_mask = 1.0 - core_mask

    # Multi-scale coherent billowing eddy:
    # - Thick core gets gentle macro-only displacement (keeps cloud heart plump & smooth)
    # - Cloud margins get rich, crisp 4-octave turbulent entrainment curl & wispy tendrils
    def eddy_macro(i):
        return 7.5 * n(x, y, 36.0 * scale, i, aspect, p.turn) + 3.2 * n(
            x, y, 16.5 * scale, i + 1, aspect, 0.44 + p.turn
        )

    def eddy_edge(i):
        return (
            3.0 * n(x, y, 14.0 * scale, i + 2, 1.25, -0.52 + p.turn)
            + 1.35 * n(x, y, 6.5 * scale, i + 12, 1.15, 0.78 + p.turn)
            + 0.50 * n(x, y, 3.2 * scale, i + 15, 1.08, -0.95 + p.turn)
        )

    base_amp = {
        "fog": 0.34,
        "mist": 0.30,
        "radiation_fog": 0.28,
        "advection": 0.38,
        "valley": 0.34,
        "cirrus": 0.44,
        "cirrocumulus": 0.54,
        "cirrostratus": 0.32,
        "anvil": 0.48,
        "cellular": 0.56,
        "veil": 0.52,
        "ribbon": 0.54,
        "waves": 0.46,
        "lee_waves": 0.30,
        "altocumulus": 0.54,
        "altostratus": 0.30,
        "stratocumulus": 0.52,
        "stratocumulus_sheet": 0.46,
        "stratocumulus_rolls": 0.52,
        "broken_stratocumulus": 0.56,
        "stratocumulus_lenticularis": 0.32,
        "stratocumulus_castellanus": 0.60,
        "stratocumulus_cumulogenitus": 0.56,
        "congestus": 0.68,
        "open_cell": 0.64,
    }.get(p.kind, 0.58)

    # Core uses gentle 0.42x warp; edges get full rich multi-scale turbulent entrainment warp
    macro_w = base_amp * (0.42 + 0.58 * edge_mask)
    edge_w = base_amp * (0.12 + 1.05 * edge_mask)
    xx = x + (macro_w * eddy_macro(83) + edge_w * eddy_edge(83)).clamp(-36, 36)
    yy = y + (macro_w * eddy_macro(86) + edge_w * eddy_edge(86)).clamp(-36, 36)

    g = grid(core, xx, yy)
    beta = F.grid_sample(core.beta[None], g[None], align_corners=True, padding_mode="border")[0]

    # Rich multi-scale texture at cloud edges, very subtle creamy smoothness in thick cores
    wisp_broad = n(xx, yy, 20.0 * scale, 89, aspect, p.turn)
    wisp_med = n(xx, yy, 9.2 * scale, 90, 1.25, 0.35 + p.turn)
    wisp_fine = n(xx, yy, 4.2 * scale, 91, 1.12, -0.42 + p.turn)
    wisp_micro = n(x, y, 2.2 * scale, 92, 1.05, 0.68 + p.turn)
    rough_core = 0.045 * wisp_broad + 0.025 * wisp_med
    rough_edge = 0.14 * wisp_broad + 0.12 * wisp_med + 0.095 * wisp_fine + 0.055 * wisp_micro
    rough = core_mask * rough_core + edge_mask * rough_edge
    beta.mul_(torch.exp((base_amp * rough - 0.008 * base_amp**2).clamp(-0.95, 0.85)))

    # Edge-only wispy entrainment shredding (feathers outer fringes richly without touching thick cores)
    if p.kind not in GROUND_FOG_KINDS and p.kind not in ("cirrostratus", "altostratus"):
        edge_strength = (
            0.35
            if p.kind in ("lee_waves", "stratocumulus_lenticularis", "veil")
            else 0.72
            if p.kind in STRATOCUMULUS_KINDS or p.kind in WAVE_KINDS
            else 0.76
        )
        beta_ref = max(1e-4, 0.012 * p.loading * weather.scene.strength)
        margin_mask = torch.exp(-beta / beta_ref) * (0.25 + 0.75 * edge_mask)
        wisp_env = 0.42 * wisp_broad + 0.34 * wisp_med + 0.24 * wisp_fine + 0.14 * wisp_micro
        # Rich feathery modulation [0.15..1.55] on thin margins — crisp delicate wisps, zero hard cutoff
        feather = torch.sigmoid(1.85 * wisp_env + 0.25) * 1.50
        beta = beta * ((1.0 - margin_mask * edge_strength) + margin_mask * edge_strength * feather)

    # Physically coupled small translucent fractus cloudlets ("小碎半透明碎云"):
    # Form organically in the humid entrainment halo around main clouds and across humid gaps,
    # with fine multi-scale wispy internal texture and soft semi-transparent optical depth.
    if (
        p.kind in STRATOCUMULUS_KINDS
        or p.kind in WAVE_KINDS
        or p.kind in ("cumulus", "streets", "cellular", "open_cell", "congestus", "altocumulus", "floccus")
    ) and p.kind not in ("stratocumulus_lenticularis", "lee_waves"):
        # Broad humid halo (~55 m blur) around existing clouds: strongest in outer skirts & nearby gaps
        halo_grid = blur(tau_core_grid.clamp_max(12.0), max(2.0, min(7.0, 56.0 / core.ds)))
        halo_val = sample(halo_grid, g_base).clamp_min(0.0)
        # Peaks near cloud flanks and humid gaps (suppresses inside thick cores where core_mask -> 1)
        humid_env = (1.0 - torch.exp(-halo_val / 1.4)) * (1.0 - core_mask).pow(1.6)
        # Two-scale organic fractus cloudlets (small 35-75 m shreds + tiny 14-30 m wisps)
        # Keep warp amplitude/wavelength <= 0.22 so domain warp stays diffeomorphic (zero caustic rings)
        f_warp_x = x + 9.0 * n(x, y, 42.0 * scale, 100, 1.45, p.turn)
        f_warp_y = y + 9.0 * n(x, y, 42.0 * scale, 101, 1.45, -0.4 + p.turn)
        patch_gate = torch.sigmoid(1.9 * n(f_warp_x, f_warp_y, 120.0 * scale, 102, 1.45, p.turn) - 0.10)
        shred_med = n(f_warp_x, f_warp_y, 36.0 * scale, 103, 1.65, p.turn + 0.12)
        shred_small = n(f_warp_x, f_warp_y, 15.0 * scale, 104, 1.40, p.turn - 0.35)
        shred_fine = n(x, y, 6.5 * scale, 105, 1.18, p.turn + 0.55)
        shred_sig = 0.52 * shred_med + 0.36 * shred_small + 0.24 * shred_fine
        # Smooth sparse fractus puffs with rich internal feathery texture (tau ~ 0.08..1.8)
        fractus_2d = (
            patch_gate
            * humid_env
            * (0.31 * F.softplus((shred_sig - 0.48) / 0.25) - 0.022).clamp_min(0.0)
        )
        # Distribute fractus vertically in the lower-mid cloud belt (f ~ 0.15..0.55)
        nz_b = beta.shape[0]
        f_z = ((torch.arange(nz_b, device=beta.device) + 0.5) / nz_b)[:, None, None]
        z_fractus = torch.exp(-((f_z - 0.32) / 0.16).square())
        z_fractus = z_fractus / (z_fractus.sum() * core.dz).clamp_min(1e-6)
        # Scale by physical loading & strength so strength=0 still yields exact 0 extinction
        fractus_tau = 1.85 * p.loading * weather.scene.strength * fractus_2d
        beta = beta + z_fractus * fractus_tau

    return Volume(beta, left * dx, top * dx, dx, p)

def march(v, scene, x, y, z0, *, keep=False, initial=None):
    """Midpoint quadrature of beta ds on rays starting at (x,y,z0).

    Constant beta per vertical bin and bilinear in x/y. Projected step length
    scales with the resolved mesh. 'keep' stores depth to the centre of each bin.
    """
    sx, sy = scene.slope
    dz, mu = v.dz, scene.mu
    count = max(1, math.ceil(math.hypot(sx, sy) * dz / (scene.ray_step * v.ds)))
    coords = grid(v, x, y)
    h, w = v.beta.shape[-2:]
    slopes = coords.new_tensor([2 * sx / ((w - 1) * v.ds), 2 * sy / ((h - 1) * v.ds)])
    tau = torch.zeros_like(x) if initial is None else initial.clone()
    partial = []
    for k in reversed(range(v.beta.shape[0])):
        inc = torch.zeros_like(tau)
        for j in range(count):
            z = v.profile.base + (k + (j + 0.5) / count) * dz
            inc += sample(v.beta[k], coords + (z - z0) * slopes)
        inc.mul_(dz / (mu * count))
        if keep:
            partial.append(tau + 0.5 * inc)
        tau += inc
    return tau, partial[::-1]


def illuminated(weather, p, limits, x, y, z0, *, capture=False, above=None):
    """Request only the world region crossed by rays, even for remote cirrus."""
    sx, sy = weather.scene.slope
    a, b, c, d = limits
    z1, z2 = p.base - z0, p.base + p.depth - z0
    bounds = (
        a + min(z1 * sx, z2 * sx),
        b + min(z1 * sy, z2 * sy),
        c + max(z1 * sx, z2 * sx),
        d + max(z1 * sy, z2 * sy),
    )
    v = refine(weather, p, bounds)
    total, beam = march(v, weather.scene, x, y, z0, keep=capture, initial=above)
    if capture:
        return v, beam
    return total


def mesh(device, left, top, h, w, ds):
    y, x = torch.meshgrid(
        torch.arange(h, device=device) * ds + top,
        torch.arange(w, device=device) * ds + left,
        indexing="ij",
    )
    return x, y, (left, top, left + (w - 1) * ds, top + (h - 1) * ds)


def _cloud_top_relief(v, scene):
    """Compute macro-scale volumetric cloud-top slope illumination (Marshak 3D effect).

    Because real clouds are multiple-scattering media, light diffuses over ~40-100 m
    inside each puff: each rounded puff exhibits ONE smooth sunlit side and ONE soft
    cool-gray shaded side, never sharp terrain-like ravines or crumpled-foil creases.
    """
    nz = v.beta.shape[0]
    dz = v.dz
    tau_acc = torch.zeros_like(v.beta[0])
    z_acc = torch.zeros_like(v.beta[0])
    w_acc = torch.zeros_like(v.beta[0])
    for k in reversed(range(nz)):
        z = (k + 0.5) * dz
        inc = v.beta[k] * dz
        w = torch.exp(-0.85 * tau_acc) * (-torch.expm1(-0.85 * inc))
        z_acc += w * z
        w_acc += w
        tau_acc += inc
    z_skin = z_acc / (w_acc + 0.12)
    # Broad macro Gaussian blur (~36 m in world units) suppresses all high-frequency
    # interior wrinkles so shading follows the smooth macro curvature of each cloud puff.
    sigma_vox = max(2.2, min(10.0, 36.0 / v.ds))
    z_macro = blur(z_skin, sigma_vox)
    pad_z = F.pad(z_macro[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    gx = (pad_z[1:-1, 2:] - pad_z[1:-1, :-2]) / (2.0 * v.ds)
    gy = (pad_z[2:, 1:-1] - pad_z[:-2, 1:-1]) / (2.0 * v.ds)
    # Gentle volumetric puff-slope gain: smooth bright lit side vs soft shaded side
    relief_gain = 0.65
    nx_n = -gx * relief_gain
    ny_n = -gy * relief_gain
    inv_norm = torch.rsqrt(1.0 + nx_n.square() + ny_n.square())
    sx, sy = scene.slope
    sun_inv = 1.0 / math.sqrt(1.0 + sx * sx + sy * sy)
    sun_x, sun_y, sun_z = sx * sun_inv, sy * sun_inv, sun_inv
    ndotl = ((nx_n * sun_x + ny_n * sun_y + sun_z) * inv_norm).clamp(0.15, 1.0)
    slope_factor = (ndotl / max(0.30, sun_z)).clamp(0.56, 1.26)

    # Very subtle macro dome-height lift (no harsh dark interior grooves)
    z_env = blur(z_macro, sigma_vox * 1.8)
    rel_h = (z_macro - z_env) / max(45.0, 0.30 * v.profile.depth)
    ao = (0.97 + 0.08 * torch.tanh(1.2 * rel_h)).clamp(0.88, 1.06)
    return slope_factor, ao


def view_layer(weather, layers, index, x, y, limits):
    """Integrate vertical optical depth, dual-octave solar visibility, and 3D cloud-top relief."""
    p = layers[index]
    cfg = weather.scene
    sx, sy = cfg.slope
    z0 = p.base + 0.5 * p.depth
    a, b, c, d = limits
    ds = max(cfg.grid_m / 3, cfg.gsd_m)
    mx, my = abs(sx) * p.depth / 2 + ds, abs(sy) * p.depth / 2 + ds
    left, top = math.floor((a - mx) / ds) * ds, math.floor((b - my) / ds) * ds
    w, h = math.ceil((c + mx - left) / ds) + 1, math.ceil((d + my - top) / ds) + 1
    xx, yy, box = mesh(x.device, left, top, h, w, ds)
    higher = torch.zeros_like(xx)
    for upper in layers[index + 1 :]:
        higher += illuminated(weather, upper, box, xx, yy, z0) * (1 - upper.g**2) / (1 - p.g**2)
    v, beam = illuminated(weather, p, box, xx, yy, z0, capture=True, above=higher)
    del v
    # Request a small world halo around limits so 3D cloud-top normal & crevice AO are tile-invariant
    halo = max(120.0, 12.0 * max(cfg.grid_m / 2, cfg.gsd_m))
    v = refine(weather, p, (a - halo, b - halo, c + halo, d + halo))
    uv = grid(v, x, y)
    tau = torch.zeros_like(x)
    lit_direct = torch.zeros_like(x)
    lit_multi = torch.zeros_like(x)
    weight_d = torch.zeros_like(x)
    weight_m = torch.zeros_like(x)
    zsum = torch.zeros_like(x)
    kappa = 1 - p.g**2
    # Direct single-scatter attenuates faster than diffuse multiple scattering (Nubis dual-octave)
    k_dir = min(0.54, max(0.34, 1.55 * kappa))
    k_mul = 0.58 * kappa
    for k in reversed(range(len(beam))):
        z = p.base + (k + 0.5) * v.dz
        inc = sample(v.beta[k], uv) * v.dz
        uv_sun = torch.stack(
            (
                (x - left - sx * (z - z0)) * (2 / (ds * (w - 1))) - 1,
                (y - top - sy * (z - z0)) * (2 / (ds * (h - 1))) - 1,
            ),
            -1,
        )
        at_cloud = sample(beam[k], uv_sun)
        contrib_d = torch.exp(-k_dir * tau) * (-torch.expm1(-k_dir * inc))
        contrib_m = torch.exp(-k_mul * tau) * (-torch.expm1(-k_mul * inc))
        lit_direct += contrib_d * torch.exp(-k_dir * at_cloud)
        lit_multi += contrib_m * torch.exp(-k_mul * at_cloud)
        weight_d += contrib_d
        weight_m += contrib_m
        zsum += inc * z
        tau += inc
    beam_lit = 0.44 * (lit_direct / weight_d.clamp_min(1e-8)) + 0.56 * (lit_multi / weight_m.clamp_min(1e-8))

    if p.kind in GROUND_FOG_KINDS or p.kind in ("haze", "cirrus", "cirrostratus", "altostratus", "veil"):
        ao = torch.ones_like(x)
        return tau, beam_lit, zsum, ao

    slope_grid, ao_grid = _cloud_top_relief(v, cfg)
    slope_f = sample(slope_grid, uv)
    ao = sample(ao_grid, uv)
    # Smoothly ramp 3D normal-slope & crevice AO only as cloud becomes optically solid (tau > 4..12)
    # so translucent outer skirts remain luminous and airy with zero dark edge ring.
    solid_w = (1.0 - torch.exp(-0.15 * tau)).pow(1.45)
    zenith_w = min(1.0, cfg.sun_zenith_deg / 18.0)
    eff_w = solid_w * (0.25 + 0.75 * zenith_w)
    # On semi-transparent flanks, prevent slope_f from dipping too dark
    slope_soft = torch.lerp(slope_f.clamp(0.62, 1.25), slope_f, solid_w)
    light = (beam_lit * ((1.0 - eff_w) + eff_w * slope_soft)).clamp(0.0, 1.36)
    ao = (1.0 - solid_w) + solid_w * ao
    return tau, light, zsum, ao


def blur(value, sigma):
    """Finite support for exact tile halos."""
    if sigma < 0.3:
        return value
    r = math.ceil(3 * sigma)
    x = torch.arange(-r, r + 1, device=value.device, dtype=value.dtype)
    kernel = torch.exp(-0.5 * (x / sigma).square())
    kernel /= kernel.sum()
    tmp = value.reshape(-1, 1, *value.shape[-2:])
    tmp = F.conv2d(F.pad(tmp, (r, r, 0, 0), mode="replicate"), kernel.view(1, 1, 1, -1))
    tmp = F.conv2d(F.pad(tmp, (0, 0, r, r), mode="replicate"), kernel.view(1, 1, -1, 1))
    return tmp.reshape_as(value)


def sigmas(cfg):
    return min(12.0, 9.0 / cfg.gsd_m), min(16.0, 21.0 / cfg.gsd_m)


def transfer(clear, weather, layers, left, top):
    """Return channel-first supervision on a padded output tile in linear units."""
    cfg = weather.scene
    near, far = sigmas(cfg)
    x, y, box = mesh(clear.device, left, top, *clear.shape[-2:], cfg.gsd_m)
    zero = torch.zeros_like(x)
    one = torch.ones_like(clear)
    tau, tau_s, haze, fog, zsum = [zero.clone() for _ in range(5)]
    up, down, detail, sky_beam, total_up, scatter_down = [one.clone() for _ in range(6)]
    path = torch.zeros_like(clear)
    wavelengths = clear.new_tensor([0.645, 0.555, 0.470])[:, None, None]
    sun_tint = clear.new_tensor([1.03, 1.00, 0.94])[:, None, None]
    sky_tint = clear.new_tensor([0.75, 0.83, 0.95])[:, None, None]
    for i, p in enumerate(layers):
        col, light, z, ao = view_layer(weather, layers, i, x, y, box)
        sun = illuminated(weather, p, box, x, y, 0.0) if cfg.sun_zenith_deg else col
        tau += col
        tau_s += sun
        zsum += z
        if p.kind == "haze":
            haze += col
        elif p.kind in GROUND_FOG_KINDS:
            fog += col
        chroma = (wavelengths / 0.55) ** (-p.angstrom)
        v, s = col * chroma, sun * chroma
        kappa = 1.0 - p.g**2
        up *= torch.exp(-v)
        down *= torch.exp(-s)
        detail *= torch.exp(-kappa * v)
        sky_beam *= torch.exp(-kappa * s)
        transmitted = 2.0 / (2.0 + (1 - p.g) * v)
        total_up *= transmitted
        scatter_down *= 2.0 / (2.0 + (1 - p.g) * s)
        if p.kind in GROUND_FOG_KINDS or p.kind == "haze":
            tint = (
                [0.69, 0.74, 0.80]
                if p.kind == "haze"
                else [0.80, 0.85, 0.91]
                if p.kind == "uniform_mist"
                else [0.81, 0.84, 0.88]
                if p.kind in ("mist", "radiation_fog")
                else [0.79, 0.81, 0.83]
            )
            air = clear.new_tensor(tint)[:, None, None]
            path = path * transmitted + (1.0 - torch.exp(-v)) * air * (0.64 + 0.36 * light)
            detail *= torch.exp(-(1 - kappa) * v)
            total_up *= (0.22 * transmitted + 0.78 * torch.exp(-v)) / transmitted
        else:
            # Solid-core delta-Eddington reflectance: optically thick cores reach realistic
            # opaque cloud albedo while thin wispy edges remain smoothly translucent.
            tau_eff = (1.0 - p.g) * v
            if p.kind in ICE_KINDS or p.kind in ("thin", "veil", "ribbon", "altostratus"):
                r = tau_eff / (1.55 * cfg.mu + tau_eff)
                diffuse_light = (0.34 + 0.22 * (1.0 - torch.exp(-0.20 * col))) * ao
                source = r * (diffuse_light * sky_tint + 0.74 * light * sun_tint)
            else:
                r = (1.55 * tau_eff) / (0.82 * cfg.mu + 1.55 * tau_eff)
                # Strong 3D sunlit-face vs. cool blue-gray shadowed-flank contrast
                # with crevice ambient occlusion (ao) and Beer-Powder edge softening.
                powder = 1.0 - 0.10 * torch.exp(-0.45 * col)
                diffuse_light = (0.28 + 0.18 * (1.0 - torch.exp(-0.18 * col))) * ao
                direct_term = 0.72 * light * powder
                source = r * (diffuse_light * sky_tint + direct_term * sun_tint)
                # Solid cores also attenuate diffuse ground bleed-through cleanly
                core_block = torch.exp(-0.18 * v)
                detail *= 0.45 + 0.55 * core_block
                total_up *= (0.35 * transmitted + 0.65 * torch.exp(-0.65 * kappa * v)) / transmitted
            path = transmitted * path + source
    diffuse_sky = 0.16
    ground = diffuse_sky + (1.0 - diffuse_sky) * (
        sky_beam + 0.62 * blur((scatter_down - sky_beam).clamp_min(0), far)
    )
    ground = ground.clamp(0.0, 1.0)
    surface = clear * ground
    adjacency = (total_up - detail).clamp_min(0.0) * blur(surface, near)
    gain = ground * detail
    radiance = clear * gain + adjacency + path
    return {
        "tau": tau,
        "tau_sun": tau_s,
        "tau_haze": haze,
        "tau_fog": fog,
        "tau_cloud": (tau - haze - fog).clamp_min(0.0),
        "height_m": torch.where(tau > 0.01, zsum / tau.clamp_min(0.01), 0.0),
        "height_valid": (tau > 0.01).float(),
        "t_up": up,
        "t_down": down,
        "t_detail": detail,
        "irradiance": ground,
        "path": path,
        "adjacency": adjacency,
        "radiance": radiance,
        "opacity": 1.0 - detail.mean(0),
        "shadow": 1.0 - ground.mean(0),
        "valid": (radiance <= 1.0).all(0).float(),
    }
