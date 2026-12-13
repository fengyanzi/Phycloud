"""Nadir radiative transfer. Exact Beer terms are kept separate from closures."""
import math
import torch
import torch.nn.functional as F
from .config import GROUND_FOG_KINDS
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

    The same continuous extinction is used on view, illumination and shadow rays.
    All perturbations precede ray integration, none are painted on the final RGB.
    """
    ds = weather.scene.grid_m
    if p.kind == "haze":
        return volume(weather, p, bounds)
    a, b, c, d = bounds
    dx = ds / 3 if p.kind != "cirrus" else ds / 2
    left, top = math.floor(a / dx) - 1, math.floor(b / dx) - 1
    w = math.ceil(c / dx) - left + 2
    h = math.ceil(d / dx) - top + 2
    y, x = torch.meshgrid(
        (torch.arange(h, device=weather.device) + top) * dx,
        (torch.arange(w, device=weather.device) + left) * dx,
        indexing="ij",
    )
    n = weather.noise
    scale = min(1.6, max(0.65, p.cell / 168.0))
    aspect = 5.0 if p.kind == "cirrus" else 1.22

    def eddy(i):
        return (
            6.7 * n(x, y, 21 * scale, i, aspect, p.turn)
            + 3.35 * n(x, y, 9.8 * scale, i + 1, aspect, 0.44 + p.turn)
            + 1.7 * n(x, y, 4.6 * scale, i + 2, aspect, -0.52 + p.turn)
        )

    amp = {
        "fog": 0.36,
        "mist": 0.30,
        "advection": 0.40,
        "valley": 0.34,
        "cirrus": 0.41,
        "cellular": 0.64,
        "veil": 0.66,
        "ribbon": 0.62,
        "waves": 0.58,
        "open_cell": 0.80,
    }.get(p.kind, 0.83)
    xx = x + amp * eddy(83).clamp(-31, 31)
    yy = y + amp * eddy(86).clamp(-31, 31)
    rough = 0.105 * n(xx, yy, 11.0 * scale, 89, aspect, p.turn) + 0.07 * n(
        x, y, 5.0 * scale, 90, aspect, p.turn
    )
    core = volume(weather, p, (a - 40, b - 40, c + 40, d + 40))
    g = grid(core, xx, yy)
    # Interpolate columns together. Fine variations change liquid loading,
    # and therefore both optical depth and lighting.
    beta = F.grid_sample(core.beta[None], g[None], align_corners=True, padding_mode="border")[0]
    beta.mul_(torch.exp(amp * rough - 0.008 * amp**2))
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


def view_layer(weather, layers, index, x, y, limits):
    """Integrate vertical optical depth and scatterer-weighted solar visibility."""
    p = layers[index]
    cfg = weather.scene
    sx, sy = cfg.slope
    z0 = p.base + 0.5 * p.depth
    a, b, c, d = limits
    # Shear the beam grid rather than interpolating a shadow at every step.
    # Each optical path remains straight across the entire volume.
    ds = max(cfg.grid_m / 3, cfg.gsd_m)
    mx, my = abs(sx) * p.depth / 2 + ds, abs(sy) * p.depth / 2 + ds
    left, top = math.floor((a - mx) / ds) * ds, math.floor((b - my) / ds) * ds
    w, h = math.ceil((c + mx - left) / ds) + 1, math.ceil((d + my - top) / ds) + 1
    xx, yy, box = mesh(x.device, left, top, h, w, ds)
    higher = torch.zeros_like(xx)
    for upper in layers[index + 1 :]:
        higher += illuminated(weather, upper, box, xx, yy, z0) * (1 - upper.g**2) / (1 - p.g**2)
    v, beam = illuminated(weather, p, box, xx, yy, z0, capture=True, above=higher)
    # Keep the vertical mesh invariant to changes of solar geometry, including
    # floating-point interpolation of the advected fields on a finite grid.
    del v
    v = refine(weather, p, limits)
    uv = grid(v, x, y)
    tau = torch.zeros_like(x)
    lit = torch.zeros_like(x)
    weight = torch.zeros_like(x)
    zsum = torch.zeros_like(x)
    kappa = 1 - p.g**2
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
        contrib = torch.exp(-kappa * tau) * (-torch.expm1(-kappa * inc))
        lit += contrib * torch.exp(-kappa * at_cloud)
        weight += contrib
        zsum += inc * z
        tau += inc
    return tau, lit / weight.clamp_min(1e-8), zsum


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
    for i, p in enumerate(layers):
        col, light, z = view_layer(weather, layers, i, x, y, box)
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
        # Approximate conservative two-stream slab plus 3D directional shading.
        # Use the view cosine (=1) for all surface-to-sensor transmissions.
        transmitted = 2.0 / (2.0 + (1 - p.g) * v)
        total_up *= transmitted
        scatter_down *= 2.0 / (2.0 + (1 - p.g) * s)
        if p.kind in GROUND_FOG_KINDS or p.kind == "haze":
            tint = (
                [0.69, 0.74, 0.80]
                if p.kind == "haze"
                else [0.78, 0.82, 0.86]
                if p.kind == "mist"
                else [0.79, 0.81, 0.83]
            )
            air = clear.new_tensor(tint)[:, None, None]
            path = path * transmitted + (1.0 - torch.exp(-v)) * air * (0.63 + 0.37 * light)
            # Extinction of ground detail in a fog/aerosol column.
            detail *= torch.exp(-(1 - kappa) * v)
            total_up *= (0.22 * transmitted + 0.78 * torch.exp(-v)) / transmitted
        else:
            r = (1 - p.g) * v / (2 * cfg.mu + (1 - p.g) * v)
            # The directional contribution is integrated in the volume. The
            # diffuse source is a closure, not a multiple-scattering solution.
            diffuse_light = 0.52 + 0.33 * (1.0 - torch.exp(-0.16 * col))
            source = r * (diffuse_light + 0.58 * light)
            path = transmitted * path + source
    # Direct solar plus forward-scattered and diffuse skylight. Keep physical
    # direct transmittance separate from these effective transport coefficients.
    diffuse_sky = 0.17
    ground = diffuse_sky + (1.0 - diffuse_sky) * (
        sky_beam + 0.70 * blur((scatter_down - sky_beam).clamp_min(0), far)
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
