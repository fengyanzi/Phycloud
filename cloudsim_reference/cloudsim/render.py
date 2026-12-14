"""Radiative compositing of cloud / haze layers over a clear image.

All radiometry is done on linearised reflectance. Per RGB channel and layer:

* Two-stream reflectance of a conservative scattering slab
  ``R = (1-g)tau / (2 mu0 + (1-g)tau)`` and total transmittance ``1 - R``.
* Of the transmitted light only the delta-scaled direct part
  ``exp(-(1-g^2) tau)`` keeps ground detail sharp; the rest is diffuse and
  reaches the sensor as a spatially smoothed copy of the ground.
* Cloud shadows: the same layer projected along the sun direction attenuates
  the direct solar beam while preserving the parent cloud's fractal silhouette.
* Haze (boundary-layer aerosol / fog): Koschmieder ``L t + A (1 - t)`` with
  wavelength-dependent ``tau`` (Angstrom law) and an adjacency blur.
* Cloud bodies: bright, billowing multiple-scattered tops with soft
  cotton-like edge transitions and subtle volume shading without rock-like
  grey craters or cyan color casts.
"""
import math
from dataclasses import asdict, dataclass

import torch

from .fields import LayerSpec, cloud_top_height
from .ops import crop, gaussian_blur, linear_to_srgb, soft_clip, srgb_to_linear

WAVELENGTHS_UM = (0.645, 0.555, 0.470)  # R, G, B


@dataclass
class Illumination:
    sun_zenith_deg: float = 40.0
    sun_azimuth_deg: float = 135.0      # clockwise from image "up"
    sky_fraction: float = 0.16          # skylight share in cloud shadows (lower = deeper shadow)
    sky_color: tuple = (0.88, 0.96, 1.08)
    cloud_white: float = 1.05           # linear radiance of a thick sunlit cloud top
    cloud_ambient: float = 0.55         # high multiple-scattering ambient inside cloud body

    def to_dict(self) -> dict:
        d = asdict(self)
        d["sky_color"] = list(self.sky_color)
        return d

    @property
    def mu0(self) -> float:
        return math.cos(math.radians(self.sun_zenith_deg))

    @property
    def sun_dir(self) -> tuple[float, float]:
        """Unit image-plane vector (x right, y down) pointing towards the sun."""
        az = math.radians(self.sun_azimuth_deg)
        return math.sin(az), -math.cos(az)

    def shadow_offset(self, altitude_px: float) -> tuple[int, int]:
        """Pixel offset (dx, dy) at which a ground pixel samples its shadowing cloud."""
        d = altitude_px * math.tan(math.radians(self.sun_zenith_deg))
        sx, sy = self.sun_dir
        return round(sx * d), round(sy * d)


def _spectral(tau: torch.Tensor, angstrom: float) -> torch.Tensor:
    lam = torch.tensor(WAVELENGTHS_UM, device=tau.device, dtype=tau.dtype)
    return tau[None] * ((lam / 0.55) ** (-angstrom)).view(3, 1, 1)


def _slab(tau_l: torch.Tensor, g: float, mu: float):
    """Reflectance, sharp (direct) and diffuse transmittance of a cloud slab."""
    scaled = (1.0 - g) * tau_l
    refl = scaled / (2.0 * mu + scaled)
    sharp = torch.exp(-(1.0 - g * g) * tau_l / mu)
    diffuse = (1.0 - refl - sharp).clamp_min(0.0)
    return refl, sharp, diffuse


def _radiative_smooth(tau: torch.Tensor, sigma: float) -> torch.Tensor:
    """Smooth optical depth inside the cloud only (normalised convolution).

    Multiple scattering homogenises reflected light below the radiative
    smoothing scale, but does not push the cloud boundary outwards.
    """
    if sigma < 0.3:
        return tau
    support = 1.0 - torch.exp(-tau / 2.0)
    num = gaussian_blur(tau, sigma)
    den = gaussian_blur(support, sigma).clamp_min(1e-3)
    return support * num / den


def _convective_relative_height(tau: torch.Tensor, cells: torch.Tensor | None, spec: LayerSpec) -> torch.Tensor:
    """Normalized 3D cloud-top column height shared by cloud-top lighting and ground shadow."""
    fill = -torch.expm1(-tau / max(0.36 * float(spec.tau), 1e-3))
    if spec.tau < 10.0:
        # Optically soft mist/cloud puffs: C^infinity smooth profile at tau->0 (no singular rim bevels!)
        height = 0.78 * fill
    else:
        height = 0.72 * (fill + 1e-4).pow(0.55)
    if cells is not None:
        interior = 1.0 - torch.exp(-tau / max(2.2, 0.22 * float(spec.tau)))
        height = height + 0.40 * interior * torch.sigmoid(1.35 * cells)
    return height


def _cloud_lighting(spec: LayerSpec, fields: dict, illum: Illumination, margin: int, h: int, w: int) -> torch.Tensor:
    """Physically unified directional 3D volume shading across convective cloud domes.

    Uses the exact same 3D cloud-top relief ``_convective_relative_height`` and solar
    vector ``illum.sun_dir`` as the ray-marched ground shadow, aligning sunlit cloud
    crowns, softly shaded leeward slopes, and ground shadows to a single light source.
    """
    c_scale = spec.cell_scale if spec.cell_scale > 0 else 0.16 * min(h, w)
    sigma = min(max(2.2, 0.020 * c_scale), 28.0)
    pad = min(margin, math.ceil(0.25 * c_scale + 4.0 * sigma) + 2)

    tau = crop(fields["tau"], margin - pad, margin - pad, h + 2 * pad, w + 2 * pad)
    cells = crop(fields["cells"], margin - pad, margin - pad, h + 2 * pad, w + 2 * pad) if "cells" in fields else None

    rel_h = _convective_relative_height(tau, cells, spec)
    height = spec.thickness_px * gaussian_blur(rel_h, sigma)

    # Fine cotton-turret micro-relief on dense interiors
    if cells is not None:
        fine_sigma = min(max(1.4, 0.009 * c_scale), 3.8)
        interior = 1.0 - torch.exp(-tau / 4.5)
        height = height + 0.12 * spec.thickness_px * interior * gaussian_blur(cells, fine_sigma)

    gy, gx = torch.gradient(height)
    sx, sy = illum.sun_dir
    tan_z = math.tan(math.radians(illum.sun_zenith_deg))

    # Surface normal (-gx, -gy, 1) dotted with solar ray: >1 on sun-facing slopes, <1 on shadow-facing slopes
    direct = (1.0 - tan_z * (sx * gx + sy * gy)) / torch.sqrt(1.0 + gx.square() + gy.square())
    direct = direct.clamp(0.42, 1.38)

    # Gentle up-sun turret screening (taller sunward domes softly shade leeward slopes/valleys)
    obstruction = torch.zeros_like(height)
    ys = torch.arange(height.shape[0], device=tau.device)
    xs = torch.arange(height.shape[1], device=tau.device)
    for dist in (0.09 * c_scale, 0.21 * c_scale):
        iy = (ys + round(dist * sy)).clamp(0, height.shape[0] - 1)
        ix = (xs + round(dist * sx)).clamp(0, height.shape[1] - 1)
        excess = height[iy[:, None], ix] - height - dist / max(tan_z, 0.15)
        obstruction = torch.maximum(obstruction, excess)
    screen = -torch.expm1(-obstruction / max(0.18 * spec.thickness_px, 0.8))
    direct = direct * (1.0 - 0.75 * spec.self_shadow * screen)

    # Soft saddle/crevice ambient occlusion between coalesced cloud puffs
    reach = max(1, round(0.11 * c_scale))
    hollow = torch.zeros_like(height)
    for axis, coords in ((0, ys), (1, xs)):
        ahead = height.index_select(axis, (coords + reach).clamp_max(coords.numel() - 1))
        behind = height.index_select(axis, (coords - reach).clamp_min(0))
        hollow = torch.maximum(hollow, torch.minimum(ahead, behind) - height)
    enclosure = -torch.expm1(-hollow / max(0.18 * spec.thickness_px, 0.8))
    if spec.name == "cellular_bank":
        dense = (tau / 0.80).clamp(0.0, 1.0)
        direct = direct * (1.0 - 0.65 * spec.self_shadow * dense * enclosure)
        weight = min(max(spec.relief_contrast, 0.24), 0.90) * (-torch.expm1(-tau / 0.55))
        lit = (1.0 + weight * (direct - 1.0)).clamp(0.46, 1.34)
    else:
        dense = ((tau - 3.5) / 10.0).clamp(0.0, 1.0)
        direct = direct * (1.0 - 0.55 * spec.self_shadow * dense * enclosure)
        # Smoothly fade 3D relief out in thin translucent fringes so edges stay pure feathery cotton
        weight = min(max(spec.relief_contrast, 0.18), 0.72) * (-torch.expm1(-tau / 3.2))
        lit = (1.0 + weight * (direct - 1.0)).clamp(0.68, 1.26)
    return crop(gaussian_blur(lit, 1.0), pad, pad, h, w)


def _street_relative_height(tau, cells, spec):
    """Condensing column height in units of the street's vertical extent."""
    fill = -torch.expm1(-tau / max(0.42 * spec.tau, 1e-3))
    height = 0.74 * fill.sqrt()
    if cells is not None:
        height = height + 0.66 * fill * torch.sigmoid(1.6 * cells)
    return height


def _ray_shadow_column(spec, fields, illum, margin, h, w, height_fn, max_rel_h: float = 1.40, levels: int = 5):
    """Integrate optical depth at successive 3D column heights along the solar ray."""
    total = torch.zeros_like(crop(fields["tau"], margin, margin, h, w))
    slab = max_rel_h / levels
    for level in range(levels):
        altitude = spec.altitude_px + level * slab * spec.thickness_px
        dx, dy = illum.shadow_offset(altitude)
        reach = max(abs(dx), abs(dy))
        if reach > margin:
            # Custom canvases may provide just the base-level shadow margin.
            dx, dy = round(dx * margin / reach), round(dy * margin / reach)
        y, x = margin + dy, margin + dx
        tau = crop(fields["tau"], y, x, h, w)
        cells = crop(fields["cells"], y, x, h, w) if "cells" in fields else None
        height = height_fn(tau, cells, spec)
        depth = (height - level * slab).clamp_min(0.0)
        if level < levels - 1:
            depth = depth.clamp_max(slab)
        # The shares sum to the source optical depth. A shallow wisp
        # casts just one weak shadow; a tall bank extends its shadow down-sun.
        total += tau * (depth / height.clamp_min(1e-8))
    return total


def _street_top_light(spec, fields, illum, margin, h, w):
    """Relative direct illumination of resolved cumulus tops and their lee slopes."""
    cell = max(3.0, spec.cell_scale)
    sigma = max(0.8, 0.048 * cell)
    pad = min(margin, math.ceil(0.26 * cell + 4 * sigma) + 2)

    def patch(field):
        return crop(field, margin - pad, margin - pad, h + 2 * pad, w + 2 * pad)

    tau = patch(fields["tau"])
    cells = patch(fields["cells"]) if "cells" in fields else None
    height = _street_relative_height(tau, cells, spec)
    height = spec.thickness_px * gaussian_blur(height, sigma)
    # The upward normal of z(x,y) is (-dz/dx, -dz/dy, 1). The sun vector
    # uses image coordinates, including positive y downwards.
    gy, gx = torch.gradient(height)
    sx, sy = illum.sun_dir
    tan_z = math.tan(math.radians(illum.sun_zenith_deg))
    direct = (1.0 - tan_z * (sx * gx + sy * gy)) / torch.sqrt(1.0 + gx.square() + gy.square())
    direct = direct.clamp(0.0, 1.40)
    # A taller up-sun turret can screen a neighbouring fold. Sample the ray
    # on the extended canvas so a frame edge does not interrupt the shadow.
    obstruction = torch.zeros_like(height)
    ys = torch.arange(height.shape[0], device=tau.device)
    xs = torch.arange(height.shape[1], device=tau.device)
    for distance in (0.10 * cell, 0.26 * cell):
        iy = (ys + round(distance * sy)).clamp(0, height.shape[0] - 1)
        ix = (xs + round(distance * sx)).clamp(0, height.shape[1] - 1)
        excess = height[iy[:, None], ix] - height - distance / max(tan_z, 1e-3)
        obstruction = torch.maximum(obstruction, excess)
    screen = -torch.expm1(-obstruction / max(0.12 * spec.thickness_px, 0.5))
    direct = direct * (1.0 - spec.self_shadow * screen)
    reach = max(1, round(0.13 * cell))
    hollow = torch.zeros_like(height)
    for axis, coords in ((0, ys), (1, xs)):
        ahead = height.index_select(axis, (coords + reach).clamp_max(coords.numel() - 1))
        behind = height.index_select(axis, (coords - reach).clamp_min(0))
        hollow = torch.maximum(hollow, torch.minimum(ahead, behind) - height)
    enclosure = -torch.expm1(-hollow / max(0.13 * spec.thickness_px, 0.5))
    # Thin fragments get their tone mainly from transmission. Dense cloud
    # faces receive direct light here and diffuse ambient light in render().
    weight = spec.relief_contrast * (-torch.expm1(-tau / 4.0))
    dense = ((tau - 5.0) / 12.0).clamp(0.0, 1.0)
    direct = direct * (1.0 - spec.self_shadow * dense * enclosure)
    weight = weight * (1.0 - 0.28 * dense.square() * (3.0 - 2.0 * dense))
    return crop(1.0 + weight * (direct - 1.0), pad, pad, h, w)


def _direct_beam_from_above(spec, above, illum: Illumination, margin: int, h: int, w: int, mu0: float) -> torch.Tensor:
    """Unscattered solar beam reaching ``spec`` after the clouds above it.

    The sample is shifted by the altitude gap, the same geometry as a ground
    shadow but only across the air between the two layers. An empty ``above``
    returns ones, so a single cloud layer is unchanged.
    """
    ref = above[0][1]["tau"] if above else None
    if ref is None:
        raise RuntimeError("direct beam requested with no upper layer")
    beam = torch.ones(3, h, w, device=ref.device, dtype=ref.dtype)
    for upper, fields in above:
        dz = float(upper.altitude_px - spec.altitude_px)
        if dz < 2.0:
            continue
        dx, dy = illum.shadow_offset(dz)
        dx = int(max(-margin, min(margin, dx)))
        dy = int(max(-margin, min(margin, dy)))
        tau_u = crop(fields["tau"], margin + dy, margin + dx, h, w)
        direct = torch.exp(-(1.0 - upper.g * upper.g) * _spectral(tau_u, upper.angstrom) / max(mu0, 0.15))
        penumbra = (0.0025 * dz / max(mu0, 0.15) + 0.6) / max(upper.shadow_sharpness, 1.0)
        beam = beam * gaussian_blur(direct, penumbra).clamp(0.0, 1.0)
    return beam


def _cloud_top_incident(beam: torch.Tensor, illum: Illumination) -> torch.Tensor:
    """Illumination of a cloud top relative to a clear-sky value of 1.

    Full sun stays exactly 1. In shadow the top is lit by diffuse sky, a bit
    brighter than the ground because neighbouring cloud faces still scatter.
    """
    sky = torch.tensor(illum.sky_color, device=beam.device, dtype=beam.dtype).view(3, 1, 1)
    sky = sky / sky.mean().clamp_min(1e-3)
    ambient = max(float(illum.sky_fraction), 0.46)
    return beam + (1.0 - beam) * (ambient * sky)


def render(
    clear_srgb: torch.Tensor,
    layers: list[tuple[LayerSpec, dict]],
    illum: Illumination,
    margin: int,
    noise_dn: float = 0.0,
    generator: torch.Generator | None = None,
) -> dict:
    """Composite ``layers`` (spec, canvas fields from ``layer_fields``) over a (3,H,W) sRGB image in [0,1]."""
    _, h, w = clear_srgb.shape
    device, dtype = clear_srgb.device, clear_srgb.dtype
    mu0 = illum.mu0
    sky = torch.tensor(illum.sky_color, device=device, dtype=dtype).view(3, 1, 1)
    f = illum.sky_fraction
    sun = (1.0 - f * sky) / (1.0 - f)  # clear-sky irradiance normalised to 1
    frame = lambda x: crop(x, margin, margin, h, w)  # noqa: E731

    hazes = [(s, t) for s, t in layers if s.kind == "haze"]
    clouds = sorted(((s, t) for s, t in layers if s.kind == "cloud"), key=lambda st: st[0].altitude_px)

    # 1. Ground irradiance with cloud shadows (crisp silhouettes aligned with the parent cloud).
    t_down = torch.ones(3, h, w, device=device, dtype=dtype)
    for spec, fields in clouds:
        tau_c = fields["tau"]
        if not spec.casts_shadow:
            continue
        dx, dy = illum.shadow_offset(spec.altitude_px)
        if max(abs(dx), abs(dy)) > margin:
            raise ValueError(f"shadow offset {(dx, dy)} exceeds margin {margin}")
        if spec.name == "streets" and spec.thickness_px > 0:
            shadow_column = _ray_shadow_column(spec, fields, illum, margin, h, w, _street_relative_height, 1.40, levels=5)
        elif spec.thickness_px > 0:
            shadow_column = _ray_shadow_column(spec, fields, illum, margin, h, w, _convective_relative_height, 1.15, levels=10)
        else:
            shadow_column = crop(tau_c, margin + dy, margin + dx, h, w)
        tau_s = _spectral(shadow_column * spec.shadow_darkness, spec.angstrom)
        _, direct, diffuse = _slab(tau_s, spec.g, mu0)
        # Direct-beam loss creates a sharp shadow matching the cloud;
        # only a small fraction of forward-scattered diffuse light reaches the shadow core.
        sharp_factor = max(spec.shadow_sharpness, 1.0)
        diff_sigma = min(0.18 * spec.altitude_px / sharp_factor, 96.0)
        diff_weight = 1.0 / (sharp_factor ** 0.8)
        trans = direct + diff_weight * gaussian_blur(diffuse, diff_sigma)
        penumbra = (0.0035 * spec.altitude_px / mu0 + 0.8) / sharp_factor
        t_down = t_down * gaussian_blur(trans, penumbra).clamp(0.0, 1.0)
    irradiance = f * sky + (1.0 - f) * sun * t_down
    radiance = srgb_to_linear(clear_srgb) * irradiance

    # 2. Boundary-layer haze between ground and clouds.
    haze_trans = torch.ones_like(radiance)
    for spec, fields in hazes:
        t = torch.exp(-_spectral(frame(fields["tau"]), spec.angstrom))
        a = spec.adjacency * (1.0 - t)
        mixed = radiance * (1.0 - a) + gaussian_blur(radiance, spec.adjacency_px) * a
        airlight = torch.tensor(spec.airlight, device=device, dtype=dtype).view(3, 1, 1)
        radiance = mixed * t + airlight * (1.0 - t)
        haze_trans = haze_trans * t

    # 3. Cloud layers, bottom to top. A lower top is lit only by the direct
    # beam that the clouds above it transmit; single-layer scenes have no
    # cloud above, so the incident factor is identically 1.
    sharp_total = torch.ones_like(radiance)
    tau_total = torch.zeros(h, w, device=device, dtype=dtype)
    for index, (spec, fields) in enumerate(clouds):
        above = clouds[index + 1 :]
        if above:
            beam = _direct_beam_from_above(spec, above, illum, margin, h, w, mu0)
        else:
            beam = torch.ones(3, h, w, device=device, dtype=dtype)
        incident = _cloud_top_incident(beam, illum)
        tau = frame(fields["tau"])
        tau_total += tau
        # Keep radiative smoothing tight (<= 1.2 px) so the cloud center retains the
        # exact same crisp cotton-billow definition as the cloud edges.
        tau_rs = _radiative_smooth(tau, min(spec.radiative_smooth_px, 1.2))
        refl, _, _ = _slab(_spectral(tau_rs, spec.angstrom), spec.g, mu0)
        _, sharp, _ = _slab(_spectral(tau, spec.angstrom), spec.g, mu0)
        if spec.tau >= 14.0:
            # Moderate opacity boost restricted strictly to the deep updraft cores (`tau_rs > 8.5`),
            # modulated by dome crest height so inter-cloud saddles retain subtle depth while
            # the semi-transparent edge skirt (`0 < tau < 8.5`) stays pure two-stream transmittance.
            dome_opaque = ((tau_rs - 8.5).clamp_min(0.0) / 10.5).clamp_max(1.0) ** 1.35
            if "cells" in fields:
                crest = torch.sigmoid((2.0 if spec.name in ("streets", "scattered_heads") else 1.35) * frame(fields["cells"]))
                lo_w, hi_w = (0.26, 0.92) if spec.name in ("streets", "scattered_heads") else (0.48, 0.62)
                dome_opaque = dome_opaque * (lo_w + hi_w * crest)
            boost_scale = 0.40 if spec.name in ("streets", "scattered_heads") else 0.32
            refl = refl + (1.0 - refl) * (boost_scale * dome_opaque).unsqueeze(0)
        diffuse = (1.0 - refl - sharp).clamp_min(0.0)
        near = gaussian_blur(radiance, min(spec.forward_blur_px, 3.5))
        far = gaussian_blur(radiance, max(8.0, min(0.06 * spec.altitude_px, 16.0)))
        below = radiance * sharp + diffuse * (0.75 * near + 0.25 * far)
        # Ground <-> cloud-base inter-reflection.
        below = below / (1.0 - refl * far.mean(0, keepdim=True)).clamp_min(0.25)

        if spec.name == "streets" and spec.thickness_px > 0:
            lit = _street_top_light(spec, fields, illum, margin, h, w)
        elif spec.thickness_px > 0:
            lit = _cloud_lighting(spec, fields, illum, margin, h, w)
            core_boost = 1.0 + 0.04 * (1.0 - torch.exp(-tau_rs / 8.0))
            lit = core_boost * lit
        else:
            lit = torch.ones_like(tau)
        # Direct-beam self-shading fades out where an upper cloud has already
        # removed the sun; diffuse sky does not cast those crevices.
        lit = 1.0 + (lit - 1.0) * beam.mean(0)
        a = 0.36 if spec.name == "cellular_bank" else illum.cloud_ambient
        tint = torch.tensor(spec.tint, device=device, dtype=dtype).view(3, 1, 1)
        # Subtle warm-crest vs. pearl-fold chromatic micro-variation so even bright
        # white cloud cores have organic non-uniform white tones without blue cast.
        warm_delta = (lit - 1.0).clamp(-0.25, 0.25)
        micro_tint = torch.stack(
            [1.0 + 0.04 * warm_delta, 1.0 + 0.01 * warm_delta, 1.0 - 0.04 * warm_delta],
            dim=0,
        )
        body = illum.cloud_white * incident * tint * micro_tint * (a + (1.0 - a) * lit[None])
        radiance = below + refl * body
        sharp_total = sharp_total * sharp

    out = linear_to_srgb(soft_clip(radiance, knee=0.85))
    if noise_dn > 0:
        noise = torch.randn(out.shape, generator=generator, device=device, dtype=dtype)
        out = out + noise * (noise_dn / 255.0) * torch.sqrt(0.25 + out)
    out = out.clamp(0.0, 1.0)

    return {
        "cloudy": out,
        # share of ground detail no longer directly visible (cloud + haze)
        "opacity": 1.0 - (sharp_total * haze_trans).mean(0),
        # relative loss of ground irradiance
        "shadow": (1.0 - irradiance.mean(0)).clamp(0.0, 1.0),
        "tau": tau_total,
    }
