"""All distances are in metres. Profiles are simulation priors, not observations."""
import math
import re
from dataclasses import dataclass, replace
import numpy as np


@dataclass(frozen=True)
class Layer:
    kind: str
    base: float
    depth: float
    radius_um: float
    cell: float
    aspect: float
    bias: float
    lift: float
    g: float = 0.85
    angstrom: float = 0.0
    loading: float = 1.0
    turn: float = 0.0


# Base height, active depth, effective radius, cell pitch, anisotropy,
# mean saturation forcing, peak updraft (m/s).
PROFILES = {
    "haze": Layer("haze", 0, 650, 0, 620, 1.8, 0, 0, 0.68, 1.18),
    "fog": Layer("fog", 0, 95, 7.5, 340, 1.65, 0.02, 0.10, 0.84, 0.09),
    "thin": Layer("thin", 1650, 162, 11, 220, 1.6, 0.08, 0.32),
    "cirrus": Layer("cirrus", 8300, 440, 32, 175, 6.5, 0.02, 0.18, 0.76),
    "cumulus": Layer("cumulus", 820, 425, 12, 330, 1.14, -0.55, 3.1),
    "wispy": Layer("wispy", 690, 210, 11, 154, 1.75, -0.39, 0.78),
    "stratus": Layer("stratus", 515, 230, 10, 330, 1.3, 0.47, 0.55),
    "floccus": Layer("floccus", 1140, 120, 12, 104, 1.38, -0.24, 0.68),
    "streets": Layer("streets", 680, 320, 12, 210, 1.5, -0.29, 2.3),
    "veil": Layer("veil", 1420, 142, 11, 175, 1.9, 0.15, 0.23),
    "cellular": Layer("cellular", 625, 390, 11, 142, 1.21, 0.18, 2.5),
    "heads": Layer("heads", 665, 270, 12, 174, 1.23, -1.53, 2.7),
    # Extended organization priors migrated from CloudAtlas into the 3D moist solver.
    "mist": Layer("mist", 0, 115, 8.0, 460, 1.55, -0.18, 0.08, 0.83, 0.16),
    "advection": Layer("advection", 0, 175, 8.5, 540, 2.15, -0.05, 0.14, 0.84, 0.09),
    "valley": Layer("valley", 0, 145, 8.0, 440, 1.45, -0.14, 0.10, 0.84, 0.10),
    "open_cell": Layer("open_cell", 610, 460, 12, 520, 1.08, -0.46, 2.7),
    "waves": Layer("waves", 1760, 290, 10.5, 260, 1.95, -0.24, 0.52),
    "ribbon": Layer("ribbon", 1820, 215, 11, 230, 2.4, 0.04, 0.26),
}

GROUND_FOG_KINDS = frozenset(("fog", "mist", "advection", "valley"))
GROUND_KINDS = GROUND_FOG_KINDS | frozenset(("haze",))
CONVECTIVE_KINDS = frozenset(("heads", "cumulus", "streets", "cellular", "open_cell"))

EXTENDED_TYPES = ("mist", "advection", "valley", "open_cell", "waves", "ribbon")
CLOUD_TYPES = tuple(PROFILES)[:9] + ("mixed",) + EXTENDED_TYPES

RECIPES = {
    "veil_cumulus": (("heads", 1.0), ("veil", 1.0)),
    # One continuous liquid volume from thin cellular layer to rising towers.
    "cellular_cumulus": (("cellular", 1.0),),
    "haze_cumulus_cirrus": (("haze", 0.3), ("cumulus", 0.84), ("cirrus", 0.68)),
    "thin_cumulus": (("cumulus", 0.86), ("thin", 0.72)),
    "haze_stratus_cirrus": (("haze", 0.3), ("stratus", 0.84), ("cirrus", 0.65)),
    "wispy_thin_cirrus": (("wispy", 0.9), ("thin", 0.68), ("cirrus", 0.75)),
}
MIXED_RECIPES = tuple(RECIPES)

TYPE_LABELS = {
    "haze": "区域性霾",
    "fog": "贴地雾海",
    "mist": "斑块薄雾",
    "advection": "平流雾带",
    "valley": "河谷薄雾",
    "thin": "薄幕云",
    "ribbon": "高空薄云带",
    "cirrus": "羽状卷云",
    "cumulus": "散积云",
    "wispy": "丝缕碎云",
    "stratus": "破碎层云",
    "floccus": "絮状积云",
    "streets": "积云云街",
    "cellular_cumulus": "密集胞状积云",
    "cellular": "密集胞状积云",
    "open_cell": "开放胞状云",
    "waves": "波状云列",
    "veil_cumulus": "薄幕与积云",
    "thin_cumulus": "薄云与浅积云",
    "haze_cumulus_cirrus": "霾、积云与卷云",
    "haze_stratus_cirrus": "霾、层云与卷云",
    "wispy_thin_cirrus": "丝缕、薄幕与卷云",
}


def parse_custom_recipe(spec: str):
    """Parse ascending non-overlapping multi-layer recipes like 'mist=0.7+streets+cirrus=0.45'."""
    parts = spec.split("+")
    if not 2 <= len(parts) <= 5 or len(spec) > 120:
        raise ValueError("custom recipe must combine 2 to 5 layers with '+'")
    layout = []
    prev_top = 0.0
    for part in parts:
        match = re.fullmatch(r"([a-z_]+)(?:=([0-9](?:[.][0-9]{1,4})?))?", part.strip())
        if not match:
            raise ValueError(f"invalid layer token {part!r}; expected layer or layer=weight")
        kind = match.group(1)
        if kind == "cellular_cumulus":
            kind = "cellular"
        weight = float(match.group(2) or 1.0)
        if kind not in PROFILES or not (0.0 < weight <= 3.0):
            raise ValueError(f"unknown layer {kind!r} or weight outside (0, 3]")
        p = PROFILES[kind]
        if p.base < prev_top:
            raise ValueError(
                f"layers must ascend without overlap: {kind} base {p.base} m < previous top {prev_top} m"
            )
        prev_top = p.base + p.depth
        layout.append((kind, weight))
    return tuple(layout)


@dataclass(frozen=True)
class Scene:
    seed: int = 2035
    gsd_m: float = 2.0
    origin_m: tuple[float, float] = (0.0, 0.0)
    cloud_amount: float = 0.5
    strength: float = 1.0
    scale_factor: float = 1.0
    sun_zenith_deg: float = 35.0
    sun_azimuth_deg: float = 292.0
    wind_deg: float = 25.0
    wind_speed: float = 4.0
    shear: float = 1.5
    steps: int = 8
    grid_m: float = 8.0
    levels: int = 16
    ray_step: float = 0.75
    tile: int = 1024

    def __post_init__(self):
        if len(self.origin_m) != 2 or not all(
            math.isfinite(v)
            for v in (
                *self.origin_m,
                self.sun_azimuth_deg,
                self.wind_deg,
                self.shear,
                self.wind_speed,
                self.strength,
                self.gsd_m,
            )
        ):
            raise ValueError("invalid metric or angular parameter")
        if not (
            0 < self.gsd_m
            and 0 <= self.cloud_amount <= 1
            and self.strength >= 0
            and 0.3 <= self.scale_factor <= 3
            and 0 <= self.sun_zenith_deg <= 75
            and 0 <= self.wind_speed <= 40
            and abs(self.shear) <= 12
        ):
            raise ValueError("check GSD, amount, scale, strength, solar zenith or wind")
        if not all(isinstance(v, int) for v in (self.seed, self.levels, self.tile, self.steps)):
            raise ValueError("seed, levels, tile and steps must be integers")
        if not (
            0 <= self.seed < 2**63
            and 0 <= self.steps <= 32
            and 4 <= self.levels <= 64
            and 2 <= self.grid_m <= 64
            and 0.05 <= self.ray_step <= 2
            and self.tile >= 32
        ):
            raise ValueError("check seed, steps, levels, grid_m, ray_step or tile")

    @property
    def slope(self):
        a = math.radians(self.sun_azimuth_deg)
        d = math.tan(math.radians(self.sun_zenith_deg))
        return d * math.sin(a), -d * math.cos(a)

    @property
    def mu(self):
        return math.cos(math.radians(self.sun_zenith_deg))


def profiles(scene, cloud_type, recipe):
    if "+" in cloud_type:
        if recipe is not None:
            raise ValueError("recipe cannot be combined with custom '+' layout")
        layout = parse_custom_recipe(cloud_type)
        resolved = cloud_type
    elif cloud_type in MIXED_RECIPES and recipe is None:
        layout = RECIPES[cloud_type]
        resolved = cloud_type
    else:
        if cloud_type not in CLOUD_TYPES:
            raise ValueError(f"choose from {CLOUD_TYPES} or a '+' multi-layer recipe")
        rng = np.random.default_rng(scene.seed)
        if cloud_type == "mixed":
            if recipe is None:
                recipe = str(rng.choice(MIXED_RECIPES))
            if recipe not in RECIPES:
                raise ValueError(f"choose from {MIXED_RECIPES}")
            layout = RECIPES[recipe]
            resolved = recipe
        elif recipe is not None:
            raise ValueError("recipe is only valid with mixed")
        else:
            layout = ((cloud_type, 1.0),)
            resolved = None
    result = []
    for kind, loading in layout:
        p = PROFILES[kind]
        if kind == "haze" and len(layout) > 1:
            p = replace(p, depth=min(p.depth, PROFILES[layout[1][0]].base))
        result.append(
            replace(
                p,
                cell=p.cell * scene.scale_factor,
                turn=0.32 if kind == "cirrus" else 0.12 if p.base > 1300 else 0.0,
                loading=loading,
            )
        )
    return resolved, result
