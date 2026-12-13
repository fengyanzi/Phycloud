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
    "fog": Layer("fog", 0, 110, 7.5, 340, 1.65, 0.02, 0.10, 0.84, 0.09),
    "thin": Layer("thin", 1650, 162, 11, 220, 1.6, 0.08, 0.32),
    "cirrus": Layer("cirrus", 8300, 440, 32, 175, 6.5, 0.02, 0.18, 0.76),
    "cumulus": Layer("cumulus", 820, 460, 12, 330, 1.14, -0.55, 3.1),
    "wispy": Layer("wispy", 690, 220, 11, 154, 1.75, -0.39, 0.78),
    "stratus": Layer("stratus", 515, 250, 10, 330, 1.3, 0.34, 0.60),
    "floccus": Layer("floccus", 1140, 145, 12, 104, 1.38, -0.24, 0.72),
    "streets": Layer("streets", 680, 340, 12, 210, 1.5, -0.29, 2.3),
    "veil": Layer("veil", 1420, 155, 11, 175, 1.9, 0.12, 0.25),
    "cellular": Layer("cellular", 625, 410, 11, 142, 1.21, 0.18, 2.5),
    "heads": Layer("heads", 665, 290, 12, 174, 1.23, -1.53, 2.7),
    # Extended v6/v7 organization priors in the 3D moist solver.
    "mist": Layer("mist", 0, 130, 8.0, 460, 1.55, -0.18, 0.08, 0.83, 0.16),
    "uniform_mist": Layer("uniform_mist", 0, 260, 7.6, 720, 1.30, 0.16, 0.05, 0.81, 0.24),
    "radiation_fog": Layer("radiation_fog", 0, 210, 7.4, 520, 1.40, 0.06, 0.07, 0.83, 0.14),
    "advection": Layer("advection", 0, 175, 8.5, 540, 2.15, -0.05, 0.14, 0.84, 0.09),
    "valley": Layer("valley", 0, 150, 8.0, 440, 1.45, -0.14, 0.10, 0.84, 0.10),
    "open_cell": Layer("open_cell", 610, 480, 12, 520, 1.08, -0.46, 2.7),
    # Gravity-wave & mid-level clouds
    "waves": Layer("waves", 1850, 420, 10.5, 290, 1.65, -0.02, 1.05),
    "lee_waves": Layer("lee_waves", 3100, 440, 10.0, 320, 2.05, -0.10, 1.18),
    "ribbon": Layer("ribbon", 1820, 225, 11, 230, 2.4, 0.04, 0.28),
    "altocumulus": Layer("altocumulus", 2600, 300, 9.5, 175, 1.32, -0.10, 0.85),
    "altostratus": Layer("altostratus", 3600, 620, 11.5, 680, 1.75, 0.18, 0.34, 0.83, 0.05),
    # Expanded stratocumulus family (7 distinct physical morphologies with 3D domed relief)
    "stratocumulus": Layer("stratocumulus", 880, 580, 10.5, 520, 1.18, -0.08, 1.45),
    "stratocumulus_sheet": Layer("stratocumulus_sheet", 840, 560, 11.0, 760, 1.30, 0.14, 1.25),
    "stratocumulus_rolls": Layer("stratocumulus_rolls", 920, 560, 11.0, 560, 1.65, -0.10, 1.50),
    "broken_stratocumulus": Layer("broken_stratocumulus", 980, 560, 10.5, 620, 1.22, -0.28, 1.48),
    "stratocumulus_lenticularis": Layer("stratocumulus_lenticularis", 1050, 540, 10.2, 480, 1.50, -0.38, 1.50),
    "stratocumulus_castellanus": Layer("stratocumulus_castellanus", 860, 780, 11.8, 520, 1.16, -0.14, 2.35),
    "stratocumulus_cumulogenitus": Layer("stratocumulus_cumulogenitus", 940, 620, 11.2, 580, 1.34, -0.22, 1.68),
    # Deep convective & high-altitude ice clouds
    "congestus": Layer("congestus", 750, 1080, 13.5, 420, 1.08, -0.68, 4.4),
    "cirrocumulus": Layer("cirrocumulus", 7800, 380, 26, 145, 1.85, -0.08, 0.36, 0.78, 0.03),
    "cirrostratus": Layer("cirrostratus", 8400, 560, 28, 420, 3.8, 0.20, 0.14, 0.77, 0.04),
    "anvil": Layer("anvil", 7200, 950, 30, 380, 2.6, -0.28, 0.38, 0.76, 0.02),
}

GROUND_FOG_KINDS = frozenset(("fog", "mist", "uniform_mist", "radiation_fog", "advection", "valley"))
GROUND_KINDS = GROUND_FOG_KINDS | frozenset(("haze",))
CONVECTIVE_KINDS = frozenset(("heads", "cumulus", "streets", "cellular", "open_cell", "congestus"))
STRATOCUMULUS_KINDS = frozenset(
    (
        "stratocumulus",
        "stratocumulus_sheet",
        "stratocumulus_rolls",
        "broken_stratocumulus",
        "stratocumulus_lenticularis",
        "stratocumulus_castellanus",
        "stratocumulus_cumulogenitus",
    )
)
WAVE_KINDS = frozenset(("waves", "lee_waves"))
ICE_KINDS = frozenset(("cirrus", "cirrostratus", "cirrocumulus", "anvil"))

EXTENDED_TYPES = (
    "mist",
    "uniform_mist",
    "radiation_fog",
    "advection",
    "valley",
    "open_cell",
    "waves",
    "lee_waves",
    "ribbon",
    "stratocumulus",
    "stratocumulus_sheet",
    "stratocumulus_rolls",
    "broken_stratocumulus",
    "stratocumulus_lenticularis",
    "stratocumulus_castellanus",
    "stratocumulus_cumulogenitus",
    "altocumulus",
    "altostratus",
    "congestus",
    "cirrocumulus",
    "cirrostratus",
    "anvil",
)
CLOUD_TYPES = tuple(PROFILES)[:9] + ("mixed",) + EXTENDED_TYPES

RECIPES = {
    # Original v5 recipes (preserved for backward compatibility)
    "veil_cumulus": (("heads", 1.0), ("veil", 1.0)),
    "cellular_cumulus": (("cellular", 1.0),),
    "haze_cumulus_cirrus": (("haze", 0.3), ("cumulus", 0.84), ("cirrus", 0.68)),
    "thin_cumulus": (("cumulus", 0.86), ("thin", 0.72)),
    "haze_stratus_cirrus": (("haze", 0.3), ("stratus", 0.84), ("cirrus", 0.65)),
    "wispy_thin_cirrus": (("wispy", 0.9), ("thin", 0.68), ("cirrus", 0.75)),
    # Physically coupled multi-layer meteorological regimes (v6.2)
    "morning_valley_cumulus": (("valley", 0.78), ("floccus", 0.88)),
    "marine_advection_streets": (("advection", 0.68), ("streets", 0.96)),
    "mist_waves_cirrus": (("uniform_mist", 0.82), ("waves", 0.96), ("cirrus", 0.56)),
    "frontal_system": (
        ("uniform_mist", 0.62),
        ("stratocumulus", 0.84),
        ("altocumulus", 0.76),
        ("cirrostratus", 0.68),
    ),
    "convective_outflow": (("haze", 0.34), ("congestus", 1.0), ("anvil", 0.78)),
    "coastal_open_cell_veil": (("mist", 0.58), ("open_cell", 0.96), ("ribbon", 0.62)),
    "marine_stratocumulus_mist": (("uniform_mist", 0.72), ("broken_stratocumulus", 0.92)),
    # Expanded v7 physically coupled meteorological regimes
    "mist_broken_sc_cirrus": (("uniform_mist", 0.74), ("broken_stratocumulus", 0.90), ("cirrus", 0.55)),
    "mist_sc_castellanus_ac": (
        ("uniform_mist", 0.66),
        ("stratocumulus_castellanus", 0.92),
        ("altocumulus", 0.65),
    ),
    "mist_lee_waves_cirrus": (("uniform_mist", 0.70), ("lee_waves", 0.95), ("cirrus", 0.52)),
    "radiation_fog_sc_rolls": (("radiation_fog", 0.78), ("stratocumulus_rolls", 0.88)),
    "haze_sc_cumulogenitus_cc": (
        ("haze", 0.35),
        ("stratocumulus_cumulogenitus", 0.92),
        ("cirrocumulus", 0.64),
    ),
    "valley_sc_lenticularis_cs": (
        ("valley", 0.72),
        ("stratocumulus_lenticularis", 0.90),
        ("cirrostratus", 0.58),
    ),
    "warm_front_overrunning": (
        ("uniform_mist", 0.62),
        ("stratocumulus_sheet", 0.78),
        ("altostratus", 0.76),
        ("cirrostratus", 0.66),
    ),
    "cold_front_post_sc": (
        ("uniform_mist", 0.58),
        ("stratocumulus", 0.88),
        ("waves", 0.68),
        ("cirrus", 0.50),
    ),
    "marine_inversion_double_deck": (
        ("uniform_mist", 0.76),
        ("stratocumulus_rolls", 0.86),
        ("altocumulus", 0.68),
    ),
}
MIXED_RECIPES = tuple(RECIPES)

TYPE_LABELS = {
    "haze": "区域性霾",
    "fog": "贴地雾海",
    "mist": "斑块薄雾",
    "uniform_mist": "全域立体梯度薄雾",
    "radiation_fog": "贴地辐射层状雾",
    "advection": "平流雾带",
    "valley": "河谷薄雾",
    "thin": "薄幕云",
    "ribbon": "高空薄云带",
    "cirrus": "羽状卷云",
    "cirrocumulus": "鱼鳞卷积云",
    "cirrostratus": "卷层云幕",
    "anvil": "对流云砧",
    "cumulus": "散积云",
    "congestus": "浓积云塔",
    "wispy": "丝缕碎云",
    "stratus": "破碎层云",
    "stratocumulus": "闭胞起伏层积云",
    "stratocumulus_sheet": "广域起伏层积云幕",
    "stratocumulus_rolls": "层积云滚轴",
    "broken_stratocumulus": "碎裂层积云块",
    "stratocumulus_lenticularis": "荚状起伏层积云",
    "stratocumulus_castellanus": "堡状层积云",
    "stratocumulus_cumulogenitus": "积云演化层积云",
    "altocumulus": "高积云群",
    "altostratus": "起伏高层云幕",
    "floccus": "絮状积云",
    "streets": "积云云街",
    "cellular_cumulus": "密集胞状积云",
    "cellular": "密集胞状积云",
    "open_cell": "开放胞状云",
    "waves": "重力波状云列",
    "lee_waves": "地形背风波荚状云",
    "veil_cumulus": "薄幕与积云",
    "thin_cumulus": "薄云与浅积云",
    "haze_cumulus_cirrus": "霾、积云与卷云",
    "haze_stratus_cirrus": "霾、层云与卷云",
    "wispy_thin_cirrus": "丝缕、薄幕与卷云",
    "morning_valley_cumulus": "晨间河谷雾与浅积云",
    "marine_advection_streets": "海陆平流雾与积云云街",
    "mist_waves_cirrus": "全域立体薄雾、重力波云与卷云",
    "frontal_system": "锋面四层云系",
    "convective_outflow": "强对流浓积云与云砧",
    "coastal_open_cell_veil": "海岸薄雾、开放胞状云与薄带",
    "marine_stratocumulus_mist": "全域立体薄雾与碎裂层积云",
    "mist_broken_sc_cirrus": "全域薄雾、碎裂层积云与卷云",
    "mist_sc_castellanus_ac": "全域薄雾、堡状层积云与高积云",
    "mist_lee_waves_cirrus": "全域薄雾、地形背风波与卷云",
    "radiation_fog_sc_rolls": "贴地辐射雾与层积云滚轴",
    "haze_sc_cumulogenitus_cc": "区域霾、积云演化层积云与卷积云",
    "valley_sc_lenticularis_cs": "河谷雾、荚状层积云与卷层云",
    "warm_front_overrunning": "暖锋滑升四层云系",
    "cold_front_post_sc": "冷锋后薄雾、闭胞层积云与波状卷云",
    "marine_inversion_double_deck": "海洋逆温薄雾、层积云滚轴与高积云",
}


def parse_custom_recipe(spec: str):
    """Parse ascending non-overlapping multi-layer recipes like 'uniform_mist=0.7+waves+cirrus=0.5'."""
    parts = spec.split("+")
    if not 2 <= len(parts) <= 5 or len(spec) > 140:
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


def _ekman_turn(kind: str, base: float) -> float:
    """Physical wind-direction veering with altitude (radians)."""
    if kind in ICE_KINDS:
        return 0.34 if kind == "cirrus" else 0.28
    if base >= 3000:
        return 0.25
    if base >= 2200:
        return 0.20
    if base > 1300:
        return 0.12
    return 0.0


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
                turn=_ekman_turn(kind, p.base),
                loading=loading,
            )
        )
    return resolved, result
