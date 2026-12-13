"""python -m cloudsim_v5 --types cellular_cumulus veil_cumulus mist+streets+cirrus=0.5"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from PIL import Image
from . import Scene, CLOUD_TYPES, MIXED_RECIPES, iter_tiles, metadata, _device
from .config import parse_custom_recipe
from .supervision import audit_rays, check_tile, TRAIN_KEYS


def _validate_case(case: str) -> str:
    if case in CLOUD_TYPES or case in MIXED_RECIPES:
        return case
    if "+" in case:
        parse_custom_recipe(case)
        return case
    raise argparse.ArgumentTypeError(
        f"unknown type {case!r}; choose from {(*CLOUD_TYPES, *MIXED_RECIPES)} or a '+' recipe"
    )


def render_case(image, case, cfg, out, device, labels="train", audit=32, crop=None):
    kind, recipe = ("mixed", case) if case in MIXED_RECIPES else (case, None)
    with Image.open(image) as f:
        f = f.convert("RGB")
        if crop:
            x, y, w, h = crop
            if min(x, y) < 0 or min(w, h) < 1 or x + w > f.width or y + h > f.height:
                raise ValueError("crop must be inside image")
            f = f.crop((x, y, x + w, y + h))
            cfg = replace(
                cfg, origin_m=(cfg.origin_m[0] + x * cfg.gsd_m, cfg.origin_m[1] + y * cfg.gsd_m)
            )
        clear = np.asarray(f)
    meta = metadata(cfg, kind, recipe)
    safe_name = case.replace("+", "__").replace("=", "_")
    work = out / image.stem / safe_name
    work.mkdir(parents=True, exist_ok=True)
    report = work / "scene.json"
    if report.exists():
        raise FileExistsError(f"{report} already exists, use a fresh --out folder")
    meta.update(
        {
            "input": image.name,
            "crop": crop,
            "shape": list(clear.shape[:2]),
            "device": device,
            "tiles": [],
            "labels": labels,
        }
    )
    t = time.perf_counter()
    keys = None if labels == "full" else (*TRAIN_KEYS, "opacity", "shadow")
    cloudy = np.empty_like(clear)
    counts = {k: 0.0 for k in ("tau", "opacity", "shadow", "valid")}
    if labels != "none":
        Image.fromarray(clear).save(work / "clear.png")
    for r, c, rgb, aux in iter_tiles(clear, cfg, kind, recipe, device, keys=keys):
        cloudy[r, c] = rgb
        row = {"xywh": [c.start, r.start, c.stop - c.start, r.stop - r.start]}
        for name in counts:
            counts[name] += float(aux[name].sum(dtype=np.float64))
        row["closure"] = check_tile(clear[r, c], rgb, aux)
        tag = f"y{r.start:05d}_x{c.start:05d}"
        if audit:
            anchors, row["audit"] = audit_rays(cfg, kind, recipe, r, c, aux, device, audit)
            row["reference"] = f"rays_{tag}.npz"
            np.savez(work / row["reference"], **anchors)
        if labels != "none":
            row["targets"] = f"labels_{tag}.npz"
            np.savez_compressed(work / row["targets"], **aux)
        meta["tiles"].append(row)
    meta["means"] = {k: v / np.prod(clear.shape[:2]).item() for k, v in counts.items()}
    Image.fromarray(cloudy).save(work / "cloudy.png")
    meta["seconds"] = round(time.perf_counter() - t, 3)
    report.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{work}  opacity={meta['means']['opacity']:.3f}  {meta['seconds']:.2f}s", flush=True)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--image",
        type=Path,
        default=Path("examples/clear/j4c7_0.png"),
        help="single RGB image or a flat directory of images",
    )
    p.add_argument("--out", type=Path, default=Path("output/v5"))
    p.add_argument(
        "--types", nargs="+", type=_validate_case, default=["cellular_cumulus"]
    )
    p.add_argument("--device", default="auto")
    p.add_argument("--labels", choices=("none", "train", "full"), default="train")
    p.add_argument(
        "--audit-rays", type=int, default=32, help="FP64 reference rays per tile, 0 disables"
    )
    p.add_argument("--crop", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    p.add_argument("--origin", nargs=2, type=float, default=(0.0, 0.0))
    for name, attr in (
        ("seed", "seed"),
        ("gsd", "gsd_m"),
        ("amount", "cloud_amount"),
        ("scale", "scale_factor"),
        ("strength", "strength"),
        ("wind", "wind_deg"),
        ("wind-speed", "wind_speed"),
        ("shear", "shear"),
        ("steps", "steps"),
        ("sun-zenith", "sun_zenith_deg"),
        ("sun-azimuth", "sun_azimuth_deg"),
        ("grid", "grid_m"),
        ("levels", "levels"),
        ("tile", "tile"),
        ("ray-step", "ray_step"),
    ):
        default = getattr(Scene(), attr)
        p.add_argument(
            "--" + name, dest=attr, type=type(default), default=None if attr == "wind_deg" else default
        )
    a = p.parse_args()
    if a.audit_rays < 0:
        p.error("audit-rays must be nonnegative")
    options = {k: getattr(a, k) for k in Scene.__dataclass_fields__ if k != "origin_m"}
    if a.wind_deg is None:
        options["wind_deg"] = Scene.wind_deg
    scene = Scene(origin_m=tuple(a.origin), **options)
    device = _device(a.device)
    if device == "cpu":
        torch.set_num_threads(min(6, torch.get_num_threads()))
    batch = a.image.is_dir()
    files = (
        [
            x
            for x in sorted(a.image.iterdir())
            if x.suffix.lower() in (".jpg", ".png", ".jpeg", ".tif", ".tiff") and x.is_file()
        ]
        if batch
        else [a.image]
    )
    if not files or len({x.stem for x in files}) != len(files):
        p.error("supply distinct nonempty image stems")
    if len(set(a.types)) != len(a.types):
        p.error("duplicate case names")
    for image in files:
        cfg = scene
        if batch:
            salt = hashlib.blake2b(image.name.encode(), digest_size=4).digest()
            cfg = replace(cfg, seed=(scene.seed + int.from_bytes(salt, "little")) % (2**63))
            if a.wind_deg is None:
                cfg = replace(cfg, wind_deg=float(np.random.default_rng(cfg.seed).uniform(0.0, 360.0)))
        for case in a.types:
            render_case(image, case, cfg, a.out, device, a.labels, a.audit_rays, a.crop)


if __name__ == "__main__":
    main()
