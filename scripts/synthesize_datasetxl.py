"""Synthesize a datasetxl-style tree from clear images (v4: random GSD scale & cloud amount).

Layout (same filenames as clear, 10 cloud/haze regimes `cloud_0 .. cloud_9`):

    <out_dir>/clear      copies or hardlinks of the source clear images
    <out_dir>/cloud_0    haze    (1. 细粒子气溶胶霾 Aerosol Haze)
    <out_dir>/cloud_1    fog     (2. 粗液滴辐射浓雾 Radiation Fog)
    <out_dir>/cloud_2    thin    (3. 中低空薄层云 Thin Cloud, amount + opacity co-varied)
    <out_dir>/cloud_3    cirrus  (4. 高空冰晶卷云 Fibrous Cirrus, amount + opacity co-varied)
    <out_dir>/cloud_4    cumulus (5. 浓密淡积云 Dense Cumulus)
    <out_dir>/cloud_5    wispy   (6. 消散态半透明碎积云 Wispy Fractocumulus)
    <out_dir>/cloud_6    stratus (7. 成片层积云 Coalesced Stratocumulus)
    <out_dir>/cloud_7    mixed   (8. 多层混合天气 4-Recipe Multi-Layer Mixed)
    <out_dir>/cloud_8    floccus (9. 絮状薄云 Flocculent Thin Cloud)
    <out_dir>/cloud_9    streets (10. 积云云街 Cloud Streets)
    <out_dir>/meta/<cloud_dir>.jsonl

For every image and cloud regime, both ``cloud_amount`` (from sparse ~5-10% to dense)
and ``scale_factor`` (ground resolution scale from 0.55x wide-swath to 2.00x close-up)
are randomly sampled (either continuously or across the 3x3 tiers) and logged in ``meta``.
Already written PNGs are skipped so runs can be stopped and resumed safely.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import shutil
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

Image.MAX_IMAGE_PIXELS = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloudsim import AMOUNT_TIERS, SCALE_TIERS, synthesize  # noqa: E402

# Directory name -> cloudsim preset (`cloud_0 .. cloud_8` unchanged; `cloud_9` is streets).
CLOUD_DIRS = {
    "cloud_0": "haze",
    "cloud_1": "fog",
    "cloud_2": "thin",
    "cloud_3": "cirrus",
    "cloud_4": "cumulus",
    "cloud_5": "wispy",
    "cloud_6": "stratus",
    "cloud_7": "mixed",
    "cloud_8": "floccus",
    "cloud_9": "streets",
}

DEFAULT_CLOUDS = list(CLOUD_DIRS.keys())


def copy_clear_images(src: Path, dest: Path, link: bool = False) -> int:
    """Copy or hardlink clear PNGs into dest."""
    if dest.is_symlink():
        dest.unlink()
    dest.mkdir(parents=True, exist_ok=True)
    copied = 0
    for path in sorted(src.glob("*.png")):
        target = dest / path.name
        if target.exists() and target.stat().st_size == path.stat().st_size:
            continue
        if link:
            try:
                target.hardlink_to(path)
            except OSError:
                shutil.copy2(path, target)
        else:
            shutil.copy2(path, target)
        copied += 1
    return copied


def stable_seed(base: int, name: str, kind: str) -> int:
    return (base * 1_000_003 + zlib.crc32(f"{name}|{kind}".encode())) % (2**31)


def sample_amount_and_scale(
    seed: int,
    amount_mode: str,
    amount_range: tuple[float, float],
    scale_mode: str,
    scale_range: tuple[float, float],
) -> tuple[float, float]:
    """Deterministically sample (cloud_amount, scale_factor) for a given image seed."""
    rng = np.random.default_rng(seed ^ 0x5A5A5A5A)
    if amount_mode == "tiered":
        tier_vals = list(AMOUNT_TIERS.values())
        base_amt = float(tier_vals[int(rng.integers(0, len(tier_vals)))])
        amt = float(np.clip(base_amt + rng.uniform(-0.05, 0.05), amount_range[0], amount_range[1]))
    else:
        amt = float(rng.uniform(amount_range[0], amount_range[1]))

    if scale_mode == "tiered":
        tier_scs = list(SCALE_TIERS.values())
        base_sc = float(tier_scs[int(rng.integers(0, len(tier_scs)))])
        sc = float(np.clip(base_sc * math.exp(rng.uniform(-0.06, 0.06)), scale_range[0], scale_range[1]))
    else:
        lo, hi = max(0.30, scale_range[0]), min(2.50, scale_range[1])
        sc = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
    return amt, sc


def _save_png(cloudy: np.ndarray, dest: Path, compress_level: int = 4) -> None:
    tmp = dest.with_suffix(".png.part")
    Image.fromarray(cloudy).save(tmp, format="PNG", compress_level=compress_level)
    tmp.replace(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clear_dir", default="/mnt/HDD/yxy/Infdehaze/decloud/datasetxl/clear")
    parser.add_argument("--out_dir", default="/mnt/HDD/yxy/Infdehaze/decloud/datasetxl_sim8_v4")
    parser.add_argument("--clouds", nargs="*", default=DEFAULT_CLOUDS, choices=list(CLOUD_DIRS))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--strength", type=float, default=1.0, help="global optical-depth multiplier")
    parser.add_argument(
        "--amount_mode",
        default="continuous",
        choices=["continuous", "tiered"],
        help="'continuous' samples uniformly in --amount_range; 'tiered' samples around low/medium/high tiers",
    )
    parser.add_argument(
        "--amount_range",
        type=float,
        nargs=2,
        default=[0.0, 1.0],
        metavar=("MIN_AMT", "MAX_AMT"),
        help="cloud_amount sampling range in [0, 1] (default: 0.0 1.0)",
    )
    parser.add_argument(
        "--scale_mode",
        default="continuous",
        choices=["continuous", "tiered"],
        help="'continuous' samples log-uniformly in --scale_range; 'tiered' samples around 0.55x/1.00x/2.00x",
    )
    parser.add_argument(
        "--scale_range",
        type=float,
        nargs=2,
        default=[0.55, 2.00],
        metavar=("MIN_SCALE", "MAX_SCALE"),
        help="ground resolution scale_factor range (default: 0.55 2.00)",
    )
    parser.add_argument("--limit", type=int, default=0, help="only the first N clear images; 0 means all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rank", type=int, default=0, help="worker rank for multi-GPU sharding")
    parser.add_argument("--world_size", type=int, default=1, help="total number of GPU workers")
    parser.add_argument("--io_workers", type=int, default=8, help="background threads for PNG compression")
    parser.add_argument("--link_clear", action="store_true", help="hardlink clear images instead of full copy")
    args = parser.parse_args()

    clear_dir, out_dir = Path(args.clear_dir), Path(args.out_dir)
    all_files = sorted(clear_dir.glob("*.png"))
    if args.limit:
        all_files = all_files[: args.limit]
    if not all_files:
        raise SystemExit(f"no png files in {clear_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    if args.rank == 0:
        copied = copy_clear_images(clear_dir, out_dir / "clear", link=args.link_clear)
        if copied:
            print(f"prepared {copied} clear images in {out_dir / 'clear'}")
        (out_dir / "cloud_map.json").write_text(
            json.dumps(
                {
                    "version": "v4",
                    "clear": str(clear_dir),
                    "clouds": {k: CLOUD_DIRS[k] for k in args.clouds},
                    "seed": args.seed,
                    "strength": args.strength,
                    "amount_mode": args.amount_mode,
                    "amount_range": list(args.amount_range),
                    "scale_mode": args.scale_mode,
                    "scale_range": list(args.scale_range),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    for name in args.clouds:
        (out_dir / name).mkdir(parents=True, exist_ok=True)
    meta_dir = out_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    files = all_files[args.rank :: args.world_size]
    pending = {
        path: [name for name in args.clouds if not (out_dir / name / path.name).exists()]
        for path in files
    }
    pending = {path: names for path, names in pending.items() if names}
    n_write = sum(len(names) for names in pending.values())
    print(
        f"[rank {args.rank}/{args.world_size} on {args.device}] "
        f"{len(files)} clear images assigned, {n_write} cloudy images to write "
        f"(amount={args.amount_mode} {args.amount_range}, scale={args.scale_mode} {args.scale_range})"
    )

    suffix = f".rank{args.rank}.jsonl" if args.world_size > 1 else ".jsonl"
    handles = {name: open(meta_dir / f"{name}{suffix}", "a", encoding="utf-8") for name in args.clouds}
    futures = []
    try:
        with ThreadPoolExecutor(max_workers=max(1, args.io_workers)) as pool:
            with tqdm(total=n_write, unit="img", desc=f"GPU{args.rank}", position=args.rank) as bar:
                for path, names in pending.items():
                    clear = np.asarray(Image.open(path).convert("RGB"))
                    for name in names:
                        kind = CLOUD_DIRS[name]
                        img_seed = stable_seed(args.seed, path.name, kind)
                        amt, sc = sample_amount_and_scale(
                            img_seed,
                            args.amount_mode,
                            tuple(args.amount_range),
                            args.scale_mode,
                            tuple(args.scale_range),
                        )
                        cloudy, _, meta = synthesize(
                            clear,
                            kind,
                            seed=img_seed,
                            strength=args.strength,
                            device=args.device,
                            cloud_amount=amt,
                            scale_factor=sc,
                        )
                        dest = out_dir / name / path.name
                        futures.append(pool.submit(_save_png, cloudy, dest))
                        if len(futures) >= args.io_workers * 3:
                            futures.pop(0).result()
                        handles[name].write(json.dumps({"file": path.name, **meta}) + "\n")
                        handles[name].flush()
                        bar.set_postfix(
                            file=path.name,
                            cloud=name,
                            amt=f"{amt:.2f}",
                            sc=f"{sc:.2f}x",
                            refresh=False,
                        )
                        bar.update(1)
            for fut in futures:
                fut.result()
    finally:
        for handle in handles.values():
            handle.close()
    print(f"[rank {args.rank}] done -> {out_dir}")


if __name__ == "__main__":
    main()
