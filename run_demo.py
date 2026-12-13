"""在本目录复现当前 v4 云雾合成。Windows 和 Linux 都能直接运行。

    python run_demo.py --check
    python run_demo.py
    python run_demo.py --grid cumulus
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cloudsim import AMOUNT_TIERS, CLOUD_TYPES, MIXED_RECIPES, SCALE_TIERS, synthesize  # noqa: E402

EXAMPLE_DIR = ROOT / "examples" / "clear"
Image.MAX_IMAGE_PIXELS = None


def pick_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(
            "当前 PyTorch 看不到 NVIDIA GPU。请改用 --device cpu，"
            "或按 README.md 安装 CUDA 版 PyTorch 后重试。"
        )
    return name


def load_rgb(path: Path) -> np.ndarray:
    image = np.asarray(Image.open(path).convert("RGB"))
    if image.ndim != 3 or image.shape[2] != 3:
        raise SystemExit(f"需要 RGB 图像: {path}")
    return image


def as_number_or_text(value: str):
    try:
        return float(value)
    except ValueError:
        return value


def thumb(image: np.ndarray, size: int) -> Image.Image:
    return Image.fromarray(image).resize((size, size), Image.Resampling.BILINEAR)


def labeled(image: Image.Image, text: str) -> Image.Image:
    bar = 28
    canvas = Image.new("RGB", (image.width, image.height + bar), (255, 255, 255))
    canvas.paste(image, (0, bar))
    ImageDraw.Draw(canvas).text((6, 6), text, fill=(180, 30, 30))
    return canvas


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def synthesize_one(clear, kind, seed, amount, scale, device, street_shading=None, recipe=None, **edge_controls):
    start = time.perf_counter()
    cloudy, _, meta = synthesize(
        clear,
        kind,
        seed=seed,
        device=device,
        cloud_amount=amount,
        scale_factor=scale,
        street_shading=street_shading,
        recipe=recipe,
        **edge_controls,
        noise_dn=0.0,
    )
    return cloudy, meta, time.perf_counter() - start


def run_types(clear_path, kinds, seed, amount, scale, device, out_dir, thumb_size, street_shading=None, recipe=None, **edge_controls):
    clear = load_rgb(clear_path)
    dest = out_dir / clear_path.stem
    dest.mkdir(parents=True, exist_ok=True)
    tiles = [labeled(thumb(clear, thumb_size), "clear")]
    for index, kind in enumerate(kinds):
        cloudy, meta, elapsed = synthesize_one(clear, kind, seed + index, amount, scale, device, street_shading, recipe, **edge_controls)
        Image.fromarray(cloudy).save(dest / f"{kind}.png")
        save_json(dest / f"{kind}.json", meta)
        stats = meta["stats"]
        tiles.append(labeled(thumb(cloudy, thumb_size), f"{kind} op={stats['mean_opacity']:.2f}"))
        print(
            f"{clear_path.name} {kind}: {elapsed:.1f}s  "
            f"opacity={stats['mean_opacity']:.3f}  "
            f"cloud_fraction={stats['cloud_fraction']:.3f}"
        )
    sheet = Image.new("RGB", (tiles[0].width * len(tiles), tiles[0].height), "white")
    for index, tile in enumerate(tiles):
        sheet.paste(tile, (index * tile.width, 0))
    sheet_path = dest / "sheet.jpg"
    sheet.save(sheet_path, quality=90)
    print(f"saved {sheet_path}")


def run_grid(clear_path, kind, seed, device, out_dir, thumb_size, street_shading=None, recipe=None, **edge_controls):
    clear = load_rgb(clear_path)
    amounts = list(AMOUNT_TIERS.items())
    scales = list(SCALE_TIERS.items())
    rows = []
    dest = out_dir / f"grid_{kind}"
    dest.mkdir(parents=True, exist_ok=True)
    for row_index, (amount_name, amount) in enumerate(amounts):
        row = []
        for col_index, (scale_name, scale) in enumerate(scales):
            cloudy, meta, elapsed = synthesize_one(
                clear, kind, seed + 10 * row_index + col_index, amount, scale, device, street_shading, recipe, **edge_controls
            )
            Image.fromarray(cloudy).save(dest / f"{amount_name}_{scale_name}.png")
            save_json(dest / f"{amount_name}_{scale_name}.json", meta)
            row.append(labeled(thumb(cloudy, thumb_size), f"{amount_name} {scale:.2f}x"))
            print(f"{kind} {amount_name} {scale_name}: {elapsed:.1f}s")
        rows.append(row)
    tile_w, tile_h = rows[0][0].size
    sheet = Image.new("RGB", (tile_w * len(scales), tile_h * len(amounts)), "white")
    for row_index, row in enumerate(rows):
        for col_index, tile in enumerate(row):
            sheet.paste(tile, (col_index * tile_w, row_index * tile_h))
    sheet_path = out_dir / f"grid_{kind}.jpg"
    sheet.save(sheet_path, quality=90)
    print(f"saved {sheet_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="只打印 Python / PyTorch / GPU 信息后退出")
    parser.add_argument("--image", type=Path, default=None, help="一张清晰图；默认 examples/clear/j4c7_0.png")
    parser.add_argument("--all-images", action="store_true", help="跑 examples/clear 里的每一张图")
    parser.add_argument("--types", nargs="*", choices=list(CLOUD_TYPES))
    parser.add_argument("--recipe", choices=MIXED_RECIPES, help="只生成指定的 mixed 配方；结果按配方分目录")
    parser.add_argument("--edge-humidity", type=float, help="云边湿润度 0 到 1，默认 0.55；仅两种散积云混合配方")
    parser.add_argument("--outflow-cells", type=float, nargs=2, metavar=("DX", "DY"), help="脱离云体的相对位移（向右、向下），单位为云胞尺度，总长不超过 1.5")
    parser.add_argument("--amount", default="medium", help="云量：小数、low/medium/high 或 random")
    parser.add_argument("--scale", default="medium", help="地面分辨率尺度：小数、small/medium/large 或 random")
    parser.add_argument("--street-shading", type=float, help="积云云街云顶明暗对比，0 到 1，默认 0.85")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto", help="auto、cpu 或 cuda")
    parser.add_argument("--grid", default=None, choices=list(CLOUD_TYPES), help="对一种云做 3 档云量 × 3 档尺度")
    parser.add_argument("--thumb", type=int, default=360)
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    args = parser.parse_args()
    edge_controls = dict(edge_humidity=args.edge_humidity, outflow_cells=args.outflow_cells)
    if any(value is not None for value in edge_controls.values()) and args.recipe not in ("veil_cumulus", "cellular_cumulus"):
        parser.error("云边参数仅适用于 --recipe veil_cumulus 或 cellular_cumulus")
    if args.recipe:
        if args.grid not in (None, "mixed") or args.types not in (None, ["mixed"]):
            parser.error("--recipe 只能用于 mixed")
        args.out = args.out / args.recipe
    if args.types is None:
        args.types = ["mixed"] if args.recipe else list(CLOUD_TYPES)

    print(f"python {sys.version.split()[0]}")
    print(f"torch {torch.__version__}  cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpu {torch.cuda.get_device_name(0)}")
    if args.check:
        return

    device = pick_device(args.device)
    print(f"device {device}")
    args.out.mkdir(parents=True, exist_ok=True)

    if args.all_images:
        images = sorted(EXAMPLE_DIR.glob("*.png"))
        if not images:
            raise SystemExit(f"{EXAMPLE_DIR} 里没有 png")
    else:
        image = args.image or (EXAMPLE_DIR / "j4c7_0.png")
        if not image.is_file():
            raise SystemExit(f"找不到清晰图: {image}")
        images = [image]

    if args.grid:
        for image in images:
            dest = args.out / image.stem if args.all_images else args.out
            run_grid(image, args.grid, args.seed, device, dest, args.thumb, args.street_shading, args.recipe, **edge_controls)
        return

    amount = as_number_or_text(args.amount)
    scale = as_number_or_text(args.scale)
    for image in images:
        run_types(image, args.types, args.seed, amount, scale, device, args.out, args.thumb, args.street_shading, args.recipe, **edge_controls)


if __name__ == "__main__":
    main()
