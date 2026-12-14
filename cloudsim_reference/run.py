"""Synthesize clouds on one clear RGB image.

    python run.py
    python run.py --image path/to/clear.png
    python run.py --image path/to/clear.png --types cumulus veil_cumulus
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

from cloudsim import CLOUD_TYPES, synthesize  # noqa: E402

EXAMPLE = ROOT / "examples" / "clear.png"


def pick_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. Re-run with --device cpu.")
    return name


def load_rgb(path: Path) -> np.ndarray:
    image = np.asarray(Image.open(path).convert("RGB"))
    if image.ndim != 3 or image.shape[2] != 3:
        raise SystemExit(f"expected an RGB image: {path}")
    return image


def as_number_or_text(value: str):
    try:
        return float(value)
    except ValueError:
        return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, default=EXAMPLE, help="one clear RGB image (default: examples/clear.png)")
    parser.add_argument("--types", nargs="*", default=list(CLOUD_TYPES), choices=list(CLOUD_TYPES))
    parser.add_argument("--amount", default="0.55", help="cloud amount in [0, 1], or low/medium/high/random")
    parser.add_argument("--scale", default="1.0", help="spatial scale, or small/medium/large/random")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    args = parser.parse_args()

    if not args.image.is_file():
        raise SystemExit(f"clear image not found: {args.image}")

    device = pick_device(args.device)
    clear = load_rgb(args.image)
    dest = args.out / args.image.stem
    dest.mkdir(parents=True, exist_ok=True)
    amount = as_number_or_text(args.amount)
    scale = as_number_or_text(args.scale)

    print(f"image {args.image.name}  {clear.shape[1]}x{clear.shape[0]}  device {device}")
    thumbs = []
    side = 320
    clear_thumb = Image.fromarray(clear).resize((side, side), Image.Resampling.BILINEAR)
    thumbs.append(("clear", clear_thumb))

    for index, kind in enumerate(args.types):
        started = time.perf_counter()
        cloudy, _, meta = synthesize(
            clear,
            kind,
            seed=args.seed + index,
            device=device,
            cloud_amount=amount,
            scale_factor=scale,
            noise_dn=0.0,
        )
        Image.fromarray(cloudy).save(dest / f"{kind}.png")
        (dest / f"{kind}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        thumbs.append((kind, Image.fromarray(cloudy).resize((side, side), Image.Resampling.BILINEAR)))
        stats = meta["stats"]
        print(
            f"{kind}: {time.perf_counter() - started:.1f}s  "
            f"opacity={stats['mean_opacity']:.3f}  cloud_fraction={stats['cloud_fraction']:.3f}"
        )

    cols = 4
    rows = (len(thumbs) + cols - 1) // cols
    label_h = 28
    sheet = Image.new("RGB", (side * cols, (side + label_h) * rows), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for index, (name, thumb) in enumerate(thumbs):
        r, c = divmod(index, cols)
        x, y = c * side, r * (side + label_h)
        draw.text((x + 8, y + 6), name, fill=(30, 30, 30))
        sheet.paste(thumb, (x, y + label_h))
    sheet_path = dest / "sheet.jpg"
    sheet.save(sheet_path, quality=90)
    print(f"saved {sheet_path}")


if __name__ == "__main__":
    main()
