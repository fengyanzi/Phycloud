"""Contact sheet: clear crop followed by every cloud type (downsampled)."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloudsim import CLOUD_TYPES, synthesize  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clear_dir", default="data/test2048/clear")
    parser.add_argument("--images", nargs="*", help="file names; default: first 4")
    parser.add_argument("--types", nargs="*", default=list(CLOUD_TYPES))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--thumb", type=int, default=512)
    parser.add_argument("--out", default="previews/sheet.jpg")
    parser.add_argument("--save_full", action="store_true", help="also save full-res outputs")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    files = args.images or sorted(p.name for p in Path(args.clear_dir).glob("*.png"))[:4]
    cols = 1 + len(args.types)
    t = args.thumb
    sheet = Image.new("RGB", (cols * t, len(files) * t), "white")
    draw = ImageDraw.Draw(sheet)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for r, name in enumerate(files):
        clear = np.asarray(Image.open(Path(args.clear_dir) / name).convert("RGB"))
        sheet.paste(Image.fromarray(clear).resize((t, t), Image.BILINEAR), (0, r * t))
        draw.text((6, r * t + 6), "clear", fill="red")
        for c, kind in enumerate(args.types, start=1):
            start = time.time()
            cloudy, _, meta = synthesize(clear, kind, seed=args.seed + 1000 * r + c, device=args.device)
            elapsed = time.time() - start
            sheet.paste(Image.fromarray(cloudy).resize((t, t), Image.BILINEAR), (c * t, r * t))
            draw.text((c * t + 6, r * t + 6), f"{kind} op={meta['stats']['mean_opacity']:.2f}", fill="red")
            if args.save_full:
                Image.fromarray(cloudy).save(out.parent / f"{Path(name).stem}_{kind}.png")
            print(f"{name} {kind}: {elapsed:.2f}s {meta['stats']}")
    sheet.save(out, quality=88)
    print("saved", out)


if __name__ == "__main__":
    main()
