"""Show images in the terminal (works over SSH; no GUI or install needed).

  python3 r8_view.py ~/out/cat_0000_fpga.png
  python3 r8_view.py ../../test_images/cifar10/dog_00*.png --cols 32
"""
import argparse
import shutil
import sys

import numpy as np
from PIL import Image

import r8_viz as viz


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--cols", type=int, help="width in characters (default: fit the terminal, max 80)")
    ap.add_argument("--color", choices=["auto", "always", "never"], default="auto")
    args = ap.parse_args()
    viz.setup(args.color)
    term = shutil.get_terminal_size((100, 40))
    for f in args.files:
        try:
            with Image.open(f) as im:
                rgb = np.asarray(im.convert("RGB"))
        except OSError as e:
            print(viz.red(f"{f}: {e}"))
            continue
        cols = args.cols or min(80, term.columns - 2, rgb.shape[1] * 4 if rgb.shape[1] <= 64 else rgb.shape[1])
        rows = max(1, round(cols * rgb.shape[0] / rgb.shape[1] / 2))
        if not args.cols and rows > term.lines - 3:
            rows = term.lines - 3
            cols = max(1, round(rows * 2 * rgb.shape[1] / rgb.shape[0]))
        print(viz.bold(f) + viz.dim(f"  {rgb.shape[1]}x{rgb.shape[0]}"))
        print("\n".join(viz.image_lines(rgb, cols, rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
