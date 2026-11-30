"""Extract labelled CIFAR-10 *test-set* images as PNGs for r8_classify.py.

  python make_cifar_samples.py cifar-10-binary.tar.gz out_dir --per-class 10

Reads the archive read-only and writes <class>_<testindex>.png (32x32 RGB).
Takes the first N test images of each class (deterministic).
"""
import argparse
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("archive")
    ap.add_argument("out")
    ap.add_argument("--per-class", type=int, default=10)
    args = ap.parse_args()
    with tarfile.open(args.archive) as tar:
        raw = tar.extractfile("cifar-10-batches-bin/test_batch.bin").read()
    rec = np.frombuffer(raw, np.uint8).reshape(-1, 3073)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    counts = [0] * 10
    for idx, r in enumerate(rec):
        c = int(r[0])
        if counts[c] >= args.per_class:
            continue
        Image.fromarray(r[1:].reshape(3, 32, 32).transpose(1, 2, 0)).save(out / f"{CLASSES[c]}_{idx:04d}.png")
        counts[c] += 1
        if min(counts) >= args.per_class:
            break
    print(f"wrote {sum(counts)} images to {out}")


if __name__ == "__main__":
    main()
