"""Deterministic test frames (32x32 RGB uint8) used by every golden check."""
from pathlib import Path

import numpy as np

from r8hw import LIVE_DEMO


def sample_frame():
    """The bundled sample.png through the demo's center crop/resize."""
    from PIL import Image
    import sys
    if str(LIVE_DEMO) not in sys.path:
        sys.path.insert(0, str(LIVE_DEMO))
    from r8hw import pil_compat
    pil_compat()
    from classify import center_input
    with Image.open(LIVE_DEMO / "sample.png") as im:
        rgb, _ = center_input(np.asarray(im.convert("RGB")))
    return rgb[0]


def synthetic_frames():
    rng = np.random.default_rng(364)
    yy, xx = np.mgrid[0:32, 0:32]
    frames = {
        "noise": rng.integers(0, 256, (32, 32, 3), dtype=np.uint8),
        "white": np.full((32, 32, 3), 255, np.uint8),
        "black": np.zeros((32, 32, 3), np.uint8),
        "checker": (((yy + xx) % 2) * 255).astype(np.uint8)[..., None].repeat(3, 2),
        "gradient": np.stack([xx * 8, yy * 8, (xx + yy) * 4], -1).clip(0, 255).astype(np.uint8),
        # Bright bottom/right border: exercises the stride-2 bottom/right padding.
        "edge": np.pad(np.zeros((30, 30, 3), np.uint8), ((0, 2), (0, 2), (0, 0)), constant_values=255),
    }
    return frames


def all_frames():
    frames = {"sample": sample_frame()}
    frames.update(synthetic_frames())
    return frames
