"""Prepare one frame's exact TPU DMA payloads and check returned INT32 results."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from classify import center_input
from resnet8.export import load_export
from resnet8.integer import quantize, requantize_wide, saturate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("directory", type=Path, help="New directory for fixture packets")
    parser.add_argument("--returned", type=Path,
                        help="Check a hardware capture of all 16 output packets in order")
    args = parser.parse_args()
    model = load_export(Path(__file__).resolve().parent / "model")
    with Image.open(args.image) as image:
        rgb, _ = center_input(np.asarray(image.convert("RGB")))
    layer = model.layers[0]
    inp = quantize(rgb, model.scales["input"])
    padded = np.pad(inp, ((0, 0), (1, 1), (1, 1), (0, 0)))
    windows = np.stack([padded[:, y:y + 32, x:x + 32, :]
                        for y in range(3) for x in range(3)], axis=3).reshape(1024, 27)
    weights = layer["weights"].reshape(27, 26)
    raw = windows.astype(np.int32) @ weights.astype(np.int32)
    reference = model.run(rgb)
    np.testing.assert_array_equal(raw.reshape(1, 32, 32, 26) + layer["bias"],
                                  reference["conv0_acc"])
    if args.returned is not None:
        captured = np.frombuffer(args.returned.read_bytes(), dtype="<i4").reshape(1024, 26)
        np.testing.assert_array_equal(captured, raw)
        print("Capture matches all 26,624 raw INT32 dot products.")
    else:
        captured = raw
    biased = captured.reshape(1, 32, 32, 26) + layer["bias"]
    conv0 = saturate(requantize_wide(biased, layer["multiplier"], layer["shift"]), layer["relu"])
    np.testing.assert_array_equal(conv0, reference["conv0"])
    args.directory.mkdir(parents=True, exist_ok=False)
    (args.directory / "weights.bin").write_bytes(weights.tobytes())
    for index, chunk in enumerate(np.split(windows, 16)):
        (args.directory / f"input_{index:02}.bin").write_bytes(chunk.tobytes())
    (args.directory / "expected_raw.bin").write_bytes(raw.astype("<i4").tobytes())
    (args.directory / "conv0_int8.bin").write_bytes(conv0.tobytes())
    print("PASS: 16 x 64 input vectors; all 26,624 raw results plus bias and INT8 outputs agree with reference.")


if __name__ == "__main__":
    main()
