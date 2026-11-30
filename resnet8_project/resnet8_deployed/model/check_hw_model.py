"""Check the tiled hardware model against the exported integer oracle.

For every frame: every instruction's written tensor (all 13 stored tensors,
pooled vector and logits) must equal IntegerModel.run exactly. Also checks the
input quantizer against resnet8.integer.quantize for all 256 byte values.
"""
import sys

import numpy as np

import r8hw
from frames import all_frames


def check_frame(ref_model, comp, name, rgb):
    ref = ref_model.run(rgb[None])
    from resnet8.integer import quantize
    q = r8hw.quantize_rgb(rgb)
    np.testing.assert_array_equal(q, quantize(rgb, ref_model.scales["input"]))
    hw = r8hw.HwModel(comp)
    hw.load_input(q)
    result = hw.run()
    checked = 0
    for idx, ins in enumerate(comp.program[:-1]):
        layer = ref_model.layers[idx]
        out = layer.get("relu_name", layer["name"])
        expect = r8hw.tensor_to_words(np.asarray(ref[out]).reshape(comp.tensor_shape[layer["name"] if out == "logits" else out]))
        writes = [(a, w) for i, a, w in hw.trace if i == idx]
        base = ins.dst * r8hw.BUF_WORDS
        got = np.zeros_like(expect)
        seen = np.zeros(len(expect), bool)
        for a, w in writes:
            assert 0 <= a - base < len(expect), (out, a)
            assert not seen[a - base], ("double write", out, a)
            seen[a - base] = True
            got[a - base] = w
        assert seen.all(), ("missing writes", out)
        np.testing.assert_array_equal(got, expect, err_msg=f"{name}:{out}")
        checked += expect.size
    logits = result[:10]
    np.testing.assert_array_equal(logits, ref["logits"][0])
    return logits, checked, hw.stats


def main():
    ref_model = r8hw.load_reference()
    comp = r8hw.compile_model(ref_model)
    from resnet8.integer import quantize
    allv = np.arange(256, dtype=np.uint8)
    np.testing.assert_array_equal(r8hw.quantize_rgb(allv), quantize(allv, ref_model.scales["input"]))
    print(f"program: {len(comp.program)} instructions, {len(comp.weights)} weight rows "
          f"({len(comp.weights) // r8hw.ROWS} tiles), {len(comp.params)} parameter entries, "
          f"buffers {comp.tensor_buf}")
    for ins in comp.program:
        print(f"  {ins.name:16s} op={ins.op} src={ins.src} src2={ins.src2} dst={ins.dst} "
              f"{ins.h}x{ins.w}->{ins.ho}x{ins.wo} gin={ins.gin} gout={ins.gout} wbase={ins.wbase} pbase={ins.pbase}")
    for name, rgb in all_frames().items():
        logits, checked, stats = check_frame(ref_model, comp, name, rgb)
        print(f"PASS {name:9s} logits={logits.tolist()} intermediates={checked} bytes {stats}")
    print("PASS check_hw_model: tiled model bit-exact on all frames and layers")


if __name__ == "__main__":
    sys.exit(main())
