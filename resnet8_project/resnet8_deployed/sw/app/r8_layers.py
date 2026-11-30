"""Layer-by-layer FPGA vs CPU comparison: correctness and compute time per layer.

  python3 r8_layers.py [--image ../../test_images/sample.png] [--json f --md f]

For each of the 14 program instructions (one per layer of the frozen graph):
  * FPGA: the program is run from instruction 0 up to and including this layer
    (fresh input frame each time), the layer's output tensor is dumped through
    S2MM and compared byte-for-byte with IntegerModel.run. PL cycles for the
    layer = RUN_CYCLES(prefix k) - RUN_CYCLES(prefix k-1), at 100 MHz. Pure PL
    compute time: no DMA, driver or Python is included.
  * CPU: the same layer timed inside the C model (1 and 4 A53 cores) and inside
    the NumPy integer reference (same functions as resnet8/integer.py).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import r8_viz as viz
from r8_camera import center_input, r8board
from r8_classify import load_rgb
from r8board import r8hw

sys.path.insert(0, str(Path(__file__).resolve().parent / "cpu_ref"))
import r8cpu  # noqa: E402

DEFAULT = Path(__file__).resolve().parents[2] / "test_images" / "sample.png"


def numpy_layer_times(ref, q, reps):
    """IntegerModel.run split per layer (identical operations), returns ({name: ms}, values)."""
    from resnet8.integer import conv_accumulate, requantize_wide, saturate
    best = {}
    for _ in range(reps):
        v = {"input": q[None]}
        for l in ref.layers:
            t0 = time.perf_counter()
            src = v[l["inputs"][0]]
            if l["op"] == "conv":
                acc = conv_accumulate(src, l["weights"], l["bias"], l["stride"])
                v[l["name"]] = saturate(requantize_wide(acc, l["multiplier"], l["shift"]), l["relu"])
            elif l["op"] == "dense":
                acc = src.reshape(len(src), -1).astype(np.int32) @ l["weights"].astype(np.int32) + l["bias"]
                v[l["name"]] = saturate(requantize_wide(acc, l["multiplier"], l["shift"]), l["relu"])
            elif l["op"] == "add":
                a = requantize_wide(src, l["multiplier"][0], l["shift"][0])
                b = requantize_wide(v[l["inputs"][1]], l["multiplier"][1], l["shift"][1])
                v[l["relu_name"]] = saturate(a + b, True)
            else:
                acc = src.sum(axis=(1, 2), keepdims=True, dtype=np.int32)
                v[l["name"]] = saturate(requantize_wide(acc, l["multiplier"], l["shift"]))
            ms = (time.perf_counter() - t0) * 1e3
            best.setdefault(l["name"], []).append(ms)
    return {k: float(np.median(x)) for k, x in best.items()}, v


def layer_macs(ref):
    size, out = {"input": (32, 32, 3)}, {}
    for l in ref.layers:
        h, w, c = size[l["inputs"][0]]
        if l["op"] == "conv":
            s = l["stride"]
            h, w = (h + s - 1) // s, (w + s - 1) // s
            c = l["weights"].shape[-1]
            out[l["name"]] = (h * w * int(np.prod(l["weights"].shape)), (h, w, c))
        elif l["op"] == "dense":
            c = l["weights"].shape[-1]
            out[l["name"]] = (int(np.prod(l["weights"].shape)), (1, 1, c))
            h = w = 1
        elif l["op"] == "avgpool":
            out[l["name"]] = (0, (1, 1, c))
            h = w = 1
        else:
            out[l["name"]] = (0, (h, w, c))
        size[l["name"]] = size[l.get("relu_name") or l["name"]] = (h, w, c)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", default=str(DEFAULT))
    ap.add_argument("--cpu-reps", type=int, default=7)
    ap.add_argument("--json")
    ap.add_argument("--md")
    ap.add_argument("--color", choices=["auto", "always", "never"], default="auto")
    args = ap.parse_args()
    viz.setup(args.color)
    ref, comp = r8board.load_model_and_program()
    dev = r8board.R8Device()
    dev.reset()
    dev.load_parameters(comp)
    patch, _ = center_input(load_rgb(args.image))
    q = r8hw.quantize_rgb(patch[0])
    gold = ref.run(q[None], already_quantized=True)
    frame = r8hw.encode_input(q)
    macs = layer_macs(ref)

    fpga, prev = [], {"cycles": 0, "feed": 0, "passes": 0, "ppu": 0}
    for k, ins in enumerate(comp.program[:-1]):
        layer = ref.layers[k]
        dev.load(r8hw.KIND_ACT, 0, frame)
        a = dev.run(0, k + 1)
        name = layer.get("relu_name", layer["name"])
        shape = comp.tensor_shape[layer["name"] if name == "logits" else name]
        want = r8hw.tensor_to_words(np.asarray(gold[name]).reshape(shape))
        got, _ = dev.dump(ins.dst * r8hw.BUF_WORDS, len(want))
        cur = {"cycles": a.cycles, "feed": a.feed, "passes": a.passes, "ppu": a.ppu}
        fpga.append({"layer": layer["name"], "op": layer["op"], "tensor": name, "bit_exact": bool(np.array_equal(got, want)),
                     **{f"d_{k2}": cur[k2] - prev[k2] for k2 in cur}})
        prev = cur
    _, full_hw = dev.infer(q)

    c1, c4 = r8cpu.CModel(ref, 1), r8cpu.CModel(ref, 4)
    t1, t4 = {}, {}
    for model, store in ((c1, t1), (c4, t4)):
        runs = []
        for _ in range(args.cpu_reps):
            t = {}
            model.run(q, t)
            runs.append(t)
        store.update({k: float(np.median([r[k] for r in runs])) for k in runs[0]})
    tn, _ = numpy_layer_times(ref, q, 2)

    rows = []
    for f in fpga:
        m, shape = macs[f["layer"]]
        cyc = f["d_cycles"]
        pl_ms = cyc / 1e5
        rows.append({**f, "out_shape": "x".join(map(str, shape)), "macs": m, "pl_us": pl_ms * 1e3,
                     "mac_util_pct": 100 * m / (cyc * 702) if cyc and m else 0.0,
                     "feed_pct": 100 * f["d_feed"] / cyc if cyc else 0.0,
                     "c1_ms": t1[f["layer"]], "c4_ms": t4[f["layer"]], "numpy_ms": tn[f["layer"]],
                     "speedup_vs_c4": t4[f["layer"]] / pl_ms if pl_ms else None,
                     "speedup_vs_c1": t1[f["layer"]] / pl_ms if pl_ms else None})
    tot = {"pl_cycles_sum": sum(r["d_cycles"] for r in rows), "pl_cycles_full_run": int(full_hw["cycles"]),
           "macs": sum(r["macs"] for r in rows), "c1_ms": sum(t1.values()), "c4_ms": sum(t4.values()),
           "numpy_ms": sum(tn.values()), "all_bit_exact": all(r["bit_exact"] for r in rows)}

    print(viz.bold(f"Layer-by-layer: FPGA (PL compute only) vs CPU  ·  image {Path(args.image).name}"))
    hdr = (f"{'layer':16s} {'out':>9s} {'MACs':>10s} {'PL cyc':>7s} {'PL µs':>7s} {'util':>5s} "
           f"{'C 1c ms':>8s} {'C 4c ms':>8s} {'NumPy ms':>9s} {'vs C4':>6s}  exact  PL time share")
    print(viz.bold(hdr))
    mx = max(r["d_cycles"] for r in rows)
    for r in rows:
        sp = f"{r['speedup_vs_c4']:5.1f}x" if r["speedup_vs_c4"] else "     -"
        ok = viz.green("  ✓  ") if r["bit_exact"] else viz.red("  ✗  ")
        print(f"{r['layer']:16s} {r['out_shape']:>9s} {r['macs']:>10,} {r['d_cycles']:>7,} {r['pl_us']:7.1f} "
              f"{r['mac_util_pct']:4.0f}% {r['c1_ms']:8.2f} {r['c4_ms']:8.2f} {r['numpy_ms']:9.1f} {sp} {ok} "
              f"{viz.bar(r['d_cycles'] / mx, 20, 32)}")
    print(f"{'total':16s} {'':>9s} {tot['macs']:>10,} {tot['pl_cycles_sum']:>7,} {tot['pl_cycles_sum'] / 100:7.1f} "
          f"{100 * tot['macs'] / (tot['pl_cycles_sum'] * 702):4.0f}% {tot['c1_ms']:8.2f} {tot['c4_ms']:8.2f} "
          f"{tot['numpy_ms']:9.1f} {tot['c4_ms'] / (tot['pl_cycles_sum'] / 1e5):5.1f}x")
    print(viz.dim(f"sum of per-layer PL cycles {tot['pl_cycles_sum']:,}; full single run {tot['pl_cycles_full_run']:,} "
                  f"cycles. util = useful MACs / (layer cycles x 702). All 14 layer tensors bit-exact: "
                  f"{tot['all_bit_exact']}"))
    rep = {"image": args.image, "layers": rows, "totals": tot}
    if args.json:
        Path(args.json).expanduser().write_text(json.dumps(rep, indent=1))
    if args.md:
        L = ["| Layer | Output | MACs | PL cycles | PL µs | MAC util | C 1-core ms | C 4-core ms | NumPy ms | FPGA vs C 4-core | Bit-exact |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            sp = f"{r['speedup_vs_c4']:.1f}×" if r["speedup_vs_c4"] else "-"
            L.append(f"| {r['layer']} | {r['out_shape']} | {r['macs']:,} | {r['d_cycles']:,} | {r['pl_us']:.1f} | "
                     f"{r['mac_util_pct']:.0f}% | {r['c1_ms']:.2f} | {r['c4_ms']:.2f} | {r['numpy_ms']:.1f} | {sp} | "
                     f"{'✓' if r['bit_exact'] else '✗'} |")
        L.append(f"| **total** | | {tot['macs']:,} | {tot['pl_cycles_sum']:,} | {tot['pl_cycles_sum'] / 100:.1f} | "
                 f"{100 * tot['macs'] / (tot['pl_cycles_sum'] * 702):.0f}% | {tot['c1_ms']:.2f} | {tot['c4_ms']:.2f} | "
                 f"{tot['numpy_ms']:.1f} | {tot['c4_ms'] / (tot['pl_cycles_sum'] / 1e5):.1f}× | "
                 f"{'all ✓' if tot['all_bit_exact'] else '✗'} |")
        Path(args.md).expanduser().write_text("\n".join(L) + "\n")
    return 0 if tot["all_bit_exact"] else 1


if __name__ == "__main__":
    sys.exit(main())
