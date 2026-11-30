"""Board self-test: golden comparison, per-layer dumps, latency, recovery.

  sudo python3 r8_selftest.py [--repeat 200] [--image path.png] [--json report.json]

Every frame's ten INT8 logits must equal IntegerModel.run on the CPU; each
layer's tensor is dumped through S2MM after a truncated program run and must
match the oracle. Latency: 'transaction' starts before quantization and
DMA-buffer preparation and stops when logits are CPU-visible.
"""
import argparse
import fcntl
import json
import platform
import time

import numpy as np

import r8board
from r8board import r8hw

import sys
sys.path.insert(0, str(r8board.HERE.parents[1] / "model"))
from frames import all_frames  # noqa: E402


def pct(v, q):
    return float(np.percentile(np.asarray(v, np.float64), q))


def check_layers(dev, ref, comp, rgb):
    gold = ref.run(rgb[None])
    frame = r8hw.encode_input(r8hw.quantize_rgb(rgb))
    out = []
    for k, ins in enumerate(comp.program[:-1]):
        # Buffer 0 (input) is reused by later layers, so every truncated run starts from a fresh frame.
        dev.load(r8hw.KIND_ACT, 0, frame)
        a = dev.run(0, k + 1)
        layer = ref.layers[k]
        name = layer.get("relu_name", layer["name"])
        shape = comp.tensor_shape[layer["name"] if name == "logits" else name]
        want = r8hw.tensor_to_words(np.asarray(gold[name]).reshape(shape))
        got, ns = dev.dump(ins.dst * r8hw.BUF_WORDS, len(want))
        ok = np.array_equal(got, want)
        out.append({"layer": name, "words": len(want), "match": ok, "cycles": a.cycles, "dump_ns": ns})
        if not ok:
            raise SystemExit(f"FAIL layer {name}: {int((got != want).sum())} mismatching bytes")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repeat", type=int, default=100)
    ap.add_argument("--image", action="append", default=[])
    ap.add_argument("--json", default="r8_selftest.json")
    args = ap.parse_args()
    ref, comp = r8board.load_model_and_program()
    dev = r8board.R8Device()
    report = {"host": platform.uname()._asdict(), "id": hex(dev.reg("ID")), "config": hex(dev.reg("CONFIG"))}
    dev.reset()
    report["param_load"] = dev.load_parameters(comp)
    pl = report["param_load"]
    print(f"interface {report['id']}, parameters {pl['bytes']} B loaded in {pl['wall_s']*1e3:.2f} ms "
          f"(weights DMA {pl['dma_ns']['weights']/1e3:.1f} us = "
          f"{len(comp.weights)*32/pl['dma_ns']['weights']*1e3:.1f} MB/s), image sha256 {pl['sha256']}")

    frames = all_frames()
    for path in args.image:
        from PIL import Image
        sys.path.insert(0, str(r8hw.LIVE_DEMO))
        from classify import center_input
        with Image.open(path) as im:
            frames[path] = center_input(np.asarray(im.convert("RGB")))[0][0]

    report["layers_sample"] = check_layers(dev, ref, comp, frames["sample"])
    print(f"PASS per-layer dump: {len(report['layers_sample'])} tensors bit-exact for 'sample'")

    results = {}
    for name, rgb in frames.items():
        gold = ref.run(rgb[None])["logits"][0]
        trans, ioctl, hw, cyc = [], [], [], set()
        for i in range(args.repeat):
            t0 = time.perf_counter()
            q = r8hw.quantize_rgb(rgb)
            logits, t = dev.infer(q)
            t1 = time.perf_counter()
            if not np.array_equal(logits, gold):
                raise SystemExit(f"FAIL {name} run {i}: fpga {logits.tolist()} golden {gold.tolist()}")
            trans.append((t1 - t0) * 1e3)
            ioctl.append(t["ioctl_ns"] / 1e6)
            hw.append(t["run_ns"] / 1e6)
            cyc.add(t["cycles"])
        mm, _ = dev.infer(r8hw.quantize_rgb(rgb), mmio_input=True)
        if not np.array_equal(mm, gold):
            raise SystemExit(f"FAIL {name}: MMIO-input path mismatch")
        results[name] = {"logits": gold.tolist(), "class": r8hw_class(gold), "runs": args.repeat,
                         "transaction_ms_median": pct(trans, 50), "transaction_ms_p95": pct(trans, 95),
                         "ioctl_ms_median": pct(ioctl, 50), "run_ms_median": pct(hw, 50),
                         "hw_cycles": sorted(cyc), "hw_ms": max(cyc) / r8board.CLOCK_HZ * 1e3}
        r = results[name]
        print(f"PASS {name:9s} {args.repeat} runs bit-exact, class {r['class']:10s} "
              f"transaction median {r['transaction_ms_median']:.3f} ms p95 {r['transaction_ms_p95']:.3f} ms, "
              f"ioctl {r['ioctl_ms_median']:.3f} ms, run {r['run_ms_median']:.3f} ms, cycles {r['hw_cycles']}")
    report["frames"] = results

    # Recovery: a 1000-cycle watchdog must fault the run; reset restores service with warm parameters.
    reg = r8board.Reg(0x48, 1000)
    fcntl.ioctl(dev.fd, r8board.IOC_WRREG, reg)
    try:
        dev.infer(r8hw.quantize_rgb(frames["sample"]))
        raise SystemExit("FAIL watchdog did not trigger")
    except OSError as e:
        report["recovery"] = {"forced_fault_errno": e.errno}
    fcntl.ioctl(dev.fd, r8board.IOC_WRREG, r8board.Reg(0x48, 100_000_000))
    logits, _ = dev.infer(r8hw.quantize_rgb(frames["sample"]))
    assert np.array_equal(logits, ref.run(frames["sample"][None])["logits"][0])
    print(f"PASS recovery: forced watchdog fault (errno {report['recovery']['forced_fault_errno']}), "
          "soft reset, warm rerun bit-exact")
    report["runs_counter"] = dev.reg("RUNS")
    with open(args.json, "w") as f:
        json.dump(report, f, indent=1, default=str)
    print(f"PASS r8_selftest: report {args.json}")


def r8hw_class(logits):
    sys.path.insert(0, str(r8hw.LIVE_DEMO))
    from resnet8.common import CLASSES
    return CLASSES[int(np.argmax(logits))]


if __name__ == "__main__":
    main()
