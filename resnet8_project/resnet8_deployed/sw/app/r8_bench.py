"""CPU-only vs FPGA-accelerated ResNet-8 benchmark on the KV260.

  python3 r8_bench.py                                   (100 CIFAR test images, ~1 min)
  python3 r8_bench.py --json bench.json --md bench.md   (save results)

Backends (all produce bit-identical INT8 logits; this is checked on every image):
  fpga       this design: 27x26 INT8 array in PL at 100 MHz via /dev/r8accel
  c-4core    r8cpu.c, gcc -O3 -mcpu=cortex-a53, OpenMP on all 4 A53 cores
  c-1core    the same C code on one core
  numpy-blas NumPy im2col + float32 GEMM (exact for this model)
  numpy-ref  the golden integer model (live_demo/resnet8/integer.py), as used by classify.py

Timer boundaries (time.perf_counter on the A53):
  network     quantized INT8 32x32x3 frame in memory -> 10 INT8 logits in memory.
              For fpga this includes the ioctl, frame packing, MM2S DMA, PL run and result read.
  end-to-end  decoded RGB image -> class index, adding centre crop + LANCZOS resize + quantize.
  throughput  back-to-back frames over the whole image set, one process, frames/s.
Cold start (parameter upload / model preparation) is reported separately, not in per-frame numbers.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import r8_viz as viz
from r8_camera import CLASSES, center_input, r8board, reference_center_input
from r8_classify import collect, count_macs, load_rgb, truth_of
from r8board import r8hw

sys.path.insert(0, str(Path(__file__).resolve().parent / "cpu_ref"))
import r8cpu  # noqa: E402

DEFAULT_IMAGES = Path(__file__).resolve().parents[2] / "test_images" / "cifar10"


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def sysinfo(dev, param):
    cpu = Path("/sys/devices/system/cpu/cpu0/cpufreq")
    rd = lambda p: (cpu / p).read_text().strip() if (cpu / p).exists() else "?"
    return {"board": sh("cat /sys/firmware/devicetree/base/model | tr -d '\\0'"), "kernel": platform.release(),
            "os": sh("grep PRETTY_NAME /etc/os-release | cut -d= -f2 | tr -d '\"'"),
            "cpu": f"{os.cpu_count()}x Cortex-A53", "cpu_mhz": int(rd("scaling_cur_freq")) // 1000
            if rd("scaling_cur_freq").isdigit() else None, "governor": rd("scaling_governor"),
            "python": platform.python_version(), "numpy": np.__version__,
            "blas": sh("readlink -f /etc/alternatives/libblas.so.3-aarch64-linux-gnu"),
            "gcc": sh("gcc --version | head -1"), "c_flags": " ".join(r8cpu.CFLAGS),
            "fpga_interface": f"{dev.reg('ID'):#010x}", "pl_clock_mhz": 100, "array": "27x26 INT8 (702 MACs)",
            "bitstream_sha256": sh("sha256sum /lib/firmware/xilinx/r8accel/r8_kv260.bit.bin | cut -c1-64"),
            "parameter_image_sha256": param["sha256"]}


def stats(ms):
    a = np.asarray(ms, float)
    return {"n": int(a.size), "median_ms": float(np.median(a)), "p95_ms": float(np.percentile(a, 95)),
            "mean_ms": float(a.mean()), "min_ms": float(a.min()), "max_ms": float(a.max())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", default=[str(DEFAULT_IMAGES)])
    ap.add_argument("--n", type=int, default=100, help="max images")
    ap.add_argument("--repeat", type=int, default=20, help="timed FPGA runs per image")
    ap.add_argument("--cpu-repeat", type=int, default=3, help="timed runs per image for the C backends")
    ap.add_argument("--slow-n", type=int, default=10, help="images timed (once each) for the NumPy backends")
    ap.add_argument("--json")
    ap.add_argument("--md")
    ap.add_argument("--color", choices=["auto", "always", "never"], default="auto")
    args = ap.parse_args()
    viz.setup(args.color)
    files = collect(args.images)[:args.n]

    print(viz.bold("ResNet-8 on KV260: CPU-only vs FPGA") + viz.dim(f"  ({len(files)} images)"))
    cold = {}
    t = time.perf_counter()
    ref, comp = r8board.load_model_and_program()
    cold["load_export_and_compile_ms"] = (time.perf_counter() - t) * 1e3
    dev = r8board.R8Device()
    dev.reset()
    param = dev.load_parameters(comp)
    cold["fpga_parameter_upload_ms"] = param["wall_s"] * 1e3
    cold["fpga_parameter_bytes"] = param["bytes"]
    cold["fpga_weight_dma_us"] = param["dma_ns"]["weights"] / 1e3
    t = time.perf_counter()
    c4, c1 = r8cpu.CModel(ref, 4), r8cpu.CModel(ref, 1)
    cold["c_model_prepare_ms"] = (time.perf_counter() - t) * 1e3
    blas = r8cpu.BlasModel(ref)
    info = sysinfo(dev, param)
    macs = count_macs(ref)
    print(viz.dim(f"{info['board']} | {info['os']} | kernel {info['kernel']} | {info['cpu']} @ {info['cpu_mhz']} MHz "
                  f"({info['governor']}) | PL 100 MHz"))

    fpga_infer = lambda q: dev.infer(q)[0]
    backends = {"fpga": fpga_infer, "c-4core": lambda q: c4.run(q)["logits"],
                "c-1core": lambda q: c1.run(q)["logits"], "numpy-blas": lambda q: blas.run(q)["logits"],
                "numpy-ref": lambda q: ref.run(q[None], already_quantized=True)["logits"][0]}
    slow = {"numpy-blas", "numpy-ref"}

    rgbs = [load_rgb(f) for f in files]
    pre_ms, qs = [], []
    for rgb in rgbs:
        t = time.perf_counter()
        patch, _ = center_input(rgb)
        qs.append(r8hw.quantize_rgb(patch[0]))
        pre_ms.append((time.perf_counter() - t) * 1e3)
        if not np.array_equal(patch, reference_center_input(rgb)[0]):
            raise SystemExit("preprocessing differs from live_demo classify.center_input")

    print(viz.dim("checking every backend against the golden model on every image ..."), flush=True)
    gold = [ref.run(q[None], already_quantized=True)["logits"][0] for q in qs]
    mism = {k: 0 for k in backends}
    checked = {k: 0 for k in backends}
    for i, q in enumerate(qs):
        for k, fn in backends.items():
            if k in slow and i >= args.slow_n:
                continue
            checked[k] += 1
            mism[k] += not np.array_equal(fn(q), gold[i])
    labelled = [(i, truth_of(f)) for i, f in enumerate(files) if truth_of(f)]
    acc = (sum(CLASSES[int(np.argmax(gold[i]))] == t for i, t in labelled), len(labelled))

    res = {}
    for k, fn in backends.items():
        print(viz.dim(f"timing {k} ..."), flush=True)
        net, e2e = [], []
        idx = range(min(args.slow_n, len(qs))) if k in slow else range(len(qs))
        reps = 1 if k in slow else args.repeat if k == "fpga" else args.cpu_repeat
        for i in idx:
            fn(qs[i])
            for _ in range(reps):
                t = time.perf_counter()
                fn(qs[i])
                net.append((time.perf_counter() - t) * 1e3)
            t = time.perf_counter()
            patch, _ = center_input(rgbs[i])
            int(np.argmax(fn(r8hw.quantize_rgb(patch[0]))))
            e2e.append((time.perf_counter() - t) * 1e3)
        n_tp = len(idx)
        c0, w0 = time.process_time(), time.perf_counter()
        for i in idx:
            fn(qs[i])
        wall, cpu_s = time.perf_counter() - w0, time.process_time() - c0
        res[k] = {"network": stats(net), "end_to_end": stats(e2e), "throughput_fps": n_tp / wall,
                  "process_cpu_util_pct": 100 * cpu_s / wall, "bit_exact": mism[k] == 0,
                  "images_checked": checked[k], "mismatches": mism[k]}
        res[k]["gops"] = 2 * macs / (res[k]["network"]["median_ms"] / 1e3) / 1e9

    hw = []
    for q in qs[:20]:
        _, h = dev.infer(q)
        hw.append(h)
    fpga_hw = {"pl_cycles": int(np.median([h["cycles"] for h in hw])),
               "pl_run_ms": float(np.median([h["run_ns"] for h in hw]) / 1e6),
               "frame_dma_us": float(np.median([h["load_ns"] for h in hw]) / 1e3),
               "ioctl_ms": float(np.median([h["ioctl_ns"] for h in hw]) / 1e6),
               "feed_cycles": dev.reg("FEED"), "weight_tile_passes": dev.reg("PASSES"), "ppu_cycles": dev.reg("PPU")}
    fpga_hw["pl_only_gops"] = 2 * macs / (fpga_hw["pl_cycles"] / 1e8) / 1e9
    fpga_hw["mac_utilisation_pct"] = 100 * macs / (fpga_hw["pl_cycles"] * 702)
    report = {"system": info, "macs_per_frame": macs, "images": len(files), "accuracy_top1": acc,
              "preprocess": stats(pre_ms), "cold_start": cold, "backends": res, "fpga_hw": fpga_hw,
              "timer_boundaries": __doc__.split("Timer boundaries")[1].split("Cold start")[0].strip()}

    f = res["fpga"]
    names = {"fpga": "FPGA (this design)", "c-4core": "C, 4x A53 cores", "c-1core": "C, 1x A53 core",
             "numpy-blas": "NumPy float32 GEMM", "numpy-ref": "NumPy integer ref"}
    colors = {"fpga": 32, "c-4core": 33, "c-1core": 33, "numpy-blas": 31, "numpy-ref": 31}
    print()
    print(viz.bold("network latency, frame -> logits (median, log scale)"))
    lo, hi = np.log10(0.1), np.log10(max(r["network"]["median_ms"] for r in res.values()) * 1.2)
    for k, r in res.items():
        m = r["network"]["median_ms"]
        frac = (np.log10(m) - lo) / (hi - lo)
        sp = "" if k == "fpga" else f"FPGA {m / f['network']['median_ms']:.1f}x faster"
        print(f"  {names[k]:20s} {viz.bar(frac, 36, colors[k])} {viz.fmt_ms(m):>9s}  {viz.dim(sp)}")
    print()
    hdr = f"  {'backend':20s} {'net med':>9s} {'net p95':>9s} {'e2e med':>9s} {'frames/s':>9s} {'GOP/s':>7s} {'CPU busy':>9s}  exact"
    print(viz.bold(hdr))
    for k, r in res.items():
        ok = viz.green(f"✓ {r['images_checked']}") if r["bit_exact"] else viz.red(f"✗ {r['mismatches']}")
        print(f"  {names[k]:20s} {viz.fmt_ms(r['network']['median_ms']):>9s} {viz.fmt_ms(r['network']['p95_ms']):>9s} "
              f"{viz.fmt_ms(r['end_to_end']['median_ms']):>9s} {r['throughput_fps']:9.1f} {r['gops']:7.2f} "
              f"{r['process_cpu_util_pct']:8.0f}%  {ok}")
    print()
    print(viz.bold("FPGA detail"))
    print(f"  PL run {fpga_hw['pl_cycles']:,} cycles = {fpga_hw['pl_cycles'] / 1e5:.3f} ms @100 MHz "
          f"({fpga_hw['pl_only_gops']:.1f} GOP/s, {fpga_hw['mac_utilisation_pct']:.0f}% of the 702 MACs busy on useful work)")
    print(f"  ioctl {fpga_hw['ioctl_ms']:.3f} ms = frame DMA {fpga_hw['frame_dma_us']:.0f} µs + PL run "
          f"{fpga_hw['pl_run_ms']:.3f} ms + driver; preprocessing on the A53 {viz.fmt_ms(report['preprocess']['median_ms'])}")
    print(f"  cold start: {cold['fpga_parameter_bytes']:,} B of parameters uploaded in "
          f"{cold['fpga_parameter_upload_ms']:.1f} ms (weights DMA {cold['fpga_weight_dma_us']:.0f} µs); "
          f"once per bitstream load")
    print(f"  {macs:,} MACs per frame; top-1 on these images {acc[0]}/{acc[1]}; "
          f"all backends bit-exact: {all(r['bit_exact'] for r in res.values())}")
    print(viz.dim("  'CPU busy' = this process's CPU time / wall time (100% = one core; C 4-core can exceed it)."))

    if args.json:
        Path(args.json).expanduser().write_text(json.dumps(report, indent=1, default=str))
    if args.md:
        L = ["# ResNet-8 on KV260: CPU-only vs FPGA", "",
             f"{info['board']}, {info['os']}, kernel {info['kernel']}, {info['cpu']} @ {info['cpu_mhz']} MHz "
             f"({info['governor']}), PL 100 MHz, bitstream sha256 `{info['bitstream_sha256'][:16]}`. "
             f"{len(files)} images, {macs:,} MACs/frame. All backends produce bit-identical logits.", "",
             "| Backend | Network median | Network p95 | End-to-end median | Frames/s | GOP/s | CPU busy | FPGA speedup | Bit-exact |",
             "|---|---|---|---|---|---|---|---|---|"]
        for k, r in res.items():
            speedup = r["network"]["median_ms"] / f["network"]["median_ms"]
            L.append(f"| {names[k]} | {r['network']['median_ms']:.3f} ms | {r['network']['p95_ms']:.3f} ms | "
                     f"{r['end_to_end']['median_ms']:.3f} ms | {r['throughput_fps']:.1f} | {r['gops']:.2f} | "
                     f"{r['process_cpu_util_pct']:.0f}% | {speedup:.1f}x | "
                     f"{r['images_checked'] - r['mismatches']}/{r['images_checked']} |")
        L += ["", f"FPGA PL run: {fpga_hw['pl_cycles']:,} cycles = {fpga_hw['pl_cycles'] / 1e5:.3f} ms "
                  f"({fpga_hw['pl_only_gops']:.1f} GOP/s, {fpga_hw['mac_utilisation_pct']:.0f}% MAC utilisation). "
                  f"Cold parameter upload {cold['fpga_parameter_upload_ms']:.1f} ms.", "",
              "Timer boundaries: " + report["timer_boundaries"].replace("\n", " ")]
        Path(args.md).expanduser().write_text("\n".join(L) + "\n")
    return 0 if all(r["bit_exact"] for r in res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
