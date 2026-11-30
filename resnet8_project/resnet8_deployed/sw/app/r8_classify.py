"""Classify saved images on the FPGA ResNet-8 with a visual terminal report (no camera needed).

  python3 r8_classify.py ../../test_images/cifar10/cat_0000.png
  python3 r8_classify.py ../../test_images/cifar10/            (100 images: table, accuracy, confusion)
  python3 r8_classify.py ~/photo.jpg --cpu                     (also time the C CPU-only model)
  python3 r8_classify.py ../../test_images/cifar10/ --out ~/out  (+ annotated PNGs and ~/out/report.html)

Each image card shows the input with the classified centre square outlined, the
32x32 image the FPGA actually receives, all ten class probabilities, a timing
breakdown and hardware counters. Up to --cards images get a full card; larger
runs print one line per image. Arguments may be files or directories.

Preprocessing is live_demo/classify.py's square centre crop and LANCZOS 32x32
resize, then the exact input quantizer. Every image is also run on the NumPy
integer oracle (the CPU golden model) and the logits must match bit-exactly
(--no-verify skips it). Filenames starting with a CIFAR-10 class name
(cat_0042.png) give a ground-truth label and an accuracy figure.

Timers: total = preprocessing start -> logits CPU-visible. Inside it:
preprocess (crop, resize, quantize), frame DMA (MM2S), PL run (START->done IRQ),
driver (frame packing, result read, syscall). PL clock 100 MHz.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import r8_viz as viz
from r8_camera import CLASSES, center_input, r8board
from r8board import r8hw

sys.path.insert(0, str(Path(__file__).resolve().parent / "cpu_ref"))
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
MACS = 0


def count_macs(ref):
    """Multiply-accumulates per frame from the layer shapes (32x32 input, SAME padding)."""
    size, n = {"input": 32}, 0
    for l in ref.layers:
        s = size[l["inputs"][0]]
        if l["op"] == "conv":
            s = (s + l["stride"] - 1) // l["stride"]
            n += s * s * int(np.prod(l["weights"].shape))
        elif l["op"] == "dense":
            n += int(np.prod(l["weights"].shape))
        size[l.get("relu_name") or l["name"]] = size[l["name"]] = s
    return n


def collect(paths):
    files = []
    for p in map(Path, paths):
        p = p.expanduser()
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in EXTS)
        elif p.is_file():
            files.append(p)
        else:
            raise SystemExit(f"not found: {p}")
    if not files:
        raise SystemExit("no images found")
    return files


def truth_of(path):
    head = Path(path).stem.split("_")[0].lower()
    return head if head in CLASSES else None


def load_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


class Session:
    """FPGA with parameters loaded once, plus the CPU golden model and an optional C baseline."""

    def __init__(self, verify=True, cpu=False, quiet=False):
        t0 = time.perf_counter()
        self.ref, comp = r8board.load_model_and_program()
        self.dev = r8board.R8Device()
        self.dev.reset()
        self.param = self.dev.load_parameters(comp)
        global MACS
        MACS = count_macs(self.ref)
        self.verify = verify
        self.cpu = None
        if cpu:
            import r8cpu
            self.cpu = r8cpu.CModel(self.ref, 4)
        self.startup_s = time.perf_counter() - t0
        if not quiet:
            self.banner()

    def banner(self):
        d = self.dev
        print(viz.bold("KV260 FPGA ResNet-8") + viz.dim(f"  interface {d.reg('ID'):#010x}, PL clock 100 MHz, "
              f"27x26 INT8 array (702 MACs)"))
        print(viz.dim(f"parameters {self.param['bytes']:,} B uploaded once in {self.param['wall_s'] * 1e3:.1f} ms "
                      f"(sha256 {self.param['sha256'][:16]}); runs so far {d.reg('RUNS')}"))

    def classify(self, rgb, name="image", truth=None, repeat=1):
        runs = []
        for _ in range(max(1, repeat)):
            t0 = time.perf_counter()
            patch, region = center_input(rgb)
            q = r8hw.quantize_rgb(patch[0])
            t1 = time.perf_counter()
            logits, hw = self.dev.infer(q)
            t2 = time.perf_counter()
            runs.append((t0, t1, t2, logits, hw))
        t0, t1, t2, logits, hw = runs[len(runs) // 2]
        for r in runs[1:]:
            if not np.array_equal(r[3], runs[0][3]):
                raise RuntimeError(f"{name}: FPGA logits differ between repeats")
        totals = [(r[2] - r[0]) * 1e3 for r in runs]
        res = {"name": name, "truth": truth, "logits": logits, "patch": patch[0], "region": region,
               "shown": viz.with_crop_box(rgb, region), "rgb": rgb, "size": rgb.shape[1::-1],
               "pre_ms": (t1 - t0) * 1e3, "ioctl_ms": hw["ioctl_ns"] / 1e6, "dma_ms": hw["load_ns"] / 1e6,
               "run_ms": hw["run_ns"] / 1e6, "total_ms": float(np.median(totals)), "totals": totals,
               "cycles": hw["cycles"], "feed": self.dev.reg("FEED"), "passes": self.dev.reg("PASSES"),
               "ppu": self.dev.reg("PPU"), "match": None, "ref_ms": None, "cpu_ms": None}
        res["probs"] = self.ref.probabilities({"logits": logits[None]})[0]
        res["pred"] = CLASSES[int(np.argmax(logits))]
        if self.verify:
            t = time.perf_counter()
            gold = self.ref.run(q[None], already_quantized=True)["logits"][0]
            res["ref_ms"] = (time.perf_counter() - t) * 1e3
            res["match"] = bool(np.array_equal(gold, logits))
        if self.cpu is not None:
            t = time.perf_counter()
            cl = self.cpu.run(q)["logits"]
            res["cpu_ms"] = (time.perf_counter() - t) * 1e3
            if not np.array_equal(cl, logits):
                res["match"] = False
        return res


def card(r, cols=24):
    w, h = r["size"]
    right = [viz.bold("class probabilities") + viz.dim("   (INT8 logit)")] + \
        viz.prob_lines(r["probs"], CLASSES, r["logits"], r["truth"])
    title = f"━━ {r['name']} " if viz.UNICODE else f"== {r['name']} "
    out = ["", viz.bold(title + ("━" if viz.UNICODE else "=") * max(4, 70 - len(title)))]
    if (w, h) == (32, 32):
        only = viz.image_lines(r["patch"], 32, rows=16) + [viz.dim("32x32 input = what the FPGA sees")]
        out += viz.side_by_side(only, right, gap=3)
    else:
        left = viz.image_lines(r["rgb"], cols, box=r["region"]) + [viz.dim(f"input {w}x{h}, yellow = centre crop")]
        mid = viz.image_lines(r["patch"], cols, rows=cols // 2) + [viz.dim("32x32 sent to FPGA")]
        out += viz.side_by_side(left, mid, right, gap=3)
    conf = r["probs"].max() * 100
    verdict = ""
    if r["truth"]:
        verdict = viz.green(" ✓ correct") if r["truth"] == r["pred"] else viz.red(f" ✗ wrong (truth: {r['truth']})")
    out.append(f"FPGA says: {viz.bold(viz.cyan(r['pred'].upper()))} {conf:.1f}%{verdict}")
    drv = max(0.0, r["ioctl_ms"] - r["dma_ms"] - r["run_ms"])
    other = max(0.0, r["total_ms"] - r["pre_ms"] - r["ioctl_ms"])
    out += viz.timing_lines([("preprocess", r["pre_ms"], 35), ("frame DMA", r["dma_ms"], 33),
                             ("PL run", r["run_ms"], 32), ("driver", drv + other, 90)], r["total_ms"], width=40)
    util = MACS / (r["cycles"] * 702) * 100
    out.append(viz.dim(f"hardware: {r['cycles']:,} cycles = {r['cycles'] / 1e5:.3f} ms @100 MHz, array fed "
                       f"{r['feed'] / r['cycles'] * 100:.0f}% of cycles, {r['passes']} weight-tile passes, "
                       f"{util:.0f}% MAC utilisation, {MACS * 2 / (r['cycles'] / 1e8) / 1e9:.1f} GOP/s"))
    chk = []
    if r["match"] is not None:
        chk.append(viz.green("CPU golden ✓ bit-exact") if r["match"] else viz.red("CPU golden ✗ MISMATCH"))
    if r["ref_ms"] is not None:
        chk.append(f"NumPy reference {viz.fmt_ms(r['ref_ms'])} ({r['ref_ms'] / r['total_ms']:.0f}x slower)")
    if r["cpu_ms"] is not None:
        chk.append(f"C on 4 A53 cores {viz.fmt_ms(r['cpu_ms'])} ({r['cpu_ms'] / r['total_ms']:.1f}x slower)")
    if chk:
        out.append(" · ".join(chk))
    return out


def line(r):
    p = r["probs"].max()
    ok = "" if not r["truth"] else (viz.green("✓") if r["truth"] == r["pred"] else viz.red("✗ " + r["truth"]))
    gold = "" if r["match"] is None else (viz.dim("golden ✓") if r["match"] else viz.red("golden MISMATCH"))
    code = 90 if not r["truth"] else 32 if r["truth"] == r["pred"] else 31
    return (f"{r['name'][:26]:26s} {r['pred']:10s} {viz.bar(p, 12, code)} {p * 100:5.1f}%  "
            f"{viz.pad(ok, 13)} {r['total_ms']:6.2f} ms  {gold}")


def summary(results, param):
    out = ["", viz.bold("━━ summary" if viz.UNICODE else "== summary")]
    tot = np.concatenate([r["totals"] for r in results])
    mism = sum(r["match"] is False for r in results)
    out.append(f"{len(results)} images, {len(tot)} FPGA inferences: frame->logits median {np.median(tot):.3f} ms, "
               f"p95 {np.percentile(tot, 95):.3f} ms; PL run {results[0]['cycles'] / 1e5:.3f} ms per frame")
    out.append(viz.green("golden check: all logits bit-exact with the CPU integer model") if not mism and
               results[0]["match"] is not None else (viz.red(f"golden MISMATCHES: {mism}") if mism else
                                                     viz.dim("golden check skipped")))
    lab = [r for r in results if r["truth"]]
    if lab:
        cm = np.zeros((10, 10), int)
        for r in lab:
            cm[CLASSES.index(r["truth"]), CLASSES.index(r["pred"])] += 1
        acc = np.trace(cm) / cm.sum()
        out.append(f"accuracy {viz.bold(f'{np.trace(cm)}/{cm.sum()} = {acc * 100:.1f}%')}  "
                   + viz.bar(acc, 30, 32))
        if len(lab) >= 20:
            out += ["", "confusion matrix (rows = true class, green = correct):"] + viz.confusion_lines(cm, CLASSES)
    ref = [r["ref_ms"] for r in results if r["ref_ms"] is not None]
    cpu = [r["cpu_ms"] for r in results if r["cpu_ms"] is not None]
    if ref or cpu:
        out += ["", "per-frame latency, CPU vs FPGA (median, log scale):"]
        rows = [("FPGA (this design)", float(np.median(tot)), 32)]
        if cpu:
            rows.append(("C, 4x A53 cores", float(np.median(cpu)), 33))
        if ref:
            rows.append(("NumPy reference", float(np.median(ref)), 31))
        hi = np.log10(max(v for _, v, _ in rows) * 1.2)
        for name, v, code in rows:
            out.append(f"  {name:20s} {viz.bar((np.log10(v) + 1) / (hi + 1), 36, code)} {viz.fmt_ms(v):>9s}  "
                       f"{'' if code == 32 else f'{v / rows[0][1]:.1f}x slower'}")
        out.append(viz.dim("  (FPGA includes preprocessing and DMA; for a controlled comparison run r8_bench.py)"))
    return out


def annotate_png(r, path):
    im = Image.fromarray(r["shown"])
    s = max(1, 256 // min(im.size))
    if s > 1:
        im = im.resize((im.width * s, im.height * s), Image.NEAREST)
    canvas = Image.new("RGB", (max(im.width, 256), im.height + 44))
    canvas.paste(im, (0, 44))
    d = ImageDraw.Draw(canvas)
    lab = f"FPGA: {r['pred']} {r['probs'].max() * 100:.0f}%"
    if r["truth"]:
        lab += f"  (truth {r['truth']} {'OK' if r['truth'] == r['pred'] else 'X'})"
    d.text((4, 4), lab, fill=(255, 255, 255))
    d.text((4, 24), f"{r['total_ms']:.2f} ms total, PL {r['cycles'] / 1e5:.3f} ms", fill=(200, 255, 200))
    canvas.save(path)


def html_summary(results, param):
    tot = np.concatenate([r["totals"] for r in results])
    lab = [r for r in results if r["truth"]]
    s = (f"<p>{len(results)} images · frame→logits median {np.median(tot):.3f} ms, p95 {np.percentile(tot, 95):.3f} ms"
         f" · PL {results[0]['cycles'] / 1e5:.3f} ms ({results[0]['cycles']:,} cycles @100 MHz)"
         f" · parameters {param['bytes']:,} B loaded once in {param['wall_s'] * 1e3:.1f} ms")
    if lab:
        s += f" · accuracy {sum(r['truth'] == r['pred'] for r in lab)}/{len(lab)}"
    mism = sum(r["match"] is False for r in results)
    s += f" · golden mismatches {mism}</p>" if results[0]["match"] is not None else "</p>"
    if len(lab) >= 20:
        cm = np.zeros((10, 10), int)
        for r in lab:
            cm[CLASSES.index(r["truth"]), CLASSES.index(r["pred"])] += 1
        head = "".join(f"<th>{n[:5]}</th>" for n in CLASSES)
        body = "".join(f"<tr><th>{n}</th>" + "".join(
            f"<td style='background:{'#1a5' if i == j and v else '#a33' if v else 'none'}'>{v or ''}</td>"
            for j, v in enumerate(cm[i])) + "</tr>" for i, n in enumerate(CLASSES))
        s += f"<h2>Confusion matrix (rows: truth)</h2><table><tr><th></th>{head}</tr>{body}</table>"
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="image files and/or directories")
    ap.add_argument("--cards", type=int, default=10, help="full visual card per image if at most this many images")
    ap.add_argument("--cols", type=int, default=24, help="terminal width of each image (characters)")
    ap.add_argument("--color", choices=["auto", "always", "never"], default="auto")
    ap.add_argument("--out", help="write annotated PNGs and report.html here")
    ap.add_argument("--html", help="write an HTML report (default <out>/report.html)")
    ap.add_argument("--csv", help="per-image results")
    ap.add_argument("--repeat", type=int, default=1, help="FPGA runs per image (timing statistics)")
    ap.add_argument("--cpu", action="store_true", help="also run and time the C CPU-only model (4 cores)")
    ap.add_argument("--no-verify", action="store_true", help="skip the NumPy golden check")
    args = ap.parse_args()
    viz.setup(args.color)
    files = collect(args.inputs)
    ses = Session(verify=not args.no_verify, cpu=args.cpu)
    print(viz.dim(f"{len(files)} image(s)"))
    show_cards = len(files) <= args.cards
    if not show_cards:
        print(viz.bold(f"{'image':26s} {'FPGA class':10s} {'confidence':19s} {'truth':13s} {'time':>9s}"))
    results = []
    for f in files:
        r = ses.classify(load_rgb(f), f.name, truth_of(f), args.repeat)
        results.append(r)
        print("\n".join(card(r, args.cols)) if show_cards else line(r), flush=True)
    print("\n".join(summary(results, ses.param)))
    if args.out:
        out = Path(args.out).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        for r in results:
            annotate_png(r, out / f"{Path(r['name']).stem}_fpga.png")
    html_path = args.html or (str(Path(args.out).expanduser() / "report.html") if args.out else None)
    if html_path:
        viz.html_report(html_path, "KV260 FPGA ResNet-8 results", results, CLASSES, html_summary(results, ses.param))
        print(viz.dim(f"HTML report: {html_path}  (view: python3 -m http.server -d {Path(html_path).parent} 8000, "
                      f"then browse http://<board-ip>:8000/{Path(html_path).name})"))
    if args.csv:
        Path(args.csv).expanduser().parent.mkdir(parents=True, exist_ok=True)
        with open(Path(args.csv).expanduser(), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["image", "truth", "fpga_class", "confidence", "logits", "golden_match", "total_ms_median",
                        "preprocess_ms", "frame_dma_ms", "pl_run_ms", "hw_cycles", "numpy_ref_ms", "c4_cpu_ms"])
            for r in results:
                w.writerow([r["name"], r["truth"] or "", r["pred"], f"{r['probs'].max():.4f}",
                            " ".join(map(str, r["logits"].tolist())), r["match"], f"{r['total_ms']:.3f}",
                            f"{r['pre_ms']:.3f}", f"{r['dma_ms']:.4f}", f"{r['run_ms']:.4f}", r["cycles"],
                            "" if r["ref_ms"] is None else f"{r['ref_ms']:.2f}",
                            "" if r["cpu_ms"] is None else f"{r['cpu_ms']:.2f}"])
    return 1 if any(r["match"] is False for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
