"""Interactive FPGA ResNet-8 demo shell (no camera needed).

  python3 r8_demo.py

Type a class name (cat, dog, ship ...) for a random test image of that class,
'random', 'next', a path to your own image, 'all' for the whole test set,
'bench' for CPU vs FPGA on the last image, 'view <file>' to look at any image,
'serve' to browse the session's HTML report from your PC. 'help' lists everything.
"""
import argparse
import random
import shutil
import socket
import sys
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

import r8_viz as viz
from r8_classify import (CLASSES, Session, card, collect, html_summary, line, load_rgb, summary, truth_of,
                         annotate_png)
from r8board import r8hw

TEST_DIR = Path(__file__).resolve().parents[2] / "test_images"
HELP = """commands:
  cat | dog | ship | ...   random CIFAR-10 test image of that class
  random  (r)              random test image          next (n)   next test image in order
  <path>                   classify your own image file, or every image in a folder
  all                      whole test set: table, accuracy, confusion matrix
  bench                    CPU-only vs FPGA timing on the last image (C 1/4 cores, NumPy, FPGA)
  view <path>              show any image in the terminal
  save                     write annotated PNGs + report.html for this session to {out}
  serve [port]             save, then serve {out} over HTTP for your PC's browser
  info                     hardware counters and parameter status
  help (?)   quit (q)"""


def board_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "<board-ip>"


class Demo:
    def __init__(self, out, cols):
        self.out, self.cols = Path(out).expanduser(), cols
        self.ses = Session(verify=True, cpu=False)
        self.tests = collect([TEST_DIR / "cifar10"]) if (TEST_DIR / "cifar10").is_dir() else []
        if (TEST_DIR / "sample.png").exists():
            self.tests.append(TEST_DIR / "sample.png")
        self.pos, self.history, self.last_rgb, self.server, self.cpu = 0, [], None, None, {}

    def run_files(self, files, force_cards=False):
        res = []
        many = len(files) > 6 and not force_cards
        if many:
            print(viz.bold(f"{'image':26s} {'FPGA class':10s} {'confidence':19s} {'truth':13s} {'time':>9s}"))
        for f in files:
            rgb = load_rgb(f)
            r = self.ses.classify(rgb, Path(f).name, truth_of(f))
            self.last_rgb = rgb
            res.append(r)
            print(line(r) if many else "\n".join(card(r, self.cols)), flush=True)
        if len(res) > 1:
            print("\n".join(summary(res, self.ses.param)))
        self.history += res

    def bench(self):
        if self.last_rgb is None:
            print("classify an image first")
            return
        if not self.cpu:
            sys.path.insert(0, str(Path(__file__).resolve().parent / "cpu_ref"))
            import r8cpu
            self.cpu = {"c4": r8cpu.CModel(self.ses.ref, 4), "c1": r8cpu.CModel(self.ses.ref, 1)}
        from r8_camera import center_input
        patch, _ = center_input(self.last_rgb)
        q = r8hw.quantize_rgb(patch[0])
        ref = self.ses.ref
        rows = [("FPGA (this design)", lambda: self.ses.dev.infer(q)[0], 50, 32),
                ("C, 4x A53 cores", lambda: self.cpu["c4"].run(q)["logits"], 20, 33),
                ("C, 1x A53 core", lambda: self.cpu["c1"].run(q)["logits"], 10, 33),
                ("NumPy integer ref", lambda: ref.run(q[None], already_quantized=True)["logits"][0], 2, 31)]
        gold = ref.run(q[None], already_quantized=True)["logits"][0]
        print(viz.dim("network latency, INT8 frame -> logits, median (log scale):"))
        out, base = [], None
        for name, fn, n, code in rows:
            exact = np.array_equal(fn(), gold)
            ts = []
            for _ in range(n):
                t = time.perf_counter()
                fn()
                ts.append((time.perf_counter() - t) * 1e3)
            m = float(np.median(ts))
            base = base or m
            out.append((name, m, code, exact))
        hi = np.log10(max(m for _, m, _, _ in out) * 1.2)
        for name, m, code, exact in out:
            frac = (np.log10(m) + 1) / (hi + 1)
            sp = "" if m == base else f"{m / base:.0f}x slower than FPGA" if m / base >= 10 else f"{m / base:.1f}x slower than FPGA"
            print(f"  {name:20s} {viz.bar(frac, 36, code)} {viz.fmt_ms(m):>9s}  "
                  f"{viz.green('exact') if exact else viz.red('MISMATCH')}  {viz.dim(sp)}")
        print(viz.dim("  full benchmark over 100 images with p95, throughput and end-to-end: python3 r8_bench.py"))

    def save(self):
        if not self.history:
            print("nothing classified yet")
            return None
        self.out.mkdir(parents=True, exist_ok=True)
        for r in self.history:
            annotate_png(r, self.out / f"{Path(r['name']).stem}_fpga.png")
        viz.html_report(self.out / "report.html", "KV260 FPGA ResNet-8 demo session", self.history[::-1], CLASSES,
                        html_summary(self.history, self.ses.param))
        print(f"saved {len(self.history)} annotated PNGs and report.html in {self.out}")
        return self.out

    def serve(self, port):
        if self.save() is None:
            return
        if self.server is None:
            handler = partial(SimpleHTTPRequestHandler, directory=str(self.out))
            handler.log_message = lambda *a, **k: None
            try:
                self.server = ThreadingHTTPServer(("0.0.0.0", port), handler)
            except OSError as e:
                print(viz.red(f"cannot listen on port {port}: {e}"))
                return
            threading.Thread(target=self.server.serve_forever, daemon=True).start()
        port = self.server.server_address[1]
        print(f"open {viz.bold(f'http://{board_ip()}:{port}/report.html')} in your PC's browser "
              f"(stays up while this demo runs; 'save' refreshes it)")

    def info(self):
        d = self.ses.dev
        print(f"interface {d.reg('ID'):#010x} · runs {d.reg('RUNS')} · last run {d.reg('RUN_CYCLES'):,} cycles, "
              f"feed {d.reg('FEED'):,}, passes {d.reg('PASSES')}, PPU {d.reg('PPU'):,} · status {d.reg('STATUS'):#x} "
              f"error {d.reg('ERROR'):#x}")
        print(f"parameters {self.ses.param['bytes']:,} B (sha256 {self.ses.param['sha256'][:16]}), "
              f"{len(self.history)} images this session, {len(self.tests)} test images available")

    def handle(self, cmd):
        word, _, arg = cmd.strip().partition(" ")
        w = word.lower()
        if not w:
            return True
        if w in ("q", "quit", "exit"):
            return False
        if w in ("help", "?", "h"):
            print(HELP.format(out=self.out))
        elif w in CLASSES or w in ("car", "plane"):
            w = {"car": "automobile", "plane": "airplane"}.get(w, w)
            pool = [f for f in self.tests if truth_of(f) == w]
            if pool:
                self.run_files([random.choice(pool)])
            else:
                print("no test images of that class")
        elif w in ("random", "r"):
            self.run_files([random.choice(self.tests)])
        elif w in ("next", "n"):
            self.run_files([self.tests[self.pos % len(self.tests)]])
            self.pos += 1
        elif w == "all":
            self.run_files(self.tests)
        elif w == "bench":
            self.bench()
        elif w == "view":
            p = Path(arg.strip()).expanduser()
            if not p.is_file():
                print(f"not found: {p}")
            else:
                rgb = load_rgb(p)
                cols = min(80, shutil.get_terminal_size((100, 40)).columns - 2)
                print("\n".join(viz.image_lines(rgb, cols if rgb.shape[1] > 64 else min(cols, 64))))
        elif w == "save":
            self.save()
        elif w == "serve":
            self.serve(int(arg) if arg.strip().isdigit() else 8000)
        elif w == "info":
            self.info()
        else:
            p = Path(cmd.strip()).expanduser()
            if p.exists():
                try:
                    files = collect([p])
                except SystemExit as e:
                    print(e)
                    return True
                self.run_files(files)
            else:
                print(f"unknown command or file: {cmd.strip()!r}  (type 'help')")
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="~/r8_demo_out", help="where 'save'/'serve' write results")
    ap.add_argument("--cols", type=int, default=24)
    ap.add_argument("--color", choices=["auto", "always", "never"], default="auto")
    ap.add_argument("commands", nargs="*", help="run these commands then exit (e.g. cat dog bench)")
    args = ap.parse_args()
    viz.setup(args.color)
    demo = Demo(args.out, args.cols)
    if args.commands:
        for c in args.commands:
            print(viz.cyan(f"r8> {c}"))
            demo.handle(c)
        return 0
    try:
        import readline  # noqa: F401  (history and line editing)
    except ImportError:
        pass
    print(viz.dim("type a class name (e.g. 'cat'), 'random', a file path, 'all', 'bench', or 'help'"))
    while True:
        try:
            cmd = input(viz.cyan("r8> ") if viz.COLOR else "r8> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        try:
            if not demo.handle(cmd):
                break
        except Exception as e:  # keep the shell alive on a bad file etc.
            print(viz.red(f"error: {e}"))
    if demo.server:
        demo.server.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
