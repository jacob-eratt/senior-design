"""Write deterministic RTL fixtures and the board parameter image.

Outputs (default build/fixtures):
  prog.mem / weights.mem / params.mem   256-bit load beats, one hex line each
  frame_<name>.mem                      1024 activation beats (quantized input)
  trace_<name>.mem                      every expected activation write, in RTL order:
                                        [207:0] word, [219:208] address, [231:224] instruction
  meta.mem                              32-bit words: n_prog n_weights n_params n_frames,
                                        then per frame: n_trace, conv0 writes, result address
  frames.txt                            frame names in meta order
  param_image.bin, *.bin                raw little-endian beat streams for the board
  fixtures.json                         hashes of model export and every generated file
"""
import argparse
import json
from pathlib import Path

import numpy as np

import r8hw
from frames import all_frames


def hexlines(beats_bytes):
    b = np.frombuffer(beats_bytes, np.uint8).reshape(-1, r8hw.BEAT)
    return "".join(row[::-1].tobytes().hex() + "\n" for row in b)


def trace_lines(trace):
    out = []
    for idx, addr, word in trace:
        v = int.from_bytes(np.asarray(word, np.int8).view(np.uint8).tobytes(), "little")
        v |= addr << 208
        v |= idx << 224
        out.append(f"{v:064x}\n")
    return "".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "build" / "fixtures")
    ap.add_argument("--frames", default="sample,edge,checker,noise",
                    help="comma list of frame names for RTL traces")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ref = r8hw.load_reference()
    comp = r8hw.compile_model(ref)
    prog = r8hw.encode_program(comp)
    weights = r8hw.encode_rows(comp.weights)
    params = r8hw.encode_params(comp.params)
    files = {"prog.mem": hexlines(prog), "weights.mem": hexlines(weights), "params.mem": hexlines(params)}
    (args.out / "prog.bin").write_bytes(prog)
    (args.out / "weights.bin").write_bytes(weights)
    (args.out / "params.bin").write_bytes(params)
    frames = all_frames()
    names = args.frames.split(",")
    meta = [len(comp.program), len(comp.weights), len(comp.params), len(names)]
    logits = {}
    for name in names:
        rgb = frames[name]
        q = r8hw.quantize_rgb(rgb)
        hw = r8hw.HwModel(comp)
        hw.load_input(q)
        result = hw.run()
        golden = ref.run(rgb[None])["logits"][0]
        np.testing.assert_array_equal(result[:10], golden)
        logits[name] = golden.tolist()
        files[f"frame_{name}.mem"] = hexlines(r8hw.encode_input(q))
        files[f"trace_{name}.mem"] = trace_lines(hw.trace)
        (args.out / f"frame_{name}.bin").write_bytes(r8hw.encode_input(q))
        conv0 = sum(1 for i, _, _ in hw.trace if i == 0)
        meta += [len(hw.trace), conv0, comp.program[-1].result_addr]
    files["meta.mem"] = "".join(f"{v:08x}\n" for v in meta)
    files["frames.txt"] = "\n".join(names) + "\n"
    for n, text in files.items():
        (args.out / n).write_text(text, encoding="ascii")
    from resnet8.common import sha256
    manifest = {
        "model_files": {k: v["sha256"] for k, v in json.loads(
            (r8hw.LIVE_DEMO / "model" / "manifest.json").read_text())["files"].items()},
        "param_image_sha256": r8hw.image_hash([prog, weights, params]),
        "program": [{"name": i.name, "words": [f"{w:08x}" for w in i.words()]} for i in comp.program],
        "logits": logits,
        "files": {p.name: sha256(p) for p in sorted(args.out.iterdir())
                  if p.is_file() and p.name != "fixtures.json"},
    }
    (args.out / "fixtures.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {len(files)} fixture files to {args.out}; param image sha256 {manifest['param_image_sha256']}")
    for n, l in logits.items():
        print(f"  {n:9s} logits {l}")


if __name__ == "__main__":
    main()
