"""Live USB-camera demo: center crop -> FPGA ResNet-8 -> class overlay.

  sudo python3 r8_camera.py --camera 0            (window on the KV260 desktop)
  sudo python3 r8_camera.py --camera 0 --headless --frames 300 --csv cam.csv
  sudo python3 r8_camera.py --video clip.mp4 --headless
  sudo python3 r8_camera.py --image ../../../live_demo/sample.png

Preprocessing is identical to live_demo/classify.py (square center crop,
PIL LANCZOS resize to 32x32) followed by the exact input quantizer. The
network runs entirely on the FPGA; the CPU only prepares the frame and reads
ten logits. --verify N re-runs every Nth frame on the CPU integer oracle.
Timers: capture = cap.read(); transaction = preprocessing start -> logits
CPU-visible (includes quantization, DMA-buffer packing, MM2S, run, result read);
display = overlay + imshow.
"""
import argparse
import csv
import sys
import time

import numpy as np
from PIL import Image

import r8board
from r8board import r8hw

sys.path.insert(0, str(r8hw.LIVE_DEMO))
r8hw.pil_compat()
from classify import center_input as reference_center_input  # noqa: E402
from resnet8.common import CLASSES  # noqa: E402


def center_input(rgb):
    """Same result as live_demo classify.center_input (square centre crop, LANCZOS 32x32), but the crop is
    made contiguous before Image.fromarray, which is ~3x faster on the A53 for camera-sized frames
    (checked identical on 106 images of sizes 32x32 to 1920x1080)."""
    height, width = rgb.shape[:2]
    edge = min(height, width)
    x, y = (width - edge) // 2, (height - edge) // 2
    crop = np.ascontiguousarray(rgb[y:y + edge, x:x + edge])
    patch = Image.fromarray(crop).resize((32, 32), Image.Resampling.LANCZOS)
    return np.asarray(patch)[None], (x, y, edge)


def classify(dev, ref, rgb, verify):
    t0 = time.perf_counter()
    patch, region = center_input(rgb)
    q = r8hw.quantize_rgb(patch[0])
    logits, hw = dev.infer(q)
    t1 = time.perf_counter()
    match = None
    if verify:
        match = bool(np.array_equal(logits, ref.run(patch)["logits"][0]))
    return logits, hw, (t1 - t0) * 1e3, region, match


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--camera", type=int)
    src.add_argument("--video")
    src.add_argument("--image")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--frames", type=int)
    ap.add_argument("--verify", type=int, default=30, help="CPU golden check every N frames (0 = off)")
    ap.add_argument("--csv", help="per-frame timing log")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    args = ap.parse_args()

    ref, comp = r8board.load_model_and_program()
    dev = r8board.R8Device()
    dev.reset()
    pl = dev.load_parameters(comp)
    print(f"FPGA interface {dev.reg('ID'):#010x}; parameters {pl['bytes']} B in {pl['wall_s']*1e3:.1f} ms "
          f"(sha256 {pl['sha256'][:16]})", flush=True)

    if args.image:
        with Image.open(args.image) as im:
            rgb = np.asarray(im.convert("RGB"))
        logits, hw, ms, _, match = classify(dev, ref, rgb, True)
        print(f"{CLASSES[int(np.argmax(logits))]}  logits {logits.tolist()}  golden match {match}  "
              f"transaction {ms:.3f} ms  hw {hw['cycles']} cycles")
        return 0 if match else 1

    import cv2
    cap = cv2.VideoCapture(args.camera if args.camera is not None else args.video)
    if args.camera is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise SystemExit("cannot open capture source")
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    print(f"capture {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
          f"fourcc {fourcc.to_bytes(4, 'little').decode(errors='replace')} fps {cap.get(cv2.CAP_PROP_FPS):.1f}",
          flush=True)
    log = csv.writer(open(args.csv, "w", newline="")) if args.csv else None
    if log:
        log.writerow(["frame", "class", "capture_ms", "transaction_ms", "hw_cycles", "display_ms", "golden_match"])
    n, t_prev, fps, mism, trans = 0, time.perf_counter(), 0.0, 0, []
    try:
        while args.frames is None or n < args.frames:
            tc = time.perf_counter()
            ok, frame = cap.read()
            cap_ms = (time.perf_counter() - tc) * 1e3
            if not ok:
                break
            verify = args.verify > 0 and n % args.verify == 0
            logits, hw, ms, (x, y, edge), match = classify(dev, ref, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), verify)
            trans.append(ms)
            mism += match is False
            label = CLASSES[int(np.argmax(logits))]
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6) if n else 1.0 / max(now - t_prev, 1e-6)
            t_prev = now
            td = time.perf_counter()
            if not args.headless:
                cv2.rectangle(frame, (x, y), (x + edge - 1, y + edge - 1), (255, 255, 255), 1)
                cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 0), -1)
                cv2.putText(frame, f"FPGA ResNet-8: {label}", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(frame, f"frame->logits {ms:.2f} ms | PL {hw['cycles']/1e5:.3f} ms @100MHz | {fps:.1f} fps",
                            (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 255, 200), 1, cv2.LINE_AA)
                cv2.imshow("KV260 FPGA ResNet-8 (center crop) | Q to quit", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            disp_ms = (time.perf_counter() - td) * 1e3
            if args.headless:
                print(f"{n}: {label:10s} transaction {ms:.3f} ms  hw {hw['cycles']} cyc  capture {cap_ms:.1f} ms  "
                      f"{fps:.1f} fps" + ("" if match is None else f"  golden {'OK' if match else 'MISMATCH'}"),
                      flush=True)
            if log:
                log.writerow([n, label, f"{cap_ms:.3f}", f"{ms:.3f}", hw["cycles"], f"{disp_ms:.3f}", match])
            n += 1
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()
    if trans:
        print(f"{n} frames, transaction median {np.median(trans):.3f} ms p95 {np.percentile(trans, 95):.3f} ms, "
              f"golden mismatches {mism}")
    return 1 if mism else 0


if __name__ == "__main__":
    sys.exit(main())
