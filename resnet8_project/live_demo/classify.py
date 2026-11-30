"""Classify a still image, webcam, or video using the exported INT8 ResNet-8."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from resnet8.common import CLASSES
from resnet8.export import load_export


def center_input(rgb):
    height, width = rgb.shape[:2]
    edge = min(height, width)
    x, y = (width - edge) // 2, (height - edge) // 2
    crop = rgb[y:y + edge, x:x + edge]
    patch = Image.fromarray(crop).resize((32, 32), Image.Resampling.LANCZOS)
    return np.asarray(patch)[None], (x, y, edge)


def predict(model, rgb):
    patch, region = center_input(rgb)
    start = perf_counter()
    probabilities = model.probabilities(model.run(patch))[0]
    elapsed_ms = 1000 * (perf_counter() - start)
    top = [(CLASSES[i], float(probabilities[i]))
           for i in np.argsort(-probabilities, kind="stable")[:3]]
    return top, elapsed_ms, region


def video(model, source, headless, limit):
    try:
        import cv2
    except ImportError:
        raise SystemExit("Camera and video modes require OpenCV. See README.md.") from None

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise SystemExit(f"Could not open capture source: {source}")
    try:
        count = 0
        while limit is None or count < limit:
            ok, frame = capture.read()
            if not ok:
                if isinstance(source, int) or count == 0:
                    raise SystemExit(f"Could not read a frame from: {source}")
                break
            top, ms, (x, y, edge) = predict(model, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            count += 1
            label = f"{top[0][0]}  {top[0][1]:.0%}  |  CPU inference {ms:.1f} ms"
            if headless:
                print(f"{count}: {label}", flush=True)
                continue
            cv2.rectangle(frame, (x, y), (x + edge - 1, y + edge - 1), (255, 255, 255), 1)
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), (0, 0, 0), -1)
            cv2.putText(frame, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow("ResNet-8 | center crop classification | Q to quit", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        capture.release()
        if not headless:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--camera", type=int)
    source.add_argument("--video", type=Path)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, help="Stop after this many camera/video frames")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    model = load_export(Path(__file__).resolve().parent / "model")
    if args.image is not None:
        with Image.open(args.image) as image:
            top, ms, _ = predict(model, np.asarray(image.convert("RGB")))
        for name, probability in top:
            print(f"{name:12s} {probability:.2%}")
        print(f"Full INT8 ResNet-8 CPU inference: {ms:.2f} ms")
        return
    video(model, args.camera if args.camera is not None else str(args.video),
          args.headless, args.frames)


if __name__ == "__main__":
    main()
