"""Run detection on an image, folder, video or webcam with a live FPS overlay."""
import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def annotate(model, frame, args):
    """Detect, draw boxes and FPS. FPS covers inference plus box drawing."""
    start = time.perf_counter()
    result = model.predict(frame, conf=args.conf, iou=args.nms_iou, imgsz=args.imgsz,
                           device=args.device, verbose=False)[0]
    out = result.plot()
    fps = 1.0 / (time.perf_counter() - start)
    return out, fps, len(result.boxes)


def draw_fps(frame, fps, count):
    text = f"FPS: {fps:.1f} | objects: {count}"
    scale = max(0.4, frame.shape[1] / 1200)
    thick = max(1, round(scale * 2))
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    cv2.rectangle(frame, (0, 0), (w + 20, h + base + 20), (0, 0, 0), -1)
    cv2.putText(frame, text, (10, h + 10), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 255, 0), thick, cv2.LINE_AA)


def run_images(model, paths, out_dir, args):
    # warm-up so the first image's FPS is not dominated by model loading
    model.predict(cv2.imread(str(paths[0])), imgsz=args.imgsz, device=args.device, verbose=False)
    for path in paths:
        frame = cv2.imread(str(path))
        if frame is None:
            print("Skipping unreadable file", path)
            continue
        out, fps, n = annotate(model, frame, args)
        draw_fps(out, fps, n)
        cv2.imwrite(str(out_dir / f"{path.stem}_det.jpg"), out)
        print(f"{path.name}: {n} objects, {fps:.1f} FPS")


def run_video(model, source, out_dir, args):
    webcam = source.isdigit()
    cap = cv2.VideoCapture(int(source) if webcam else source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {source}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    out_path = out_dir / f"{'webcam' if webcam else Path(source).stem}_det.mp4"
    writer, smooth, times, frames = None, None, [], 0
    while True:
        ok, frame = cap.read()
        if not ok or (args.max_frames and frames >= args.max_frames):
            break
        out, fps, n = annotate(model, frame, args)
        smooth = fps if smooth is None else 0.9 * smooth + 0.1 * fps
        draw_fps(out, smooth, n)
        if writer is None:
            h, w = out.shape[:2]
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
        writer.write(out)
        frames += 1
        if frames > 1:  # first frame is warm-up
            times.append(1.0 / fps)
        if args.show:
            cv2.imshow("detections", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if writer:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()
    if times:
        print(f"{frames} frames, average {len(times) / sum(times):.1f} FPS, saved {out_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", default="weights/best.pt")
    p.add_argument("--source", required=True, help="image, folder, video, or webcam index")
    p.add_argument("--out", default="results/detections")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--nms-iou", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None)
    p.add_argument("--max-frames", type=int, default=0, help="0 = whole video")
    p.add_argument("--show", action="store_true", help="live window (local machine only)")
    args = p.parse_args()

    model = YOLO(args.weights)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    source = Path(args.source)
    if source.is_dir():
        paths = sorted(f for f in source.iterdir() if f.suffix.lower() in IMAGE_EXT)
        if not paths:
            raise SystemExit("No images in folder")
        run_images(model, paths, out_dir, args)
    elif source.suffix.lower() in IMAGE_EXT:
        run_images(model, [source], out_dir, args)
    else:
        run_video(model, args.source, out_dir, args)


if __name__ == "__main__":
    main()
