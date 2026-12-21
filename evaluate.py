"""Report mAP, per-class metrics, speed, recall by object size and false positives."""
import argparse
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

from box_utils import iou

START, END = "<!-- METRICS:START -->", "<!-- METRICS:END -->"


def size_analysis(model, data, args):
    """Match predictions to labels (same class, IoU >= 0.5), bucketed by box area."""
    cfg = yaml.safe_load(Path(data).read_text())
    root = Path(cfg["path"])
    total = {"small": 0, "medium": 0, "large": 0}
    found = dict(total)
    n_pred = n_fp = 0
    for path in sorted((root / cfg["val"]).glob("*.jpg")):
        img = cv2.imread(str(path))
        h, w = img.shape[:2]
        gts = []
        label = root / "labels" / "val" / f"{path.stem}.txt"
        for line in label.read_text().splitlines():
            c, cx, cy, bw, bh = map(float, line.split())
            gts.append((int(c), ((cx - bw / 2) * w, (cy - bh / 2) * h,
                                 (cx + bw / 2) * w, (cy + bh / 2) * h)))
        r = model.predict(img, conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)[0]
        preds = sorted(zip(r.boxes.conf.tolist(), r.boxes.cls.tolist(), r.boxes.xyxy.tolist()), reverse=True)
        used = set()
        for _, cls, box in preds:
            n_pred += 1
            best, best_iou = None, 0.5
            for i, (gc, gbox) in enumerate(gts):
                if i not in used and gc == int(cls) and iou(box, gbox) >= best_iou:
                    best, best_iou = i, iou(box, gbox)
            if best is None:
                n_fp += 1
            else:
                used.add(best)
        for i, (_, b) in enumerate(gts):
            area = (b[2] - b[0]) * (b[3] - b[1])
            key = "small" if area < 32 ** 2 else "medium" if area < 96 ** 2 else "large"
            total[key] += 1
            found[key] += i in used
    return total, found, n_pred, n_fp


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", default="weights/best.pt")
    p.add_argument("--data", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--device", default=None)
    p.add_argument("--readme", default="README.md")
    args = p.parse_args()

    model = YOLO(args.weights)
    m = model.val(data=args.data, imgsz=args.imgsz, device=args.device,
                  project=str(Path("runs").resolve()), name="val", exist_ok=True)
    ms = m.speed["inference"]

    lines = ["| Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Inference ms/image |",
             "|---|---|---|---|---|",
             f"| {m.box.mp:.3f} | {m.box.mr:.3f} | {m.box.map50:.3f} | {m.box.map:.3f} | {ms:.1f} |",
             "", "| Class | Precision | Recall | AP@0.5 | AP@0.5:0.95 |", "|---|---|---|---|---|"]
    for i, c in enumerate(m.box.ap_class_index):
        pr, rc, ap50, ap = m.box.class_result(i)
        lines.append(f"| {m.names[int(c)]} | {pr:.3f} | {rc:.3f} | {ap50:.3f} | {ap:.3f} |")

    total, found, n_pred, n_fp = size_analysis(model, args.data, args)
    lines += ["", f"Recall by object size (confidence {args.conf}, IoU 0.5):", "",
              "| Size (box area) | Objects | Found | Recall |", "|---|---|---|---|"]
    limits = {"small": "< 32² px", "medium": "32² to 96² px", "large": "≥ 96² px"}
    for k in total:
        rec = f"{found[k] / total[k]:.3f}" if total[k] else "n/a"
        lines.append(f"| {k} ({limits[k]}) | {total[k]} | {found[k]} | {rec} |")
    share = n_fp / n_pred if n_pred else 0
    lines += ["", f"False positives: {n_fp} of {n_pred} predictions ({share:.1%})."]

    table = "\n".join(lines)
    print(table)
    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.md").write_text(table + "\n", encoding="utf-8")

    readme = Path(args.readme)
    if readme.exists():
        text = readme.read_text(encoding="utf-8")
        if START in text and END in text:
            head, rest = text.split(START, 1)
            tail = rest.split(END, 1)[1]
            readme.write_text(f"{head}{START}\n{table}\n{END}{tail}", encoding="utf-8")
            print("\nREADME metrics section updated")


if __name__ == "__main__":
    main()
