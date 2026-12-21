"""Fine-tune a lightweight YOLO model."""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="path to data.yaml")
    p.add_argument("--model", default="yolov8n.pt", help="pretrained weights")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patience", type=int, default=8, help="early stopping")
    p.add_argument("--freeze", type=int, default=10, help="layers to freeze, 0 = none")
    p.add_argument("--device", default=None)
    p.add_argument("--project", default="runs")
    p.add_argument("--name", default="road_hazard")
    p.add_argument("--export", default="weights/best.pt")
    args = p.parse_args()

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                patience=args.patience, freeze=args.freeze or None, device=args.device,
                project=str(Path(args.project).resolve()), name=args.name,
                exist_ok=True, seed=42)

    run = Path(model.trainer.save_dir)
    export = Path(args.export)
    export.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(run / "weights" / "best.pt", export)

    results = Path("results")
    results.mkdir(exist_ok=True)
    for f in ("results.png", "confusion_matrix_normalized.png", "args.yaml"):
        if (run / f).exists():
            shutil.copy(run / f, results / f)
    print("Best weights saved to", export)


if __name__ == "__main__":
    main()
