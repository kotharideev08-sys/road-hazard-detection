"""Build a YOLO-format road hazard dataset from COCO 2017."""
import argparse
import json
import random
import shutil
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from tqdm import tqdm

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def get_annotations(cache):
    cache.mkdir(parents=True, exist_ok=True)
    files = {s: cache / "annotations" / f"instances_{s}2017.json" for s in ("train", "val")}
    if not all(f.exists() for f in files.values()):
        archive = cache / "annotations.zip"
        print("Downloading COCO annotations (about 250 MB)...")
        urllib.request.urlretrieve(ANN_URL, archive)
        with zipfile.ZipFile(archive) as z:
            for s in files:
                z.extract(f"annotations/instances_{s}2017.json", cache)
        archive.unlink()
    return files


def to_yolo(bbox, width, height):
    """COCO [x, y, w, h] in pixels -> YOLO [cx, cy, w, h] scaled to 0..1."""
    x, y, w, h = bbox
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width, x + w), min(height, y + h)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height,
            (x2 - x1) / width, (y2 - y1) / height)


def select_images(per_class, limit, rng):
    """Take images class by class in turn, so rare classes are not drowned out."""
    queues = [rng.sample(sorted(ids), len(ids)) for ids in per_class.values()]
    chosen = set()
    while len(chosen) < limit and any(queues):
        for q in queues:
            while q:
                i = q.pop()
                if i not in chosen:
                    chosen.add(i)
                    break
            if len(chosen) >= limit:
                break
    return sorted(chosen)


def download(job):
    url, dest = job
    if dest.exists():
        return True
    for _ in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                data = r.read()
            dest.write_bytes(data)
            return True
        except OSError:
            pass
    return False


def build_split(ann_file, split, classes, limit, out, rng, workers):
    coco = json.loads(Path(ann_file).read_text())
    name_to_id = {c["name"]: c["id"] for c in coco["categories"]}
    unknown = [c for c in classes if c not in name_to_id]
    if unknown:
        raise SystemExit(f"Unknown COCO classes: {unknown}")
    cat_to_idx = {name_to_id[c]: i for i, c in enumerate(classes)}

    images = {im["id"]: im for im in coco["images"]}
    anns, per_class = defaultdict(list), defaultdict(set)
    for a in coco["annotations"]:
        if a["category_id"] in cat_to_idx and not a.get("iscrowd"):
            anns[a["image_id"]].append(a)
            per_class[cat_to_idx[a["category_id"]]].add(a["image_id"])

    img_dir, lbl_dir = out / "images" / split, out / "labels" / split
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    ids = select_images(per_class, limit, rng)
    jobs = [(images[i]["coco_url"], img_dir / images[i]["file_name"]) for i in ids]
    with ThreadPoolExecutor(workers) as pool:
        ok = list(tqdm(pool.map(download, jobs), total=len(jobs), desc=split))

    counts = Counter()
    for i, success in zip(ids, ok):
        if not success:
            continue
        im, lines = images[i], []
        for a in anns[i]:
            box = to_yolo(a["bbox"], im["width"], im["height"])
            if box:
                idx = cat_to_idx[a["category_id"]]
                counts[classes[idx]] += 1
                lines.append(f"{idx} " + " ".join(f"{v:.6f}" for v in box))
        (lbl_dir / Path(im["file_name"]).with_suffix(".txt")).write_text("\n".join(lines))
    print(f"{split}: {sum(ok)} images, {len(ok) - sum(ok)} failed, boxes: {dict(counts)}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="datasets/road_hazard")
    p.add_argument("--cache", default="datasets/coco_cache")
    p.add_argument("--classes", nargs="+", default=[
        "person", "bicycle", "car", "motorcycle", "bus", "truck",
        "traffic light", "stop sign", "dog", "cow"])
    p.add_argument("--train-images", type=int, default=3000)
    p.add_argument("--val-images", type=int, default=600)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()

    out = Path(args.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    files = get_annotations(Path(args.cache))
    rng = random.Random(args.seed)
    build_split(files["train"], "train", args.classes, args.train_images, out, rng, args.workers)
    build_split(files["val"], "val", args.classes, args.val_images, out, rng, args.workers)

    cfg = {"path": str(out), "train": "images/train", "val": "images/val",
           "names": dict(enumerate(args.classes))}
    (out / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("Wrote", out / "data.yaml")


if __name__ == "__main__":
    main()
