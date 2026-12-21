# Road Hazard Detector (YOLOv8-nano)

Week 5: object detection. A YOLOv8-nano model fine-tuned to detect road users and hazards, with a live FPS overlay.

**Classes:** person, bicycle, car, motorcycle, bus, truck, traffic light, stop sign, dog, cow

## Repository layout

| File | Purpose |
|---|---|
| `road_hazard_colab.ipynb` | Runs the whole pipeline in Google Colab |
| `prepare_data.py` | Builds a YOLO-format subset of COCO 2017 |
| `train.py` | Fine-tunes the model |
| `detect.py` | Inference on images, video or webcam with FPS overlay |
| `evaluate.py` | mAP, per-class metrics, recall by size, false positives |
| `box_utils.py` | IoU and NMS written from scratch |
| `weights/best.pt` | Fine-tuned weights |
| `results/` | Metrics, training curves, sample outputs, demo clip |

## Setup

```bash
git clone https://github.com/kotharideev08-sys/road-hazard-detection.git
cd road-hazard-detection
pip install -r requirements.txt
```

## Usage

```bash
python prepare_data.py --train-images 3000 --val-images 600
python train.py --data datasets/road_hazard/data.yaml --epochs 30 --batch 16
python evaluate.py --data datasets/road_hazard/data.yaml
python detect.py --source path/to/image_or_folder
python detect.py --source path/to/video.mp4
python detect.py --source 0 --show      # webcam, local machine only
```

Every script supports `--help`.

## Dataset

Each image has a `.txt` label file with one line per object: `class cx cy w h`, with coordinates divided by image width or height. `data.yaml` lists the image folders and class names.

- **Train:** subset of COCO `train2017`, picked class by class in turn so rarer classes are better represented.
- **Validation:** subset of COCO `val2017`. The pretrained weights were trained on `train2017`, so validating on those images would inflate the scores.

## Avoiding overfitting

- Start from COCO-pretrained weights and freeze the first 10 layers (the backbone).
- Early stopping (`--patience 8`); `best.pt` is the best validation checkpoint, not the last epoch.
- Ultralytics augmentation during training (mosaic, flips, scaling, colour jitter).
- Watch `results/results.png`: validation loss rising while training loss keeps falling means overfitting.

## Results

![Training curves](results/results.png)

<!-- METRICS:START -->
| Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Inference ms/image |
|---|---|---|---|---|
| 0.682 | 0.546 | 0.601 | 0.409 | 3.6 |

| Class | Precision | Recall | AP@0.5 | AP@0.5:0.95 |
|---|---|---|---|---|
| person | 0.797 | 0.570 | 0.686 | 0.418 |
| bicycle | 0.675 | 0.363 | 0.448 | 0.246 |
| car | 0.634 | 0.579 | 0.591 | 0.381 |
| motorcycle | 0.702 | 0.515 | 0.601 | 0.345 |
| bus | 0.643 | 0.713 | 0.724 | 0.564 |
| truck | 0.512 | 0.359 | 0.451 | 0.288 |
| traffic light | 0.640 | 0.325 | 0.369 | 0.178 |
| stop sign | 0.735 | 0.663 | 0.709 | 0.609 |
| dog | 0.714 | 0.713 | 0.711 | 0.557 |
| cow | 0.768 | 0.656 | 0.719 | 0.500 |

Recall by object size (confidence 0.25, IoU 0.5):

| Size (box area) | Objects | Found | Recall |
|---|---|---|---|
| small (< 32² px) | 1907 | 658 | 0.345 |
| medium (32² to 96² px) | 1636 | 1141 | 0.697 |
| large (≥ 96² px) | 1027 | 857 | 0.834 |

False positives: 1173 of 3829 predictions (30.6%).
<!-- METRICS:END -->

### Demo

![Demo](results/demo.gif)

### Observations and edge cases

TODO: write after looking at the outputs.

- Small or distant objects:
- False positives:
- Occlusion, night or blur:
- Speed vs. accuracy:

## What I learned

### Bounding box regression

YOLOv8 is anchor-free. For each grid point on three feature maps (strides 8, 16, 32) it predicts the distances to the **left, top, right and bottom** edges of the box. For a point `(px, py)` and stride `s`:

`x1 = px - l*s`, `y1 = py - t*s`, `x2 = px + r*s`, `y2 = py + b*s`

Each distance is predicted as a probability distribution over discrete bins, and the expected value is used. Two losses refine it:

- **CIoU loss** penalises low overlap, distance between centres and aspect-ratio mismatch. Unlike plain IoU loss, it still gives a useful gradient when boxes do not overlap.
- **Distribution Focal Loss (DFL)** pushes probability towards the bins next to the true distance.

### IoU

`IoU = area of intersection / area of union`, from 0 (no overlap) to 1 (identical). Here a prediction counts as correct if the class matches and IoU is at least 0.5. mAP@0.5:0.95 averages AP over IoU thresholds from 0.5 to 0.95, so it rewards tighter boxes.

### Non-Maximum Suppression

The model produces many overlapping boxes for one object. NMS sorts them by confidence, keeps the highest, removes others of the same class whose IoU with it exceeds a threshold, and repeats. A threshold that is too low can delete real neighbours in a crowd; one that is too high leaves duplicates.

## Limitations

- COCO has few Indian road scenes and no classes for potholes, debris or auto-rickshaws. Those need a custom labelled dataset, which `train.py --data` accepts.
- Reported FPS depends on the hardware. It covers model inference and box drawing, not video reading or writing.
