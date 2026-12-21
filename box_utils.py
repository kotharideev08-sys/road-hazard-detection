"""IoU and NMS written from scratch. Run this file to see a small demo."""


def iou(a, b):
    """IoU of two boxes given as (x1, y1, x2, y2)."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(boxes, scores, iou_thr=0.5):
    """Greedy NMS for one class. Returns indices of the boxes that are kept."""
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep = []
    while order:
        best = order.pop(0)
        keep.append(best)
        order = [i for i in order if iou(boxes[best], boxes[i]) <= iou_thr]
    return keep


if __name__ == "__main__":
    boxes = [(100, 100, 200, 200), (105, 105, 205, 205), (300, 300, 400, 400)]
    scores = [0.9, 0.8, 0.7]
    print("IoU(box0, box1) =", round(iou(boxes[0], boxes[1]), 3))
    print("Kept after NMS  =", nms(boxes, scores))
