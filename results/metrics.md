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
