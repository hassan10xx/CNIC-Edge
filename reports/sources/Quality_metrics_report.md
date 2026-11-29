# Quality metrics — CNIC-Edge

Date: 2026-11-29. Section 4 of the evaluation: the quality group of proposal Table 8 (FR1, FR2, FR3, glare) and
NFR4, the change against the FP32 baseline. INT8 was not adopted (D4), so the comparison is FP32 against FP16 only.

## 0. Setup

| Item | FP32 baseline | FP16 (what the app ships) |
|---|---|---|
| Stage 0, card segmentation (YOLO26n-seg) | `yoloseggg.pt`, PyTorch | `stage0_seg_640_fp16.tflite` |
| Stage 1, field detection (YOLO11n) | `stage_1.pt`, PyTorch | `stage1_det_640_fp16.tflite` |
| Orientation (YOLO11n-cls) | `orientation_classifier.pt`, notebook pipeline on the PC | the app on the Infinix X6853 (D5 run) |
| Corners (FR2) | notebook pipeline on the PC (`.pt` models) | the app on the Infinix X6853 (D5 run) |
| Glare (SegFormer-B0) | `glare_512_fp32.tflite` (same output as PyTorch to 5e-6) | `glare_512_fp16.tflite` |

- **Test splits**: Stage 0 `data3_doc_segm` test, 103 images with 104 cards. Stage 1 `cnic-labeling` test, 45 images
  with 489 fields. Orientation: the D5 derived set, 71 landscape card crops × 4 angles = 284 (32 portrait photos left
  out). Glare: the glare dataset's held-out test split, 138 images.
- **Detection metrics**: ultralytics 8.4.184 `val` with its defaults (confidence 0.001, NMS IoU 0.7), imgsz 640,
  batch 1. P and R are at the confidence where mean F1 is highest; F1 is the mean of the per-class F1 at that point.
  The FP16 files run through ultralytics' LiteRT 2.3.0 backend.
- **Stage 1 labels**: 3 of the 45 label files mix polygon rows into a box dataset, and ultralytics drops such images
  as corrupt. A temporary copy turned those polygons into boxes, so all 45 images count (the copy was deleted).
- **Which maths?** On the PC the FP16 files run FP16 weights with FP32 arithmetic (x86 XNNPACK has no FP16 maths).
  On the phone the app forces FP16 arithmetic. The orientation and corner rows are measured on the phone, so they
  include it. For the others, D4's device parity measured it per model against PyTorch: no verdict changes for glare,
  Stage 0 and orientation, and one field at the 0.40 threshold edge for Stage 1 on a photocopy.

## 1. Stage 0 card detection and segmentation (FR1)

103 test images, 104 cards, 4 classes (smart/legacy × front/back).

| Version | Output | P | R | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|---|
| FP32 `.pt` | box | 0.9894 | 0.9917 | 0.9905 | 0.9875 | 0.9796 |
| FP16 `.tflite` | box | 0.9888 | 0.9917 | 0.9903 | 0.9875 | 0.9840 |
| **Change** | box | −0.0006 | 0 | −0.0002 | 0 | +0.0044 |
| FP32 `.pt` | mask | 0.9894 | 0.9917 | 0.9905 | 0.9875 | 0.9857 |
| FP16 `.tflite` | mask | 0.9888 | 0.9917 | 0.9903 | 0.9875 | 0.9870 |
| **Change** | mask | −0.0006 | 0 | −0.0002 | 0 | +0.0013 |

FP16 makes no measurable difference. The small rise in mAP@0.5:0.95 is conversion noise, not a gain. End to end, the
app classifies all 103 test photos correctly (D5, FR1).

## 2. Stage 1 field detection (input to FR6)

45 test images, 489 fields, 13 classes.

| Version | P | R | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| FP32 `.pt` | 0.9498 | 0.9596 | 0.9544 | 0.9654 | 0.7651 |
| FP16 `.tflite` | 0.9355 | 0.9529 | 0.9435 | 0.9622 | 0.7576 |
| **Change** | −0.0143 | −0.0067 | −0.0109 | −0.0032 | −0.0075 |

- FP16 costs about 1 point of F1 and under 1 point of mAP. This is the largest FP16 change of the four models.
- Per class, mAP@0.5:0.95 moves by at most ±0.022, except `country` (0.777 → 0.696, −0.081).
- mAP@0.5:0.95 (0.77) sits far below mAP@0.5 (0.97). The fields are found, but the boxes around the small text fields
  are loose. `name`, `gender`, `fname` and `signature` are the lowest (0.65–0.67).
- The completeness verdict built on these detections (FR6, false-reject and false-accept rates) is in the D5 report.

## 3. Orientation (FR3)

Top-1 accuracy on the 284 derived crops: **FP32 99.3 % (282/284), FP16 99.3 % (282/284), change 0**.

Confusion matrix (rows = true rotation, columns = predicted). It is identical for FP32 and FP16:

| True ↓ / predicted → | 0° | 90° | 180° | 270° |
|---|---|---|---|---|
| 0° | **70** | 0 | 1 | 0 |
| 90° | 0 | **71** | 0 | 0 |
| 180° | 1 | 0 | **70** | 0 |
| 270° | 0 | 0 | 0 | **71** |

Both errors come from the same smart-card photo: shown at 0° and at 180°, the model swaps the two. This 180°
confusion is the failure mode the proposal expected. FP16 changes only the confidence (0.975 → 0.974 and
0.593 → 0.648), not the answer.

## 4. Corner error (FR2)

The measure is the worst of the four corners: the distance from each found corner to its ground-truth corner, in
pixels on the 640 × 640 images and as a share of the card's diagonal. The ground-truth corners come from each
photo's card polygon (convex hull, then a 4-point fit, as in D5). All 103 test photos are used.

| Version | Median px | p90 px | Max px | Median % | p90 % | ≤ 2 % | ≤ 5 % |
|---|---|---|---|---|---|---|---|
| FP32 notebook pipeline (PC) | 13.5 | 22.0 | 186.2 | 1.86 | 3.05 | 57 / 103 | 99 / 103 |
| FP16 app (X6853) | 13.5 | 23.3 | 187.1 | 2.00 | 3.19 | 52 / 103 | 100 / 103 |
| **Change** | 0 | +1.3 | +0.9 | +0.14 pt | +0.14 pt | −5 | +1 |

- The FP16 row is the whole app on the phone: FP16 maths plus the app's own Kotlin and OpenCV post-processing. Its
  change is therefore an upper bound on what FP16 alone costs.
- The median is the same, and the tail moves by about 1 px. The ≤ 2 % count drops by 5 because the median itself
  sits at 1.9–2.0 %, so many photos are close to that line.
- The largest error (about 187 px, 23 %) is a card partly outside the frame (`CUT_OFF`). The app rejects that photo
  anyway.

## 5. Glare segmentation (IoU and Dice)

Glare-region IoU and Dice on the 138 test images. Pixels from all images are pooled, the letterbox padding is ignored,
and a pixel counts as glare when p > 0.5, as in the training notebook.

| Version | Glare IoU | Glare Dice |
|---|---|---|
| FP32 `glare_512_fp32.tflite` | 0.6278 | 0.7714 |
| FP16 `glare_512_fp16.tflite` | 0.6278 | 0.7714 |
| **Change** | < 0.0001 | < 0.0001 |

- Both files were scored on Kaggle (`conversion/kaggle_glare_fp16_eval.ipynb`; the glare dataset is about 10 GB). The
  notebook uses the same data and code as the earlier INT8 notebook, and its FP32 row reproduces 0.6278 exactly, so
  the two runs are comparable.
- Image by image against FP32: glare-mask IoU at least 0.995, coverage change at most 0.0001, and no change in the
  GLARE verdict on any of the 138 images. Kaggle's x86 CPU runs the FP16 weights with FP32 maths.
- FP16 maths on the phone (D4 device parity, forced FP16 against PyTorch, real CNIC photos): coverage change at most
  0.0019, glare-mask IoU at least 0.976, and no change in the GLARE verdict.

## 6. NFR4: change against FP32

| Model / metric | FP32 | FP16 | Change |
|---|---|---|---|
| Stage 0 mask mAP@0.5:0.95 | 0.9857 | 0.9870 | +0.0013 |
| Stage 0 F1 | 0.9905 | 0.9903 | −0.0002 |
| Stage 1 mAP@0.5:0.95 | 0.7651 | 0.7576 | −0.0075 |
| Stage 1 F1 | 0.9544 | 0.9435 | −0.0109 |
| Orientation top-1 | 99.3 % | 99.3 % | 0 |
| FR2 median worst-corner error | 13.5 px | 13.5 px | 0 |
| FR2 photos within 2 % of the diagonal | 57 / 103 | 52 / 103 | −5 |
| Glare IoU / Dice | 0.6278 / 0.7714 | 0.6278 / 0.7714 | < 0.0001 |

FP16 changes every measured metric by about 1 point or less. Stage 1 loses the most (−1.1 points of F1). NFR4 sets
no target; it asks for the change to be measured and reported, and this table does that for FP16.

## 7. Reproduce

```
python conversion/q4_metrics.py val       # WSL ~/cnic_tf: §1, §2 (Stage 0/1, FP32 .pt vs FP16 .tflite)
python conversion/q4_metrics.py corners   # WSL: §4 (FP32 notebook pipeline; FP16 from D5's tmp/d5/dev_full.json)
# §3: D5's tmp/d5/ref_orient.json (FP32) and dev_orient.json (FP16 app)  -> conversion/q4_metrics.json "orientation"
# §5: Kaggle, conversion/kaggle_glare_fp16_eval.ipynb -> conversion/glare_fp16_report.json
python conversion/md_to_docx.py Quality_metrics_report.md
```

The detection, orientation and corner numbers are in `conversion/q4_metrics.json`, the glare numbers in
`conversion/glare_fp16_report.json`.

## Data handling

The CNIC test photos stay on this PC: `datasets/` and `tmp/d5/` are not uploaded or committed. The temporary
Stage 1 copy and the label caches made by ultralytics were deleted. The Kaggle notebook needs only the public glare
dataset and the two glare model files, and no CNIC images. No card image appears in this report.
