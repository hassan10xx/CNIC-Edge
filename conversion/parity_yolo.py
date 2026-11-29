"""Check every exported YOLO stage (ONNX / LiteRT, FP32 / FP16) against its PyTorch .pt at the level the
pipeline acts on -- not raw tensors:
  stage0_seg   best detection: same card class? confidence change, box IoU, mask IoU, MIN_DET_CONFIDENCE verdict
  orient_cls   same predicted angle? top-1 probability change
  stage1_det   same set of fields at STAGE1_MIN_CONFIDENCE (what the completeness gate sees)? best-confidence change
               per field, box IoU of matched fields

Inputs are the images the pipeline really feeds each stage, built once with --build from the notebook's own
code (Stage 0 working frames, rectified card crops in 4 rotations, upright CLAHE crops) into
parity_data/yolo/ -- CNIC photos, keep local, never commit or upload.

usage (repo root):  python conversion/parity_yolo.py --build      # once, needs the notebook's dependencies
                    python conversion/parity_yolo.py              # compares every export found in conversion/models
needs: ultralytics (+ ai-edge-litert for .tflite)
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
DATA = os.path.join(HERE, "parity_data", "yolo")
STAGES = {"stage0_seg": ("yoloseggg.pt", 640), "orient_cls": ("orientation_classifier.pt", 224),
          "stage1_det": ("stage_1.pt", 640)}
MIN_DET_CONFIDENCE, STAGE1_MIN_CONFIDENCE, STAGE1_IOU = 0.55, 0.40, 0.45   # CONFIG in current_work_done.ipynb


def build():
    """Run the notebook pipeline's own pre-processing on Testing_samples and save each stage's inputs."""
    nb = json.load(open(os.path.join(PROJ, "current_work_done.ipynb"), encoding="utf8"))
    ns = {"__name__": "parity_yolo"}   # skips the cell's __main__ demo
    exec(compile("".join(nb["cells"][0]["source"]), "<pipeline>", "exec"), ns)
    cfg = dict(ns["CONFIG"], WEIGHTS_PATH=os.path.join(PROJ, "yoloseggg.pt"),
               ORI_WEIGHTS_PATH=os.path.join(PROJ, "orientation_classifier.pt"))
    os.makedirs(DATA, exist_ok=True)
    rot = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    folder = os.path.join(PROJ, "Testing_samples")
    for k, f in enumerate(sorted(os.listdir(folder))):
        frame = ns["load_and_preprocess"](os.path.join(folder, f), cfg)
        cv2.imwrite(os.path.join(DATA, f"stage0_seg_{k:02d}.png"), frame.work_bgr)
        det = ns["run_detection"](frame, cfg)
        if not det.valid:
            continue
        native = ns["rectify_card_native"](frame.orig_bgr, det.corners, frame.scale, cfg)
        for a, code in rot.items():
            cv2.imwrite(os.path.join(DATA, f"orient_cls_{k:02d}_{a:03d}.png"), native if code is None else cv2.rotate(native, code))
        if det.card_class in cfg["STAGE0_TO_CARD_TYPE"]:   # Stage 1 only ever sees front cards
            cv2.imwrite(os.path.join(DATA, f"stage1_det_{k:02d}.png"), ns["finalize_capture"](native, {}, cfg))
    for s in STAGES:
        print(f"{s}: {len(glob.glob(os.path.join(DATA, s + '_*.png')))} inputs")


def box_iou(a, b):
    x1, y1 = np.maximum(a[:2], b[:2]); x2, y2 = np.minimum(a[2:], b[2:])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return float(inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9))


def run(model, img, stage, imgsz, rect=False):
    # rect=False: full imgsz x imgsz letterbox, what a fixed-size export (and the phone) gets; ultralytics'
    # .pt default (rect=True) pads only to a multiple of 32, so the .pt reference must be told to match
    kw = {"conf": STAGE1_MIN_CONFIDENCE, "iou": STAGE1_IOU} if stage == "stage1_det" else {}
    return model.predict(img, imgsz=imgsz, verbose=False, rect=rect, **kw)[0]


def compare(stage, ref, out):
    """Per-input disagreement between the .pt result `ref` and the export's result `out`."""
    if stage == "orient_cls":
        same = ref.probs.top1 == out.probs.top1
        return {"flip": not same, "conf_diff": abs(float(ref.probs.top1conf) - float(out.probs.data[ref.probs.top1]))}
    if stage == "stage0_seg":
        if len(ref.boxes) == 0 or len(out.boxes) == 0:
            return {"flip": len(ref.boxes) != len(out.boxes), "conf_diff": 0.0, "box_iou": float(len(ref.boxes) == len(out.boxes))}
        i, j = int(ref.boxes.conf.argmax()), int(out.boxes.conf.argmax())   # the pipeline uses the best detection
        rc, oc = float(ref.boxes.conf[i]), float(out.boxes.conf[j])
        r = {"flip": int(ref.boxes.cls[i]) != int(out.boxes.cls[j]) or (rc >= MIN_DET_CONFIDENCE) != (oc >= MIN_DET_CONFIDENCE),
             "conf_diff": abs(rc - oc), "box_iou": box_iou(ref.boxes.xyxy[i].cpu().numpy(), out.boxes.xyxy[j].cpu().numpy())}
        if ref.masks is not None and out.masks is not None:
            mr, mo = ref.masks.data[i].cpu().numpy() > 0.5, out.masks.data[j].cpu().numpy() > 0.5
            if mr.shape == mo.shape:
                r["mask_iou"] = float((mr & mo).sum() / max(1, (mr | mo).sum()))
        return r
    best = lambda res: {int(c): (float(p), b) for c, p, b in sorted(  # noqa: E731 -- best box per class
        zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(), res.boxes.xyxy.cpu().numpy()), key=lambda t: t[1])}
    br, bo = best(ref), best(out)
    shared = br.keys() & bo.keys()
    return {"flip": br.keys() != bo.keys(), "fields_changed": sorted(ref.names[c] for c in br.keys() ^ bo.keys()),
            "conf_diff": max([abs(br[c][0] - bo[c][0]) for c in shared], default=0.0),
            "box_iou": min([box_iou(br[c][1], bo[c][1]) for c in shared], default=1.0)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="(re)build the stage inputs from Testing_samples")
    a = ap.parse_args()
    if a.build or not glob.glob(os.path.join(DATA, "*.png")):
        build()
    report = []
    for stage, (pt, imgsz) in STAGES.items():
        imgs = [cv2.imread(p) for p in sorted(glob.glob(os.path.join(DATA, stage + "_*.png")))]
        ref_model = YOLO(os.path.join(PROJ, pt))
        refs = [run(ref_model, im, stage, imgsz) for im in imgs]
        # first row: the notebook's own .pt inference (rect letterbox) vs the square letterbox every export uses --
        # how much the pipeline's Python results can differ from on-device ones before any conversion
        exports = [p for p in sorted(glob.glob(os.path.join(HERE, "models", f"{stage}_{imgsz}_*")))
                   if p.endswith((".onnx", ".tflite"))]
        for path in [os.path.join(PROJ, pt) + " (rect letterbox)", *exports]:
            if path.endswith("(rect letterbox)"):
                rs = [compare(stage, r, run(ref_model, im, stage, imgsz, rect=True)) for r, im in zip(refs, imgs)]
            else:
                model = YOLO(path, task=ref_model.task)
                rs = [compare(stage, r, run(model, im, stage, imgsz)) for r, im in zip(refs, imgs)]
            row = {"model": os.path.basename(path), "n": len(rs), "flips": sum(r["flip"] for r in rs),
                   "max_conf_diff": max(r["conf_diff"] for r in rs)}
            for k in ("box_iou", "mask_iou"):
                if any(k in r for r in rs):
                    row["min_" + k] = min(r[k] for r in rs if k in r)
            changed = sorted({f for r in rs for f in r.get("fields_changed", [])})
            if changed:
                row["fields_changed"] = changed
            report.append(row)
            print(f"{row['model']:<26} inputs {row['n']:>3}  decision flips {row['flips']:>2}  max conf change "
                  f"{row['max_conf_diff']:.4f}" + "".join(f"  {k} {row[k]:.3f}" for k in ("min_box_iou", "min_mask_iou") if k in row)
                  + (f"  fields changed: {', '.join(changed)}" if changed else ""))
    json.dump(report, open(os.path.join(HERE, "parity_report_yolo.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
