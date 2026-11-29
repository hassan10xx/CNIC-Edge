"""Section 4 quality metrics (proposal Table 8, NFR4): FP32 baseline (.pt) vs the FP16 LiteRT files the app ships.

  python conversion/q4_metrics.py val       # WSL ~/cnic_tf: Stage 0 + Stage 1 P, R, F1, mAP50, mAP50-95 on the test splits
  python conversion/q4_metrics.py corners   # WSL: FR2 corner error of the FP32 notebook pipeline vs the app's FP16 run (D5)
  -> conversion/q4_metrics.json (each command updates its own key)

ultralytics val defaults (conf 0.001, IoU 0.7), imgsz 640, batch 1. The .pt runs as ultralytics runs it (PyTorch FP32,
rectangular letterbox); the .tflite as the app feeds it (square 640 input; on this PC FP16 weights with FP32 maths).
Corner ground truth and the app's FP16 corners come from d5_testsplit.py (tmp/d5/gt.json, tmp/d5/dev_full.json).
"""
import json
import math
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
OUT = os.path.join(HERE, "q4_metrics.json")
TMP = os.path.join(PROJ, "tmp")
SPLITS = {  # test split, its class names (datasets/*/data.yaml), the FP32 and FP16 models, task
    "stage0": (os.path.join(PROJ, "datasets", "data3_doc_segm"), ["back_smart", "front_smart", "legacy_back", "legacy_front"],
               os.path.join(PROJ, "yoloseggg.pt"), os.path.join(HERE, "models", "stage0_seg_640_fp16.tflite"), "segment"),
    "stage1": (os.path.join(PROJ, "datasets", "cnic-labeling"),
               ["CNIC-HHMI", "bdate", "country", "edate", "fname", "gender", "id", "idate", "nadra_logo", "name", "pak_logo", "picture", "signature"],
               os.path.join(PROJ, "stage_1.pt"), os.path.join(HERE, "models", "stage1_det_640_fp16.tflite"), "detect"),
}


def save(key, value):
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    d[key] = value
    json.dump(d, open(OUT, "w"), indent=1)


def boxes_only(root, dst):
    """Copy of the test split with polygon rows turned into boxes: the Roboflow detect export mixes a few polygon rows in,
    and ultralytics drops such images as corrupt (3 of 45 for Stage 1)."""
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(dst, "test", sub), exist_ok=True)
    for f in os.listdir(os.path.join(root, "test", "images")):
        shutil.copy(os.path.join(root, "test", "images", f), os.path.join(dst, "test", "images", f))
    for f in os.listdir(os.path.join(root, "test", "labels")):
        rows = []
        for line in open(os.path.join(root, "test", "labels", f)):
            v = line.split()
            if len(v) > 5:
                xs, ys = [float(x) for x in v[1::2]], [float(y) for y in v[2::2]]
                v = [v[0]] + [f"{x:.6f}" for x in ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys))]
            if v:
                rows.append(" ".join(v) + "\n")
        open(os.path.join(dst, "test", "labels", f), "w").writelines(rows)
    return dst


def val():
    from ultralytics import YOLO
    res = {}
    for stage, (root, names, pt, fp16, task) in SPLITS.items():
        if task == "detect":
            root = boxes_only(root, os.path.join(TMP, f"q4_{stage}_data"))
        lbl = os.path.join(root, "test", "labels")
        res[stage] = {"images": len(os.listdir(os.path.join(root, "test", "images"))),
                      "instances": sum(1 for f in os.listdir(lbl) for line in open(os.path.join(lbl, f)) if line.strip())}
        yaml =os.path.join(TMP, f"q4_{stage}.yaml")  # absolute paths: the Roboflow yaml's ../test/images is relative to nothing useful
        with open(yaml, "w") as f:
            f.write(f"path: {root}\ntrain: test/images\nval: test/images\ntest: test/images\nnames: {names}\n")
        for label, weights in (("fp32_pt", pt), ("fp16_tflite", fp16)):
            m = YOLO(weights, task=task).val(data=yaml, split="test", imgsz=640, batch=1, plots=False, verbose=False,
                                             project=TMP, name=f"q4_{stage}_{label}", exist_ok=True)
            row = {}
            for kind in (("box", "mask") if task == "segment" else ("box",)):
                mm = getattr(m, "seg" if kind == "mask" else "box")
                row[kind] = {"P": mm.mp, "R": mm.mr, "F1": float(mm.f1.mean()), "mAP50": mm.map50, "mAP50_95": mm.map,
                             "per_class_mAP50_95": {names[c]: float(mm.maps[c]) for c in range(len(names))}}
            res[stage][label] = row
            print(stage, label, res[stage]["images"], res[stage]["instances"],
                  {k: {x: round(v, 4) for x, v in r.items() if x != "per_class_mAP50_95"} for k, r in row.items()})
            shutil.rmtree(os.path.join(TMP, f"q4_{stage}_{label}"), ignore_errors=True)
        os.remove(yaml)
        if task == "detect":
            shutil.rmtree(root)  # CNIC photos: no copies left behind
    save("val", res)


def corner_stats(results, gt):
    px, rel = [], []
    for r in results:
        g = gt.get(r["image"])
        if g and r.get("corners"):
            d = max(math.dist(a, b) for a, b in zip(r["corners"], g["corners"]))
            px.append(d)
            rel.append(d / g["diag"])

    def q(xs, p):
        xs = sorted(xs)
        return xs[int(round(p * (len(xs) - 1)))]
    return {"n": len(px), "median_px": q(px, .5), "p90_px": q(px, .9), "max_px": max(px), "median_pct": q(rel, .5),
            "p90_pct": q(rel, .9), "max_pct": max(rel), "within_2pct": sum(x <= .02 for x in rel), "within_5pct": sum(x <= .05 for x in rel)}


def corners():
    sys.path.insert(0, HERE)
    import parity_app as pa  # its reference(): the notebook pipeline, glare via the FP32 ONNX (= PyTorch)
    gt = json.load(open(os.path.join(TMP, "d5", "gt.json")))["stage0"]
    pa.IMAGES = os.path.join(SPLITS["stage0"][0], "test", "images")
    pa.REF = os.path.join(TMP, "q4_fp32_full.json")
    pa.reference()
    fp32 = json.load(open(pa.REF))
    fp16 = json.load(open(os.path.join(TMP, "d5", "dev_full.json")))["results"]
    out = {"fp32_notebook_pc": corner_stats(fp32, gt), "fp16_app_phone": corner_stats(fp16, gt),
           "fp32_card_class_correct": sum(r["card_class"] == gt[r["image"]]["class"] for r in fp32 if r["image"] in gt)}
    save("corners", out)
    os.remove(pa.REF)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"val": val, "corners": corners}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
