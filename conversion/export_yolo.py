"""Export the three YOLO stages to mobile formats, FP32 + FP16, with ultralytics' own exporters.
  --format onnx    runs anywhere (this PC): ultralytics ONNX export; FP16 = quantize=16 (FP16 weights and
                   maths, float32 inputs/outputs -- same convention as the glare ONNX)
  --format litert  needs Linux x86 with AVX (e.g. Kaggle; see kaggle_convert_yolo_litert.ipynb): ultralytics'
                   litert-torch export -- no onnx2tf axis guessing, the converter that gave exact results for the
                   glare model. ultralytics has no FP16 LiteRT option, so FP16 = the same export with litert-torch's
                   FP16 weight recipe (full_fp16_recipe), as used for glare_512_fp16.tflite.
writes: conversion/models/{stage0_seg_640,orient_cls_224,stage1_det_640}_{fp32,fp16}.{onnx,tflite}

usage (repo root):  python conversion/export_yolo.py --format onnx [--weights-dir .]
needs: ultralytics (it installs its own export requirements)
"""
import argparse
import os
import shutil
import sys

from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
# (weights, output name, input size the pipeline runs it at -- see CONFIG in current_work_done.ipynb)
MODELS = [("yoloseggg.pt", "stage0_seg", 640), ("orientation_classifier.pt", "orient_cls", 224),
          ("stage_1.pt", "stage1_det", 640)]


def export(pt, fmt, imgsz, fp16):
    if fmt == "onnx":
        return YOLO(pt).export(format="onnx", imgsz=imgsz, **({"quantize": 16} if fp16 else {}))
    import litert_torch
    from litert_torch.generative.quantize import quant_recipes
    convert = litert_torch.convert
    if fp16:  # ultralytics calls litert_torch.convert(model, (im,)) itself; add the FP16 recipe to that call
        litert_torch.convert = lambda m, args, **kw: convert(m, args, quant_config=quant_recipes.full_fp16_recipe(), **kw)
    try:
        return YOLO(pt).export(format="litert", imgsz=imgsz)
    finally:
        litert_torch.convert = convert


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", choices=["onnx", "litert"], required=True)
    ap.add_argument("--weights-dir", default=os.path.dirname(HERE))
    ap.add_argument("--out", default=os.path.join(HERE, "models"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ext = ".onnx" if a.format == "onnx" else ".tflite"
    for pt, name, imgsz in MODELS:
        for prec in ("fp32", "fp16"):
            f = export(os.path.join(a.weights_dir, pt), a.format, imgsz, prec == "fp16")
            dst = os.path.join(a.out, f"{name}_{imgsz}_{prec}{ext}")
            shutil.move(str(f), dst)
            print(f"==> {os.path.basename(dst)}: {os.path.getsize(dst) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
