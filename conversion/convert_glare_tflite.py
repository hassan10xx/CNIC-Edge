"""Convert the glare model straight from PyTorch to LiteRT (.tflite), FP32 and FP16, with
litert-torch (Google's PyTorch -> LiteRT converter, formerly ai-edge-torch).

Not onnx2tf: at 512x512, stage 1's output enters stage 2 as a (1, 64, 64, 64) NCHW tensor
(channels == height == width) and onnx2tf's NCHW->NHWC layout guessing picks the wrong axis
there. Every op came out a LiteRT builtin, but stages 2-3 and the decoder were wrong (mask IoU
0.0 vs PyTorch on every test image). litert-torch lowers the PyTorch graph itself, with no
layout guessing.

Input stays NCHW float32 1 x 3 x SIZE x SIZE, pre-processed exactly as for the ONNX model;
output glare_prob 1 x SIZE x SIZE. FP16 = FP16 weights, FP32 maths (weight-only recipe).

usage (repo root):  python conversion/convert_glare_tflite.py [--size 512]
needs: litert-torch, torch, transformers, safetensors, opencv-python, and an AVX CPU (jaxlib),
so not the team's Xeon X5680 PC -- there, use kaggle_convert_glare_tflite.ipynb instead.
Then put the .tflite files in conversion/models/ and run parity_glare.py.
"""
import argparse
import os
import sys

import litert_torch
import torch
from litert_torch.generative.quantize import quant_recipes

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from export_glare import PROJ, load_glare  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--weights", default=os.path.join(PROJ, "glare.safetensors"))
    ap.add_argument("--models", default=os.path.join(HERE, "models"))
    a = ap.parse_args()
    model = load_glare(a.weights, a.size)
    sample = (torch.zeros(1, 3, a.size, a.size),)
    for prec, quant in (("fp32", None), ("fp16", quant_recipes.full_fp16_recipe())):
        dst = os.path.join(a.models, f"glare_{a.size}_{prec}.tflite")
        litert_torch.convert(model, sample, quant_config=quant).export(dst)
        print(f"{os.path.basename(dst)}: {os.path.getsize(dst) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
