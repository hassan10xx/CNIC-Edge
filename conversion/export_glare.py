"""Export the glare model (SegFormer-B0, glare.safetensors) to ONNX FP32 + FP16,
and save PyTorch reference outputs for parity_glare.py.

The exported graph is SegFormer + bilinear upsample to SIZE + softmax, so its one
output `glare_prob` (1 x SIZE x SIZE) is exactly the `probs` map that
predict_glare_mask in current_work_done.ipynb computes. Pre-processing stays
outside the model, as in the notebook: letterbox the card crop to SIZE x SIZE on
black, scale to 0..1, ImageNet mean/std, NCHW float32 input `pixel_values`.

usage (repo root):  python conversion/export_glare.py [--size 512] [--images Testing_samples]
needs: torch, transformers, safetensors, onnx, onnxscript, onnxruntime,
       onnxconverter-common, opencv-python
"""
import argparse
import json
import os
import shutil
import sys
import tempfile

import cv2
import numpy as np
import torch
from transformers import SegformerConfig, SegformerForSemanticSegmentation

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class GlareProb(torch.nn.Module):
    def __init__(self, seg, size):
        super().__init__()
        self.seg, self.size = seg, size

    def forward(self, pixel_values):
        logits = self.seg(pixel_values=pixel_values).logits
        logits = torch.nn.functional.interpolate(
            logits, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return torch.softmax(logits, dim=1)[:, 1]


def load_glare(weights, size):
    """GlareProb around glare.safetensors: SegFormer-B0 weights (= SegformerConfig defaults)
    with 2 labels but no config.json. from_pretrained (not load_state_dict) so transformers
    remaps the legacy key names; the assert fails loudly if the config is wrong."""
    with tempfile.TemporaryDirectory() as tmp:
        SegformerConfig(num_labels=2).save_pretrained(tmp)
        shutil.copy(weights, os.path.join(tmp, "model.safetensors"))
        seg, info = SegformerForSemanticSegmentation.from_pretrained(tmp, output_loading_info=True)
    assert not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")), info
    return GlareProb(seg.eval(), size).eval()


def letterbox(bgr, size):
    """predict_glare_mask's pre-processing. Returns (NCHW input, (top, left, h, w))."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    s = size / max(h, w)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    canvas = np.zeros((size, size, 3), np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x = (canvas.astype(np.float32) / 255.0 - MEAN) / STD
    return np.transpose(x, (2, 0, 1)), (top, left, nh, nw)


def main():
    import onnx  # here, not at the top: convert_glare_litert_torch.py imports this module without ONNX installed
    from onnxconverter_common import float16

    sys.stdout.reconfigure(encoding="utf-8")  # torch.onnx prints emoji; Windows consoles default to cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--weights", default=os.path.join(PROJ, "glare.safetensors"))
    ap.add_argument("--images", default=os.path.join(PROJ, "Testing_samples"),
                    help="any photos; only used as realistic parity inputs")
    ap.add_argument("--out", default=os.path.join(HERE, "models"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    model = load_glare(a.weights, a.size)

    # parity data: real photos + one all-black frame (pure padding)
    names, xs, rects = [], [], []
    for f in sorted(os.listdir(a.images)):
        bgr = cv2.imread(os.path.join(a.images, f))
        if bgr is None:
            continue
        x, r = letterbox(bgr, a.size)
        names.append(f); xs.append(x); rects.append(r)
    x0, r0 = letterbox(np.zeros((300, 474, 3), np.uint8), a.size)
    names.append("<black>"); xs.append(x0); rects.append(r0)
    inputs = np.stack(xs).astype(np.float32)
    with torch.no_grad():
        ref = np.concatenate([model(torch.from_numpy(x[None])).numpy() for x in inputs])

    pdir = os.path.join(HERE, "parity_data")  # holds ID photos as tensors -- keep local, don't commit
    os.makedirs(pdir, exist_ok=True)
    np.save(os.path.join(pdir, f"inputs_{a.size}.npy"), inputs)
    np.save(os.path.join(pdir, f"torch_{a.size}.npy"), ref)
    json.dump({"names": names, "rects": rects}, open(os.path.join(pdir, f"meta_{a.size}.json"), "w"), indent=1)

    fp32 = os.path.join(a.out, f"glare_{a.size}_fp32.onnx")
    torch.onnx.export(model, (torch.from_numpy(inputs[:1]),), fp32, input_names=["pixel_values"],
                      output_names=["glare_prob"], opset_version=18, dynamo=True, external_data=False)
    m = onnx.load(fp32)
    onnx.checker.check_model(m)

    fp16 = os.path.join(a.out, f"glare_{a.size}_fp16.onnx")
    # keep_io_types: app still feeds/reads float32; weights and maths run in FP16
    onnx.save(float16.convert_float_to_float16(m, keep_io_types=True), fp16)

    for p in (fp32, fp16):
        print(f"{os.path.basename(p)}: {os.path.getsize(p) / 1e6:.1f} MB")
    print(f"parity data: {len(names)} inputs -> {pdir}")


if __name__ == "__main__":
    main()
