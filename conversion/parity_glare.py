"""Check every exported glare model against the PyTorch reference (proposal §6.5)
and time it on this machine's CPU. Run after export_glare.py, and after
convert_glare_tflite.py for the .tflite files; a format is skipped if its file or
runtime is missing.

Per model, over the parity inputs (letterboxed card/photo region only):
  max|dp| mean|dp|  glare-probability error vs PyTorch
  mask IoU          agreement of the p >= 0.5 glare masks (worst input; 1.0 = identical)
  cov diff          largest change in glare coverage, the number the gate thresholds
  flips             inputs whose GLARE verdict (coverage > threshold) changes
  ms                median latency on THIS CPU -- not the phone; use bench_glare_android.sh

usage (repo root):  python conversion/parity_glare.py [--size 512] [--threads 4]
needs: numpy, onnxruntime; tensorflow or ai-edge-litert for .tflite
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GLARE_PROB_THRESHOLD = 0.5      # CONFIG["GLARE_MODEL_PROB_THRESHOLD"] in the notebook
GLARE_COVERAGE_THRESHOLD = 0.08  # CONFIG["GLARE_COVERAGE_THRESHOLD"]


def load_parity(size):
    """export_glare.py's parity inputs, PyTorch outputs, input names and letterboxed regions."""
    pdir = os.path.join(HERE, "parity_data")
    xs = np.load(os.path.join(pdir, f"inputs_{size}.npy"))
    ref = np.load(os.path.join(pdir, f"torch_{size}.npy"))
    meta = json.load(open(os.path.join(pdir, f"meta_{size}.json")))
    regions = [(slice(t, t + h), slice(l, l + w)) for t, l, h, w in meta["rects"]]
    return xs, ref, meta["names"], regions


def compare(outs, ref, names, regions):
    """Agreement of glare maps `outs` with the PyTorch `ref`, over each input's image region."""
    def coverage(p, r):
        return float((p[r] >= GLARE_PROB_THRESHOLD).mean())

    d = [np.abs(o[r] - p[r]) for o, p, r in zip(outs, ref, regions)]
    ious = []
    for o, p, r in zip(outs, ref, regions):
        mo, mp = o[r] >= GLARE_PROB_THRESHOLD, p[r] >= GLARE_PROB_THRESHOLD
        union = (mo | mp).sum()
        ious.append(1.0 if union == 0 else (mo & mp).sum() / union)
    covs = [coverage(o, r) for o, r in zip(outs, regions)]
    ref_cov = [coverage(p, r) for p, r in zip(ref, regions)]
    flips = [n for n, c, rc in zip(names, covs, ref_cov)
             if (c > GLARE_COVERAGE_THRESHOLD) != (rc > GLARE_COVERAGE_THRESHOLD)]
    return {"max_abs": float(max(x.max() for x in d)), "mean_abs": float(np.mean([x.mean() for x in d])),
            "min_mask_iou": float(min(ious)),
            "max_cov_diff": float(max(abs(c - rc) for c, rc in zip(covs, ref_cov))),
            "verdict_flips": flips,
            "per_image": [{"name": n, "mask_iou": round(float(i), 4), "cov_ref": round(rc, 4), "cov": round(c, 4)}
                          for n, i, rc, c in zip(names, ious, ref_cov, covs)]}


def onnx_runner(path, threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    return lambda x: sess.run(None, {"pixel_values": x[None]})[0].reshape(x.shape[1:])


def tflite_runner(path, threads):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    it = Interpreter(model_path=path, num_threads=threads)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    nhwc = inp["shape"][-1] == 3
    ops = sorted({o["op_name"] for o in it._get_ops_details()})
    # Flex/custom ops need the TF select-ops runtime on the phone: a conversion failure in practice
    bad = [o for o in ops if o.startswith("Flex") or o == "CUSTOM"]
    print(f"  {os.path.basename(path)}: {len(ops)} op types{', NON-BUILTIN: ' + str(bad) if bad else ', all LiteRT builtins'}")

    def run(x):
        it.set_tensor(inp["index"], np.transpose(x, (1, 2, 0))[None] if nhwc else x[None])
        it.invoke()
        return it.get_tensor(out["index"]).reshape(x.shape[1:])
    return run


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--models", default=os.path.join(HERE, "models"))
    a = ap.parse_args()

    xs, ref, names, regions = load_parity(a.size)
    rows = []
    for fmt, runner in (("onnx", onnx_runner), ("tflite", tflite_runner)):
        for path in sorted(glob.glob(os.path.join(a.models, f"glare_{a.size}_*.{fmt}"))):  # fp32, fp16, int8, ...
            try:
                run = runner(path, a.threads)
            except ImportError as e:
                print(f"  skip {os.path.basename(path)} ({e})")
                continue
            outs = [run(x) for x in xs]
            for _ in range(3):
                run(xs[0])
            t = []
            for _ in range(20):
                t0 = time.perf_counter(); run(xs[0]); t.append((time.perf_counter() - t0) * 1000)
            rows.append({"model": os.path.basename(path), "MB": round(os.path.getsize(path) / 1e6, 1),
                         **compare(outs, ref, names, regions), "ms_median_this_cpu": round(float(np.median(t)), 1)})

    print(f"\n{'model':<26}{'MB':>6}{'max|dp|':>10}{'mean|dp|':>10}{'mask IoU':>10}{'cov diff':>10}{'flips':>7}{'ms':>8}")
    for r in rows:
        print(f"{r['model']:<26}{r['MB']:>6}{r['max_abs']:>10.4f}{r['mean_abs']:>10.5f}{r['min_mask_iou']:>10.3f}"
              f"{r['max_cov_diff']:>10.4f}{len(r['verdict_flips']):>7}{r['ms_median_this_cpu']:>8}")
    json.dump({"threads": a.threads, "n_inputs": len(xs), "rows": rows},
              open(os.path.join(HERE, f"parity_report_{a.size}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
