"""On-device parity for every exported model: run the parity inputs on the phone and compare decisions.
  .tflite  litert_bench (LiteRT 2.3.0): default XNNPACK maths, and forced FP16 maths -- all arithmetic in
           FP16, which only the phone can verify (the FP16-weight file alone keeps FP32 maths)
  .onnx    ort_bench (ONNX Runtime 1.31.0, CPU EP), which on ARM runs FP16 models in FP16
  glare_*      vs PyTorch, same metrics as parity_glare.py (inputs: parity_data/ from export_glare.py)
  stage0_seg_* / orient_cls_* / stage1_det_*
               vs the FP32 file of the same runtime on the same phone with default maths (parity_yolo.py
               shows those match PyTorch exactly), at the level the pipeline acts on: card class + confidence
               verdict + box/mask IoU, predicted angle, set of fields at STAGE1_MIN_CONFIDENCE. Inputs:
               parity_data/yolo/ (parity_yolo.py --build), pre-processed by ultralytics itself.
Build the tools with litert_bench/build_litert_bench.sh and ort_bench/build_ort_bench.sh; a format whose
tool is missing is skipped.

The parity inputs are CNIC photos (as tensors): they go to /data/local/tmp on the phone and are
deleted again afterwards, even if a run fails.

usage (repo root):  python conversion/parity_glare_android.py [--threads 8] [--models a.tflite b.onnx ...]
needs: numpy, adb (on PATH, $ADB, or Android Studio's default location), a phone with USB debugging on;
       for YOLO models also ultralytics + opencv (input pre-processing)
writes: conversion/parity_report_android_<phone>.json (glare per-image numbers included)
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from parity_glare import compare, load_parity  # noqa: E402

REMOTE = "/data/local/tmp/cnic_parity"
LRT = os.path.join(HERE, "tools_litert_lib")
ORT = os.path.join(HERE, "tools_ort")
YOLO_STAGES = ("stage0_seg", "orient_cls", "stage1_det")


def find_adb():
    for c in (os.environ.get("ADB"), shutil.which("adb"),
              os.path.join(os.environ.get("LOCALAPPDATA", ""), "Android", "Sdk", "platform-tools", "adb.exe")):
        if c and os.path.isfile(c):
            return c
    sys.exit("adb not found: install Android platform-tools or set ADB=/path/to/adb")


def group(model):
    """'glare' or the YOLO stage a model file belongs to, from its name."""
    return "glare" if model.startswith("glare_") else next((s for s in YOLO_STAGES if model.startswith(s)), None)


def yolo_inputs(stage):
    """The stage's parity images, pre-processed exactly as ultralytics does for a fixed-size export."""
    import cv2
    from parity_yolo import DATA, PROJ, STAGES
    from ultralytics import YOLO
    pt, imgsz = STAGES[stage]
    m = YOLO(os.path.join(PROJ, pt))
    xs, files = [], sorted(glob.glob(os.path.join(DATA, stage + "_*.png")))
    for p in files:
        im = cv2.imread(p)
        m.predict(im, imgsz=imgsz, rect=False, verbose=False)   # sets up the predictor with these args
        xs.append(m.predictor.preprocess([im]).cpu().numpy().astype(np.float32))
    if not xs:
        sys.exit(f"no {stage} inputs in {DATA}: run python conversion/parity_yolo.py --build first")
    return xs, m.names, [os.path.basename(p) for p in files]


def xyxy(b):  # YOLO raw boxes are centre x, centre y, width, height
    return np.array([b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2])


def yolo_decide(stage, outs):
    """What the pipeline would act on, straight from the raw outputs (best box per class = what NMS keeps)."""
    if stage == "orient_cls":
        p = outs[0].reshape(-1)
        return {"top1": int(p.argmax()), "probs": p}
    o = next(a for a in outs if a.ndim == 3)[0]           # (4 + classes [+ mask coeffs], anchors)
    if stage == "stage1_det":
        s = o[4:]
        return {"best": s.max(1), "box": [xyxy(o[:4, a]) for a in s.argmax(1)]}
    protos = next(a for a in outs if a.ndim == 4)[0]      # (32, 160, 160)
    nc = o.shape[0] - 4 - protos.shape[0]
    s = o[4:4 + nc]
    a = int(s.max(0).argmax())
    coeff = o[4 + nc:, a]
    mask = (coeff @ protos.reshape(len(coeff), -1)).reshape(protos.shape[1:]) > 0   # sigmoid > 0.5
    return {"cls": int(s[:, a].argmax()), "conf": float(s[:, a].max()), "box": xyxy(o[:4, a]), "mask": mask}


def yolo_compare(stage, ref, out, names):
    from parity_yolo import MIN_DET_CONFIDENCE, STAGE1_MIN_CONFIDENCE, box_iou
    if stage == "orient_cls":
        return {"flip": ref["top1"] != out["top1"], "conf_diff": abs(float(ref["probs"][ref["top1"]] - out["probs"][ref["top1"]]))}
    if stage == "stage0_seg":
        mi = (ref["mask"] & out["mask"]).sum() / max(1, (ref["mask"] | out["mask"]).sum())
        return {"flip": ref["cls"] != out["cls"] or (ref["conf"] >= MIN_DET_CONFIDENCE) != (out["conf"] >= MIN_DET_CONFIDENCE),
                "conf_diff": abs(ref["conf"] - out["conf"]), "box_iou": box_iou(ref["box"], out["box"]), "mask_iou": float(mi)}
    pr, po = set(np.flatnonzero(ref["best"] >= STAGE1_MIN_CONFIDENCE)), set(np.flatnonzero(out["best"] >= STAGE1_MIN_CONFIDENCE))
    shared = pr & po
    return {"flip": pr != po, "fields_changed": sorted(names[int(c)] for c in pr ^ po),
            "changed_conf": {names[int(c)]: [round(float(ref["best"][c]), 4), round(float(out["best"][c]), 4)] for c in pr ^ po},
            "conf_diff": max([float(abs(ref["best"][c] - out["best"][c])) for c in shared], default=0.0),
            "box_iou": min([box_iou(ref["box"][c], out["box"][c]) for c in shared], default=1.0)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--models", nargs="*", help="file names in conversion/models (default: every model there)")
    a = ap.parse_args()
    adb = find_adb()

    def run(*args):
        return subprocess.run([adb, *args], capture_output=True, text=True)

    def sh(cmd):
        return run("shell", cmd).stdout.replace("\r", "")

    if run("get-state").stdout.strip() != "device":
        sys.exit("no authorised device: enable USB debugging and check 'adb devices'")
    models = a.models or sorted(os.path.basename(p) for p in glob.glob(os.path.join(HERE, "models", "*"))
                                if p.endswith((".tflite", ".onnx")))
    for m in models:   # YOLO checks compare against the FP32 file of the same runtime, so make sure it's included
        if group(m) in YOLO_STAGES and "_fp32" not in m:
            ref = re.sub(r"_fp\d+\.", "_fp32.", m)
            if ref not in models and os.path.exists(os.path.join(HERE, "models", ref)):
                models.append(ref)
    tools = {".tflite": [os.path.join(LRT, "litert_bench"), os.path.join(LRT, "libLiteRt.so")],
             ".onnx": [os.path.join(ORT, "ort_bench"), *glob.glob(os.path.join(ORT, "jni", "arm64-v8a", "*.so"))]}
    have = {ext: len(fs) > 1 and all(os.path.isfile(f) for f in fs) for ext, fs in tools.items()}
    keep = []
    for m in models:
        why = None if have[os.path.splitext(m)[1]] else "its benchmark tool isn't built"
        why = why or (None if group(m) else "not a glare or YOLO-stage model")
        if why:
            print(f"  skip {m} ({why})")
        else:
            keep.append(m)
    models = keep
    if not models:
        sys.exit("nothing to check")

    # inputs per group, and runs: (model, runtime, maths, group, fp16 flag or None for onnx)
    inputs, names, files = {}, {}, {}
    for g in sorted({group(m) for m in models}):
        if g == "glare":
            size = int(next(m for m in models if group(m) == "glare").split("_")[1])
            xs, ref, img_names, regions = load_parity(size)
            inputs[g] = [x[None].astype(np.float32) for x in xs]
        else:
            inputs[g], names[g], files[g] = yolo_inputs(g)
    runs = []
    for m in models:
        if m.endswith(".tflite"):
            runs += [(m, "litert", "default", group(m), 0), (m, "litert", "forced_fp16", group(m), 1)]
        else:
            runs.append((m, "onnxruntime", "default", group(m), None))

    device = sh("getprop ro.product.model").strip()
    outputs = {}   # (model, maths) -> [list of output arrays per input]
    sh(f"mkdir -p {REMOTE}")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            push = [os.path.join(HERE, "models", m) for m in models]
            for ext in {os.path.splitext(m)[1] for m in models}:
                push += tools[ext]
            for f in push:
                if run("push", f, f"{REMOTE}/").returncode:
                    sys.exit(f"adb push failed: {f}")
            for g, xs in inputs.items():
                for i, x in enumerate(xs):
                    p = os.path.join(tmp, f"{g}_{i}.bin")
                    x.tofile(p)
                    run("push", p, f"{REMOTE}/")
            sh(f"chmod +x {REMOTE}/litert_bench {REMOTE}/ort_bench 2>/dev/null")
            for m, rt, maths, g, fp16 in runs:
                tool = f"./litert_bench {m} {a.threads} 1 0 {fp16}" if rt == "litert" else f"./ort_bench {m} {a.threads} 1 0"
                outs = []
                for i in range(len(inputs[g])):
                    log = sh(f"cd {REMOTE} && rm -f out.bin* && LD_LIBRARY_PATH={REMOTE} {tool} {g}_{i}.bin out.bin 2>&1")
                    shapes = re.search(r"out_shapes=(\S+)", log)
                    if not shapes:
                        sys.exit(f"{m} {maths}, input {i}: run failed\n{log[-1500:]}")
                    arrs = []
                    for k, shp in enumerate(shapes.group(1).split(";")):
                        dims = [int(d) for d in shp.split("x")]
                        local = os.path.join(tmp, "out.bin")
                        run("pull", f"{REMOTE}/out.bin" + (f".{k}" if k else ""), local)
                        y = np.fromfile(local, np.float32) if os.path.exists(local) else np.empty(0)
                        if y.size != int(np.prod(dims)):
                            sys.exit(f"{m} {maths}, input {i}: output {k} has {y.size} values, expected {dims}\n{log[-800:]}")
                        arrs.append(y.reshape(dims))
                        os.remove(local)
                    outs.append(arrs)
                outputs[(m, maths)] = outs
                print(f"  {m} {maths}: {len(outs)} inputs done")
    finally:
        sh(f"rm -rf {REMOTE}")   # the inputs are ID photos: never leave them on the phone

    report = {"device": device, "threads": a.threads, "glare": [], "yolo": []}
    glare_runs = [r for r in runs if r[3] == "glare"]
    if glare_runs:
        print(f"\n{device}, {a.threads} threads -- glare vs PyTorch (worst/real = all inputs / real photos, without the black frame)")
        print(f"{'model':<24}{'runtime':<13}{'maths':<13}{'max|dp|':>9}{'mean|dp|':>10}{'IoU worst/real':>16}"
              f"{'cov shift worst/real':>22}{'flips':>7}")
        for m, rt, maths, _, _ in glare_runs:
            r = {"model": m, "runtime": rt, "maths": maths,
                 **compare([o[0].reshape(ref.shape[1:]) for o in outputs[(m, maths)]], ref, img_names, regions)}
            report["glare"].append(r)
            real = [p for p in r["per_image"] if p["name"] != "<black>"]
            print(f"{m:<24}{rt:<13}{maths:<13}{r['max_abs']:>9.4f}{r['mean_abs']:>10.5f}"
                  f"{r['min_mask_iou']:>9.3f}/{min(p['mask_iou'] for p in real):.3f}"
                  f"{r['max_cov_diff']:>14.4f}/{max(abs(p['cov'] - p['cov_ref']) for p in real):.4f}"
                  f"{len(r['verdict_flips']):>7}  {', '.join(r['verdict_flips'])}")

    yolo_runs = [r for r in runs if r[3] in YOLO_STAGES]
    if yolo_runs:
        print(f"\n{device}, {a.threads} threads -- YOLO stages vs the same runtime's FP32 file, default maths, on this phone")
        print(f"{'model':<28}{'runtime':<13}{'maths':<13}{'inputs':>7}{'flips':>7}{'max conf chg':>14}{'min box IoU':>13}{'min mask IoU':>14}")
        for m, rt, maths, g, _ in yolo_runs:
            ref_key = (re.sub(r"_fp\d+\.", "_fp32.", m), "default")
            if (m, maths) == ref_key or ref_key not in outputs:
                continue
            rs = [yolo_compare(g, yolo_decide(g, r), yolo_decide(g, o), names[g])
                  for r, o in zip(outputs[ref_key], outputs[(m, maths)])]
            row = {"model": m, "runtime": rt, "maths": maths, "reference": ref_key[0], "n": len(rs),
                   "flips": sum(r["flip"] for r in rs), "max_conf_diff": max(r["conf_diff"] for r in rs)}
            for k in ("box_iou", "mask_iou"):
                if any(k in r for r in rs):
                    row["min_" + k] = min(r[k] for r in rs)
            changed = sorted({f for r in rs for f in r.get("fields_changed", [])})
            if changed:
                row["fields_changed"] = changed
            # which inputs flipped (parity_data/yolo file, and for Stage 1 the changed fields' [reference, this] conf)
            row["flipped_inputs"] = [{"input": f, **({"changed_conf": r["changed_conf"]} if "changed_conf" in r else {})}
                                     for f, r in zip(files[g], rs) if r["flip"]]
            report["yolo"].append(row)
            print(f"{m:<28}{rt:<13}{maths:<13}{row['n']:>7}{row['flips']:>7}{row['max_conf_diff']:>14.4f}"
                  f"{row.get('min_box_iou', float('nan')):>13.3f}{row.get('min_mask_iou', float('nan')):>14.3f}"
                  + (f"  fields changed: {', '.join(changed)}" if changed else ""))
            for fi in row["flipped_inputs"]:
                print(f"      flipped: {fi['input']}" + "".join(f"  {k} {v[0]:.4f} -> {v[1]:.4f}"
                                                            for k, v in fi.get("changed_conf", {}).items()))
    json.dump(report, open(os.path.join(HERE, f"parity_report_android_{report['device'].replace(' ', '_')}.json"), "w"), indent=1)  # one file per phone


if __name__ == "__main__":
    main()
