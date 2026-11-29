"""End-to-end parity: the Android app's pipeline (CNIC-Edge-App/, eval mode) vs the notebook's (current_work_done.ipynb
cell 0) on the same photos -- every gate verdict, the metric behind it, orientation and the Stage 1 field set.

Two steps, because the reference needs ultralytics/torch and the phone step needs only adb:
  python conversion/parity_app.py --reference   # notebook pipeline -> parity_data/app_reference.json
                                                 # (needs ultralytics, torch, onnxruntime, opencv: e.g. the WSL venv)
  python conversion/parity_app.py               # app on the phone -> parity_data/app_device.json, then compare
                                                 # -> conversion/parity_report_app_<phone>.json
The glare stage of the reference runs glare_512_fp32.onnx (parity_glare.py: identical to PyTorch) so that
transformers isn't needed. The photos are CNICs: they go to the app's private eval folder on the phone and are
deleted again afterwards, even if a run fails; parity_data/ stays local.
Needs the debug APK installed: cd android && gradlew assembleDebug, then adb install -r app/build/outputs/apk/debug/app-debug.apk
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
IMAGES = os.path.join(PROJ, "Testing_samples")
REF = os.path.join(HERE, "parity_data", "app_reference.json")
DEV = os.path.join(HERE, "parity_data", "app_device.json")
PKG = "edu.fast.cnicedge"
REMOTE = f"/sdcard/Android/data/{PKG}/files/eval"
METRICS = ("confidence", "tilt_deg", "fill_ratio_guide", "luma", "occlusion_pct", "blur_var", "effective_res_frac", "glare_pct")


def reference():
    import numpy as np
    import onnxruntime as ort

    nb = json.load(open(os.path.join(PROJ, "current_work_done.ipynb"), encoding="utf8"))
    ns = {"__name__": "parity_app"}  # skips the cell's __main__ demo
    exec(compile("".join(nb["cells"][0]["source"]), "<pipeline>", "exec"), ns)
    cfg = dict(ns["CONFIG"], WEIGHTS_PATH=os.path.join(PROJ, "yoloseggg.pt"),
               ORI_WEIGHTS_PATH=os.path.join(PROJ, "orientation_classifier.pt"),
               STAGE1_WEIGHTS_PATH=os.path.join(PROJ, "stage_1.pt"))
    sess = ort.InferenceSession(os.path.join(HERE, "models", "glare_512_fp32.onnx"), providers=["CPUExecutionProvider"])
    cv2 = ns["cv2"]

    def predict_glare_mask(rectified_bgr, config):  # the notebook's function with the ONNX export as the model
        img_rgb = cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]
        size = config["GLARE_MODEL_IMG_SIZE"]
        s = size / max(h, w)
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        canvas = np.zeros((size, size, 3), np.uint8)
        top, left = (size - nh) // 2, (size - nw) // 2
        canvas[top:top + nh, left:left + nw] = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = (canvas.astype(np.float32) / 255.0 - ns["IMAGENET_MEAN"]) / ns["IMAGENET_STD"]
        probs = sess.run(None, {sess.get_inputs()[0].name: np.transpose(x, (2, 0, 1))[None].astype(np.float32)})[0][0]
        return cv2.resize(probs[top:top + nh, left:left + nw], (w, h), interpolation=cv2.INTER_LINEAR)

    ns["predict_glare_mask"] = predict_glare_mask
    out = []
    for f in sorted(os.listdir(IMAGES)):
        if not f.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        r, _, _, _ = ns["run_pipeline"](os.path.join(IMAGES, f), cfg)
        s0 = r["stage0"]
        out.append({"image": f, "code": s0["code"], "card_class": s0["card_class"], "corners": s0["corners"],
                    "corners_source": s0["corners_source"], "final_status": r["final_status"],
                    "metrics": json.loads(json.dumps(s0["metrics"], default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))),
                    "completeness": r["completeness"] and {"status": r["completeness"]["status"], "code": r["completeness"]["code"],
                                                         "missing": r["completeness"]["missing_classes"]},
                    "detections": [{k: d[k] for k in ("class_name", "confidence", "bbox")} for d in r["stage1_detections"]]})
        print(f"{f}: {s0['code']} -> {r['final_status']}")
    json.dump(out, open(REF, "w"), indent=1)
    print(f"-> {REF}")


def find_adb():
    for c in (os.environ.get("ADB"), os.path.join(os.environ.get("LOCALAPPDATA", ""), "Android", "Sdk", "platform-tools", "adb.exe")):
        if c and os.path.isfile(c):
            return c
    return "adb"


def device(images=IMAGES, out=DEV, mode=None, photo_fill=False):
    """Runs the app's eval mode on every photo in `images` (also used by d5_cases.py / d5_testsplit.py);
    mode="capture" treats each image as the flat card crop (orientation, Stage 1, completeness only);
    photo_fill=True uses the gallery photo check's size gate (PHOTO_FILL_MIN) instead of the notebook's."""
    adb = find_adb()

    def sh(cmd):
        return subprocess.run([adb, "shell", cmd], capture_output=True, text=True).stdout.replace("\r", "")

    if subprocess.run([adb, "get-state"], capture_output=True, text=True).stdout.strip() != "device":
        sys.exit("no authorised device: enable USB debugging and check 'adb devices'")
    if PKG not in sh(f"pm list packages {PKG}"):
        sys.exit("the app isn't installed: build CNIC-Edge-App/ and adb install -r app/build/outputs/apk/debug/app-debug.apk")
    model = sh("getprop ro.product.model").strip()
    # A folder adb creates belongs to the shell user, and on newer Android (seen on 16) the app can't list or write
    # it (EACCES on results.json); open it to the app for the run. It is deleted again in the finally below.
    sh(f"am force-stop {PKG}; rm -rf {REMOTE}; mkdir -p {REMOTE}; chmod 777 {REMOTE}")
    # eval runs inside the activity: with the screen off Android freezes the app and the run stalls
    sh("input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard")
    if "mWakefulness=Awake" not in sh("dumpsys power"):
        sys.exit("the phone's screen is off: unlock it and run again")
    try:
        files = [f for f in sorted(os.listdir(images)) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        for f in files:
            subprocess.run([adb, "push", os.path.join(images, f), f"{REMOTE}/{f}"], capture_output=True, check=True)
        sh(f"am start -n {PKG}/.MainActivity --ez eval true" + (f" --es eval_mode {mode}" if mode else "")
           + (" --es eval_fill photo" if photo_fill else ""))
        for _ in range(60 + 15 * len(files)):  # model load + ~1 s per photo (a 12 MP photo reaching every gate: several s)
            if "results.json" in sh(f"ls {REMOTE}"):
                break
            time.sleep(1)
        else:
            sys.exit("timed out waiting for results.json; see adb logcat -s CNICEdge")
        time.sleep(1)  # let the write finish
        res = json.loads(subprocess.run([adb, "exec-out", f"cat {REMOTE}/results.json"], capture_output=True).stdout)
    finally:
        sh(f"am force-stop {PKG}; rm -rf {REMOTE}")  # ID photos: never leave them on the phone
    json.dump({"device": model, "results": res}, open(out, "w"), indent=1)
    return model, res


def compare(model, dev):
    ref = {r["image"]: r for r in json.load(open(REF))}
    rows = []
    print(f"\n{model}: app (LiteRT FP16, forced FP16 maths) vs notebook (.pt / glare ONNX FP32)")
    print(f"{'image':<44}{'notebook':<14}{'app':<14}{'final nb/app':<14}{'corner px':>10}  metric changes")
    for d in dev:
        r = ref.get(d["image"])
        if r is None:
            continue
        diffs = {}
        for k in METRICS:
            a, b = r["metrics"].get(k), d["metrics"].get(k)
            if a is not None and b is not None:
                diffs[k] = round(b - a, 4)
        if r["metrics"].get("orientation") and d["metrics"].get("orientation"):
            ro, do = r["metrics"]["orientation"], d["metrics"]["orientation"]
            diffs["orientation"] = f"{ro['angle']}->{do['angle']}" if ro["angle"] != do["angle"] else round(do["score"] - ro["score"], 4)
        corner = None
        if r["corners"] and d["corners"]:
            corner = max(abs(a - b) for p, q in zip(r["corners"], d["corners"]) for a, b in zip(p, q))
        rc, dc = r.get("completeness") or {}, d.get("completeness") or {}
        row = {"image": d["image"], "code": [r["code"], d["code"]], "final": [r["final_status"], d["final_status"]],
               "card_class": [r["card_class"], d["card_class"]], "max_corner_px": corner, "metric_diff": diffs,
               "missing": [rc.get("missing"), dc.get("missing")], "timings_ms": d.get("timings_ms"),
               "agree": r["code"] == d["code"] and r["final_status"] == d["final_status"] and rc.get("missing") == dc.get("missing")}
        rows.append(row)
        print(f"{d['image'][:43]:<44}{r['code']:<14}{d['code']:<14}{r['final_status'] + '/' + d['final_status']:<14}"
              f"{'' if corner is None else f'{corner:.1f}':>10}  " + " ".join(f"{k}={v}" for k, v in diffs.items()))
    agree = sum(r["agree"] for r in rows)
    print(f"\nsame gate verdict, final status and missing fields: {agree}/{len(rows)}")
    json.dump({"device": model, "agree": agree, "n": len(rows), "rows": rows}, open(os.path.join(HERE, f"parity_report_app_{model.replace(' ', '_')}.json"), "w"), indent=1)  # one file per phone


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", action="store_true", help="run the notebook pipeline (needs ultralytics/torch)")
    ap.add_argument("--compare-only", action="store_true", help="re-compare the saved device results")
    a = ap.parse_args()
    if a.reference:
        return reference()
    if not os.path.exists(REF):
        sys.exit(f"run --reference first (writes {REF})")
    if a.compare_only:
        d = json.load(open(DEV))
        return compare(d["device"], d["results"])
    compare(*device())


if __name__ == "__main__":
    main()
