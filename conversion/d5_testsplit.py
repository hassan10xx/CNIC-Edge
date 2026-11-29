"""D5 integration tests on the dataset test splits, through the app's real pipeline (eval mode) on the phone.

  python conversion/d5_testsplit.py prep   # WSL ~/cnic_tf (needs opencv): ground truth + derived inputs -> tmp/d5/
  python conversion/d5_testsplit.py run    # Windows: phone eval (3 runs) -> conversion/d5_testsplit_report.json
  python conversion/d5_testsplit.py reference     # WSL, no phone: the notebook's capture phase on the FR3/FR6 crops
  python conversion/d5_testsplit.py run --saved   # score saved results (app's where present, else the PC reference's)

  FR1  Stage 0 test split (data3_doc_segm, 103 photos, 4 classes): card type + face vs the label, back -> BACK_FACE
  FR2  same photos: app corners vs the corners of the ground-truth mask polygon (px and % of the card diagonal)
  FR3  derived orientation set (proposal 5.1): each ground-truth card crop at 0/90/180/270 deg (412 crops),
       capture-phase eval mode -> top-1 accuracy + confusion matrix
  FR6  completeness gate (13 smart / 9 legacy fields): on the upright front crops above (all genuine, expected PASS)
       and on the Stage 1 test split (cnic-labeling, 45 images; expected verdict from its field labels)
Both Roboflow exports are 640 x 640 stretched (their pre-processing): full-pipeline gate verdicts after Stage 0 are
reported but are not comparable with real camera frames. Ground-truth crops assume the photo shows the card upright
(the proposal's own assumption for the derived set); portrait-shaped crops (a sideways card) are left out and counted.
tmp/d5/ holds CNIC images from the datasets: local only, deleted after the run.
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
S0 = os.path.join(PROJ, "datasets", "data3_doc_segm", "test")
S1 = os.path.join(PROJ, "datasets", "cnic-labeling", "test")
OUT = os.path.join(PROJ, "tmp", "d5")
GT = os.path.join(OUT, "gt.json")
REPORT = os.path.join(HERE, "d5_testsplit_report.json")
S0_NAMES = ["back_smart", "front_smart", "legacy_back", "legacy_front"]  # datasets/data3_doc_segm/data.yaml
S1_NAMES = ["CNIC-HHMI", "bdate", "country", "edate", "fname", "gender", "id", "idate", "nadra_logo", "name", "pak_logo", "picture", "signature"]
TYPE = {"front_smart": "smart", "legacy_front": "legacy", "back_smart": "back", "legacy_back": "back"}
REQUIRED = {  # Config.STAGE1_REQUIRED_CLASSES
    "smart": set(S1_NAMES),
    "legacy": {"CNIC-HHMI", "bdate", "fname", "gender", "id", "nadra_logo", "name", "picture", "signature"},
}
SMART_ONLY = {"country", "edate", "idate", "pak_logo"}
ROTATE = {90: "ROTATE_90_CLOCKWISE", 180: "ROTATE_180", 270: "ROTATE_90_COUNTERCLOCKWISE"}  # the card turned clockwise


def order(pts):  # Gates.orderCorners: tl, tr, br, bl by x+y and y-x extremes
    s = [p[0] + p[1] for p in pts]
    d = [p[1] - p[0] for p in pts]
    return [pts[s.index(min(s))], pts[d.index(min(d))], pts[s.index(max(s))], pts[d.index(max(d))]]


def prep():
    import cv2
    import numpy as np

    def quad(poly):  # 4 corners of a ground-truth polygon: hull -> approxPolyDP, minAreaRect as fallback
        hull = cv2.convexHull(np.float32(poly))
        peri = cv2.arcLength(hull, True)
        for eps in np.arange(0.02, 0.101, 0.005):
            a = cv2.approxPolyDP(hull, eps * peri, True)
            if len(a) == 4:
                return order(a.reshape(4, 2).tolist())
        return order(cv2.boxPoints(cv2.minAreaRect(hull)).tolist())

    shutil.rmtree(OUT, ignore_errors=True)
    for d in ("orient", "fields"):
        os.makedirs(os.path.join(OUT, d))
    gt = {"stage0": {}, "fields": {}, "orient_skipped_portrait": [], "multi_instance": []}
    for f in sorted(os.listdir(os.path.join(S0, "images"))):
        stem = os.path.splitext(f)[0]
        img = cv2.imread(os.path.join(S0, "images", f))
        h, w = img.shape[:2]
        inst = []
        for line in open(os.path.join(S0, "labels", stem + ".txt")):
            v = line.split()
            if len(v) >= 7:
                poly = (np.float32(v[1:]).reshape(-1, 2) * [w, h]).tolist()
                inst.append((cv2.contourArea(np.float32(poly)), int(v[0]), poly))
        if not inst:
            continue
        if len(inst) > 1:
            gt["multi_instance"].append(f)
        _, cls, poly = max(inst)
        q = quad(poly)
        name = S0_NAMES[cls]
        gt["stage0"][f] = {"class": name, "corners": q, "diag": float(np.hypot(*(np.float32(q[2]) - q[0])))}
        tl, tr, br, bl = (np.float32(p) for p in q)
        cw, ch = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))), int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
        if ch > cw:  # a sideways card in the photo: its upright direction is unknown
            gt["orient_skipped_portrait"].append(f)
            continue
        crop = cv2.warpPerspective(img, cv2.getPerspectiveTransform(np.float32(q), np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]])), (cw, ch))
        for angle in (0, 90, 180, 270):
            out = crop if angle == 0 else cv2.rotate(crop, getattr(cv2, ROTATE[angle]))
            cv2.imwrite(os.path.join(OUT, "orient", f"{TYPE[name]}__{stem}__rot{angle:03d}.png"), out)
    for f in sorted(os.listdir(os.path.join(S1, "images"))):
        stem = os.path.splitext(f)[0]
        present = {S1_NAMES[int(line.split()[0])] for line in open(os.path.join(S1, "labels", stem + ".txt")) if line.strip()}
        typ = "smart" if present & SMART_ONLY else "legacy"
        gt["fields"][f"{typ}__{f}"] = {"type": typ, "present": sorted(present), "expected": "PASS" if REQUIRED[typ] <= present else "NON_CNIC"}
        shutil.copy(os.path.join(S1, "images", f), os.path.join(OUT, "fields", f"{typ}__{f}"))
    json.dump(gt, open(GT, "w"), indent=1)
    n_or = len(os.listdir(os.path.join(OUT, "orient")))
    print(f"stage0 {len(gt['stage0'])} photos ({len(gt['multi_instance'])} with >1 card), orientation crops {n_or} "
          f"({len(gt['orient_skipped_portrait'])} portrait photos left out), fields {len(gt['fields'])} -> {OUT}")


def reference():
    """FR3 / FR6 without a phone: the notebook's own capture phase (finalize_capture -> run_stage1_detection ->
    verify_field_completeness, .pt models) on the same crops, saved in the app's capture-mode result format."""
    nb = json.load(open(os.path.join(PROJ, "current_work_done.ipynb"), encoding="utf8"))
    ns = {"__name__": "d5_testsplit"}  # skips the cell's __main__ demo
    exec(compile("".join(nb["cells"][0]["source"]), "<pipeline>", "exec"), ns)
    cfg = dict(ns["CONFIG"], WEIGHTS_PATH=os.path.join(PROJ, "yoloseggg.pt"),
               ORI_WEIGHTS_PATH=os.path.join(PROJ, "orientation_classifier.pt"), STAGE1_WEIGHTS_PATH=os.path.join(PROJ, "stage_1.pt"))
    for name in ("orient", "fields"):
        out = []
        for f in sorted(os.listdir(os.path.join(OUT, name))):
            metrics = {}
            final = ns["finalize_capture"](ns["cv2"].imread(os.path.join(OUT, name, f)), metrics, cfg)
            _, best = ns["run_stage1_detection"](final, cfg)
            typ = f.split("__")[0] if f.split("__")[0] in REQUIRED else None
            c = ns["verify_field_completeness"](best, typ, cfg)
            o = metrics["orientation"]
            out.append({"image": f, "card_type": typ, "orientation": {"angle": int(o["angle"]), "score": float(o["score"])},
                        "completeness": {"status": c["status"], "code": c["code"], "missing": list(c["missing_classes"])}})
        json.dump({"device": "PC: notebook reference pipeline (.pt models)", "results": out}, open(os.path.join(OUT, f"ref_{name}.json"), "w"), indent=1)
        print(f"{name}: {len(out)} crops -> ref_{name}.json")


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else None


def run(saved=False):
    """saved=True: no phone; score the results already saved in tmp/d5 (the app's dev_*.json, else the PC reference's ref_*.json)."""
    import math
    sys.path.insert(0, HERE)
    from parity_app import device
    gt = json.load(open(GT))
    source = {}

    def get(name, images, mode=None):
        if not saved:
            m, res = device(images=images, out=os.path.join(OUT, f"dev_{name}.json"), mode=mode)
            source[name] = f"app on {m}"
            return res
        for prefix in ("dev", "ref"):
            p = os.path.join(OUT, f"{prefix}_{name}.json")
            if os.path.exists(p):
                d = json.load(open(p))
                source[name] = d["device"] if prefix == "ref" else f"app on {d['device']}"
                return d["results"]
        return []

    full = get("full", os.path.join(S0, "images"))
    orient = get("orient", os.path.join(OUT, "orient"), "capture")
    fields = get("fields", os.path.join(OUT, "fields"), "capture")
    rep = {"source": source}

    # FR1 + FR2 + end-to-end on the Stage 0 test split
    fr1 = {"n": 0, "detected": 0, "class_ok": 0, "back_n": 0, "back_to_BACK_FACE": 0, "codes": {}, "confusion": {}, "errors": []}
    corner_px, corner_rel, e2e = [], [], {}
    for r in full:
        g = gt["stage0"].get(r["image"])
        if g is None:
            continue
        fr1["n"] += 1
        fr1["codes"][r["code"]] = fr1["codes"].get(r["code"], 0) + 1
        got = r["card_class"]  # set whenever Stage 0 found a card, also if the quad then failed the sanity gate (NO_CARD)
        if got:
            fr1["detected"] += 1
        key = f"{g['class']} -> {got or 'none'}"
        fr1["confusion"][key] = fr1["confusion"].get(key, 0) + 1
        if got == g["class"]:
            fr1["class_ok"] += 1
        elif got:
            fr1["errors"].append({"image": r["image"], "gt": g["class"], "app": got, "code": r["code"]})
        if TYPE[g["class"]] == "back":
            fr1["back_n"] += 1
            fr1["back_to_BACK_FACE"] += r["code"] == "BACK_FACE"
        else:
            e2e[r["final_status"] + "/" + r["code"]] = e2e.get(r["final_status"] + "/" + r["code"], 0) + 1
        if r["corners"]:
            d = [math.dist(a, b) for a, b in zip(r["corners"], g["corners"])]
            corner_px.append(max(d))
            corner_rel.append(max(d) / g["diag"])
    fr1["accuracy_of_detected"] = round(fr1["class_ok"] / max(1, fr1["detected"]), 4)
    fr1["accuracy_all"] = round(fr1["class_ok"] / max(1, fr1["n"]), 4)
    rep["FR1"] = fr1
    rep["FR2"] = {"n": len(corner_px), "worst_corner_px": {"median": pct(corner_px, 0.5), "p90": pct(corner_px, 0.9), "max": max(corner_px)},
                  "worst_corner_pct_of_diagonal": {"median": pct(corner_rel, 0.5), "p90": pct(corner_rel, 0.9), "max": max(corner_rel)},
                  "within_2pct_of_diagonal": sum(x <= 0.02 for x in corner_rel), "within_5pct": sum(x <= 0.05 for x in corner_rel)}
    rep["end_to_end_fronts"] = e2e

    # FR3 orientation + FR6 on the upright ground-truth front crops
    angles = (0, 90, 180, 270)
    conf = {a: {b: 0 for b in angles} for a in angles}
    fr6a = {"n": 0, "PASS": 0, "missing": {}}
    for r in orient:
        true = int(r["image"].rsplit("__rot", 1)[1][:3])
        conf[true][r["orientation"]["angle"]] += 1
        if true == 0 and r["card_type"] in REQUIRED:
            fr6a["n"] += 1
            fr6a["PASS"] += r["completeness"]["code"] == "PASS"
            for m in r["completeness"]["missing"]:
                fr6a["missing"][m] = fr6a["missing"].get(m, 0) + 1
    n_or = sum(map(sum, (c.values() for c in conf.values())))
    rep["FR3"] = {"n": n_or, "top1": round(sum(conf[a][a] for a in angles) / max(1, n_or), 4),
                  "confusion_true_to_predicted": {str(a): {str(b): conf[a][b] for b in angles} for a in angles},
                  "left_out_portrait": len(gt["orient_skipped_portrait"])}
    fr6a["frr"] = round(1 - fr6a["PASS"] / max(1, fr6a["n"]), 4)
    rep["FR6_stage0_fronts"] = fr6a

    # FR6 on the Stage 1 test split
    fr6b = {"n": 0, "agree": 0, "false_accept": 0, "false_reject": 0, "expected": {}, "app_missing": {}, "disagreements": []}
    for r in fields:
        g = gt["fields"][r["image"]]
        got = r["completeness"]["code"]
        fr6b["n"] += 1
        fr6b["expected"][g["expected"]] = fr6b["expected"].get(g["expected"], 0) + 1
        fr6b["agree"] += got == g["expected"]
        fr6b["false_accept"] += got == "PASS" and g["expected"] != "PASS"
        fr6b["false_reject"] += got != "PASS" and g["expected"] == "PASS"
        for m in r["completeness"]["missing"]:
            fr6b["app_missing"][m] = fr6b["app_missing"].get(m, 0) + 1
        if got != g["expected"]:
            fr6b["disagreements"].append({"image": r["image"], "expected": g["expected"], "app": got,
                                          "app_missing": r["completeness"]["missing"], "orientation": r["orientation"]})
    rep["FR6_stage1_split"] = fr6b
    json.dump(rep, open(REPORT, "w"), indent=1)
    print(json.dumps({k: (v if k != "FR6_stage1_split" else {x: y for x, y in v.items() if x != "disagreements"}) for k, v in rep.items()
                      if k != "FR1"} | {"FR1": {k: v for k, v in fr1.items() if k != "errors"}}, indent=1))
    print(f"-> {REPORT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "run":
        run(saved="--saved" in sys.argv)
    else:
        {"prep": prep, "reference": reference}.get(cmd, lambda: sys.exit(__doc__))()
