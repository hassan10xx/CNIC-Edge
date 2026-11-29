"""D5 / FR4: curated failure cases, one per gate code, through the app's real pipeline (eval mode) on the phone.

  python conversion/d5_cases.py base Testing_samples/copy1.jpeg   # Windows: app finds the base photo's card corners
  python conversion/d5_cases.py make                              # WSL ~/cnic_tf (needs opencv): synthetic cases
  python conversion/d5_cases.py run                               # Windows: phone eval -> conversion/d5_cases_report.json

`make` cuts the card out of the base photo and composites it onto a plain background (1600 x 1200 like the camera
frame, mild sensor noise, JPEG) with a chosen size, position, angle, perspective or degradation, so each case trips one
gate on purpose. Real photos go in failure_cases/real/ as <EXPECTED_CODE>__<anything>.jpg (e.g. GLARE__lamp.jpg).
Synthetic cases run with the notebook's thresholds (fill >= 0.35, glare <= 8 %); real photos with the gallery photo
check's (fill >= 0.12, glare <= 8 %), as when a user picks them from the gallery.
failure_cases/ holds CNIC-derived images: keep it local, never commit or upload it.
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
CASES = os.path.join(PROJ, "failure_cases")
SYN = os.path.join(CASES, "synthetic")
REAL = os.path.join(CASES, "real")
BASE = os.path.join(CASES, "base.json")
REPORT = os.path.join(HERE, "d5_cases_report.json")
ASPECT = 1.586
KEYS = ("fill_ratio_guide", "tilt_deg", "luma", "occlusion_pct", "blur_var", "native_shape", "glare_pct", "effective_res_frac")


def base(photo):
    import tempfile
    sys.path.insert(0, HERE)
    from parity_app import device
    with tempfile.TemporaryDirectory(dir=PROJ) as d:  # D:, never C:
        shutil.copy(photo, d)
        model, res = device(images=d, out=os.path.join(d, "dev.json"))
    r = res[0]
    if r["code"] != "PASS":
        sys.exit(f"base photo must pass Stage 0, got {r['code']}")
    os.makedirs(CASES, exist_ok=True)
    json.dump({"photo": os.path.relpath(photo, PROJ).replace("\\", "/"), "corners_work": r["corners"], "card_class": r["card_class"]}, open(BASE, "w"), indent=1)
    print(f"{photo}: {r['card_class']} PASS, corners -> {BASE}")


def make():
    import cv2
    import numpy as np

    b = json.load(open(BASE))
    img = cv2.imread(os.path.join(PROJ, b["photo"]))
    scale = max(img.shape[:2]) / 960 if max(img.shape[:2]) > 960 else 1.0  # Frame(): work image = long edge 960
    quad = np.float32(b["corners_work"]) * scale
    cw = int(max(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[3])))
    card = cv2.warpPerspective(img, cv2.getPerspectiveTransform(quad, np.float32([[0, 0], [cw, 0], [cw, cw / ASPECT], [0, cw / ASPECT]])),
                               (cw, int(cw / ASPECT)))
    rng = np.random.default_rng(0)

    def background(W, H):
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        lum = 95 + 40 * xx / W + 20 * yy / H  # soft light fall-off across a grey desk
        bg = np.dstack([lum * 1.05, lum, lum * 0.92]) + rng.normal(0, 4, (H, W, 3))
        return cv2.GaussianBlur(bg, (0, 0), 1.2)

    def rect(W, H, wf, cxf=0.5, cyf=0.5, deg=0.0):
        w, h = wf * W, wf * W / ASPECT
        a = np.deg2rad(deg)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        pts = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]]) @ R.T
        return np.float32(pts + [cxf * W, cyf * H])

    def place(dst, W=1600, H=1200, bg=None):
        bg = background(W, H) if bg is None else bg
        M = cv2.getPerspectiveTransform(np.float32([[0, 0], [card.shape[1], 0], [card.shape[1], card.shape[0]], [0, card.shape[0]]]), dst)
        warped = cv2.warpPerspective(card.astype(np.float32), M, (W, H))
        alpha = cv2.warpPerspective(np.ones(card.shape[:2], np.float32), M, (W, H))[..., None]
        return bg * (1 - alpha) + warped * alpha

    def finish(f):  # sensor noise, then 8-bit
        return np.clip(f + rng.normal(0, 2, f.shape), 0, 255).astype(np.uint8)

    def unsharp(u8, amount=1.0, sigma=2.0):
        blur = cv2.GaussianBlur(u8, (0, 0), sigma)
        return cv2.addWeighted(u8, 1 + amount, blur, -amount, 0)

    ctrl_q = rect(1600, 1200, 0.70, deg=2)
    control = place(ctrl_q)
    # keystone: right edge 34.5 % shorter. TILTED needs a side ratio > 0.30 while top/bottom stay within the sanity
    # gate's 12 deg (else NO_CARD): a window of about 0.30-0.33 for a card; the corner fit reads ~0.03 low
    x0, y0, w = 240.0, 247.0, 1120.0
    h = w / ASPECT
    keystone = np.float32([[x0, y0], [x0 + w, y0 + 0.1725 * h], [x0 + w, y0 + 0.8275 * h], [x0, y0 + h]])

    thumb = control.copy()  # a thumb over the bottom edge, ~20 % of the card
    (tl, tr, br, bl) = ctrl_q
    c = bl + 0.3 * (br - bl)
    cv2.ellipse(thumb, (int(c[0]), int(c[1])), (int(0.26 * 1120), int(0.50 * 1120 / ASPECT)), 2, 0, 360, (110, 145, 200), -1)
    finger = control.copy()  # a fingertip lying inside the card, ~15 % of it
    m = tl + 0.62 * (tr - tl) + 0.45 * (bl - tl)
    cv2.ellipse(finger, (int(m[0]), int(m[1])), (int(0.22 * 1120), int(0.27 * 1120 / ASPECT)), 30, 0, 360, (100, 135, 190), -1)

    glare = control.copy()
    yy, xx = np.mgrid[0:1200, 0:1600].astype(np.float32)
    g = np.exp(-(((xx - 1000) ** 2 + (yy - 560) ** 2) / (2 * 160.0 ** 2)))  # specular hot spot on the right half
    glare = glare + (255 - glare) * np.clip(1.6 * g, 0, 1)[..., None]

    def resized(f, W, H, interp=cv2.INTER_AREA):
        return cv2.resize(finish(f), (W, H), interpolation=interp)

    cases = {
        "PASS__control": finish(control),
        "NO_CARD__empty_desk": finish(background(1600, 1200)),
        "CUT_OFF__card_past_right_edge": finish(place(rect(1600, 1200, 0.70, cxf=0.80))),
        "TOO_FAR__card_35pct_width": finish(place(rect(1600, 1200, 0.35))),
        "TOO_CLOSE__card_96pct_width": finish(place(rect(1586, 1000, 0.960), 1586, 1000)),  # fill window 0.92-0.94 only
        "TILTED__rotated_16deg": finish(place(rect(1600, 1200, 0.60, deg=16))),
        "TILTED__rotated_20deg": finish(place(rect(1600, 1200, 0.60, deg=20))),
        "TILTED__rotated_25deg": finish(place(rect(1600, 1200, 0.60, deg=25))),
        "TILTED__keystone_32pct": finish(place(keystone)),
        "NOT_CENTERED__left_of_wide_frame": finish(place(rect(2400, 1200, 0.55, cxf=0.293), 2400, 1200)),
        "DARK__exposure_30pct": finish(control * 0.30),
        "BRIGHT__washed_out": finish(255 - (255 - control) * 0.12),
        "OCCLUDED__thumb_20pct": finish(thumb),
        "OCCLUDED__fingertip_inside_15pct": finish(finger),
        "BLUR__gaussian_sigma4": finish(cv2.GaussianBlur(control, (0, 0), 4)),
        "LOW_RES__card_308px": resized(control, 440, 330),
        "UPSCALED__4x_bicubic": cv2.resize(resized(control, 400, 300), (1600, 1200), interpolation=cv2.INTER_CUBIC),
        "UPSCALED__2x_bicubic_sharpened": unsharp(cv2.resize(resized(control, 800, 600), (1600, 1200), interpolation=cv2.INTER_CUBIC)),
        "GLARE__hot_spot": finish(glare),
    }
    os.makedirs(SYN, exist_ok=True)
    for f in os.listdir(SYN):
        os.remove(os.path.join(SYN, f))
    for name, im in cases.items():
        cv2.imwrite(os.path.join(SYN, name + ".jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"{len(cases)} synthetic cases from {os.path.basename(b['photo'])} -> {SYN}")


def run():
    sys.path.insert(0, HERE)
    from parity_app import device
    rows, model = [], None
    for kind, d in (("synthetic", SYN), ("real", REAL)):
        if not os.path.isdir(d) or not os.listdir(d):
            continue
        # real photos: exactly what the app does with a gallery photo (size gate PHOTO_FILL_MIN); synthetic cases were
        # built around the notebook's 0.35 (TOO_FAR, NOT_CENTERED), so they keep it
        model, res = device(images=d, out=os.path.join(CASES, f"device_{kind}.json"), photo_fill=kind == "real")
        for r in res:
            expected = r["image"].split("__")[0]
            rows.append({"case": r["image"], "kind": kind, "expected": expected, "got": r["code"], "ok": r["code"] == expected,
                         "final": r["final_status"], "card_class": r["card_class"],
                         "metrics": {k: r["metrics"].get(k) for k in KEYS if r["metrics"].get(k) is not None}})
    print(f"\n{model}: FR4 failure cases (eval mode; synthetic: notebook thresholds, real: gallery photo check)")
    for r in rows:
        m = " ".join(f"{k}={round(v, 3) if isinstance(v, float) else v}" for k, v in r["metrics"].items())
        print(f"{'ok ' if r['ok'] else 'XX '} {r['kind']:<9} {r['case'][:44]:<45} expected {r['expected']:<13} got {r['got']:<13} {m}")
    print(f"\n{sum(r['ok'] for r in rows)}/{len(rows)} cases gave the expected code")
    json.dump({"device": model, "n": len(rows), "ok": sum(r["ok"] for r in rows), "rows": rows}, open(REPORT, "w"), indent=1)
    print(f"-> {REPORT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "base" and len(sys.argv) == 3:
        base(sys.argv[2])
    elif cmd == "make":
        make()
    elif cmd == "run":
        run()
    else:
        sys.exit(__doc__)
