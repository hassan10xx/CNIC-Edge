"""Figures for the final report and the slides (no card image in any of them).

  python docs/make_figures.py        # needs matplotlib (WSL venv ~/cnic_tf) -> docs/figures/architecture.png, latency.png

architecture.png: the system as built (replaces the proposal-stage "architecture diagram.png"). 16:9, large type, so
it reads on a slide and still reads when the report shrinks it to two columns.
latency.png: per-model CPU latency on the reference phone (numbers: D4_benchmark_report.md section 2).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
for f in ("segoeui.ttf", "segoeuib.ttf", "seguisb.ttf"):  # Windows fonts when run from WSL; else matplotlib's default
    p = os.path.join("/mnt/c/Windows/Fonts", f)
    if os.path.exists(p):
        font_manager.fontManager.addfont(p)
        plt.rcParams["font.family"] = "Segoe UI"

INK, MUTED = "#1F2933", "#52606D"
GREEN, GREEN_FILL = "#1B5E20", "#DDF0E3"      # neural model
GREY, GREY_FILL = "#5B6B7B", "#EEF1F4"        # image maths, no model
AMBER, AMBER_FILL = "#B26A00", "#FFF1D6"      # capture decision
RED = "#B3261E"                               # early exit
PURPLE, PURPLE_FILL = "#6B5B95", "#F1EEF8"    # cloud, future work
KIND = {"model": (GREEN, GREEN_FILL), "plain": (GREY, GREY_FILL), "capture": (AMBER, AMBER_FILL),
        "done": (GREEN, GREEN), "cloud": (PURPLE, "#FFFFFF"), "build": ("#37474F", "#FFFFFF")}


def box(ax, x, y, w, h, title, lines, kind, title_size=16.5, sub_size=13.5):
    edge, fill = KIND[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.3", lw=2.2, ec=edge, fc=fill, zorder=3))
    colour, sub = ("#FFFFFF", "#E3F2E5") if kind == "done" else (INK, MUTED)
    top = y + h - (h - 2.6 - 2.25 * len(lines)) / 2 - 1.3
    ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=colour, zorder=4)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, top - 2.75 - 2.25 * i, line, ha="center", va="center", fontsize=sub_size, color=sub, zorder=4)


def arrow(ax, a, b, colour=INK, dashed=False, lw=2.4):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=22, lw=lw, color=colour, zorder=2,
                                 linestyle=(0, (4, 3)) if dashed else "-", shrinkA=0, shrinkB=0))


def architecture():
    fig = plt.figure(figsize=(16, 9), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])  # 160 x 90 units = 16 x 9 in: 1 unit = 0.1 in
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 90)
    ax.axis("off")
    W, H, PITCH, X0 = 18.4, 12.5, 20.4, 3.8
    col = lambda i: X0 + PITCH * i  # noqa: E731
    mid = lambda i: col(i) + W / 2  # noqa: E731

    # panels
    ax.add_patch(FancyBboxPatch((2, 19), 125, 69, boxstyle="round,pad=0,rounding_size=2", lw=2, ec="#8FA3B8", fc="#F7F9FB",
                                linestyle=(0, (6, 4)), zorder=1))
    ax.add_patch(FancyBboxPatch((130, 19), 28, 69, boxstyle="round,pad=0,rounding_size=2", lw=2, ec=PURPLE, fc=PURPLE_FILL,
                                linestyle=(0, (6, 4)), zorder=1))
    ax.text(4.6, 84.9, "ON THE PHONE", fontsize=17, fontweight="bold", color=INK, va="center")
    ax.text(23.6, 84.9, "Android, CPU only  ·  LiteRT 2.3.0 + XNNPACK  ·  four FP16 models, 22.5 MB  ·  no network",
            fontsize=14, color=MUTED, va="center")
    ax.text(144, 84.9, "CLOUD", fontsize=17, fontweight="bold", color=PURPLE, ha="center", va="center")
    ax.text(144, 81.6, "future work", fontsize=14, color=PURPLE, ha="center", va="center")

    # row 1: live guidance
    y1 = 64.5
    ax.text(4.6, 80.3, "LIVE GUIDANCE", fontsize=15, fontweight="bold", color=GREEN, va="center")
    ax.text(21.8, 80.3, "every camera frame  ·  about 134 ms per frame while no card is in view", fontsize=14, color=MUTED, va="center")
    row1 = [("Camera frame", ["CameraX", "resized to 960 px"], "plain"),
            ("Card detector", ["YOLO26n-seg, 640", "4 card classes"], "model"),
            ("Geometry gates", ["edges, tilt, size,", "centre · no model"], "plain"),
            ("Quality gates", ["light, blur,", "detail · no model"], "plain"),
            ("Glare check", ["SegFormer-B0, 512", "limit 8 % of card"], "model"),
            ("Hold steady", ["2 good frames", "in a row"], "capture")]
    for i, (t, lines, kind) in enumerate(row1):
        box(ax, col(i), y1, W, H, t, lines, kind)
        if i:
            arrow(ax, (col(i) - (PITCH - W), y1 + H / 2), (col(i), y1 + H / 2))
    exits = {1: ["NO_CARD", "BACK_FACE"], 2: ["CUT_OFF · TILTED", "TOO_FAR · TOO_CLOSE", "NOT_CENTERED"],
             3: ["DARK · BRIGHT", "BLUR · LOW_RES"], 4: ["GLARE"]}
    for i, codes in exits.items():
        arrow(ax, (mid(i), y1), (mid(i), y1 - 4.4), RED, dashed=True)
        for k, c in enumerate(codes):
            ax.text(mid(i), y1 - 6.0 - 2.15 * k, c, ha="center", va="center", fontsize=12.5, color=RED, fontweight="bold")

    # captured frame: hold steady -> row 2 (lane under the exit codes)
    lane, y2 = 50.2, 29.5
    ax.plot([mid(5), mid(5), mid(0)], [y1, lane, lane], color=INK, lw=2.4, zorder=2, solid_capstyle="round")
    arrow(ax, (mid(0), lane), (mid(0), y2 + H))
    ax.text(mid(5) + 1.2, 58.6, "captured", fontsize=12.5, color=INK, style="italic", va="center")
    ax.text(mid(5) + 1.2, 56.5, "frame", fontsize=12.5, color=INK, style="italic", va="center")

    # row 2: final check
    ax.text(16.4, 46.0, "FINAL CHECK", fontsize=15, fontweight="bold", color=GREEN, va="center")
    ax.text(31.0, 46.0, "once, on the captured frame  ·  about 250 ms", fontsize=14, color=MUTED, va="center")
    row2 = [("Fix rotation", ["YOLO11n-cls, 224", "0 / 90 / 180 / 270°"], "model"),
            ("Flatten card", ["900 × 570 crop", "CLAHE · no model"], "plain"),
            ("Field detector", ["YOLO11n, 640", "13 field classes"], "model"),
            ("Completeness", ["smart: 13 fields", "legacy: 9 fields"], "plain"),
            ("Card verified", ["clean card image", "kept on the phone"], "done")]
    for i, (t, lines, kind) in enumerate(row2):
        box(ax, col(i), y2, W, H, t, lines, kind)
        if i:
            arrow(ax, (col(i) - (PITCH - W), y2 + H / 2), (col(i), y2 + H / 2))
    arrow(ax, (mid(3), y2), (mid(3), y2 - 3.6), RED, dashed=True)
    ax.text(mid(3), y2 - 5.0, "NON_CNIC", ha="center", va="center", fontsize=12.5, color=RED, fontweight="bold")
    ax.text(mid(3), y2 - 7.1, "missing fields listed", ha="center", va="center", fontsize=12.5, color=RED)

    # cloud hand-off (not built)
    box(ax, 132.5, y2, 23, H, "NADRA Verisys", ["identity database", "check · not built"], "cloud")
    arrow(ax, (col(4) + W, y2 + H / 2), (132.5, y2 + H / 2), PURPLE, dashed=True)
    ax.text(mid(5) + 0.6, y2 + H / 2 + 4.4, "only this one image", ha="center", va="center", fontsize=12.5, color=PURPLE, style="italic")
    ax.text(mid(5) + 0.6, y2 + H / 2 + 2.3, "would be uploaded", ha="center", va="center", fontsize=12.5, color=PURPLE, style="italic")

    # legend
    lx, ly = 4.6, 21.9
    for fill, edge, label, dx in ((GREEN_FILL, GREEN, "neural model", 0), (GREY_FILL, GREY, "no model", 17.5)):
        ax.add_patch(Rectangle((lx + dx, ly - 0.9), 2.4, 1.8, fc=fill, ec=edge, lw=1.6, zorder=3))
        ax.text(lx + dx + 3.3, ly, label, fontsize=12.5, color=MUTED, va="center")
    ax.plot([lx + 30.6, lx + 34.6], [ly, ly], color=RED, lw=2.2, linestyle=(0, (4, 3)))
    ax.text(lx + 35.6, ly, "early exit with a message", fontsize=12.5, color=MUTED, va="center")

    # build-time band
    ax.add_patch(FancyBboxPatch((2, 2), 156, 14, boxstyle="round,pad=0,rounding_size=2", lw=2, ec="#8FA3B8", fc="#F3F5F7", zorder=1))
    ax.text(4.6, 10.7, "BUILD TIME", fontsize=17, fontweight="bold", color=INK, va="center")
    ax.text(4.6, 7.4, "once, on a PC", fontsize=14, color=MUTED, va="center")
    steps = [("Train", "PyTorch, T4 GPU"), ("Export", "ONNX → LiteRT"), ("Cast to FP16", "43.3 → 22.5 MB"),
             ("Parity check", "PC + phone vs PyTorch"), ("Bundle in APK", "no download at run time")]
    bw, gap, bx = 23.4, 3.0, 27.0
    for i, (t, sub) in enumerate(steps):
        x = bx + (bw + gap) * i
        box(ax, x, 4, bw, 10, t, [sub], "build", title_size=16.5, sub_size=13)
        if i:
            arrow(ax, (x - gap, 9), (x, 9))
    fig.savefig(os.path.join(OUT, "architecture.png"), dpi=200, facecolor="white")
    plt.close(fig)


def latency():
    stages = ["Glare\nSegFormer-B0", "Card detector\nYOLO26n-seg", "Field detector\nYOLO11n", "Rotation\nYOLO11n-cls"]
    series = [("LiteRT, FP16 maths (shipped)", [213, 79, 59, 4.2], GREEN),
              ("LiteRT, FP32 maths", [477, 136, 102, 5.8], "#7C9CBF"),
              ("ONNX Runtime, best setting", [534, 225, 160, 14.3], "#B8C2CC")]
    fig, ax = plt.subplots(figsize=(7, 4.4), dpi=200)
    h = 0.26
    for k, (label, vals, colour) in enumerate(series):
        ys = [i + (k - 1) * h for i in range(len(stages))]
        ax.barh(ys, vals, height=h * 0.92, color=colour, label=label)
        for y, v in zip(ys, vals):
            ax.text(v + 6, y, f"{v:g}", va="center", fontsize=12, color=INK)
    ax.set_yticks(range(len(stages)), stages, fontsize=13)
    ax.invert_yaxis()
    ax.set_xlim(0, 600)
    ax.set_xlabel("Median time per run on the reference phone (ms)", fontsize=12.5)
    ax.tick_params(axis="x", labelsize=12)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=12, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "latency.png"), dpi=200, facecolor="white")
    plt.close(fig)


def screens():
    """Four app screens side by side. The two result screens show real documents with the personal details blurred
    (docs/screenshots/*_blurred.png, made by docs/blur_screenshots.py; the unblurred originals stay local)."""
    shots = [("home_light.png", "(a) Home"), ("camera.png", "(b) Camera with guide frame"),
             ("verified_blurred.png", "(c) Card verified"), ("not_verified_blurred.png", "(d) Not a CNIC: rejected")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 8.4), dpi=200)
    for ax, (f, label) in zip(axes, shots):
        ax.imshow(plt.imread(os.path.join(HERE, "screenshots", f)))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#8FA3B8")
            sp.set_linewidth(1.5)
        ax.set_xlabel(label, fontsize=17, labelpad=10)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(os.path.join(OUT, "screens.png"), dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    architecture()
    latency()
    screens()
    print("->", OUT)
