"""Final presentation (15 slides) as native, editable PowerPoint shapes, in the visual language of the proposal deck.

  python docs/build_slides.py        # -> Final_Presentation.pptx (project root)

The package is a copy of Proposal_presentations.pptx with its slides replaced: that keeps the deck's theme and its
embedded fonts (Instrument Sans, IBM Plex Mono), so the two decks match. Everything is drawn on a 1280 x 720 px grid
(1 px = 9525 EMU), the grid the proposal deck uses. No library needed (python-pptx is not installed here).
Text cannot be measured from Python: after any change export to PDF with PowerPoint and look at every slide.
Numbers: Final_Report.md. The two result screenshots are the blurred copies (docs/screenshots/*_blurred.png).
"""
import os
import re
import zipfile
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEMPLATE = os.path.join(ROOT, "Proposal_presentations.pptx")
OUT = os.path.join(ROOT, "Final_Presentation.pptx")
SHOTS = os.path.join(HERE, "screenshots")

PX = 9525
SANS, SEMI, BOLD, MONO = "Instrument Sans", "Instrument Sans SemiBold", "Instrument Sans Bold", "IBM Plex Mono"
INK, BODY, GREY, PLUM, LAV, RULE, CARD, WHITE = "17151F", "272525", "6A6872", "3D2340", "E4D4E5", "A685A9", "F2EEEE", "FFFFFF"
RED, EDGE, LAVTXT, MID = "B3261E", "CFC8C8", "D9C7DC", "8A6F8E"  # exit codes, light border, text on plum, mid plum
NS = ('xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"')


def emu(v):
    return int(round(v * PX))


def R(t, size=14, font=SANS, color=BODY, spc=None, italic=False):
    return dict(t=t, size=size, font=font, color=color, spc=spc, italic=italic)


def P(*runs, align="l", ls=117, before=0, **style):
    """A paragraph: P("text", size=.., font=.., color=..) or P(R(..), R(..)) for mixed runs."""
    return dict(runs=[r if isinstance(r, dict) else R(r, **style) for r in runs], align=align, ls=ls, before=before)


def eyebrow(t, color=GREY):
    return P(t.upper(), size=10.5, font=MONO, color=color, spc=63)


def txbody(paras, anchor="t", inset=0, wrap=True):
    i = emu(inset)
    out = [f'<p:txBody><a:bodyPr wrap="{"square" if wrap else "none"}" lIns="{i}" tIns="{i}" rIns="{i}" bIns="{i}" rtlCol="0" '
           f'anchor="{anchor}"/><a:lstStyle/>']
    for p in paras:
        p = p if isinstance(p, dict) else P(p)
        out.append(f'<a:p><a:pPr marL="0" indent="0" algn="{p["align"]}"><a:lnSpc><a:spcPct val="{int(p["ls"] * 1000)}"/></a:lnSpc>'
                   + (f'<a:spcBef><a:spcPts val="{int(p["before"] * 100)}"/></a:spcBef>' if p["before"] else "") + "<a:buNone/></a:pPr>")
        for r in p["runs"]:
            f = r["font"]
            out.append(f'<a:r><a:rPr lang="en-US" sz="{int(r["size"] * 100)}"' + (f' spc="{r["spc"]}"' if r["spc"] else "")
                       + (' i="1"' if r["italic"] else "") + f' dirty="0"><a:solidFill><a:srgbClr val="{r["color"]}"/></a:solidFill>'
                       f'<a:latin typeface="{f}" pitchFamily="34" charset="0"/><a:ea typeface="{f}" pitchFamily="34" charset="-122"/>'
                       f'<a:cs typeface="{f}" pitchFamily="34" charset="-120"/></a:rPr><a:t>{escape(r["t"])}</a:t></a:r>')
        out.append("</a:p>")
    return "".join(out) + "</p:txBody>"


class Slide:
    def __init__(self):
        self.xml, self.media, self.n = [], [], 1

    def _id(self):
        self.n += 1
        return self.n

    def shape(self, x, y, w, h, fill=None, line=None, lw=1.0, dash=False, radius=0, geom=None, paras=None, anchor="ctr", inset=0):
        """Rectangle (radius in px), ellipse (geom="ellipse") or bare text box, with optional text inside."""
        sid = self._id()
        geom = geom or ("roundRect" if radius else "rect")
        adj = f'<a:gd name="adj" fmla="val {int(min(50000, radius / min(w, h) * 100000))}"/>' if geom == "roundRect" else ""
        fill_x = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else "<a:noFill/>"
        line_x = (f'<a:ln w="{emu(lw)}"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill>'
                  + ('<a:prstDash val="dash"/>' if dash else "") + "</a:ln>") if line else "<a:ln><a:noFill/></a:ln>"
        self.xml.append(f'<p:sp><p:nvSpPr><p:cNvPr id="{sid}" name="Shape {sid}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm>'
                        f'<a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm><a:prstGeom prst="{geom}"><a:avLst>{adj}'
                        f'</a:avLst></a:prstGeom>{fill_x}{line_x}</p:spPr>' + (txbody(paras, anchor, inset) if paras else "") + "</p:sp>")

    def text(self, x, y, w, h, *paras, anchor="t"):
        self.shape(x, y, w, h, paras=list(paras), anchor=anchor)

    def line(self, x1, y1, x2, y2, color=INK, lw=1.5, arrow=False, dash=False):
        sid = self._id()
        flip = (' flipH="1"' if x2 < x1 else "") + (' flipV="1"' if y2 < y1 else "")
        self.xml.append(f'<p:cxnSp><p:nvCxnSpPr><p:cNvPr id="{sid}" name="Line {sid}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr><p:spPr>'
                        f'<a:xfrm{flip}><a:off x="{emu(min(x1, x2))}" y="{emu(min(y1, y2))}"/><a:ext cx="{emu(abs(x2 - x1))}" '
                        f'cy="{emu(abs(y2 - y1))}"/></a:xfrm><a:prstGeom prst="line"><a:avLst/></a:prstGeom><a:ln w="{emu(lw)}"><a:solidFill>'
                        f'<a:srgbClr val="{color}"/></a:solidFill>' + ('<a:prstDash val="dash"/>' if dash else "")
                        + ('<a:tailEnd type="triangle" w="med" len="med"/>' if arrow else "") + "</a:ln></p:spPr></p:cxnSp>")

    def image(self, x, y, w, h, path, radius=0):
        sid = self._id()
        self.media.append(path)
        geom = (f'<a:prstGeom prst="roundRect"><a:avLst><a:gd name="adj" fmla="val {int(radius / min(w, h) * 100000)}"/></a:avLst></a:prstGeom>'
                if radius else '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>')
        self.xml.append(f'<p:pic><p:nvPicPr><p:cNvPr id="{sid}" name="Image {sid}"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr>'
                        f'<p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="rId{len(self.media) + 1}"/><a:stretch><a:fillRect/></a:stretch>'
                        f'</p:blipFill><p:spPr><a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>{geom}'
                        f'</p:spPr></p:pic>')

    # ---- the deck's recurring pieces ----
    def footer(self, page):
        self.shape(0, 672, 1280, 48, fill=WHITE)
        self.shape(0, 672, 1280, 1, fill="000000")
        self.text(48, 687, 133, 18, P("CNIC-Edge", size=10, color="000000"), anchor="ctr")
        self.text(1216, 687, 64, 18, P(f"{page:02d}", size=10, color="000000"), anchor="ctr")

    def header(self, label, title, x=48, y=48, size=36, w=1184):
        self.text(x, y, w, 20, eyebrow(label))
        self.text(x, y + 26, w, 60, P(title, size=size, font=SEMI, color=INK, ls=100))

    def card(self, x, y, w, h, fill=CARD):
        self.shape(x, y, w, h, fill=fill, radius=8)

    def stat(self, x, y, w, h, number, label, fill=CARD, num=INK, txt=BODY, size=46, unit=None):
        self.card(x, y, w, h, fill)
        runs = [R(number, size=size, font=SEMI, color=num)] + ([R(" " + unit, size=size * 0.48, font=SEMI, color=num)] if unit else [])
        self.text(x + 24, y + 20, w - 48, size * 1.5, P(*runs, ls=83))
        self.text(x + 24, y + 28 + size * 1.42, w - 48, h - size * 1.42 - 40, P(label, size=14, color=txt))

    def numbered(self, x, y, w, n, title, sub, dark=False):
        self.shape(x, y + 3, 37, 37, fill=LAV if dark else PLUM, geom="ellipse",
                   paras=[P(str(n), size=14, color=PLUM if dark else WHITE, align="ctr")])
        self.text(x + 56, y, w - 56, 46, P(title, size=17, font=SEMI, color=WHITE if dark else INK, ls=100),
                  P(sub, size=12, color=LAVTXT if dark else GREY, ls=100, before=2))

    def dotrow(self, x, y, w, title, sub, dark=False, dot=None):
        self.shape(x, y + 7, 9, 9, fill=dot or (LAV if dark else PLUM), geom="ellipse")
        self.text(x + 24, y, w - 24, 46, P(title, size=16, font=SEMI, color=WHITE if dark else INK, ls=100),
                  P(sub, size=12.5, color=LAVTXT if dark else GREY, ls=108, before=2))


# ------------------------------------------------------------------ slides
def s_title(s):
    s.shape(0, 0, 427, 720, fill=PLUM)
    # a card inside a guide frame: what the camera screen shows
    cx, cy, w, h = 86, 258, 254, 160
    for (ax, ay, dx, dy) in ((cx - 18, cy - 18, 1, 1), (cx + w + 18, cy - 18, -1, 1), (cx - 18, cy + h + 18, 1, -1), (cx + w + 18, cy + h + 18, -1, -1)):
        s.line(ax, ay, ax + 30 * dx, ay, color=WHITE, lw=3)
        s.line(ax, ay, ax, ay + 30 * dy, color=WHITE, lw=3)
    s.shape(cx, cy, w, h, fill="553A59", radius=12)
    s.shape(cx + 20, cy + 22, 120, 10, fill=LAV, radius=5)
    s.shape(cx + 20, cy + 52, 62, 78, fill=MID, radius=6)
    for i, lw_ in enumerate((126, 96, 112, 74)):
        s.shape(cx + 100, cy + 56 + i * 20, lw_, 8, fill=MID, radius=4)
    s.text(48, 470, 331, 20, P("ON THE PHONE · OFFLINE · CPU ONLY", size=10.5, font=MONO, color=LAVTXT, spc=63, align="ctr"))
    s.text(491, 138, 704, 60, P("Edge Computing — Final Project Presentation", size=16), P("Development Track · FAST-NUCES Islamabad · Fall 2026", size=16))
    s.text(491, 230, 704, 99, P("CNIC-Edge", size=74, font=SEMI, color=INK, ls=83))
    s.text(491, 345, 704, 64, P("Offline On-Device CNIC Capture Guidance and Layout Verification", size=20, font=SEMI, color=INK, ls=100))
    s.shape(491, 410, 704, 2, fill=RULE, radius=1)
    s.text(491, 434, 704, 110, P("Hassan Raza (i232024)", font=BOLD), P("Wasay Sabih (i230141)", font=BOLD, before=4),
           P("Shamir Shehzad (i230052)", font=BOLD, before=4), P("Instructor: Mateen Yaqub", before=10))


def s_problem(s):
    s.header("The problem", "Every rejected photo still leaves the phone")
    s.text(48, 146, 1184, 26, P("Banking and SIM apps start with a photo of the CNIC. Today a server checks every attempt.", size=16))
    s.shape(48, 196, 576, 316, fill=LAV)
    s.text(72, 218, 528, 32, P("Server check today", size=22, font=SEMI, color=INK, ls=100))
    for i, (t, d) in enumerate((("Privacy", "Every rejected photo of an identity card is uploaded too."),
                                ("Speed", "A network round trip is too slow to guide the user live."),
                                ("Availability", "It fails where the connection is poor or costly."))):
        s.dotrow(72, 274 + i * 76, 528, t, d)
    s.shape(656, 196, 576, 316, fill=PLUM)
    s.text(680, 218, 528, 32, P("CNIC-Edge: check on the phone", size=22, font=SEMI, color=WHITE, ls=100))
    for i, (t, d) in enumerate((("Private", "A failed frame is dropped on the phone. Nothing is uploaded."),
                                ("Live", "About 134 ms per frame: guidance while the card is in hand."),
                                ("Offline", "The app has no internet permission at all."))):
        s.dotrow(680, 274 + i * 76, 528, t, d, dark=True)
    s.card(48, 536, 1184, 104)
    s.text(72, 554, 540, 70, eyebrow("Moves to the edge"), P("Find the card · check photo quality · check the layout", size=15, font=SEMI, color=INK, before=8))
    s.text(680, 554, 530, 70, eyebrow("Stays in the cloud"), P("Identity database check (NADRA Verisys) · future work", size=15, font=SEMI, color=INK, before=8))


def s_requirements(s):
    s.shape(0, 0, 500, 672, fill=PLUM)
    s.text(40, 96, 420, 20, eyebrow("Scope and requirements", WHITE))
    s.text(40, 124, 420, 110, P("What it must do, and how fast", size=34, font=SEMI, color=WHITE, ls=100))
    for i, (t, d) in enumerate((("Find the card and its type", "Smart or legacy, front or back; four corners"),
                                ("Reject poor photos", "Glare, blur, light, cut off: one clear message each"),
                                ("Check the layout", "Fix rotation; all printed fields present"),
                                ("Stay offline", "No network; keep only a verified image"))):
        s.numbered(40, 262 + i * 70, 420, i + 1, t, d, dark=True)
    s.text(40, 568, 420, 60, P("It does not read the text, match the face or check a database.", size=13, color=LAVTXT))
    s.text(540, 40, 600, 20, eyebrow("Targets from the proposal"))
    cards = (("≤100", "ms", "live guidance, per frame"), ("≤500", "ms", "final check, per capture"), ("≤23", "MB", "four models, 16-bit"),
             ("≤400", "MB", "memory in use"), ("≥70", "%", "frame rate kept after 10 minutes"), ("8.0+", None, "Android version; CPU only, no special chip"))
    for i, (n, u, l) in enumerate(cards):
        s.stat(540 + (i % 3) * 232, 76 + (i // 3) * 286, 216, 262, n, l, size=36, unit=u)


def s_architecture(s):
    s.header("System design and architecture", "Two phases, so the heavy models run rarely", y=36, size=30)
    box = dict(model=(LAV, PLUM, INK, GREY), plain=(WHITE, EDGE, INK, GREY), done=(PLUM, PLUM, WHITE, LAVTXT))

    def node(x, y, title, l1, l2, kind, w=140, h=76):
        fill, edge, c1, c2 = box[kind]
        s.shape(x, y, w, h, fill=fill, line=edge, lw=1.5, radius=8,
                paras=[P(title, size=13, font=SEMI, color=c1, align="ctr", ls=100), P(l1, size=10.5, color=c2, align="ctr", ls=100, before=3),
                       P(l2, size=10.5, color=c2, align="ctr", ls=100)])

    s.shape(48, 122, 930, 416, fill="FAF8F8", line=EDGE, lw=1, radius=10)                # on the phone
    s.text(64, 134, 900, 18, P(R("ON THE PHONE", size=10.5, font=MONO, color=INK, spc=63),
                               R("     Android · CPU only · LiteRT 2.3.0 + XNNPACK · four FP16 models, 22.5 MB · no network", size=10.5, color=GREY)))
    s.text(64, 160, 900, 18, P(R("LIVE GUIDANCE", size=11, font=SEMI, color=PLUM), R("   every camera frame · about 134 ms with no card in view", size=11, color=GREY)))
    xs = [64 + 152 * i for i in range(6)]
    row1 = (("Camera frame", "CameraX", "resized to 960 px", "plain"), ("Card detector", "YOLO26n-seg, 640", "4 card classes", "model"),
            ("Geometry gates", "edges, tilt, size,", "centre · no model", "plain"), ("Quality gates", "light, blur,", "detail · no model", "plain"),
            ("Glare check", "SegFormer-B0, 512", "limit 8 % of card", "model"), ("Hold steady", "2 good frames", "in a row", "done"))
    for i, (t, a, b, k) in enumerate(row1):
        node(xs[i], 184, t, a, b, k)
        if i:
            s.line(xs[i] - 12, 222, xs[i], 222, arrow=True)
    exits = {1: ("NO_CARD", "BACK_FACE"), 2: ("CUT_OFF · TILTED", "TOO_FAR · TOO_CLOSE", "NOT_CENTERED"), 3: ("DARK · BRIGHT", "BLUR · LOW_RES"), 4: ("GLARE",)}
    for i, codes in exits.items():
        s.line(xs[i] + 70, 260, xs[i] + 70, 282, color=RED, lw=1.5, arrow=True, dash=True)
        s.text(xs[i] - 6, 286, 152, 44, *[P(c, size=9, font=MONO, color=RED, align="ctr", ls=108) for c in codes])
    s.line(xs[5] + 70, 260, xs[5] + 70, 346)                                             # captured frame -> final check
    s.line(xs[5] + 70, 346, xs[0] + 70, 346)
    s.line(xs[0] + 70, 346, xs[0] + 70, 388, arrow=True)
    s.text(xs[5] + 80, 292, 70, 34, P("captured", size=10, color=GREY, italic=True, ls=100), P("frame", size=10, color=GREY, italic=True, ls=100))
    s.text(xs[0] + 86, 358, 700, 18, P(R("FINAL CHECK", size=11, font=SEMI, color=PLUM), R("   once, on the captured frame · about 250 ms", size=11, color=GREY)))
    row2 = (("Fix rotation", "YOLO11n-cls, 224", "0 / 90 / 180 / 270°", "model"), ("Flatten card", "900 × 570 crop", "CLAHE · no model", "plain"),
            ("Field detector", "YOLO11n, 640", "13 field classes", "model"), ("Completeness", "smart: 13 fields", "legacy: 9 fields", "plain"),
            ("Card verified", "clean card image", "kept on the phone", "done"))
    for i, (t, a, b, k) in enumerate(row2):
        node(xs[i], 388, t, a, b, k)
        if i:
            s.line(xs[i] - 12, 426, xs[i], 426, arrow=True)
    s.line(xs[3] + 70, 464, xs[3] + 70, 484, color=RED, lw=1.5, arrow=True, dash=True)
    s.text(xs[3] - 30, 488, 200, 30, P("NON_CNIC", size=8.5, font=MONO, color=RED, align="ctr", ls=108),
           P("missing fields are listed", size=9.5, color=RED, align="ctr", ls=108))
    s.shape(64, 506, 14, 12, fill=LAV, line=PLUM, lw=1)                                  # legend
    s.text(84, 503, 100, 18, P("neural model", size=10, color=GREY))
    s.shape(176, 506, 14, 12, fill=WHITE, line=EDGE, lw=1)
    s.text(196, 503, 80, 18, P("no model", size=10, color=GREY))
    s.line(268, 512, 296, 512, color=RED, lw=1.5, dash=True)
    s.text(304, 503, 200, 18, P("early exit with a message", size=10, color=GREY))
    s.shape(994, 122, 238, 416, fill="F6F1F7", line=RULE, lw=1, dash=True, radius=10)    # cloud, future work
    s.text(994, 134, 238, 40, P("CLOUD", size=10.5, font=MONO, color=PLUM, spc=63, align="ctr"), P("future work", size=10.5, color=GREY, align="ctr", before=2))
    s.shape(1016, 388, 194, 76, fill=WHITE, line=RULE, lw=1.5, dash=True, radius=8,
            paras=[P("NADRA Verisys", size=13, font=SEMI, color=INK, align="ctr", ls=100), P("identity database", size=10, color=GREY, align="ctr", ls=100, before=3),
                   P("check · not built", size=10, color=GREY, align="ctr", ls=100)])
    s.line(xs[4] + 140, 426, 1016, 426, color=MID, lw=1.5, arrow=True, dash=True)
    s.text(xs[5] - 2, 388, 150, 32, P("only this one image", size=9.5, color=MID, italic=True, align="ctr", ls=100),
           P("would be uploaded", size=9.5, color=MID, italic=True, align="ctr", ls=100))
    s.card(48, 552, 1184, 104)                                                           # build time
    s.text(68, 574, 150, 60, P("BUILD TIME", size=10.5, font=MONO, color=INK, spc=63), P("once, on a PC", size=11, color=GREY, before=4))
    steps = (("Train", "PyTorch, T4 GPU"), ("Export", "ONNX → LiteRT"), ("Cast to FP16", "43.3 → 22.5 MB"), ("Parity check", "PC + phone vs PyTorch"),
             ("Bundle in APK", "no download at run time"))
    for i, (t, d) in enumerate(steps):
        x = 216 + i * 202
        s.shape(x, 572, 186, 64, fill=WHITE, line=EDGE, lw=1.5, radius=8,
                paras=[P(t, size=13, font=SEMI, color=INK, align="ctr", ls=100), P(d, size=10, color=GREY, align="ctr", ls=100, before=3)])
        if i:
            s.line(x - 16, 604, x, 604, arrow=True)


def s_early_exit(s):
    s.header("Design: early exit", "Cheap checks first, heavy models last")
    s.card(48, 156, 660, 484)
    s.text(72, 178, 600, 32, P("Order of checks on every frame", size=20, font=SEMI, color=INK, ls=100))
    rows = (("Card detector", "No card or a back face: stop here"), ("Geometry gates", "Cut off, tilted, too far, off-centre · plain image maths"),
            ("Quality gates", "Dark, bright, blurred, too small · plain image maths"), ("Glare model", "The slowest step, so it runs last"),
            ("Hold steady", "Capture by itself after 2 good frames in a row"))
    for i, (t, d) in enumerate(rows):
        s.numbered(72, 236 + i * 78, 600, i + 1, t, d)
    s.stat(732, 156, 500, 150, "1.03", "model calls per frame with a card in hand, not 2", fill=PLUM, num=WHITE, txt=LAVTXT)
    s.stat(732, 322, 500, 150, "2.8", "of frames reach the glare model", fill=LAV, unit="%")
    s.stat(732, 488, 500, 152, "1 message", "for each failed frame, then the frame is dropped on the phone")


def s_decisions(s):
    s.header("Design decisions", "Four open questions, four measured answers")
    cards = (("Runtime", "LiteRT", "2.5 to 3.5 times faster than ONNX Runtime on the phone, for every model.", "Glare 213 vs 534 ms · card detector 79 vs 225 ms"),
             ("Glare model", "SegFormer-B0", "Converts correctly with litert-torch. Another converter gave wrong masks; the parity check caught it.",
              "8.0 MB · 213 ms per run on the phone"),
             ("Number format", "16-bit floats (FP16)", "Half the size, 43.3 MB to 22.5 MB. Up to 2.2 times faster. About 1 point of accuracy or less.",
              "Largest change: field detector F1 0.954 → 0.944"),
             ("8-bit quantisation", "Tried, then rejected", "Glare score fell from 0.628 to 0.594, 12 of 138 verdicts changed, and it ran slower on the phone.",
              "Second phone: 1151 ms against 298 ms"))
    for i, (label, answer, why, proof) in enumerate(cards):
        x, y = 48 + (i % 2) * 600, 156 + (i // 2) * 246
        s.card(x, y, 584, 230)
        s.shape(x + 24, y + 26, 37, 37, fill=PLUM, geom="ellipse", paras=[P(str(i + 1), size=14, color=WHITE, align="ctr")])
        s.text(x + 80, y + 26, 480, 20, eyebrow(label))
        s.text(x + 80, y + 50, 480, 40, P(answer, size=26, font=SEMI, color=INK, ls=100))
        s.text(x + 80, y + 104, 470, 70, P(why, size=14.5))
        s.shape(x + 80, y + 182, 470, 1, fill=EDGE)
        s.text(x + 80, y + 194, 470, 18, P(proof.upper(), size=9.5, font=MONO, color=MID, spc=30))


def s_implementation(s):
    s.header("Implementation", "Four small models and a Kotlin app")
    s.card(48, 156, 720, 330)
    cols = (72, 262, 470, 590)
    for x, t in zip(cols, ("Stage", "Model", "Input", "Size")):
        s.text(x, 176, 180, 20, eyebrow(t))
    rows = (("Card detector", "YOLO26n-seg", "640 × 640", "5.8 MB"), ("Glare check", "SegFormer-B0", "512 × 512", "8.0 MB"),
            ("Rotation", "YOLO11n-cls", "224 × 224", "3.2 MB"), ("Field detector", "YOLO11n · 13 fields", "640 × 640", "5.5 MB"))
    for i, r in enumerate(rows):
        y = 210 + i * 52
        s.shape(72, y - 6, 672, 1, fill=EDGE)
        s.text(cols[0], y + 8, 190, 26, P(r[0], size=16, font=SEMI, color=INK))
        for x, t in zip(cols[1:], r[1:]):
            s.text(x, y + 9, 200, 26, P(t, size=14.5))
    s.shape(72, 412, 672, 1, fill=EDGE)
    s.text(72, 428, 400, 40, P("All four, 16-bit floats", size=16, font=SEMI, color=INK))
    s.text(590, 420, 160, 44, P("22.5 MB", size=28, font=SEMI, color=PLUM, ls=100))
    s.shape(792, 156, 440, 330, fill=PLUM, radius=8)
    s.text(816, 176, 392, 20, eyebrow("App stack", WHITE))
    for i, (t, d) in enumerate((("Kotlin", "about 2,400 lines"), ("CameraX", "camera frames"), ("LiteRT 2.3.0", "CPU, XNNPACK, 16-bit maths, 8 threads"),
                                ("OpenCV 4.12", "the image checks"), ("Jetpack Compose", "screens, English and Urdu"))):
        s.text(816, 208 + i * 54, 392, 46, P(t, size=17, font=SEMI, color=WHITE, ls=100), P(d, size=12.5, color=LAVTXT, ls=100, before=2))
    for i, (t, d) in enumerate((("Public data only", "Trained on a Kaggle T4 GPU; no card photo was collected."),
                                ("Same answers as PyTorch", "Every converted model is checked on the PC and on the phone."),
                                ("Ready before the first frame", "A one-second warm-up runs all four models at start."))):
        x = 48 + i * 400
        s.card(x, 506, 384, 134)
        s.text(x + 24, 526, 336, 100, P(t, size=17, font=SEMI, color=INK, ls=100), P(d, size=13.5, color=GREY, before=8))


def s_functionality(s):
    s.header("Functionality", "What the user sees")
    s.text(48, 146, 1184, 24, P("One short message at a time. The app captures by itself. English and Urdu, dark mode, camera or gallery photo.", size=15))
    shots = (("home_light.png", "Home", "camera or gallery"), ("camera.png", "Live guidance", "one message at a time"),
             ("verified_blurred.png", "Card verified", "fields found are listed"), ("not_verified_blurred.png", "Not a CNIC", "driving licence rejected"))
    for i, (f, t, d) in enumerate(shots):
        x = 48 + i * 296 + 51
        s.shape(x - 5, 179, 204, 448, fill=INK, radius=14)                               # phone bezel
        s.image(x, 184, 194, 438, os.path.join(SHOTS, f), radius=10)
    for i, (f, t, d) in enumerate(shots):
        x = 48 + i * 296
        s.text(x, 638, 296, 22, P(R(t, size=12.5, font=SEMI, color=INK), R("  ·  " + d, size=11, color=GREY), align="ctr", ls=100))
    s.text(820, 60, 412, 18, P("Personal details on the documents are blurred", size=10.5, color=GREY, align="r"))


def s_privacy(s):
    s.shape(0, 0, 500, 672, fill=PLUM)
    s.text(40, 150, 420, 20, eyebrow("Privacy and offline use", WHITE))
    s.text(40, 178, 420, 120, P("Nothing leaves the phone", size=34, font=SEMI, color=WHITE, ls=100))
    s.text(40, 310, 410, 200, P("The offline design is the privacy control. A failed frame is dropped at once. Only one verified card image is kept, "
                                 "inside the app's private folder.", size=15, color=LAVTXT),
           P("Android itself blocks the network: the app never asks for the internet permission.", size=15, color=LAVTXT, before=14))
    s.text(540, 40, 600, 20, eyebrow("Checked on the package and on the phone"))
    cards = (("1", None, "permission asked for: the camera"), ("0", None, "network permissions in the package"), ("0", None, "failed frames saved or uploaded"),
             ("264", "ms", "final check in aeroplane mode, with a real card verified"))
    for i, (n, u, l) in enumerate(cards):
        s.stat(540 + (i % 2) * 348, 76 + (i // 2) * 286, 332, 262, n, l, size=54, unit=u, fill=LAV if i == 3 else CARD)


def s_testing(s):
    s.header("Testing", "Tested from single checks to the whole app")
    cards = (("26", "unit tests", "20 gate tests on the phone with made-up inputs, 6 logic tests on the PC. 25 pass."),
             ("286", "test photos", "103 card, 45 field and 138 glare photos, all held out from training."),
             ("26", "failure cases", "Each one built to trip a single check. 12 behaved as planned."),
             ("1", "reference phone", "Infinix X6853: Helio G99, 8 GB, Android 16. CPU only."))
    for i, (n, t, d) in enumerate(cards):
        x = 48 + i * 300
        s.card(x, 164, 284, 356)
        s.text(x + 24, 186, 236, 80, P(n, size=58, font=SEMI, color=PLUM if i % 2 == 0 else INK, ls=83))
        s.text(x + 24, 274, 236, 30, P(t, size=20, font=SEMI, color=INK, ls=100))
        s.shape(x + 24, 318, 40, 2, fill=RULE)
        s.text(x + 24, 336, 236, 170, P(d, size=14.5))
    s.shape(48, 540, 1184, 100, fill=PLUM, radius=8)
    s.text(72, 560, 300, 20, eyebrow("Offline test", WHITE))
    s.text(72, 586, 1130, 40, P("Aeroplane mode, Wi-Fi off: the app started, scanned a real card with the camera and verified it.", size=17, font=SEMI, color=WHITE))


def s_accuracy(s):
    s.header("Results: accuracy", "16-bit models cost about one point or less")
    s.card(48, 156, 720, 484)
    for x, t in zip((72, 470, 610), ("Measured on the test photos", "32-bit", "16-bit (app)")):
        s.text(x, 178, 300, 20, eyebrow(t))
    rows = (("Card detector F1", "0.991", "0.990"), ("Field detector F1", "0.954", "0.944"), ("Field detector mAP@0.5", "0.965", "0.962"),
            ("Rotation accuracy", "99.3 %", "99.3 %"), ("Glare IoU", "0.628", "0.628"), ("Corner error, median", "13.5 px", "13.5 px"))
    for i, (m, a, b) in enumerate(rows):
        y = 216 + i * 68
        s.shape(72, y - 8, 672, 1, fill=EDGE)
        s.text(72, y + 12, 380, 30, P(m, size=17, font=SEMI, color=INK))
        s.text(470, y + 10, 130, 30, P(a, size=19, color=GREY))
        s.text(610, y + 10, 140, 30, P(b, size=19, font=SEMI, color=PLUM))
    s.stat(792, 156, 440, 150, "103 / 103", "card type and side correct on the test photos", fill=PLUM, num=WHITE, txt=LAVTXT)
    s.stat(792, 322, 440, 150, "−1.0", "points of F1 on the field detector: the largest change", fill=LAV)
    s.stat(792, 488, 440, 152, "2", "median corner error, as a share of the card's diagonal", unit="%")


def s_speed(s):
    s.header("Results: speed on the phone", "Live at 7 frames per second, on the CPU alone")
    s.card(48, 156, 700, 484)
    s.text(72, 176, 640, 20, eyebrow("Time for one run of each model (ms)"))
    series = (("LiteRT, 16-bit maths (app)", PLUM, (213, 79, 59, 4.2)), ("LiteRT, 32-bit maths", RULE, (477, 136, 102, 5.8)),
              ("ONNX Runtime, best setting", "C9C1C9", (534, 225, 160, 14.3)))
    names = ("Glare check", "Card detector", "Field detector", "Rotation")
    for g, name in enumerate(names):
        y0 = 214 + g * 92
        s.text(72, y0 + 18, 140, 40, P(name, size=14.5, font=SEMI, color=INK, ls=100))
        for k, (_, colour, vals) in enumerate(series):
            w = max(3, vals[g] / 534 * 430)
            s.shape(216, y0 + k * 22, w, 17, fill=colour, radius=2)
            s.text(216 + w + 8, y0 + k * 22 - 1, 70, 18, P(f"{vals[g]:g}", size=11.5, font=SEMI if k == 0 else SANS, color=INK if k == 0 else GREY), anchor="ctr")
    for k, (label, colour, _) in enumerate(series):
        s.shape(72 + k * 222, 598, 14, 14, fill=colour, radius=2)
        s.text(92 + k * 222, 595, 200, 20, P(label, size=10.5, color=GREY), anchor="ctr")
    cards = (("134", "ms", "live loop per frame, no card in view", PLUM, WHITE, LAVTXT), ("250", "ms", "final check after capture, middle case", LAV, INK, BODY),
             ("97", "%", "of the frame rate kept after 10 minutes", CARD, INK, BODY), ("465", "mJ", "energy per frame checked", CARD, INK, BODY))
    for i, (n, u, l, fill, num, txt) in enumerate(cards):
        s.stat(772 + (i % 2) * 234, 156 + (i // 2) * 246, 226, 238, n, l, fill=fill, num=num, txt=txt, size=46, unit=u)


def s_status(s):
    s.header("Requirements", "Where we stand against the proposal")
    cols = (("Met", PLUM, WHITE, LAVTXT, ("Card type and side: 103 of 103", "Corners: 2 % median error", "Rotation: 99.3 %", "No network: checked offline",
                                           "Output only after every check", "Models: 22.5 MB of 23 MB", "Frame rate holds: 97 %", "16-bit change measured")),
            ("Partly met", LAV, INK, BODY, ("Rejecting poor photos: covered and enlarged photos are missed", "All fields present: 18.6 % of good cards rejected",
                                            "Final check: 251 ms in the middle case, 2 of 5 over 500 ms", "One message per failure: built, not checked one by one")),
            ("Not met", CARD, INK, BODY, ("Live guidance within 100 ms: measured 147 ms", "Memory within 400 MB: about 480 MB in use")))
    for i, (title, fill, c1, c2, items) in enumerate(cols):
        x = 48 + i * 400
        s.shape(x, 156, 384, 484, fill=fill, radius=8)
        s.text(x + 24, 176, 336, 34, P(title, size=24, font=SEMI, color=c1, ls=100))
        s.text(x + 24, 214, 336, 20, P(f"{len(items)} requirements" if i == 0 else f"{len(items)} requirements", size=11, font=MONO, color=c2, spc=40))
        y = 252
        for it in items:
            s.shape(x + 24, y + 7, 7, 7, fill=c1 if i else LAV, geom="ellipse")
            lines = 1 if len(it) <= 34 else 2
            s.text(x + 44, y, 316, 22 * lines, P(it, size=14.5, color=c1 if i == 0 else c2, ls=108))
            y += 22 * lines + (22 if i else 26)


def s_limits(s):
    s.header("Limits and lessons", "What does not work yet, and what we learned")
    s.card(48, 156, 660, 484)
    s.text(72, 178, 600, 32, P("Open limits", size=20, font=SEMI, color=INK, ls=100))
    rows = (("The glare model reads too high on real cards", "Trained on general documents: 6 to 16 % on a clean card, limit 8 %"),
            ("Turned cards are not found", "The card detector loses a card turned by more than about 10 degrees"),
            ("Three checks do not work as designed", "Blur depends on photo size; covered and enlarged photos pass"),
            ("The field check is strict", "It needs every field at once: about 1 good card in 5 is rejected"),
            ("One phone", "All numbers come from one mid-range phone"))
    for i, (t, d) in enumerate(rows):
        s.dotrow(72, 232 + i * 78, 612, t, d, dot=RED)
    s.shape(732, 156, 500, 484, fill=PLUM, radius=8)
    s.text(756, 178, 452, 32, P("What we learned", size=20, font=SEMI, color=WHITE, ls=100))
    for i, (t, d) in enumerate((("The detector sets the frame time", "Not the glare model: early exit keeps glare off 97 % of frames."),
                                ("Loaded models cost memory", "Four models held ready need about 480 MB."),
                                ("Public data is not real cards", "The models behave differently on real captures."),
                                ("Parity checks earn their keep", "They caught a wrong converter and a squeezed mask."))):
        s.numbered(756, 236 + i * 96, 452, i + 1, t, d, dark=True)


def s_close(s):
    s.shape(0, 0, 1280, 720, fill=PLUM)
    s.text(96, 92, 1000, 20, eyebrow("Conclusion", LAVTXT))
    s.text(96, 124, 1000, 130, P("CNIC photo checks can run on an ordinary phone, with no network.", size=44, font=SEMI, color=WHITE, ls=100))
    for i, (n, l) in enumerate((("22.5 MB", "four models"), ("7 fps", "live guidance on the CPU"), ("0.25 s", "final check after capture"))):
        x = 96 + i * 300
        s.shape(x, 322, 280, 146, line=RULE, lw=1.5, radius=8)
        s.text(x + 24, 340, 232, 62, P(n, size=40, font=SEMI, color=WHITE, ls=83))
        s.text(x + 24, 414, 232, 40, P(l, size=14, color=LAVTXT))
    s.text(96, 500, 1000, 20, eyebrow("Next", LAVTXT))
    s.text(96, 526, 1090, 30, P("Retrain on real captures  ·  a smaller detector  ·  load models on demand  ·  test with users", size=17, color=WHITE))
    s.shape(96, 596, 150, 44, fill=LAV, radius=22, paras=[P("Live demo", size=15, font=SEMI, color=PLUM, align="ctr")])
    s.text(270, 596, 600, 44, P("Thank you. Questions?", size=20, font=SEMI, color=WHITE), anchor="ctr")
    s.text(700, 590, 484, 56, P("Code and reports: github.com/hassan10xx/CNIC-Edge", size=13, font=SEMI, color=WHITE, align="r", ls=100),
           P("Hassan Raza · Wasay Sabih · Shamir Shehzad", size=12, color=LAVTXT, align="r", ls=100, before=6), anchor="ctr")


SLIDES = [s_title, s_problem, s_requirements, s_architecture, s_early_exit, s_decisions, s_implementation, s_functionality,
          s_privacy, s_testing, s_accuracy, s_speed, s_status, s_limits, s_close]
NO_FOOTER = (s_title, s_close)


def build():
    src = zipfile.ZipFile(TEMPLATE)
    keep = {n: src.read(n) for n in src.namelist()
            if not n.endswith("/") and not re.match(r"ppt/(slides|notesSlides|media)/", n) and "slideLayout2" not in n and n != "docProps/thumbnail.jpeg"}
    slide_ct = "application/vnd.openxmlformats-officedocument.presentationml.slide+xml"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    media, parts = {}, {}
    for n, fn in enumerate(SLIDES, 1):
        s = Slide()
        fn(s)
        if fn not in NO_FOOTER:
            s.footer(n)
        rels = [f'<Relationship Id="rId1" Type="{rel}/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>']
        for k, path in enumerate(s.media):
            name = media.setdefault(path, f"shot{len(media) + 1}{os.path.splitext(path)[1].lower()}")
            rels.append(f'<Relationship Id="rId{k + 2}" Type="{rel}/image" Target="../media/{name}"/>')
        parts[f"ppt/slides/slide{n}.xml"] = (
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<p:sld {NS}><p:cSld name="Slide {n}"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/>'
            '<p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/>'
            f'</a:xfrm></p:grpSpPr>{"".join(s.xml)}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>')
        parts[f"ppt/slides/_rels/slide{n}.xml.rels"] = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Relationships '
                                                        f'xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{"".join(rels)}</Relationships>')
    for path, name in media.items():
        parts[f"ppt/media/{name}"] = open(path, "rb").read()

    def edit(name, fn):
        keep[name] = fn(keep[name].decode("utf8")).encode("utf8")

    n = len(SLIDES)
    edit("[Content_Types].xml", lambda x: re.sub(r'<Override PartName="/ppt/(slides|notesSlides)/[^>]*/>|<Override PartName="/ppt/slideLayouts/slideLayout2.xml"[^>]*/>', "", x)
         .replace("</Types>", "".join(f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="{slide_ct}"/>' for i in range(1, n + 1)) + "</Types>"))
    edit("ppt/_rels/presentation.xml.rels", lambda x: re.sub(r'<Relationship [^>]*relationships/slide"[^>]*/>', "", x)
         .replace("</Relationships>", "".join(f'<Relationship Id="rIdS{i}" Type="{rel}/slide" Target="slides/slide{i}.xml"/>' for i in range(1, n + 1)) + "</Relationships>"))
    edit("ppt/presentation.xml", lambda x: re.sub(r"<p:sldIdLst>.*?</p:sldIdLst>", "<p:sldIdLst>" + "".join(f'<p:sldId id="{255 + i}" r:id="rIdS{i}"/>' for i in range(1, n + 1))
                                                    + "</p:sldIdLst>", x))
    edit("ppt/slideMasters/slideMaster1.xml", lambda x: x.replace('<p:sldLayoutId id="2147483650" r:id="rId2"/>', ""))   # layout 2 = "Made with Gamma" badge
    edit("ppt/slideMasters/_rels/slideMaster1.xml.rels", lambda x: re.sub(r'<Relationship Id="rId2"[^>]*slideLayout2.xml"/>', "", x))
    edit("docProps/app.xml", lambda x: re.sub(r"<Slides>\d+</Slides>", f"<Slides>{n}</Slides>", re.sub(r"<Notes>\d+</Notes>", "<Notes>0</Notes>",
                                                                                                    re.sub(r"<HeadingPairs>.*?</TitlesOfParts>", "", x, flags=re.S))))
    edit("docProps/core.xml", lambda x: x.replace("<dc:title>PowerPoint Presentation</dc:title>", "<dc:title>CNIC-Edge: final project presentation</dc:title>"))
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", keep.pop("[Content_Types].xml"))
        for name, data in list(keep.items()) + list(parts.items()):
            z.writestr(name, data)
    print(f"-> {OUT}: {n} slides, {len(media)} images")


if __name__ == "__main__":
    build()
