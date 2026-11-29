"""Our report Markdown -> Word (.docx) with python-docx: A4, headings, real bullet lists, fixed-width tables with a
shaded header row, code blocks, bold / `code` inline, page numbers.

  python conversion/md_to_docx.py D5_test_report.md            # -> D5_test_report.docx next to it

Covers the Markdown our reports use (#/##/### headings, paragraphs, "- " bullets, | tables |, ``` blocks, **bold**,
`code`, \\* escapes); shortcut: no nested lists, links or images, extend if a report starts using them.
"""
import re
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor, Twips

FONT, MONO = "Calibri", "Consolas"
ACCENT = RGBColor(0x1B, 0x5E, 0x20)  # the app's green
HEADER_FILL = "E8F5E9"
TEXT_W = Twips(11906 - 2 * 1134)  # A4 width minus 2 cm margins


def shade(el, fill):
    pr = el.get_or_add_tcPr() if hasattr(el, "get_or_add_tcPr") else el.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    pr.append(shd)


def field(par, code):  # PAGE / NUMPAGES
    run = par.add_run()
    for tag, attr in (("w:fldChar", "begin"), ("w:instrText", code), ("w:fldChar", "end")):
        e = OxmlElement(tag)
        if tag == "w:fldChar":
            e.set(qn("w:fldCharType"), attr)
        else:
            e.set(qn("xml:space"), "preserve")
            e.text = attr
        run._r.append(e)


def inline(par, text, size=None, bold=False):
    text = text.replace("\\*", "@@STAR@@")
    for part in re.split(r"(\*\*.+?\*\*|`[^`]+`|\*[^*\s][^*]*\*)", text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = par.add_run(part[2:-2].replace("@@STAR@@", "*"))
            r.bold = True
        elif len(part) > 2 and part[0] == part[-1] == "*":
            r = par.add_run(part[1:-1].replace("@@STAR@@", "*"))
            r.italic = True
        elif part.startswith("`") and part.endswith("`"):
            r = par.add_run(part[1:-1].replace("@@STAR@@", "*"))
            r.font.name = MONO
            r.font.size = Pt((size or 11) - 1)
            continue
        else:
            r = par.add_run(part.replace("@@STAR@@", "*"))
            r.bold = bold or None
        if size:
            r.font.size = Pt(size)


def styles(doc):
    st = doc.styles
    st["Normal"].font.name = FONT
    st["Normal"].font.size = Pt(11)
    st["Normal"].paragraph_format.space_after = Pt(6)
    st["Normal"].paragraph_format.line_spacing = 1.15
    for name, size, before, after in (("Title", 24, 0, 6), ("Heading 1", 16, 18, 6), ("Heading 2", 13, 12, 4)):
        s = st[name]
        s.font.name, s.font.size, s.font.bold, s.font.color.rgb = FONT, Pt(size), True, ACCENT
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):  # else the template's theme font wins
            s.element.rPr.rFonts.attrib.pop(qn(a), None)
        s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(after)
        s.paragraph_format.keep_with_next = True


def table(doc, rows):
    head, body = rows[0], rows[1:]
    n = len(head)
    small = n >= 4 or any(len(c) > 60 for r in rows for c in r)
    size = 9 if small else 10
    def col(i):  # never narrower than its longest word, so codes like NOT_CENTERED don't break mid-word
        texts = [re.sub(r"[*`]", "", r[i]) if i < len(r) else "" for r in rows]
        return max(max(len(w) for t in texts for w in (t.split() or [""])) + 3, min(max(map(len, texts)), 45) + 2)
    longest = [col(i) for i in range(n)]
    widths = [int(TEXT_W * w / sum(longest)) for w in longest]
    t = doc.add_table(rows=len(rows), cols=n)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for ci, w in enumerate(widths):
        t.columns[ci].width = w
    for ri, r in enumerate(rows):
        for ci in range(n):
            cell = t.cell(ri, ci)
            cell.width = widths[ci]
            par = cell.paragraphs[0]
            par.paragraph_format.space_after = Pt(0)
            par.paragraph_format.line_spacing = 1.0
            inline(par, r[ci].strip() if ci < len(r) else "", size=size, bold=ri == 0)
            if ri == 0:
                shade(cell._tc, HEADER_FILL)
    tr = t.rows[0]._tr  # repeat the header row on every page
    trpr = tr.get_or_add_trPr()
    h = OxmlElement("w:tblHeader")
    h.set(qn("w:val"), "true")
    trpr.append(h)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def convert(md_path, out_path):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Twips(11906), Twips(16838)  # A4 portrait
    sec.left_margin = sec.right_margin = Cm(2)
    sec.top_margin = sec.bottom_margin = Cm(2)
    styles(doc)
    lines = open(md_path, encoding="utf8").read().splitlines()
    title = next(l[2:] for l in lines if l.startswith("# "))
    hp = sec.header.paragraphs[0]
    hp.text = title
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hp.runs[0].font.size, hp.runs[0].font.color.rgb = Pt(8), RGBColor(0x75, 0x75, 0x75)
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp.add_run("Page ")
    field(fp, "PAGE")
    fp.add_run(" of ")
    field(fp, "NUMPAGES")

    i, para, bullet = 0, [], None

    def flush():
        nonlocal para, bullet
        if bullet is not None:
            inline(doc.add_paragraph(style="List Bullet"), " ".join(bullet))
        elif para:
            inline(doc.add_paragraph(), " ".join(para))
        para, bullet = [], None

    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if s.startswith("```"):
            flush()
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                p = doc.add_paragraph()
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.0
                shade(p._p, "F5F5F5")
                r = p.add_run(lines[i] or " ")
                r.font.name, r.font.size = MONO, Pt(7.5)
                i += 1
        elif s.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c for c in re.split(r"(?<!\\)\|", lines[i].strip())[1:-1]]
                if not all(re.fullmatch(r"\s*:?-{3,}:?\s*", c) for c in cells):
                    rows.append([c.replace("\\|", "|") for c in cells])
                i += 1
            table(doc, rows)
            continue
        elif s.startswith("#"):
            flush()
            level = len(s) - len(s.lstrip("#"))
            doc.add_paragraph(s[level:].strip(), style={1: "Title", 2: "Heading 1"}.get(level, "Heading 2"))
        elif s.startswith("- "):
            flush()
            bullet = [s[2:]]
        elif not s:
            flush()
        elif bullet is not None and line.startswith("  "):
            bullet.append(s)
        else:
            if bullet is not None:
                flush()
            para.append(s)
        i += 1
    flush()
    doc.save(out_path)
    return out_path


if __name__ == "__main__":
    src = sys.argv[1]
    print("->", convert(src, sys.argv[2] if len(sys.argv) > 2 else re.sub(r"\.md$", ".docx", src)))
