"""Final_Report.md -> Final_Report_IEEE.docx in the official IEEE conference template (A4, two columns).

  python docs/build_ieee_report.py [repo-url]     # then export the PDF with Word (see the end of this file)

Template: docs/ieee_template.docx = IEEE's conference-template-a4.docx opened in Word and saved as a normal .docx
(IEEE ships it in the "Strict Open XML" variant, which python-docx cannot read). Every paragraph uses the template's own
styles, so fonts, sizes, spacing and the numbering of headings, figures, tables and references are IEEE's.
The Markdown is our report dialect plus: "@author Name | roll | email", "@affiliation dept | organisation | city",
"Table: TABLE I. caption" before a table, and "![Fig. 1. caption](path){wide}" ({wide} = across both columns).
shortcut: tables are single-column only, add a {wide} table mode if a report needs one.
"""
import copy
import os
import re
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, Twips

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
COL_W, PAGE_W = Cm(8.55), Cm(17.7)  # one column / both columns of the template's text area
ROMAN = [None, "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


def runs(par, text, italic_all=False):
    """**x** and *x* -> italic (IEEE uses italic run-in heads, not bold), the rest plain."""
    text = text.replace("\\*", "\x01")
    for part in re.split(r"(\*\*.+?\*\*|\*[^*\s][^*]*\*)", text):
        if not part:
            continue
        m = re.fullmatch(r"\*\*(.+)\*\*|\*(.+)\*", part)
        r = par.add_run((m.group(1) or m.group(2) if m else part).replace("\x01", "*"))
        if m or italic_all:
            r.italic = True
    return par


def sect_break(par, sect_pr):
    """End a section at this paragraph (its sectPr describes the section that ends here)."""
    par._p.get_or_add_pPr().append(copy.deepcopy(sect_pr))


def build(md_path, out_path, repo_url=""):
    doc = Document(os.path.join(HERE, "ieee_template.docx"))
    body = doc.element.body
    tpl = list(doc.paragraphs)
    title_p, title_end = tpl[0], tpl[3]
    authors_sect = tpl[8]._p.pPr.find(qn("w:sectPr"))
    two_col = tpl[89]._p.pPr.find(qn("w:sectPr"))
    assert title_p.style.name == "paper title" and two_col.find(qn("w:cols")).get(qn("w:num")) == "2", "template changed"
    one_col = copy.deepcopy(two_col)
    one_col.find(qn("w:cols")).attrib.pop(qn("w:num"))
    table_pr = copy.deepcopy(doc.tables[0]._tbl.tblPr)
    for el in list(body):  # drop the template's sample text; keep the title and the paragraph that ends its section
        if el not in (title_p._p, title_end._p) and el.tag != qn("w:sectPr"):
            body.remove(el)
    end = title_end._p.pPr.find(qn("w:sectPr"))  # no "(c) 20XX IEEE" first-page footer on a course report
    for tag in ("w:footerReference", "w:titlePg"):
        for el in end.findall(qn(tag)):
            end.remove(el)
    body.replace(body.find(qn("w:sectPr")), copy.deepcopy(two_col))  # the document ends in the two-column section

    lines = open(md_path, encoding="utf8").read().splitlines()
    authors = [[x.strip() for x in l[8:].split("|")] for l in lines if l.startswith("@author ")]
    aff = next([x.strip() for x in l[13:].split("|")] for l in lines if l.startswith("@affiliation "))
    for r in title_p.runs:
        r._r.getparent().remove(r._r)
    title_p.add_run(next(l[2:] for l in lines if l.startswith("# ")))
    # Authors: the template's own three-column section, one author per column
    for i, (name, _roll, email) in enumerate(authors):
        p = doc.add_paragraph(style="Author")
        p.paragraph_format.space_before = Pt(0)  # same top in all three columns
        if i:
            p.add_run().add_break(WD_BREAK.COLUMN)
        for k, line in enumerate([name] + aff + [email]):
            r = p.add_run(line)
            r.font.size = Pt(9)
            r.italic = k in (1, 2)
            if k < len(aff) + 1:
                r.add_break()
    sect_break(doc.add_paragraph(), authors_sect)

    fig_no = tab_no = 0
    last = None  # the last body paragraph, for section breaks before wide figures
    i, para, bullet = 0, [], None

    def flush():
        nonlocal para, bullet, last
        if bullet is not None:
            last = runs(doc.add_paragraph(style="bullet list"), " ".join(bullet))
        elif para:
            text = " ".join(para)
            m = re.match(r"\*\*(Abstract|Index Terms|Keywords)—\*\*\s*(.*)", text)
            if m:
                key = "Abstract" if m.group(1) == "Abstract" else "Keywords"
                last = doc.add_paragraph(style=key)
                last.add_run(key).italic = True
                last.add_run("—" + m.group(2))
            else:
                last = runs(doc.add_paragraph(style="Body Text"), text)
        para, bullet = [], None

    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if s.startswith(("@", "# ")):
            pass
        elif s.startswith("!["):
            flush()
            cap, path, wide = re.match(r"!\[(.*?)\]\((.*?)\)(\{wide\})?", s).groups()
            fig_no += 1
            assert cap.startswith(f"Fig. {fig_no}. "), f"figure numbering: {cap[:20]}"
            if wide:
                sect_break(last, two_col)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.keep_with_next = True
            p.add_run().add_picture(os.path.join(ROOT, path), width=PAGE_W if wide else COL_W)
            last = doc.add_paragraph(cap.split(". ", 2)[2], style="figure caption")  # the style writes "Fig. n."
            if wide:
                last.alignment = WD_ALIGN_PARAGRAPH.CENTER
                sect_break(last, one_col)
        elif s.startswith("Table: "):
            flush()
            tab_no += 1
            assert s[7:].startswith(f"TABLE {ROMAN[tab_no]}. "), f"table numbering: {s[7:30]}"
            doc.add_paragraph(s[7:].split(". ", 1)[1], style="table head").paragraph_format.keep_with_next = True  # the style writes "TABLE n."
            rows = []
            i += 1
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip()[1:-1].split("|")]
                if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            n = len(rows[0])
            plain = [[re.sub(r"\*", "", c) for c in r] for r in rows]
            word_cm = lambda w: 0.42 + sum(0.19 if ch.isupper() or ch in "_%" else 0.135 for ch in w)  # noqa: E731, 8 pt Times + cell padding
            need = [Cm(max(word_cm(w) for r in plain for w in (r[c].split() or [""]))).twips for c in range(n)]
            weight = [max(6, min(34, max(len(r[c]) for r in plain))) for c in range(n)]
            widths = [max(need[c], int(COL_W.twips * weight[c] / sum(weight))) for c in range(n)]
            over = sum(widths) - COL_W.twips  # take the excess from the columns that have slack
            slack = [w - m for w, m in zip(widths, need)]
            if over > 0 and sum(slack) > 0:
                widths = [int(w - over * sl / sum(slack)) for w, sl in zip(widths, slack)]
            t = doc.add_table(rows=len(rows), cols=n)
            t._tbl.replace(t._tbl.tblPr, copy.deepcopy(table_pr))
            for ri, r in enumerate(rows):
                for ci in range(n):
                    cell = t.cell(ri, ci)
                    cell.width = Twips(widths[ci])
                    p = cell.paragraphs[0]
                    p.style = doc.styles["table col head" if ri == 0 else "table copy"]
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ri == 0 else WD_ALIGN_PARAGRAPH.LEFT
                    p.paragraph_format.keep_with_next = len(rows) <= 9 and ri < len(rows) - 1  # short tables stay whole
                    runs(p, r[ci])
            if len(rows) > 9:  # a long table may continue in the next column: repeat its header row there
                t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
            gap = doc.add_paragraph()  # breathing room under the table
            gap.paragraph_format.space_after = Pt(0)
            gap.paragraph_format.line_spacing = Pt(6)
            continue
        elif s.startswith("## "):
            flush()
            head = s[3:]
            if head == "References":
                doc.add_paragraph(head, style="Heading 5").paragraph_format.keep_with_next = True
                for ref in lines[i + 1:]:
                    if ref.strip():
                        last = runs(doc.add_paragraph(style="references"), re.sub(r"^\[\d+\]\s*", "", ref.strip()))  # style numbers them
                        if "Available:" in ref:  # justified lines with a long URL leave wide gaps
                            last.alignment = WD_ALIGN_PARAGRAPH.LEFT
                sect_break(last, two_col)  # a section break at the very end makes Word balance the last page's columns
                tail = doc.add_paragraph()  # the empty last section needs a paragraph: make it too small to start a new page
                tail.paragraph_format.space_after = tail.paragraph_format.space_before = Pt(0)
                tail.paragraph_format.line_spacing = Pt(1)
                tail.add_run().font.size = Pt(1)
                break
            last = doc.add_paragraph(head, style="Heading 5" if head == "Acknowledgment" else "Heading 1")
        elif s.startswith("### "):
            flush()
            last = doc.add_paragraph(s[4:], style="Heading 2")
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

    text = "\n".join(p.text for p in doc.paragraphs)
    if repo_url:
        fix = lambda t: t.replace("{{REPO_URL}}", repo_url)  # noqa: E731
    else:  # no address yet: say where it is without printing a placeholder
        fix = lambda t: t.replace("in the project repository: {{REPO_URL}}.", "in the project's public GitHub repository.")  # noqa: E731
    for p in doc.paragraphs:
        for r in p.runs:
            if "{{REPO_URL}}" in r.text:
                r.text = fix(r.text)
    assert "{{" not in "\n".join(p.text for p in doc.paragraphs), "unfilled placeholder"
    doc.save(out_path)
    print(f"-> {out_path}: {fig_no} figures, {len(doc.tables)} tables, {len(text.split())} words")


if __name__ == "__main__":
    build(os.path.join(ROOT, "Final_Report.md"), os.path.join(ROOT, "Final_Report_IEEE.docx"), sys.argv[1] if len(sys.argv) > 1 else "")
    # PDF: Word -> Save As PDF, or in PowerShell:
    #   $w = New-Object -ComObject Word.Application; $d = $w.Documents.Open("<full path>\Final_Report_IEEE.docx")
    #   $d.ExportAsFixedFormat("<full path>\Final_Report_IEEE.pdf", 17); $d.Close($false); $w.Quit()
