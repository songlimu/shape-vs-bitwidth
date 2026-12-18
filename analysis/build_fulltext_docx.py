# -*- coding: utf-8 -*-
"""Build the merged manuscript Word file (论文全文_v2.md -> 小模型形状量化_论文_v2.docx) with figures."""
import os
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.table import _Cell

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "论文全文_v2.md")
OUT = os.path.join(ROOT, "小模型形状量化_论文_v2.docx")


def set_font(run, size=10.5, bold=False, italic=False, mono=False):
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.name = "Consolas" if mono else "Times New Roman"
    rPr = run._element.get_or_add_rPr()
    rf = rPr.find(qn("w:rFonts"))
    if rf is None:
        rf = rPr.makeelement(qn("w:rFonts"), {})
        rPr.append(rf)
    rf.set(qn("w:eastAsia"), "宋体")
    if mono:
        rf.set(qn("w:ascii"), "Consolas")
        rf.set(qn("w:hAnsi"), "Consolas")


def para(doc, text, size=10, bold=False, italic=False, mono=False, center=False):
    if not mono:
        text = text.replace("**", "").replace("*", "").replace("`", "")
    p = doc.add_paragraph()
    r = p.add_run(text)
    set_font(r, size, bold, italic, mono)
    p.paragraph_format.space_after = Pt(2)
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return p


def table(doc, rows, size=8.5):
    ncol = max(len(r) for r in rows)
    t = doc.add_table(rows=0, cols=ncol)
    t.style = "Table Grid"
    for i, row in enumerate(rows):
        rr = t.add_row()
        for j, tc in enumerate(rr._tr.tc_lst):
            c = _Cell(tc, t)
            run = c.paragraphs[0].add_run(str(row[j]) if j < len(row) else "")
            set_font(run, size, bold=(i == 0))
    doc.add_paragraph()


def emit(doc, md):
    lines = md.splitlines()
    # merge 3-space continuation lines of list items into the previous line
    merged = []
    for ln in lines:
        if ln.startswith("   ") and not ln.startswith("    ") and merged and merged[-1].strip() \
                and not merged[-1].lstrip().startswith(("|", "```")):
            merged[-1] = merged[-1].rstrip() + " " + ln.strip()
        else:
            merged.append(ln)
    lines = merged
    i, buf = 0, []
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            if buf:
                para(doc, " ".join(buf)); buf = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                para(doc, lines[i], size=9, mono=True)
                i += 1
            i += 1
            continue
        if ln.startswith("!FIG "):
            if buf:
                para(doc, " ".join(buf)); buf = []
            body = ln[5:]
            path, cap = [x.strip() for x in body.split("|", 1)]
            img = os.path.join(ROOT, path.replace("/", os.sep))
            if os.path.exists(img):
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.add_run().add_picture(img, width=Cm(15.5))
            para(doc, cap, size=9, italic=True, center=True)
            i += 1
            continue
        if re.match(r"^\*\*Table \d+\.\*\*", ln.strip()):
            if buf:
                para(doc, " ".join(buf)); buf = []
            para(doc, ln.strip().replace("**", ""), size=9)
            i += 1
            continue
        if re.match(r"^#{1,3} ", ln):
            if buf:
                para(doc, " ".join(buf)); buf = []
            lvl = len(ln.split(" ")[0])
            txt = ln.lstrip("#").strip()
            para(doc, txt, size={1: 14.5, 2: 12, 3: 11}.get(lvl, 11), bold=True)
            i += 1
            continue
        if ln.strip().startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[-: |]+\|\s*$", lines[i + 1]):
            if buf:
                para(doc, " ".join(buf)); buf = []
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                if not re.match(r"^\s*\|[-: |]+\|\s*$", lines[i]):
                    rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            table(doc, rows)
            continue
        if ln.startswith("    ") or ln.startswith("\t"):
            if buf:
                para(doc, " ".join(buf)); buf = []
            para(doc, ln.strip(), size=9, mono=True)
            i += 1
            continue
        if ln.strip() == "---" or ln.strip() == "":
            if buf:
                para(doc, " ".join(buf)); buf = []
            i += 1
            continue
        if re.match(r"^\d+\. ", ln.strip()) and not buf:
            para(doc, ln.strip())
            i += 1
            continue
        if ln.startswith("- ") and not buf:
            para(doc, "\u2022 " + ln[2:])
            i += 1
            continue
        buf.append(ln.strip())
        i += 1
    if buf:
        para(doc, " ".join(buf))


def main():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)   # A4
    sec.left_margin = sec.right_margin = Cm(1.9)
    sec.top_margin = sec.bottom_margin = Cm(2.0)
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(10)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    with open(SRC, encoding="utf-8") as f:
        md = f.read()
    emit(doc, md)
    doc.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
