"""Export the generated report to Word with readable tables and stable pagination.

Run python src/build_report.py, then python src/export_docx.py. Render and inspect
all pages after any layout change; structural tests do not replace visual QA.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
SRC = REPORTS / "report_draft.md"
OUT = REPORTS / "report_final.docx"
INLINE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*\s][^*]*\*)")
IMAGE = re.compile(r"^!\[[^\]]*\]\(([^)]+)\)\s*$")
TABLE_SEP = re.compile(r"^\|?\s*:?-{3,}")


def add_inline(par, text: str, italic: bool = False) -> None:
    """Render inline emphasis/code, including code nested in italic notes."""
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = par.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = par.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            add_inline(par, part[1:-1], italic=True)
            continue
        else:
            run = par.add_run(part)
        if italic:
            run.italic = True


def split_row(line: str) -> list[str]:
    """Cells of the report's Markdown pipe tables."""
    return [c.strip() for c in line.strip().strip("|").split("|")]


def widths_for(rows: list[list[str]], total: float = 6.5) -> list[float]:
    """Allocate space to long labels rather than equally sizing numeric columns."""
    head = rows[0]
    n = max(len(row) for row in rows)
    if head[:3] == ["Issue", "Rows affected", "Fix"]:
        values = [2.15, .75, 3.6]
    elif head[0] == "#":
        values = [.3, 2.2, 2.1, 1.25, .65]
    elif head[:2] == ["Method", "Cut-off"] and n == 8:
        values = [1.8, .75, .55, .7, .65, .4, .7, .95]
    elif head[0] == "case":
        values = [2.7, .76, .76, .76, .76, .76]
    elif head[0] == "Case" and n == 6:
        values = [.6, 1.0, 1.2, 1.0, .8, 1.9]
    elif head[:2] == ["k", "Question added"]:
        values = [.35, 2.2, 1.15, 1.15, 1.15]
    elif head[0] == "Encoding":
        values = [2.6] + [.975] * (n - 1)
    elif head[0] == "C_FN : C_FP":
        values = [1.0] + [1.375] * (n - 1)
    elif n >= 7:
        first = 1.15 if head[0] == "Rule" else 1.8
        values = [first] + [(total - first) / (n - 1)] * (n - 1)
    elif n == 2:
        values = [3.9, 2.6]
    else:
        values = [2.4] + [(total - 2.4) / (n - 1)] * (n - 1)
    if len(values) != n:
        values = [total / n] * n
    return [v * total / sum(values) for v in values]


def add_table(doc, rows: list[list[str]]) -> None:
    """Repeat headers, keep rows intact and keep short tables together."""
    n = max(len(row) for row in rows)
    widths = widths_for(rows)
    if doc.paragraphs:
        doc.paragraphs[-1].paragraph_format.keep_with_next = True
    table = doc.add_table(rows=len(rows), cols=n)
    table.style = "Table Grid"
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for col, width in zip(table.columns, widths):
        col.width = Inches(width)
    borders = OxmlElement("w:tblBorders")
    for name in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        edge = OxmlElement("w:" + name)
        for key, value in {"val": "single", "sz": "4", "color": "D9D9D9"}.items():
            edge.set(qn("w:" + key), value)
        borders.append(edge)
    table._tbl.tblPr.append(borders)
    height = sum(max(math.ceil(len(re.sub(r"[*`]", "", cell)) / max(4, widths[j] * 17))
                     for j, cell in enumerate(row)) * .15 + .06 for row in rows)
    keep_table = len(rows) <= 14 and height < 4.7
    aliases = {"case": "Case", "rows_in": "Input rows", "rows_out": "Output rows",
               "blank_skipped": "Blanks skipped", "ids_generated": "IDs generated", "all_checks_pass": "Checks pass"}
    for i, row in enumerate(rows):
        trpr = table.rows[i]._tr.get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
        if i == 0:
            trpr.append(OxmlElement("w:tblHeader"))
        for j in range(n):
            cell = table.cell(i, j)
            cell.width = Inches(widths[j])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cell.text = ""
            value = row[j] if j < len(row) else ""
            if i == 0:
                value = aliases.get(value, value)
            par = cell.paragraphs[0]
            add_inline(par, value)
            pf = par.paragraph_format
            pf.space_before = pf.space_after = Pt(0)
            pf.line_spacing = 1.05
            pf.keep_with_next = (i == 0 or (keep_table and i < len(rows) - 1))
            if i > 0 and re.fullmatch(r"[-+₹INR\d.,% :]+", value.strip()):
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in par.runs:
                run.font.size = Pt(8 if i == 0 and n >= 7 else 9)
                run.font.color.rgb = RGBColor.from_string("FFFFFF" if i == 0 else "000000")
                run.bold = i == 0 or bool(run.bold)
            shading = OxmlElement("w:shd")
            shading.set(qn("w:fill"), "203B53" if i == 0 else "F3F5F7" if i % 2 else "FFFFFF")
            cell._tc.get_or_add_tcPr().append(shading)
            margins = OxmlElement("w:tcMar")
            for name, amount in [("top", "45"), ("bottom", "45"), ("left", "60"), ("right", "60")]:
                edge = OxmlElement("w:" + name)
                edge.set(qn("w:w"), amount)
                edge.set(qn("w:type"), "dxa")
                margins.append(edge)
            cell._tc.get_or_add_tcPr().append(margins)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(3)
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.line_spacing = Pt(3)


def convert(src: Path = SRC, out: Path = OUT) -> dict:
    """Convert Markdown, preserving every table value and figure."""
    doc = Document()
    section = doc.sections[0]
    section.top_margin = section.bottom_margin = Inches(.8)
    section.left_margin = section.right_margin = Inches(1)
    for name in ["Normal", "Title", "Subtitle", "Heading 1", "Heading 2", "Heading 3"]:
        style = doc.styles[name]
        style.font.name = "Calibri"
        style.font.color.rgb = RGBColor(0, 0, 0)
        for border in list(style.element.iter(qn("w:pBdr"))):
            border.getparent().remove(border)
    normal = doc.styles["Normal"]
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.1
    doc.styles["Title"].font.size = Pt(23)
    doc.styles["Heading 1"].font.size = Pt(14)
    doc.styles["Heading 2"].font.size = Pt(12)
    lines = src.read_text(encoding="utf-8").splitlines()
    counts = {"headings": 0, "tables": 0, "images": 0, "paragraphs": 0}
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if line == "<!-- pagebreak -->":
            doc.add_page_break()
            i += 1
            continue
        quote = line.startswith(">")
        if quote:
            line = re.sub(r"^>\s?", "", line)
        if not line.strip():
            i += 1
            continue
        match = re.match(r"^(#{1,3})\s+(.*)$", line)
        if match:
            par = doc.add_heading(match.group(2).replace("**", ""), level=len(match.group(1)) - 1 if len(match.group(1)) > 1 else 0)
            for border in list(par._p.iter(qn("w:pBdr"))):
                border.getparent().remove(border)
            counts["headings"] += 1
            i += 1
            continue
        if line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                if not TABLE_SEP.match(lines[i]):
                    block.append(split_row(lines[i]))
                i += 1
            add_table(doc, block)
            counts["tables"] += 1
            continue
        match = IMAGE.match(line)
        if match:
            img = (src.parent / match.group(1)).resolve()
            with Image.open(img) as bitmap:
                width = min(6.5, 7.9 * bitmap.width / bitmap.height)
            doc.add_picture(str(img), width=Inches(width))
            par = doc.paragraphs[-1]
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.keep_with_next = True
            counts["images"] += 1
            i += 1
            continue
        match = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", line)
        if match:
            style = "List Number" if match.group(2)[0].isdigit() else "List Bullet"
            add_inline(doc.add_paragraph(style=style), match.group(3))
            i += 1
            continue
        par = doc.add_paragraph()
        add_inline(par, line)
        if quote:
            par.paragraph_format.left_indent = Inches(.15)
            par.paragraph_format.space_after = Pt(2)
        if line.startswith("*Figure"):
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.keep_together = True
            for run in par.runs:
                run.font.size = Pt(9)
        if line.startswith("**") and line.endswith("**"):
            par.paragraph_format.keep_with_next = True
        counts["paragraphs"] += 1
        i += 1
    doc.save(out)
    return counts


def main() -> dict:
    """Regenerate the Word report from its Markdown source."""
    counts = convert()
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.1f} MB): {counts}")
    return counts


if __name__ == "__main__":
    main()
