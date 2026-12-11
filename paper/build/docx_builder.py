"""Fill the official IEEE A4 conference template with the paper content.

The template (paper/IEEE-conference-template-a4.docx, downloaded from
https://www.ieee.org/conferences/publishing/templates and re-saved by Word) is
opened, every guidance paragraph is removed, and the content is inserted with
the template's own styles:

    paper title, Author, Abstract, Keywords, Heading 1/2 (auto-numbered I., A.),
    Body Text, equation, figure caption (auto "Fig. n."), table head (auto
    "TABLE I"), table copy / table col head, references (auto "[n]").

Inline markup in text:  *italic*  **bold**  _{subscript}  ^{superscript}
Placeholders resolved before writing:
    {c:key1,key2}  citation numbers in order of first citation
    {fig:key} / {tab:key} / {alg:key} / {eq:key}  numbers in order of appearance
    {n:key}        a number from the numbers table (see numbers.py)
"""
from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Callable, Dict, List, Sequence

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
TOKEN = re.compile(r"(\*\*.+?\*\*|\*.+?\*|_\{.+?\}|\^\{.+?\})")


# --------------------------------------------------------------------------- #
# inline markup                                                                #
# --------------------------------------------------------------------------- #
def add_runs(par, text: str, size: float | None = None, italic=False, bold=False, sub=False, sup=False,
             font: str | None = None):
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            add_runs(par, part[2:-2], size, italic, True, sub, sup, font)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            add_runs(par, part[1:-1], size, True, bold, sub, sup, font)
        elif part.startswith("_{") and part.endswith("}"):
            add_runs(par, part[2:-1], size, italic, bold, True, False, font)
        elif part.startswith("^{") and part.endswith("}"):
            add_runs(par, part[2:-1], size, italic, bold, False, True, font)
        else:
            r = par.add_run(part)
            r.italic = italic or None
            r.bold = bold or None
            if sub:
                r.font.subscript = True
            if sup:
                r.font.superscript = True
            if size:
                r.font.size = Pt(size)
            if font:
                r.font.name = font
                rpr = r._r.get_or_add_rPr()
                rf = rpr.find(qn("w:rFonts"))
                for k in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
                    rf.set(qn(k), font)


def _border(el, edges: Dict[str, int]):
    """Set table/cell borders: edges = {'top': size_eighths_pt, ...}; 0 = none."""
    tag = "w:tblBorders" if el.tag == qn("w:tblPr") else "w:tcBorders"
    b = el.find(qn(tag))
    if b is None:
        b = OxmlElement(tag)
        el.append(b)
    for edge, sz in edges.items():
        e = b.find(qn(f"w:{edge}"))
        if e is None:
            e = OxmlElement(f"w:{edge}")
            b.append(e)
        e.set(qn("w:val"), "single" if sz else "nil")
        if sz:
            e.set(qn("w:sz"), str(sz))
            e.set(qn("w:space"), "0")
            e.set(qn("w:color"), "000000")


def _cell_margins(tbl, left=40, right=40):
    tblPr = tbl._tbl.tblPr
    m = OxmlElement("w:tblCellMar")
    for side, v in (("left", left), ("right", right), ("top", 0), ("bottom", 0)):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:w"), str(v))
        e.set(qn("w:type"), "dxa")
        m.append(e)
    tblPr.append(m)


# --------------------------------------------------------------------------- #
# builder                                                                      #
# --------------------------------------------------------------------------- #
class PaperBuilder:
    def __init__(self, template: Path):
        self.doc = Document(str(template))
        body = self.doc.element.body
        ch = list(body.iterchildren())
        paras = [c for c in ch if c.tag == qn("w:p")]
        txt = lambda el: "".join(t.text or "" for t in el.iter(qn("w:t")))
        self.title_p = paras[0]
        # Body-end paragraph: the last paragraph that carries the 2-column section break.
        self.anchor = None
        for el in ch:
            ppr = el.find(qn("w:pPr")) if el.tag == qn("w:p") else None
            sp = ppr.find(qn("w:sectPr")) if ppr is not None else None
            if sp is not None and sp.find(qn("w:cols")) is not None and sp.find(qn("w:cols")).get(qn("w:num")) == "2":
                self.anchor = el
        assert self.anchor is not None, "2-column body section not found"
        self.author_ps = [p for p in paras if "Given Name Surname" in txt(p)]
        # Section ends: [title | authors (3 col) | authors row 2 (3 col) | body (2 col) | tail]
        self.sect_ps = [el for el in paras if el.find(qn("w:pPr")) is not None
                        and el.find(qn("w:pPr")).find(qn("w:sectPr")) is not None]

    # -- front matter ------------------------------------------------------- #
    def set_front(self, title: str, authors: Sequence[Sequence[str]]):
        from docx.text.paragraph import Paragraph
        body = self.doc.element.body
        tp = Paragraph(self.title_p, self.doc._body)
        for r in list(tp.runs):
            r._r.getparent().remove(r._r)
        tp.add_run(title)
        # Remove the sub-title note paragraph (guidance text).
        for el in list(body.iterchildren()):
            if el.tag == qn("w:p") and "Sub-titles are not captured" in "".join(t.text or "" for t in el.iter(qn("w:t"))):
                body.remove(el)
        # Authors: one paragraph, authors separated by column breaks; author section -> len(authors) columns.
        first = self.author_ps[0]
        for p in self.author_ps[1:]:
            p.getparent().remove(p)
        ap = Paragraph(first, self.doc._body)
        for r in list(ap.runs):
            r._r.getparent().remove(r._r)
        for k, lines in enumerate(authors):
            if k:
                ap.add_run().add_break(WD_BREAK.COLUMN)
            for j, line in enumerate(lines):
                r = ap.add_run(line)
                if j == 1 or j == 2:
                    r.italic = True
                if j < len(lines) - 1:
                    r.add_break()
        # The section that ends right after the authors: set its column count.
        sect_after = [el for el in self.sect_ps if el is not self.anchor and el.getparent() is not None]
        # sect_after[0] = title section, [1] = authors row 1, [2] = authors row 2 (remove), anchor = body
        cols = sect_after[1].find(qn("w:pPr")).find(qn("w:sectPr")).find(qn("w:cols"))
        cols.set(qn("w:num"), str(len(authors)))
        row2 = sect_after[2]
        row2.getparent().remove(row2)

    def clear_body(self, keep_from_text: str = "Abstract"):
        """Remove every paragraph/table between the authors and the body-end anchor."""
        body = self.doc.element.body
        ch = list(body.iterchildren())
        start = next(i for i, el in enumerate(ch) if el.tag == qn("w:p")
                     and "".join(t.text or "" for t in el.iter(qn("w:t"))).startswith(keep_from_text))
        end = ch.index(self.anchor)
        for el in ch[start:end]:
            body.remove(el)
        # Anchor: keep only its section break (turn it into an empty Body Text paragraph).
        for r in list(self.anchor.iter(qn("w:r"))):
            r.getparent().remove(r)
        ppr = self.anchor.find(qn("w:pPr"))
        for tag in ("w:pStyle", "w:numPr"):
            e = ppr.find(qn(tag))
            if e is not None:
                ppr.remove(e)
        # Everything after the anchor (template drawing / text boxes) is guidance: remove it.
        after = ch[ch.index(self.anchor) + 1:]
        for el in after:
            if el.tag == qn("w:p"):
                body.remove(el)

    # -- body blocks -------------------------------------------------------- #
    def _new_par(self, style: str):
        p = self.doc.add_paragraph(style=style)
        self.anchor.addprevious(p._p)
        return p

    def para(self, text: str, style: str = "Body Text", size=None, align=None, first_indent=None,
             space_after=None, keep_next=False):
        p = self._new_par(style)
        add_runs(p, text, size)
        if align is not None:
            p.alignment = align
        if first_indent is not None:
            p.paragraph_format.first_line_indent = first_indent
        if space_after is not None:
            p.paragraph_format.space_after = Pt(space_after)
        if keep_next:
            p.paragraph_format.keep_with_next = True
        return p

    def abstract(self, text: str):
        p = self._new_par("Abstract")
        r = p.add_run("Abstract")
        r.italic = True
        p.add_run("—")
        add_runs(p, text)
        for r in p.runs:
            r.bold = True

    def keywords(self, text: str):
        p = self._new_par("Keywords")
        r = p.add_run("Keywords")
        r.italic = True
        p.add_run("—")
        add_runs(p, text)
        for r in p.runs:
            r.bold = True
            r.italic = True

    def heading(self, level: int, text: str):
        return self.para(text, style=f"Heading {level}")

    def equation(self, text: str, number: int):
        p = self._new_par("equation")
        add_runs(p, "\t", font="Times New Roman")
        add_runs(p, text, font="Times New Roman")
        add_runs(p, f"\t({number})", font="Times New Roman")
        return p

    def figure(self, path: Path, width_in: float, caption: str):
        p = self._new_par("Body Text")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(path), width=Inches(width_in))
        c = self._new_par("figure caption")
        add_runs(c, caption)

    def table(self, caption: str, header: Sequence[str], rows: Sequence[Sequence[str]],
              widths_in: Sequence[float], note: str | None = None, size: float = 7.5,
              bold_cells: Sequence[tuple] = ()):
        cap = self._new_par("table head")
        add_runs(cap, caption)
        cap.paragraph_format.keep_with_next = True
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        self.anchor.addprevious(t._tbl)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        _border(t._tbl.tblPr, {"top": 8, "bottom": 8, "left": 0, "right": 0, "insideH": 0, "insideV": 0})
        _cell_margins(t)
        bold = set(bold_cells)
        for i, row in enumerate([header] + [list(r) for r in rows]):
            for j, val in enumerate(row):
                cell = t.cell(i, j)
                cell.width = Inches(widths_in[j])
                p = cell.paragraphs[0]
                p.style = self.doc.styles["table col head" if i == 0 else "table copy"]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                add_runs(p, str(val), size, bold=(i, j) in bold)
                if i == 0:
                    _border(cell._tc.get_or_add_tcPr(), {"bottom": 4})
        if note:
            n = self._new_par("Body Text")
            n.paragraph_format.first_line_indent = Pt(0)
            n.paragraph_format.space_before = Pt(2)
            n.paragraph_format.space_after = Pt(6)
            add_runs(n, note, 7)
        return t

    def algorithm(self, title: str, lines: Sequence[str], width_in: float = 3.45, size: float = 7.5):
        t = self.doc.add_table(rows=2, cols=1)
        self.anchor.addprevious(t._tbl)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        _border(t._tbl.tblPr, {"top": 8, "bottom": 8, "left": 0, "right": 0, "insideH": 4, "insideV": 0})
        _cell_margins(t)
        c0 = t.cell(0, 0)
        c0.width = Inches(width_in)
        p = c0.paragraphs[0]
        p.style = self.doc.styles["table copy"]
        add_runs(p, title, size)
        c1 = t.cell(1, 0)
        c1.width = Inches(width_in)
        first = True
        for k, line in enumerate(lines, 1):
            q = c1.paragraphs[0] if first else c1.add_paragraph()
            first = False
            q.style = self.doc.styles["table copy"]
            depth = (len(line) - len(line.lstrip(" "))) // 2
            ind = 14 + 9 * depth
            q.paragraph_format.left_indent = Pt(ind)
            q.paragraph_format.first_line_indent = Pt(-ind)
            q.paragraph_format.tab_stops.add_tab_stop(Pt(ind))
            q.alignment = WD_ALIGN_PARAGRAPH.LEFT
            r = q.add_run(f"{k}:	")
            r.font.size = Pt(size - 0.5)
            add_runs(q, line.strip(), size)
        sp = self._new_par("Body Text")
        sp.paragraph_format.space_after = Pt(0)
        sp.paragraph_format.first_line_indent = Pt(0)
        f = sp.add_run("")
        f.font.size = Pt(4)

    def references(self, refs: Sequence[str]):
        for ref in refs:
            p = self._new_par("references")
            add_runs(p, ref)

    def save(self, path: Path):
        self.doc.core_properties.author = ""
        self.doc.core_properties.comments = ""
        self.doc.save(str(path))
