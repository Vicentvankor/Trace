#!/usr/bin/env python3
"""Render the current Markdown paper draft into a simple readable PDF.

This is a fallback renderer for local review when a full LaTeX toolchain is not
available. It is not intended to replace the final LaTeX build.
"""

from __future__ import annotations

import re
from pathlib import Path

from fpdf import FPDF


INPUT = Path("docs/paper_draft_v1.md")
OUTPUT = Path("paper/paper_draft_v1_review.pdf")
FONT_REGULAR = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
FONT_MONO = "/System/Library/Fonts/SFNSMono.ttf"


def clean_inline(text: str) -> str:
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = text.replace("**", "")
    return text


class PaperPDF(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("ArialUnicode", "", 8)
        self.set_text_color(100, 100, 100)
        self.cell(0, 8, "TCMC paper draft v1", align="R")
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font("ArialUnicode", "", 8)
        self.set_text_color(100, 100, 100)
        self.cell(0, 10, str(self.page_no()), align="C")


def add_wrapped(pdf: PaperPDF, text: str, size: int = 10, style: str = "", indent: int = 0):
    pdf.set_font("ArialUnicode", style, size)
    pdf.set_text_color(20, 20, 20)
    width = 180 - indent
    if indent:
        pdf.set_x(15 + indent)
    pdf.multi_cell(width, 5.2, clean_inline(text))


def render() -> None:
    text = INPUT.read_text()
    pdf = PaperPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_font("ArialUnicode", "", FONT_REGULAR, uni=True)
    pdf.add_font("ArialUnicode", "B", FONT_BOLD, uni=True)
    pdf.add_font("MonoUnicode", "", FONT_MONO, uni=True)
    pdf.add_page()
    pdf.set_margins(15, 15, 15)

    in_code = False
    for raw in text.splitlines():
        line = raw.rstrip()
        if line.startswith("```"):
            in_code = not in_code
            if not in_code:
                pdf.ln(2)
            continue
        if in_code:
            pdf.set_font("MonoUnicode", "", 8)
            pdf.set_text_color(50, 50, 50)
            pdf.multi_cell(180, 4.5, line[:140])
            continue
        if not line.strip():
            pdf.ln(2)
            continue
        if line.startswith("# "):
            pdf.set_font("ArialUnicode", "B", 18)
            pdf.multi_cell(180, 8, clean_inline(line[2:]))
            pdf.ln(2)
        elif line.startswith("## "):
            pdf.ln(3)
            pdf.set_font("ArialUnicode", "B", 14)
            pdf.multi_cell(180, 7, clean_inline(line[3:]))
            pdf.ln(1)
        elif line.startswith("### "):
            pdf.ln(2)
            pdf.set_font("ArialUnicode", "B", 12)
            pdf.multi_cell(180, 6, clean_inline(line[4:]))
        elif line.startswith("- "):
            add_wrapped(pdf, "- " + line[2:], size=10, indent=4)
        elif re.match(r"^\d+\. ", line):
            add_wrapped(pdf, line, size=10, indent=4)
        elif line.startswith("|"):
            pdf.set_font("MonoUnicode", "", 7.5)
            pdf.set_text_color(30, 30, 30)
            pdf.multi_cell(180, 4.2, line[:170])
        else:
            add_wrapped(pdf, line, size=10)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(OUTPUT))
    print(f"[saved] {OUTPUT}")


if __name__ == "__main__":
    render()
