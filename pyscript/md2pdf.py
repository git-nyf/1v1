#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""将答辩文稿 Markdown 转换为 PDF，支持中文。"""

import re, os
from fpdf import FPDF

INPUT = r"d:\kaiwu_1v1\答辩文稿.md"
OUTPUT = r"d:\kaiwu_1v1\答辩文稿.pdf"
FONT_REG = r"C:/Windows/Fonts/msyh.ttc"
FONT_BOLD = r"C:/Windows/Fonts/msyhbd.ttc"


class MD2PDF(FPDF):
    def __init__(self):
        super().__init__("P", "mm", "A4")
        self.add_font("CN", "", FONT_REG, uni=True)
        self.add_font("CN", "B", FONT_BOLD, uni=True)
        self.set_auto_page_break(True, 22)
        self._in_code = False

    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("CN", "", 7)
        self.set_text_color(150, 150, 150)
        self.cell(0, 4, "王者荣耀 1v1 强化学习 AI — 答辩文稿", align="C")
        self.ln(6)

    def footer(self):
        self.set_y(-16)
        self.set_font("CN", "", 7)
        self.set_text_color(150, 150, 150)
        self.cell(0, 8, f"- {self.page_no()} -", align="C")

    def write_h1(self, text):
        self.ln(4)
        self.set_font("CN", "B", 18)
        self.set_text_color(41, 128, 185)
        self.multi_cell(0, 10, text)
        # underline
        y = self.get_y()
        self.set_draw_color(41, 128, 185)
        self.set_line_width(0.6)
        self.line(self.l_margin, y + 1, self.w - self.r_margin, y + 1)
        self.ln(5)

    def write_h2(self, text):
        self.ln(4)
        self.set_font("CN", "B", 13)
        self.set_text_color(44, 62, 80)
        self.multi_cell(0, 8, text)
        y = self.get_y()
        self.set_draw_color(189, 195, 199)
        self.set_line_width(0.4)
        self.line(self.l_margin, y, self.w - self.r_margin, y)
        self.ln(3)

    def write_h3(self, text):
        self.ln(2)
        self.set_font("CN", "B", 11)
        self.set_text_color(41, 128, 185)
        self.multi_cell(0, 7, text)
        self.ln(1)

    def write_body(self, text):
        if not text.strip():
            return
        self.set_font("CN", "", 10)
        self.set_text_color(44, 62, 80)
        self.multi_cell(0, 6.5, text, align="J")
        self.ln(1)

    def write_bold_body(self, text):
        """处理 **[口语稿]** 等加粗段落"""
        self.set_font("CN", "B", 10)
        self.set_text_color(44, 62, 80)
        self.multi_cell(0, 6.5, text, align="J")
        self.ln(1)

    def write_blockquote(self, text):
        self.set_fill_color(234, 242, 248)
        self.set_draw_color(41, 128, 185)
        x = self.get_x()
        y = self.get_y()
        self.set_font("CN", "", 9)
        self.set_text_color(26, 82, 118)
        # Draw left bar
        self.set_line_width(0.8)
        self.line(x + 3, y, x + 3, y + 20)
        self.set_x(x + 8)
        self.multi_cell(self.w - self.r_margin - x - 14, 5.5, text, align="J")
        self.set_line_width(0.2)
        self.ln(2)

    def write_code(self, text):
        self.set_fill_color(245, 245, 245)
        self.set_font("CN", "", 8.5)
        self.set_text_color(80, 80, 80)
        self.set_x(self.l_margin + 4)
        self.multi_cell(self.w - self.r_margin - self.l_margin - 8, 5, text, align="L")
        self.ln(1)

    def write_hr(self):
        self.ln(3)
        self.set_draw_color(200, 200, 200)
        y = self.get_y()
        self.line(self.l_margin, y, self.w - self.r_margin, y)
        self.ln(3)


def parse_and_build():
    with open(INPUT, "r", encoding="utf-8") as f:
        lines = f.readlines()

    pdf = MD2PDF()
    pdf.set_left_margin(22)
    pdf.set_right_margin(22)
    pdf.add_page()

    i = 0
    in_table = False
    in_code = False
    in_blockquote = False
    blockquote_lines = []
    table_rows = []
    table_col_widths = []
    page_break_next = False

    while i < len(lines):
        line = lines[i].rstrip()

        # Page break marker
        if '<div class="page-break">' in line or (page_break_next and not line.strip()):
            pass  # handled after h1

        # Empty line
        if not line.strip():
            if in_table:
                _render_table(pdf, table_rows, table_col_widths)
                in_table = False
                table_rows = []
                table_col_widths = []
            if in_blockquote:
                _render_blockquote(pdf, blockquote_lines)
                in_blockquote = False
                blockquote_lines = []
            pdf.ln(1)
            i += 1
            continue

        # Horizontal rule
        if line.strip() == "---":
            pdf.write_hr()
            i += 1
            continue

        # Code block
        if line.strip().startswith("```"):
            if in_code:
                in_code = False
            else:
                in_code = True
            i += 1
            continue

        if in_code:
            pdf.write_code(line)
            i += 1
            continue

        # Headers
        if line.startswith("# ") and not line.startswith("## "):
            pdf.write_h1(line[2:])
            # next hr means new page for major sections
            if i + 1 < len(lines) and lines[i + 1].strip() == "---":
                page_break_next = True
            i += 1
            continue

        if line.startswith("## "):
            pdf.write_h2(line[3:])
            i += 1
            continue

        if line.startswith("### "):
            pdf.write_h3(line[4:])
            i += 1
            continue

        # Blockquote
        if line.startswith("> "):
            in_blockquote = True
            blockquote_lines.append(line[2:])
            i += 1
            continue
        if in_blockquote and line.startswith(">"):
            blockquote_lines.append(line[1:].lstrip())
            i += 1
            continue

        # Table
        if "|" in line and line.strip().startswith("|"):
            if not in_table:
                in_table = True
                table_rows = []
                table_col_widths = []
            # Check if separator row
            if re.match(r"^\|[\s\-:|]+\|$", line.strip()):
                i += 1
                continue
            cells = [c.strip() for c in line.strip().split("|")[1:-1]]
            table_rows.append(cells)
            # Track max col width
            while len(table_col_widths) < len(cells):
                table_col_widths.append(0)
            for ci, c in enumerate(cells):
                table_col_widths[ci] = max(table_col_widths[ci], pdf.get_string_width(c) + 4)
            i += 1
            continue

        # Regular paragraph - check for inline formatting
        text = line.strip()
        # Remove markdown bold markers for rendering
        # Handle bold text
        if text.startswith("**") and "**" in text[2:]:
            # Bold-heavy line (like **[口语稿]**)
            text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
            pdf.write_bold_body(text)
        else:
            text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
            text = re.sub(r"\*(.+?)\*", r"\1", text)
            text = re.sub(r"`(.+?)`", r"\1", text)
            # handle <br> tags
            text = text.replace("<br>", "\n")
            pdf.write_body(text)

        i += 1

    # Flush remaining table
    if in_table and table_rows:
        _render_table(pdf, table_rows, table_col_widths)

    pdf.output(OUTPUT)
    print(f"PDF saved to {OUTPUT}")


def _render_table(pdf, rows, col_widths):
    if not rows:
        return
    usable = pdf.w - pdf.l_margin - pdf.r_margin
    if col_widths:
        total = sum(col_widths)
        if total < usable:
            scale = usable / total
            col_widths = [w * scale for w in col_widths]
        else:
            # Equal distribution if too wide
            col_widths = [usable / len(col_widths)] * len(col_widths)

    pdf.set_font("CN", "B", 8.5)
    pdf.set_text_color(255, 255, 255)
    pdf.set_fill_color(41, 128, 185)
    for ci, cell in enumerate(rows[0]):
        w = col_widths[ci] if ci < len(col_widths) else usable / len(rows[0])
        pdf.cell(w, 7, cell, border=0, fill=True)
    pdf.ln()

    for ri, row in enumerate(rows[1:], 1):
        if ri % 2 == 0:
            pdf.set_fill_color(248, 249, 250)
        else:
            pdf.set_fill_color(255, 255, 255)
        pdf.set_text_color(44, 62, 80)
        pdf.set_font("CN", "", 8.5)
        for ci, cell in enumerate(row):
            w = col_widths[ci] if ci < len(col_widths) else usable / len(row)
            pdf.cell(w, 6.5, cell, border=0, fill=True)
        pdf.ln()
    pdf.ln(3)


def _render_blockquote(pdf, lines):
    text = " ".join(lines)
    pdf.write_blockquote(text)


if __name__ == "__main__":
    parse_and_build()
