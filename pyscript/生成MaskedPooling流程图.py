#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
生成 Masked Mean/Max Pooling 流程 SVG 示意图。
"""

import os

BASE = os.path.dirname(os.path.abspath(__file__))
OUTPUT = os.path.join(BASE, "MaskedPooling流程图.svg")

PW, PH = 920, 340
FONT = "sans-serif"

# 配色
LIVE_BG = "#d5f5e3"; LIVE_BD = "#27ae60"
DEAD_BG = "#f5f5f5"; DEAD_BD = "#cccccc"
MASK_BG = "#fef9e7"; MASK_BD = "#f39c12"
MEAN_BG = "#d6eaf8"; MEAN_BD = "#2980b9"
MAX_BG  = "#e8daef"; MAX_BD  = "#8e44ad"
OUT_BG  = "#fdedec"; OUT_BD  = "#e74c3c"
ARROW   = "#888888"
TXT     = "#2c3e50"
SUBTLE  = "#777777"
WHITE   = "#ffffff"


def _esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _mid(x, w): return x + w / 2


def _rect(x, y, w, h, rx=4, fill=WHITE, stroke="#ccc", sw=1.0):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
            f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')


def _txt(x, y, s, size=12, c=TXT, anchor="start", bold=False):
    w = ' font-weight="bold"' if bold else ""
    return f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{c}" text-anchor="{anchor}"{w}>{_esc(s)}</text>'


def _arrow(x1, y1, x2, y2, c=ARROW, sw=1.5):
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{c}" stroke-width="{sw}" marker-end="url(#arrow)"/>')


def _unit_slot(x, y, w, h, alive, label):
    bg = LIVE_BG if alive else DEAD_BG
    bd = LIVE_BD if alive else DEAD_BD
    rows = []
    rows.append(_rect(x, y, w, h, rx=5, fill=bg, stroke=bd, sw=1.5))
    rows.append(_txt(_mid(x, w), y + h/2 + 4, label, size=11, c=bd if alive else SUBTLE, anchor="middle"))
    return "\n".join(rows)


def _svg():
    a = []
    a.append(f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{PW}" height="{PH}" viewBox="0 0 {PW} {PH}">
<defs>
  <marker id="arrow" markerWidth="7" markerHeight="5" refX="7" refY="2.5" orient="auto">
    <polygon points="0 0, 7 2.5, 0 5" fill="{ARROW}"/>
  </marker>
</defs>
<rect width="{PW}" height="{PH}" fill="{WHITE}"/>''')

    a.append(_txt(24, 34, "Masked Mean / Max Pooling", size=17, bold=True))
    a.append(_txt(24, 54, "model.py:348-362", size=11, c=SUBTLE))

    # ── 三列布局 ──
    # 左列: 输入 slots + mask（x=30 ~ 390）
    # 中列: Mean (上) / Max (下)（x=430 ~ 600）
    # 右列: Concat 输出（x=660 ~ 870）

    left_x = 30;   left_w = 360
    mid_x  = 430;  mid_w  = 170
    out_x  = 660;  out_w  = 210

    left_cx = _mid(left_x, left_w)

    # ===== 左列：输入区 =====
    a.append(_txt(left_cx, 90, "可变数量实体 (per-unit state, 32维)", size=11, anchor="middle", c=SUBTLE))

    # 4 个 slot
    sw, sh = 68, 46
    sg = 12
    sx_start = left_x + (left_w - (sw * 4 + sg * 3)) / 2
    slot_y = 108
    slot_data = [(True, "兵 #1"), (True, "兵 #2"), (False, "空位"), (True, "兵 #4")]
    for i, (alive, label) in enumerate(slot_data):
        sx = sx_start + i * (sw + sg)
        a.append(_unit_slot(sx, slot_y, sw, sh, alive, label))

    # mask 行
    mask_y = 180
    mw, mh = 68, 46
    mx_start = sx_start
    a.append(_txt(left_cx, mask_y - 12, "mask", size=12, anchor="middle", bold=True, c=MASK_BD))
    for i, (alive, _) in enumerate(slot_data):
        mx = mx_start + i * (sw + sg)
        val = "1" if alive else "0"
        a.append(_rect(mx, mask_y, mw, mh, rx=5, fill=MASK_BG, stroke=MASK_BD, sw=1.5))
        a.append(_txt(_mid(mx, mw), mask_y + mh/2 + 4, val, size=14, c=MASK_BD, anchor="middle", bold=True))

    # 竖向下箭头
    for i in range(4):
        cx = mx_start + i * (sw + sg) + mw / 2
        a.append(f'<line x1="{cx}" y1="{slot_y + sh}" x2="{cx}" y2="{mask_y}" '
                 f'stroke="{ARROW}" stroke-width="1" stroke-dasharray="3,2"/>')

    # 右向分叉箭头
    fork_from_x = mx_start + mw * 4 + sg * 3 + 15
    fork_from_y = mask_y + mh / 2
    a.append(_arrow(fork_from_x, fork_from_y, mid_x, 140))
    a.append(_arrow(fork_from_x, fork_from_y, mid_x, 250))
    a.append(_txt(fork_from_x + 5, 125, "Mean", size=11, c=MEAN_BD, bold=True))
    a.append(_txt(fork_from_x + 5, 265, "Max", size=11, c=MAX_BD, bold=True))

    # ===== 中列：Mean Pooling =====
    my1 = 90
    mh1 = 100
    a.append(_rect(mid_x, my1, mid_w, mh1, rx=7, fill=MEAN_BG, stroke=MEAN_BD, sw=1.8))
    a.append(_txt(_mid(mid_x, mid_w), my1 + 26, "Mean Pooling", size=14, anchor="middle", bold=True, c=MEAN_BD))
    a.append(_txt(_mid(mid_x, mid_w), my1 + 50, "sum / valid_count", size=11, anchor="middle", c=TXT))
    a.append(_txt(_mid(mid_x, mid_w), my1 + 70, "仅对存活单位求均值", size=10, anchor="middle", c=SUBTLE))
    a.append(_txt(_mid(mid_x, mid_w), my1 + 88, "输出 32 维", size=11, anchor="middle", c=MEAN_BD, bold=True))

    # ===== 中列：Max Pooling =====
    my2 = 220
    mh2 = 100
    a.append(_rect(mid_x, my2, mid_w, mh2, rx=7, fill=MAX_BG, stroke=MAX_BD, sw=1.8))
    a.append(_txt(_mid(mid_x, mid_w), my2 + 26, "Max Pooling", size=14, anchor="middle", bold=True, c=MAX_BD))
    a.append(_txt(_mid(mid_x, mid_w), my2 + 50, "masked_fill → max", size=11, anchor="middle", c=TXT))
    a.append(_txt(_mid(mid_x, mid_w), my2 + 70, "空位填 −∞ 不参与", size=10, anchor="middle", c=SUBTLE))
    a.append(_txt(_mid(mid_x, mid_w), my2 + 88, "输出 32 维", size=11, anchor="middle", c=MAX_BD, bold=True))

    # ===== 右列：Concat =====
    oy = (my1 + my2 + mh2) / 2 - 45
    oh = 90
    a.append(_rect(out_x, oy, out_w, oh, rx=8, fill=OUT_BG, stroke=OUT_BD, sw=2.2))
    a.append(_txt(_mid(out_x, out_w), oy + 28, "Concat", size=15, anchor="middle", bold=True, c=OUT_BD))
    a.append(_txt(_mid(out_x, out_w), oy + 50, "[ mean(32) , max(32) ]", size=11, anchor="middle", c=TXT))
    a.append(_txt(_mid(out_x, out_w), oy + 72, "= 64 维编码输出", size=12, anchor="middle", bold=True, c=OUT_BD))

    # 箭头 Mean/Max → Concat
    a.append(_arrow(mid_x + mid_w, my1 + mh1/2, out_x, oy + oh/3))
    a.append(_arrow(mid_x + mid_w, my2 + mh2/2, out_x, oy + oh*2/3))

    a.append('</svg>')
    return "\n".join(a)


if __name__ == "__main__":
    svg = _svg()
    with open(OUTPUT, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"Saved to {OUTPUT}  ({len(svg)} bytes)")
