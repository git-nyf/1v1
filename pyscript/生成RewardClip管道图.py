#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
生成三层 Reward Clip 管道 SVG 示意图。
"""

import os

BASE = os.path.dirname(os.path.abspath(__file__))
OUTPUT = os.path.join(BASE, "RewardClip管道图.svg")

PW, PH = 860, 460
FONT = "sans-serif"

# 配色
DENSE_BG = "#d5f5e3"; DENSE_BD = "#27ae60"
SPARSE_BG = "#d6eaf8"; SPARSE_BD = "#2980b9"
SHAPE_BG = "#fef9e7"; SHAPE_BD = "#f39c12"
CLIP_BG  = "#fdedec"; CLIP_BD  = "#e74c3c"
SUM_BG   = "#e8daef"; SUM_BD   = "#8e44ad"
FINAL_BG = "#d5f5e3"; FINAL_BD = "#1e8449"
ARROW    = "#888888"
TXT      = "#2c3e50"
SUBTLE   = "#777777"
WHITE    = "#ffffff"


def _esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _mid(x, w): return x + w / 2


def _rect(x, y, w, h, rx=4, fill=WHITE, stroke="#ccc", sw=1.0):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
            f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')


def _txt(x, y, s, size=12, c=TXT, anchor="start", bold=False):
    w = ' font-weight="bold"' if bold else ""
    return f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{c}" text-anchor="{anchor}"{w}>{_esc(s)}</text>'


def _block(x, y, w, h, title, subs, fill, stroke, sw=1.5):
    rows = []
    rows.append(_rect(x, y, w, h, rx=7, fill=fill, stroke=stroke, sw=sw))
    rows.append(_txt(_mid(x, w), y + 24, title, size=14, anchor="middle", bold=True, c=stroke))
    cy = y + 46
    for sub in subs:
        rows.append(_txt(_mid(x, w), cy, sub, size=11, anchor="middle", c=TXT))
        cy += 18
    return "\n".join(rows)


def _clip(x, y, w, h, label, val, fill, stroke):
    rows = []
    rows.append(_rect(x, y, w, h, rx=6, fill=fill, stroke=stroke, sw=2))
    rows.append(_txt(_mid(x, w), y + 24, label, size=12, anchor="middle", bold=True, c=stroke))
    rows.append(_txt(_mid(x, w), y + 44, val, size=12, anchor="middle", c=TXT))
    return "\n".join(rows)


def _arrow(x1, y1, x2, y2, c=ARROW, sw=1.5):
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{c}" stroke-width="{sw}" marker-end="url(#arrow)"/>')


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

    a.append(_txt(24, 34, "三层 Reward Clip 保护机制", size=17, bold=True))
    a.append(_txt(24, 54, "conf.py:216-229  —  防止极端 reward 引发 PPO 策略震荡", size=11, c=SUBTLE))

    # ── 垂直节奏：每层 y 间距紧凑 ──
    block_w = 180; block_h = 88
    clip_w  = 160; clip_h  = 62
    gap = 28
    row1_y = 80
    row2_y = row1_y + block_h + 28
    row3_y = row2_y + clip_h + 28
    row4_y = row3_y + clip_h + 28

    total_w = block_w * 3 + gap * 2
    bx1 = (PW - total_w) / 2
    bx2 = bx1 + block_w + gap
    bx3 = bx2 + block_w + gap

    # ── Row 1: 三个 reward 来源 ──
    a.append(_block(bx1, row1_y, block_w, block_h, "Dense 层",
                    ["塔 · 血量 · 经济 · 经验 · 能量", "每帧即时反馈"],
                    DENSE_BG, DENSE_BD))
    a.append(_block(bx2, row1_y, block_w, block_h, "Sparse 层",
                    ["击杀 · 死亡 · 补刀 · 破塔 · 终局", "关键事件触发"],
                    SPARSE_BG, SPARSE_BD))
    a.append(_block(bx3, row1_y, block_w, block_h, "Shaping 层",
                    ["残血恢复 · 血包 · 兵线前压", "长期行为引导"],
                    SHAPE_BG, SHAPE_BD))

    # ── Row 2: Clip 层 ──
    cx1 = bx1 + (block_w - clip_w) / 2
    cx2 = bx2 + (block_w - clip_w) / 2
    cx3_c = _mid(bx3, block_w)

    a.append(_clip(cx1, row2_y, clip_w, clip_h, "SINGLE_CLIP", "阈值 5.0", CLIP_BG, CLIP_BD))
    a.append(_clip(cx2, row2_y, clip_w, clip_h, "SPARSE_CLIP", "阈值 2.9", CLIP_BG, CLIP_BD))
    a.append(_txt(cx3_c, row2_y + clip_h/2, "量级 < 0.4 / 帧", size=11, anchor="middle", c=SUBTLE))
    a.append(_txt(cx3_c, row2_y + clip_h/2 + 16, "无需裁剪", size=11, anchor="middle", c=SUBTLE))

    # 下行箭头
    a.append(_arrow(_mid(bx1, block_w), row1_y + block_h, _mid(cx1, clip_w), row2_y))
    a.append(_arrow(_mid(bx2, block_w), row1_y + block_h, _mid(cx2, clip_w), row2_y))
    a.append(_arrow(cx3_c, row1_y + block_h, cx3_c, row2_y))

    # ── Row 3: SUM_CLIP ──
    sum_w = 280; sum_h = clip_h
    sx = (PW - sum_w) / 2
    a.append(_clip(sx, row3_y, sum_w, sum_h, "REWARD_SUM_CLIP", "阈值 8.0 (= 5.0 + 2.9 + 0.1)", SUM_BG, SUM_BD))

    # 汇聚线
    r3t = row3_y
    a.append(f'<line x1="{_mid(cx1, clip_w)}" y1="{row2_y + clip_h}" x2="{_mid(cx1, clip_w)}" y2="{r3t}" '
             f'stroke="{ARROW}" stroke-width="1.5"/>')
    a.append(f'<line x1="{_mid(cx2, clip_w)}" y1="{row2_y + clip_h}" x2="{_mid(cx2, clip_w)}" y2="{r3t}" '
             f'stroke="{ARROW}" stroke-width="1.5"/>')
    a.append(f'<line x1="{cx3_c}" y1="{row2_y + clip_h}" x2="{cx3_c}" y2="{r3t}" '
             f'stroke="{ARROW}" stroke-width="1.5"/>')
    # 水平收拢
    a.append(f'<line x1="{_mid(cx1, clip_w)}" y1="{r3t}" x2="{sx - 10}" y2="{r3t}" '
             f'stroke="{ARROW}" stroke-width="1.5" marker-end="url(#arrow)"/>')
    a.append(f'<line x1="{_mid(cx2, clip_w)}" y1="{r3t}" x2="{sx - 10}" y2="{r3t}" '
             f'stroke="{ARROW}" stroke-width="1.5"/>')
    a.append(f'<line x1="{cx3_c}" y1="{r3t}" x2="{sx + sum_w + 10}" y2="{r3t}" '
             f'stroke="{ARROW}" stroke-width="1.5" marker-end="url(#arrow)"/>')

    # ── Row 4: 最终输出 ──
    fin_w = 210; fin_h = 55
    fx = (PW - fin_w) / 2
    a.append(_rect(fx, row4_y, fin_w, fin_h, rx=8, fill=FINAL_BG, stroke=FINAL_BD, sw=2.5))
    a.append(_txt(_mid(fx, fin_w), row4_y + 22, "最终 Reward", size=14, anchor="middle", bold=True, c=FINAL_BD))
    a.append(_txt(_mid(fx, fin_w), row4_y + 42, "单帧总奖励  [−8, +8]", size=11, anchor="middle", c=TXT))

    a.append(_arrow(_mid(sx, sum_w), row3_y + sum_h, _mid(fx, fin_w), row4_y))

    a.append('</svg>')
    return "\n".join(a)


if __name__ == "__main__":
    svg = _svg()
    with open(OUTPUT, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"Saved to {OUTPUT}  ({len(svg)} bytes)")
