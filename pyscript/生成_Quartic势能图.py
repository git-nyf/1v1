#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Quartic vs Linear 势能函数对比图。数据来自 conf.py 和 reward_process.py。"""
import os, math
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Quartic势能函数.svg")

def _esc(s): return str(s).replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")

PW, PH = 700, 520
C_BG="#ffffff"; C_TXT="#2c3e50"; C_LT="#555555"
C_QUART="#c0392b"; C_LIN="#2980b9"

# 绘图区域
plot_x, plot_y = 80, 60
plot_w, plot_h = 520, 360

def quartic(x):
    return x + 1.0 - (1.0 - x)**4 / 2.0

rows = []
def a(s): rows.append(s)

a(f'<?xml version="1.0" encoding="UTF-8"?>')
a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {PW} {PH}" width="{PW}" height="{PH}">')
a(f'<rect width="{PW}" height="{PH}" fill="{C_BG}"/>')
a(f'<text x="{PW/2}" y="32" text-anchor="middle" font-family="sans-serif" font-size="18" font-weight="bold" fill="{C_TXT}">{_esc("Quartic 势能函数 φ(x) = x + 1 − (1−x)^4/2")}</text>')

# 坐标轴
a(f'<line x1="{plot_x}" y1="{plot_y}" x2="{plot_x}" y2="{plot_y+plot_h}" stroke="#ccc" stroke-width="2"/>')
a(f'<line x1="{plot_x}" y1="{plot_y+plot_h}" x2="{plot_x+plot_w}" y2="{plot_y+plot_h}" stroke="#ccc" stroke-width="2"/>')

# 轴标签
a(f'<text x="{plot_x+plot_w/2}" y="{plot_y+plot_h+30}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="{C_TXT}">{_esc("hp_rate (x)")}</text>')
a(f'<text x="{plot_x-50}" y="{plot_y+plot_h/2}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="{C_TXT}" transform="rotate(-90,{plot_x-50},{plot_y+plot_h/2})">{_esc("φ(x)")}</text>')

# 刻度
for i in range(6):
    xv = i / 5.0
    px = plot_x + xv * plot_w
    py = plot_y + plot_h
    a(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py+5}" stroke="#999" stroke-width="1"/>')
    a(f'<text x="{px}" y="{py+18}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="{C_LT}">{xv:.1f}</text>')

for i in range(5):
    yv = i / 4.0 * 2.0  # φ from 0 to 2
    py = plot_y + plot_h - (yv / 2.0) * plot_h
    a(f'<line x1="{plot_x-5}" y1="{py}" x2="{plot_x}" y2="{py}" stroke="#999" stroke-width="1"/>')
    a(f'<text x="{plot_x-10}" y="{py+4}" text-anchor="end" font-family="sans-serif" font-size="10" fill="{C_LT}">{yv:.1f}</text>')

# 绘制曲线 (用折线近似)
def draw_curve(fn, color, label, n=200):
    points = []
    for i in range(n + 1):
        x = i / n
        y = fn(x)
        px = plot_x + x * plot_w
        py = plot_y + plot_h - (y / 2.0) * plot_h
        points.append(f"{px},{py}")
    path = " ".join(f"L{p}" if j > 0 else f"M{p}" for j, p in enumerate(points))
    a(f'<path d="{path}" stroke="{color}" stroke-width="2.5" fill="none"/>')
    return points

quartic_pts = draw_curve(quartic, C_QUART, "Quartic φ(x)")
linear_pts = draw_curve(lambda x: x, C_LIN, "Linear φ(x)")

# 标注: 满血段 (x=1.0) — 斜率相同
x_annot = 0.95
qy = quartic(x_annot); ly = x_annot
px_a = plot_x + x_annot * plot_w
py_q = plot_y + plot_h - (qy / 2.0) * plot_h
py_l = plot_y + plot_h - (ly / 2.0) * plot_h
a(f'<text x="{px_a+8}" y="{py_q-10}" text-anchor="start" font-family="sans-serif" font-size="10" fill="{C_QUART}">{_esc("满血段: 斜率=1.0 (对齐绝悟)")}</text>')

# 标注: 残血段 (x=0.0) — quartic 斜率 3x
x_low = 0.08
qy_low = quartic(x_low)
px_l = plot_x + x_low * plot_w
py_ql = plot_y + plot_h - (qy_low / 2.0) * plot_h
py_ll = plot_y + plot_h - (x_low / 2.0) * plot_h
a(f'<text x="{px_l+8}" y="{py_ql-8}" text-anchor="start" font-family="sans-serif" font-size="10" fill="{C_QUART}">{_esc("残血段: 斜率≈3× (OpenAI Five 强化)")}</text>')

# 图例
leg_x, leg_y = plot_x + plot_w - 160, plot_y + 15
a(f'<rect x="{leg_x}" y="{leg_y}" width="150" height="50" rx="4" fill="#ffffff90" stroke="#ccc" stroke-width="1"/>')
a(f'<line x1="{leg_x+10}" y1="{leg_y+15}" x2="{leg_x+40}" y2="{leg_y+15}" stroke="{C_QUART}" stroke-width="2.5"/>')
a(f'<text x="{leg_x+46}" y="{leg_y+18}" text-anchor="start" font-family="sans-serif" font-size="11" fill="{C_TXT}">{_esc("Quartic φ(x)")}</text>')
a(f'<line x1="{leg_x+10}" y1="{leg_y+35}" x2="{leg_x+40}" y2="{leg_y+35}" stroke="{C_LIN}" stroke-width="2.5"/>')
a(f'<text x="{leg_x+46}" y="{leg_y+38}" text-anchor="start" font-family="sans-serif" font-size="11" fill="{C_TXT}">{_esc("Linear φ(x)")}</text>')

# 底部公式
a(f'<text x="{PW/2}" y="{PH-45}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="{C_LT}">{_esc("设计意图: 满血段严格对齐绝悟线性值，残血段自动强化「塔下必撤/残塔必推」信号，两者正交不冲突")}</text>')
a(f'<text x="{PW/2}" y="{PH-22}" text-anchor="middle" font-family="sans-serif" font-size="9" fill="#999">{_esc("数据来源: conf.py v10 注释 (quartic 数学修正) | reward_process.py _hp_potential_quartic()")}</text>')

a('</svg>')

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(rows))
print(f"[OK] {OUT}  ({PW}x{PH})")
