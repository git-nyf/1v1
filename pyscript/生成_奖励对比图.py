#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""奖励信号占比 本项目 vs SOTA 对比图。数据来自 conf.py v14 注释。"""
import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "奖励信号占比对比.svg")

def _esc(s): return str(s).replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")

PW, PH = 760, 480
C_BG="#ffffff"; C_TXT="#2c3e50"; C_LT="#555555"

# 数据 (来自 conf.py v14 注释)
# 本项目: 推塔44% 补刀35% 其他21%
# OpenAI Five Appendix G: 推塔50% 补刀15% 其他35%
# 绝悟 NeurIPS 2020 Table 4: 推塔35% 补刀25% 其他40%
groups = [
    ("本项目 (final_version)", [("推塔总反馈", 44, "#c0392b"), ("补刀 (last_hit)", 35, "#2980b9"), ("其他 (hp/money/exp/ep/kill/death)", 21, "#7f8c8d")]),
    ("OpenAI Five (Appendix G)", [("推塔", 50, "#c0392b"), ("补刀", 15, "#2980b9"), ("其他", 35, "#7f8c8d")]),
    ("绝悟 NeurIPS 2020 (Table 4)", [("推塔", 35, "#c0392b"), ("补刀", 25, "#2980b9"), ("其他", 40, "#7f8c8d")]),
]

bar_w, bar_gap, bar_area_h = 120, 50, 260
chart_top = 70
group_w = bar_w * 3 + bar_gap * 2
total_w = group_w * 3 + 60 * 2
chart_x = (PW - total_w) / 2

rows = []
def a(s): rows.append(s)

a(f'<?xml version="1.0" encoding="UTF-8"?>')
a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {PW} {PH}" width="{PW}" height="{PH}">')
a(f'<rect width="{PW}" height="{PH}" fill="{C_BG}"/>')
a(f'<text x="{PW/2}" y="34" text-anchor="middle" font-family="sans-serif" font-size="18" font-weight="bold" fill="{C_TXT}">{_esc("奖励信号占比：本项目 vs SOTA")}</text>')
a(f'<text x="{PW/2}" y="56" text-anchor="middle" font-family="sans-serif" font-size="11" fill="{C_LT}">{_esc("推塔信号应为主导，补刀不应压倒推塔 — conf.py v14 数据驱动校准的最终结果")}</text>')

# 绘制三组柱状图
for gi, (gname, items) in enumerate(groups):
    gx = chart_x + gi * (group_w + 60)
    # 组标题
    a(f'<text x="{gx+group_w/2}" y="{chart_top-10}" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="bold" fill="{C_TXT}">{_esc(gname)}</text>')
    # 柱状图
    for bi, (label, pct, color) in enumerate(items):
        bx = gx + bi * (bar_w + bar_gap)
        bar_h = (pct / 100.0) * bar_area_h
        bar_y = chart_top + bar_area_h - bar_h
        # 柱子
        a(f'<rect x="{bx}" y="{bar_y}" width="{bar_w}" height="{bar_h}" rx="4" fill="{color}" opacity="0.85"/>')
        # 百分比标签
        a(f'<text x="{bx+bar_w/2}" y="{bar_y-8}" text-anchor="middle" font-family="sans-serif" font-size="18" font-weight="bold" fill="{color}">{pct}%</text>')
        # 柱下方标签
        a(f'<text x="{bx+bar_w/2}" y="{chart_top+bar_area_h+20}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="{C_LT}">{_esc(label)}</text>')

# 底部说明
note_y = chart_top + bar_area_h + 55
a(f'<text x="{PW/2}" y="{note_y}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="{C_LT}">{_esc("推塔总反馈 = tower dense (7.0×quartic) + tower_milestone (6阶) + terminal_win (3.5)")}</text>')
a(f'<text x="{PW/2}" y="{note_y+20}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="{C_LT}">{_esc("补刀占比略高是 1v1 自然特征(单英雄~40次/局)，但推塔始终是主导信号")}</text>')

# 数据来源标注
src_y = note_y + 50
a(f'<text x="{PW/2}" y="{src_y}" text-anchor="middle" font-family="sans-serif" font-size="9" fill="#999">{_esc("数据来源: conf.py v14 注释 (v13 训练1h后真实比例核算) | OpenAI Five Appendix G | 绝悟 NeurIPS 2020 Table 4")}</text>')

a('</svg>')

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(rows))
print(f"[OK] {OUT}  ({PW}x{PH})")
