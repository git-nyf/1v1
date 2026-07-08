#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""版本迭代时间线 v1→v16。数据全部来自 conf.py 和 reward_process.py 注释。"""
import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "版本迭代路线.svg")

def _esc(s): return str(s).replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")

PW, PH = 1000, 580
C_BG="#ffffff"; C_TXT="#2c3e50"; C_LT="#555555"
C_OK="#27ae60"; C_FIX="#e67e22"; C_FAIL="#c0392b"; C_KEY="#2980b9"

# 里程碑数据 (全部来自 conf.py 注释)
milestones = [
    ("v1→v2", "PBRS 残差诊断", "tower 10→0, money 50→5\n解决 -(1-γ)ΣΦ 残差 → 胜方 dense 为负", C_FIX, True),
    ("v7", "Raw Differential", "γΦ'−Φ → Φ'−Φ 架构修正\n与绝悟/OpenAI Five 形式一致", C_KEY, True),
    ("v8", "量级 1:1 对齐", "money/exp weight=0.008×MAX=160\n与绝悟 Table 6 per-unit 对齐", C_OK, True),
    ("v10", "Quartic 数学修正", "发现 v8 推导有误 (差 25%)\nhero_hp=2.0, tower=6.67", C_FIX, True),
    ("v11", "一次改 8 项", "4 个诊断全错 → 全线撤回\n方法论转折点", C_FAIL, False),
    ("v12→v14", "补刀三轮校准", "last_hit 0.5→0.2→0.1→0.15\n补刀占比 67%→35%, 推塔→44%", C_KEY, True),
    ("v14→v16", "零和修复", "SAFE_SIEGE_BONUS=0, MINION_DAMAGE=0\n保证击杀+tower 严格零和", C_OK, True),
]

N = len(milestones)
line_y = 260
left_margin = 80
right_margin = 60
usable_w = PW - left_margin - right_margin
seg_w = usable_w / (N - 1)
NODE_R = 12

rows = []
def a(s): rows.append(s)

a(f'<?xml version="1.0" encoding="UTF-8"?>')
a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {PW} {PH}" width="{PW}" height="{PH}">')
a(f'<rect width="{PW}" height="{PH}" fill="{C_BG}"/>')
a(f'<text x="{PW/2}" y="34" text-anchor="middle" font-family="sans-serif" font-size="18" font-weight="bold" fill="{C_TXT}">{_esc("版本迭代路线图 (v1 → v16)")}</text>')
a(f'<text x="{PW/2}" y="56" text-anchor="middle" font-family="sans-serif" font-size="11" fill="{C_LT}">{_esc("conf.py 注释完整记录 | 「症状 → 假设 → 验证 → 结论」数据驱动方法论")}</text>')

# 主时间线
a(f'<line x1="{left_margin}" y1="{line_y}" x2="{PW-right_margin}" y2="{line_y}" stroke="#ddd" stroke-width="3"/>')

for i, (ver, title, desc, color, above) in enumerate(milestones):
    cx = left_margin + i * seg_w
    # 节点圆
    a(f'<circle cx="{cx}" cy="{line_y}" r="{NODE_R}" fill="{color}" stroke="{color}" stroke-width="2"/>')
    # 版本号 (节点下方)
    a(f'<text x="{cx}" y="{line_y+28}" text-anchor="middle" font-family="sans-serif" font-size="12" font-weight="bold" fill="{color}">{_esc(ver)}</text>')
    # 标题
    ty = line_y - 60 if above else line_y + 80
    a(f'<text x="{cx}" y="{ty}" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="bold" fill="{C_TXT}">{_esc(title)}</text>')
    # 描述 (多行)
    desc_lines = desc.split("\n")
    dy = ty + 18
    for dl in desc_lines:
        a(f'<text x="{cx}" y="{dy}" text-anchor="middle" font-family="sans-serif" font-size="9" fill="{C_LT}">{_esc(dl)}</text>')
        dy += 15

    # v11 特殊标注：失败标记
    if ver == "v11":
        a(f'<text x="{cx}" y="{line_y+50}" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="{C_FAIL}">{_esc("⬆ 方法论转折: 从「想当然」转向数据驱动")}</text>')

    # 连接线
    if i < N - 1:
        nx = left_margin + (i + 1) * seg_w
        a(f'<line x1="{cx+NODE_R}" y1="{line_y}" x2="{nx-NODE_R}" y2="{line_y}" stroke="{color}" stroke-width="2"/>')

# 图例
leg_y = PH - 55
leg_items = [
    (C_KEY, "关键架构/方法变更"), (C_OK, "成功迭代"), (C_FIX, "Bug 修正"), (C_FAIL, "失败 (v11)")
]
seg_lw = PW / len(leg_items)
for i, (color, label) in enumerate(leg_items):
    lx = left_margin + i * seg_lw
    a(f'<circle cx="{lx}" cy="{leg_y}" r="7" fill="{color}"/>')
    a(f'<text x="{lx+14}" y="{leg_y+4}" text-anchor="start" font-family="sans-serif" font-size="10" fill="{C_LT}">{_esc(label)}</text>')

a(f'<text x="{PW/2}" y="{PH-18}" text-anchor="middle" font-family="sans-serif" font-size="9" fill="#999">{_esc("来源: conf.py 注释 v2→v16 完整记录 | reward_process.py 版本注释")}</text>')
a('</svg>')

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(rows))
print(f"[OK] {OUT}  ({PW}x{PH})")
