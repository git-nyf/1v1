#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""对手选择三层机制决策树。数据来自 train_workflow.py + conf.py。"""
import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "对手选择机制.svg")

def _esc(s): return str(s).replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")

PW, PH = 820, 620
C_BG="#ffffff"; C_TXT="#2c3e50"; C_LT="#555555"
C_CAI="#e67e22"; C_ANC="#8e44ad"; C_SP="#2980b9"

rows = []
def a(s): rows.append(s)
def box(x, y, w, h, title, lines, fill, border):
    a(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{border}" stroke-width="2"/>')
    a(f'<text x="{x+w/2}" y="{y+20}" text-anchor="middle" font-family="sans-serif" font-size="12" font-weight="bold" fill="{C_TXT}">{_esc(title)}</text>')
    for i, line in enumerate(lines):
        a(f'<text x="{x+w/2}" y="{y+42+i*17}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="{C_LT}">{_esc(line)}</text>')

def arrow(x1, y1, x2, y2, color="#666", label="", label_offset=0):
    a(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="2" marker-end="url(#arr)"/>')
    if label:
        mx, my = (x1+x2)/2 + label_offset, (y1+y2)/2 - 8
        a(f'<text x="{mx}" y="{my}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="{color}">{_esc(label)}</text>')

a(f'<?xml version="1.0" encoding="UTF-8"?>')
a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {PW} {PH}" width="{PW}" height="{PH}">')
a(f'<defs><marker id="arr" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto" markerUnits="strokeWidth"><polygon points="0 0, 8 3, 0 6" fill="#666"/></marker></defs>')
a(f'<rect width="{PW}" height="{PH}" fill="{C_BG}"/>')
a(f'<text x="{PW/2}" y="34" text-anchor="middle" font-family="sans-serif" font-size="18" font-weight="bold" fill="{C_TXT}">{_esc("对手选择三层机制 (防退化核心)")}</text>')
a(f'<text x="{PW/2}" y="56" text-anchor="middle" font-family="sans-serif" font-size="11" fill="{C_LT}">{_esc("优先级级联判断: common_ai → anchor → selfplay | train_workflow.py + conf.py")}</text>')

# ── 决策节点 ──
cx = PW / 2
start_y = 85
bw = 360; bh = 50; gap_y = 70

# 开始节点
box(cx - 100, start_y, 200, 36, "每局开始", [], "#f0f0f0", "#ccc")
arrow(cx, start_y + 36, cx, start_y + 60)

# 判断 1: common_ai 轮转
j1_y = start_y + 60
box(cx - bw/2, j1_y, bw, 56, "① 按阵容轮转: common_ai? (10%)", [
    "每 lineup 独立计数，round(1/0.10)=10局中1局命中",
    "命中 → Common AI 对手，样本不进 buffer"], C_CAI+"40", C_CAI)

# Yes → Common AI
cai_x = cx - bw/2 - 180
cai_y = j1_y + 100
box(cai_x, cai_y, 170, 82, "Common AI 局", [
    "对手: 内置规则 AI",
    "样本: 不进训练 buffer",
    "目的: 监控绝对实力",
    "do_samples = False"], "#fff3e0", C_CAI)
arrow(cx - bw/4, j1_y + 56, cai_x + 85, cai_y, C_CAI, "命中 10%")

# No → 判断 2: anchor
arrow(cx, j1_y + 56, cx, j1_y + 100)
j2_y = j1_y + 100
box(cx - bw/2, j2_y, bw, 56, "② 随机抽签: anchor? (20%)", [
    "random.random() < 0.20 命中",
    "命中 → 加载预训练强模型"], C_ANC+"40", C_ANC)

# Yes → Anchor
anc_x = cx + bw/2 + 10
anc_y = j2_y + 100
box(anc_x, anc_y, 170, 82, "Anchor 局", [
    "对手: 预训练强模型",
    "样本: 进训练 buffer",
    "目的: 防策略退化",
    "≈18% of all episodes"], "#f3e5f5", C_ANC)
arrow(cx + bw/4, j2_y + 56, anc_x + 85, anc_y, C_ANC, "命中 20%")

# No → Selfplay
arrow(cx, j2_y + 56, cx, j2_y + 100)
sp_y = j2_y + 100
box(cx - bw/2, sp_y, bw, 64, "③ Selfplay (≈72%)", [
    "对手: 模型池随机历史模型",
    "对手样本不进 buffer",
    "实际分布: 72% sp + 18% anchor + 10% cai"], C_SP+"40", C_SP)

# ── 底部汇总 ──
summary_y = sp_y + 120
a(f'<rect x="40" y="{summary_y}" width="{PW-80}" height="100" rx="8" fill="#f8f8f8" stroke="#ddd" stroke-width="1"/>')
a(f'<text x="{PW/2}" y="{summary_y+24}" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="bold" fill="{C_TXT}">{_esc("对手分布汇总 (≈ per 100 局)")}</text>')

# 三条水平柱
bar_y = summary_y + 44; bar_h = 16; bar_lx = 80; bar_total_w = PW - 160
segments = [
    (0.10, C_CAI, "Common AI 10局 (不进buffer)"),
    (0.18, C_ANC, "Anchor 18局 (进buffer)"),
    (0.72, C_SP, "Selfplay 72局 (不进buffer)"),
]
sx = bar_lx
for pct, color, label in segments:
    sw = bar_total_w * pct
    a(f'<rect x="{sx}" y="{bar_y}" width="{sw}" height="{bar_h}" rx="3" fill="{color}"/>')
    if sw > 60:
        a(f'<text x="{sx+sw/2}" y="{bar_y+12}" text-anchor="middle" font-family="sans-serif" font-size="9" fill="#fff">{_esc(label)}</text>')
    sx += sw

a(f'<text x="{PW/2}" y="{summary_y+84}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="{C_LT}">{_esc("诊断: DL_sp 与 DL_cai 同步震荡 → reward/算法问题 | 只 sp 震荡 → selfplay分布 | 只 cai 震荡 → 灾难性遗忘")}</text>')

a(f'<text x="{PW/2}" y="{PH-20}" text-anchor="middle" font-family="sans-serif" font-size="9" fill="#999">{_esc("数据来源: train_workflow.py EpisodeRunner.run_episodes() | conf.py COMMON_AI_MIX_RATIO / ANCHOR_MIX_RATIO")}</text>')
a('</svg>')

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(rows))
print(f"[OK] {OUT}  ({PW}x{PH})")
