#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Dual-Clip PPO 原理示意。数据来自 model.py compute_loss() 和 conf.py。"""
import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "DualClip_PPO原理.svg")

def _esc(s): return str(s).replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")

PW, PH = 860, 560
C_BG="#ffffff"; C_TXT="#2c3e50"; C_LT="#555555"
C_CLIP="#2980b9"; C_DUAL="#c0392b"; C_SAFE="#27ae60"

rows = []
def a(s): rows.append(s)

a(f'<?xml version="1.0" encoding="UTF-8"?>')
a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {PW} {PH}" width="{PW}" height="{PH}">')
a(f'<rect width="{PW}" height="{PH}" fill="{C_BG}"/>')
a(f'<text x="{PW/2}" y="34" text-anchor="middle" font-family="sans-serif" font-size="18" font-weight="bold" fill="{C_TXT}">{_esc("Dual-Clip PPO 原理 (绝悟 AAAI 2020)")}</text>')
a(f'<text x="{PW/2}" y="56" text-anchor="middle" font-family="sans-serif" font-size="11" fill="{C_LT}">{_esc("CLIP_PARAM=0.2, DUAL_CLIP_C=3.0 | model.py compute_loss()")}</text>')

# ── 左侧: 标准 PPO Clip ──
l_x, l_w = 25, 390
a(f'<rect x="{l_x}" y="75" width="{l_w}" height="270" rx="8" fill="#f5f8ff" stroke="{C_CLIP}" stroke-width="2"/>')
a(f'<text x="{l_x+l_w/2}" y="102" text-anchor="middle" font-family="sans-serif" font-size="14" font-weight="bold" fill="{C_CLIP}">{_esc("标准 PPO Clipped Surrogate")}</text>')
std_items = [
    "surr1 = r(θ) × A",
    "surr2 = clip(r, 1−ε, 1+ε) × A",
    "L_CLIP = min(surr1, surr2)",
    "",
    "ε = 0.2 (CLIP_PARAM)",
    "仅约束上界: r 不能太大",
    "但不约束下界: 当 A<0 且 r 很大时",
    "surr = 巨大负数 → 方差爆炸",
]
py = 120
for item in std_items:
    a(f'<text x="{l_x+20}" y="{py}" text-anchor="start" font-family="sans-serif" font-size="11" fill="{C_TXT if item else C_LT}">{_esc(item)}</text>')
    py += 19

# ── 右侧: Dual-Clip ──
r_x, r_w = 440, 395
a(f'<rect x="{r_x}" y="75" width="{r_w}" height="270" rx="8" fill="#fff5f5" stroke="{C_DUAL}" stroke-width="2"/>')
a(f'<text x="{r_x+r_w/2}" y="102" text-anchor="middle" font-family="sans-serif" font-size="14" font-weight="bold" fill="{C_DUAL}">{_esc("Dual-Clip (绝悟原创)")}</text>')
dc_items = [
    "if A ≥ 0:  L_dual = L_CLIP (不变)",
    "if A < 0:  L_dual = max(L_CLIP, c×A)",
    "",
    "c = 3.0 (DUAL_CLIP_C)",
    "",
    "直观: 当 A<0 且 ratio 过大时",
    "c×A 给 L 一个「下界」",
    "阻止 loss 跌到无穷负",
    "→ 方差稳定，训练不崩",
    "",
    "设为 0 即退化为标准 PPO",
]
py = 120
for item in dc_items:
    color = C_SAFE if "稳定" in item or "不崩" in item else (C_DUAL if "c=3.0" in item or "绝悟" in item else C_TXT)
    a(f'<text x="{r_x+20}" y="{py}" text-anchor="start" font-family="sans-serif" font-size="11" fill="{color}">{_esc(item)}</text>')
    py += 19

# ── 底部: kaiwudrl off-policy 上下文 ──
ctx_y = 370
a(f'<rect x="{l_x}" y="{ctx_y}" width="{PW-2*l_x}" height="80" rx="8" fill="#f0fff0" stroke="{C_SAFE}" stroke-width="1.5"/>')
a(f'<text x="{PW/2}" y="{ctx_y+22}" text-anchor="middle" font-family="sans-serif" font-size="12" font-weight="bold" fill="{C_TXT}">{_esc("为什么本项目特别需要 Dual-Clip")}</text>')
a(f'<text x="{PW/2}" y="{ctx_y+46}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="{C_LT}">{_esc("kaiwudrl 框架为 off-policy 训练: Reverb buffer 中的样本来自不同时刻的策略 → r(θ) 可能极大")}</text>')
a(f'<text x="{PW/2}" y="{ctx_y+66}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="{C_LT}">{_esc("当 A<0 时, 大 ratio × 负 advantage = 巨大负数 → 标准 PPO 下界无保护 → Dual-Clip c=3.0 兜底")}</text>')

# ── 参数表 ──
tbl_y = ctx_y + 102
a(f'<rect x="{l_x}" y="{tbl_y}" width="{PW-2*l_x}" height="50" rx="6" fill="#f8f8f8" stroke="#ccc" stroke-width="1"/>')
params = ["CLIP_PARAM = 0.2", "DUAL_CLIP_C = 3.0", "PPO_INNER_EPOCHS = 1", "PPO_MINIBATCH_NUM = 1",
          "GRAD_CLIP_RANGE = 1.0", "reverb_samples_per_insert = 4"]
seg_w = (PW - 2 * l_x) / len(params)
for i, p in enumerate(params):
    a(f'<text x="{l_x+i*seg_w+seg_w/2}" y="{tbl_y+30}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="{C_TXT}">{_esc(p)}</text>')

a(f'<text x="{PW/2}" y="{PH-20}" text-anchor="middle" font-family="sans-serif" font-size="9" fill="#999">{_esc("数据来源: model.py compute_loss() Dual-clip 段 | conf.py Config.CLIP_PARAM / DUAL_CLIP_C | configure_app.toml")}</text>')
a('</svg>')

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(rows))
print(f"[OK] {OUT}  ({PW}x{PH})")
