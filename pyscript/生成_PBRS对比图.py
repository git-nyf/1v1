#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""PBRS vs Raw Differential 原理对比图。数据来自 reward_process.py v2, v7 注释。"""
import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "PBRS_vs_RawDifferential.svg")

def _esc(s): return str(s).replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")

PW, PH = 880, 600
C_BG="#ffffff"; C_TXT="#2c3e50"; C_LT="#555555"
C_BAD="#c0392b"; C_GOOD="#27ae60"; C_FORMULA="#2980b9"

rows = []
def a(s): rows.append(s)

a(f'<?xml version="1.0" encoding="UTF-8"?>')
a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {PW} {PH}" width="{PW}" height="{PH}">')
a(f'<rect width="{PW}" height="{PH}" fill="{C_BG}"/>')
a(f'<text x="{PW/2}" y="34" text-anchor="middle" font-family="sans-serif" font-size="18" font-weight="bold" fill="{C_TXT}">{_esc("PBRS 残差问题 → Raw Differential 架构修正 (v7)")}</text>')

# ── 左半: PBRS (问题) ──
left_x, left_w = 30, 390
a(f'<rect x="{left_x}" y="60" width="{left_w}" height="480" rx="8" fill="#fff5f5" stroke="{C_BAD}" stroke-width="2"/>')
a(f'<text x="{left_x+left_w/2}" y="88" text-anchor="middle" font-family="sans-serif" font-size="14" font-weight="bold" fill="{C_BAD}">{_esc("PBRS (v1–v6): γΦ(s') − Φ(s)")}</text>')

pbrs_items = [
    ("公式", "F = γ · Φ(s_{t+1}) − Φ(s_t)", C_FORMULA),
    ("理论", "Ng et al. ICML 1999: 策略不变性定理", C_LT),
    ("数学陷阱", "累积 = Σ(γΦ' − Φ) ≈ Φ_end − (1−γ)·ΣΦ", C_BAD),
    ("数值案例", "γ=0.997, 10,000帧, tower weight=10\n(1−γ)=0.003, ΣΦ≈5000\n残差=−0.003×5000×10=−150/局", C_BAD),
    ("实测现象", "胜方 dense 累积为负 (money −2.17,\ntower −6.73, exp −3.38 per episode)\n→ agent 学到「不推塔不打架」", C_BAD),
    ("根因", "高 γ 下 PBRS 残差与信号方向相反\nMüller & Kudenko 2025 §5.3", C_BAD),
]
py = 102
for label, text, color in pbrs_items:
    a(f'<text x="{left_x+14}" y="{py}" text-anchor="start" font-family="sans-serif" font-size="11" font-weight="bold" fill="{color}">{_esc(label)}</text>')
    y_offset = py + 2
    for line in text.split("\n"):
        a(f'<text x="{left_x+20}" y="{y_offset+16}" text-anchor="start" font-family="sans-serif" font-size="10" fill="{C_LT}">{_esc(line)}</text>')
        y_offset += 16
    py += max(len(text.split("\n")) * 16 + 6, 46)

# ── 右半: Raw Differential (解决方案) ──
right_x, right_w = 450, 400
a(f'<rect x="{right_x}" y="60" width="{right_w}" height="480" rx="8" fill="#f5fff5" stroke="{C_GOOD}" stroke-width="2"/>')
a(f'<text x="{right_x+right_w/2}" y="88" text-anchor="middle" font-family="sans-serif" font-size="14" font-weight="bold" fill="{C_GOOD}">{_esc("Raw Differential (v7+): Φ(s') − Φ(s)")}</text>')

raw_items = [
    ("修正", "去掉 γ 因子: Φ' − Φ (直接差分)", C_GOOD),
    ("SOTA 对齐", "绝悟 AAAI 2020: \"the increase in\nscore from one tick to the next\"", C_LT),
    ("SOTA 对齐", "OpenAI Five Appendix G:\nr = Score(s_{t+1}) − Score(s_t) (无 γ)", C_LT),
    ("安全性", "绝悟 99.8% 胜率 + OpenAI Five\n击败世界冠军 — 实证安全", C_GOOD),
    ("效果", "胜负差异放大 3–4× (v7 落地实测)\n胜方 reward 累积 +17→+54", C_GOOD),
    ("代价", "形式上不再满足 Ng1999 policy\ninvariance, 但学术+实践双重验证安全", C_LT),
]
py = 102
for label, text, color in raw_items:
    a(f'<text x="{right_x+14}" y="{py}" text-anchor="start" font-family="sans-serif" font-size="11" font-weight="bold" fill="{color}">{_esc(label)}</text>')
    y_offset = py + 2
    for line in text.split("\n"):
        a(f'<text x="{right_x+20}" y="{y_offset+16}" text-anchor="start" font-family="sans-serif" font-size="10" fill="{C_LT}">{_esc(line)}</text>')
        y_offset += 16
    py += max(len(text.split("\n")) * 16 + 6, 46)

# 中间箭头
arrow_y = 300
a(f'<text x="{left_x+left_w+10}" y="{arrow_y}" text-anchor="middle" font-family="sans-serif" font-size="24" fill="{C_BAD}">→</text>')
a(f'<text x="{left_x+left_w+10}" y="{arrow_y+20}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="{C_TXT}">{_esc("v7 修正")}</text>')

# 底部
a(f'<text x="{PW/2}" y="{PH-25}" text-anchor="middle" font-family="sans-serif" font-size="9" fill="#999">{_esc("数据来源: reward_process.py v2, v7 注释 | conf.py GAMMA 注释 (v8: 0.995→0.997)")}</text>')
a('</svg>')

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(rows))
print(f"[OK] {OUT}  ({PW}x{PH})")
