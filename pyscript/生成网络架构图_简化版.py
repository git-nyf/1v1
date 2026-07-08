#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
生成简化版神经网络架构 SVG 矢量图。
严格基于 final_version model/model.py，仅保留最关键的文字。
适合放入答辩 PPT 中展示。
"""

import os

BASE = os.path.dirname(os.path.abspath(__file__))
OUTPUT = os.path.join(BASE, "网络架构图_简化版.svg")

# ── 全局布局 ──
PW = 1120
PH = 720
PAD = 12

# 列坐标（6 列）
F_X = PAD;            F_W = 210
E_X = F_X + F_W + 14; E_W = 150
S_X = E_X + E_W + 14; S_W = 110
C_X = S_X + S_W + 14; C_W = 150
L_X = C_X + C_W + 14; L_W = 120
H_X = PAD;            H_W = PW - 2 * PAD

class C:
    BG = "#ffffff"
    FEAT = "#d5f5e3";     FEAT_B = "#27ae60"
    ENC = "#d6eaf8";      ENC_B = "#2980b9"
    POOL = "#e8daef";     POOL_B = "#8e44ad"
    LSTM = "#fdebd0";     LSTM_B = "#e67e22"
    HEAD = "#f9ebea";     HEAD_B = "#c0392b"
    ATTR = "#f5e6f8";     ATTR_B = "#7d3c98"
    VAL = "#fef9e7";      VAL_B = "#f1c40f"
    ARROW = "#888888"
    TXT = "#2c3e50"
    LIGHT = "#666666"


def _esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _svg():
    rows = []
    a = rows.append
    FONT = "sans-serif"

    a(f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {PW} {PH}"
     width="{PW}" height="{PH}">
  <defs>
    <marker id="arr" markerWidth="7" markerHeight="5" refX="6" refY="2.5"
            orient="auto" markerUnits="strokeWidth">
      <polygon points="0 0, 7 2.5, 0 5" fill="{C.ARROW}"/>
    </marker>
    <filter id="sh" x="-4%" y="-4%" width="108%" height="108%">
      <feDropShadow dx="1" dy="1.5" stdDeviation="1.5" flood-color="#00000014"/>
    </filter>
  </defs>
  <rect width="{PW}" height="{PH}" fill="{C.BG}"/>''')

    # ── 标题 ──
    a(f'<text x="{PW/2}" y="24" text-anchor="middle" font-family="{FONT}" '
      f'font-size="17" font-weight="bold" fill="#1a1a1a">'
      f'{_esc("网络架构: Unit-Encoder + LSTM + Target Attention")}</text>')
    a(f'<text x="{PW/2}" y="42" text-anchor="middle" font-family="{FONT}" '
      f'font-size="9" fill="{C.LIGHT}">'
      f'{_esc("702维输入 → 5×独立编码器 → State/Key Split → Concat(288) → LSTM(512) → 7 输出头")}</text>')

    # ── 辅助函数 ──
    def _rect(x, y, w, h, rx=5, fill=C.BG, border=C.ARROW, sw=1.2):
        a(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
          f'rx="{rx}" ry="{rx}" fill="{fill}" stroke="{border}" '
          f'stroke-width="{sw}" filter="url(#sh)"/>')

    def _text(x, y, text, size=9, bold=False, color=C.TXT, anchor="middle"):
        wt = 'font-weight="bold"' if bold else ""
        a(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="{FONT}" '
          f'font-size="{size}" fill="{color}" {wt}>{_esc(text)}</text>')

    def _path(d, c=C.ARROW, w=1.0, dash=None):
        ds = f'stroke-dasharray="{dash}"' if dash else ""
        a(f'<path d="{d}" stroke="{c}" stroke-width="{w}" fill="none" marker-end="url(#arr)" {ds}/>')

    # ══════════════════════════════════════════════
    # 1. 输入特征 (左一)
    # ══════════════════════════════════════════════
    feat_top = 58
    feat_items = [
        ("hero_block", "209维", "己方34+敌方36+技能36+buff10+…"),
        ("organ_block", "299维", "塔17×2+水晶11×2+小兵24×8+…"),
        ("meta_part1", "8维", "reward_basis 7 + game_phase 1"),
        ("target_unit_block", "180维", "9 slots × 20维 target key"),
        ("history_block", "6维", "历史动作"),
    ]
    fh_each = 32
    fh_gap = 4
    fy = feat_top + 28
    feat_centers = []
    for name, dim, desc in feat_items:
        color_box = C.FEAT_B
        _rect(F_X, fy, F_W, fh_each, rx=4, fill=C.FEAT, border=color_box)
        _text(F_X + 10, fy + 13, name, size=9, bold=True, color=C.TXT, anchor="start")
        _text(F_X + F_W - 10, fy + 13, dim, size=9, bold=True, color=color_box, anchor="end")
        _text(F_X + 10, fy + 25, desc, size=7, color=C.LIGHT, anchor="start")
        feat_centers.append(fy + fh_each / 2)
        fy += fh_each + fh_gap

    # 外框
    feat_bot = fy
    _rect(F_X - 2, feat_top, F_W + 4, feat_bot - feat_top, rx=7,
          fill="none", border=C.FEAT_B, sw=2)
    _text(F_X + F_W / 2, feat_top - 10, f"输入特征 ({702}维)",
          size=11, bold=True, color=C.FEAT_B)

    # ══════════════════════════════════════════════
    # 2. 编码器 (左二)
    # ══════════════════════════════════════════════
    enc_top = feat_top + 4
    encoders = [
        ("main_hero_encoder", "34→128→128→64"),
        ("enemy_hero_encoder", "36→128→128→64"),
        ("creep_encoder", "24→64→64→64"),
        ("turret_encoder", "17→64→64→64"),
        ("target_slot_encoder", "20→64→64→64"),
        ("game_info_encoder", "226→128→64"),
    ]
    eh_each = 28
    eh_gap = 5
    ey = enc_top + 32
    enc_centers = []
    for name, dims in encoders:
        _rect(E_X, ey, E_W, eh_each, rx=3, fill=C.ENC, border=C.ENC_B)
        _text(E_X + 8, ey + 13, name, size=8, color=C.TXT, anchor="start")
        _text(E_X + E_W - 8, ey + 13, dims, size=7, color=C.ENC_B, anchor="end")
        enc_centers.append(ey + eh_each / 2)
        ey += eh_each + eh_gap

    _rect(E_X - 2, enc_top, E_W + 4, ey - enc_top - eh_gap + 4, rx=7,
          fill="none", border=C.ENC_B, sw=2)
    _text(E_X + E_W / 2, enc_top - 10, "Unit Encoders (5+1)",
          size=11, bold=True, color=C.ENC_B)

    # ══════════════════════════════════════════════
    # 3. State/Key Split + Pooling (左三)
    # ══════════════════════════════════════════════
    pool_top = enc_top + 14
    pool_items = [
        "Hero state → 32+32",
        "Creep mean&max → 64",
        "Turret mean&max → 64",
        "Target mean → 32",
        "Target Keys(32×9) → Attention",
    ]
    ph_each = 26
    ph_gap = 4
    py = pool_top + 28
    pool_centers = []
    for item in pool_items:
        is_key = "Keys" in item
        border_c = C.ATTR_B if is_key else C.POOL_B
        fill_c = C.ATTR if is_key else C.POOL
        _rect(S_X, py, S_W, ph_each, rx=3, fill=fill_c, border=border_c)
        _text(S_X + S_W / 2, py + 16, item, size=7, color=C.TXT if not is_key else C.ATTR_B)
        pool_centers.append(py + ph_each / 2)
        py += ph_each + ph_gap

    _rect(S_X - 2, pool_top, S_W + 4, py - pool_top - ph_gap + 4, rx=7,
          fill="none", border=C.POOL_B, sw=2)
    _text(S_X + S_W / 2, pool_top - 10, "State / Key Split",
          size=11, bold=True, color=C.POOL_B)

    # ══════════════════════════════════════════════
    # 4. Concat Block (左四)
    # ══════════════════════════════════════════════
    cb_top = pool_top + 10
    cb_h = 220
    _rect(C_X, cb_top, C_W, cb_h, rx=6, fill=C.LSTM, border=C.LSTM_B)
    _text(C_X + C_W / 2, cb_top + 16, "Concat Block", size=11, bold=True, color=C.LSTM_B)
    concat_parts = [
        "main_hero_state (32)",
        "enemy_hero_state (32)",
        "creep_pool (64)",
        "turret_pool (64)",
        "target_state_pool (32)",
        "game_info_h (64)",
    ]
    cdy = cb_top + 36
    for part in concat_parts:
        _text(C_X + C_W / 2, cdy, part, size=9, color=C.LIGHT)
        cdy += 18
    cdy += 4
    _text(C_X + C_W / 2, cdy, "= 288 维", size=12, bold=True, color="#c0392b")
    _text(C_X + C_W / 2, cdy + 18, "concat_mlp [288, 512]", size=9, color=C.LSTM_B)
    cb_center_y = cb_top + cb_h / 2

    # ══════════════════════════════════════════════
    # 5. LSTM (左五)
    # ══════════════════════════════════════════════
    lstm_top = cb_top + 25
    lstm_h = 170
    _rect(L_X, lstm_top, L_W, lstm_h, rx=6, fill=C.LSTM, border=C.LSTM_B)
    _text(L_X + L_W / 2, lstm_top + 16, "LSTM", size=12, bold=True, color=C.LSTM_B)
    lstm_items = [
        "input: 512",
        "hidden: 512",
        "layers: 1",
        "steps: 16 (~3.2s)",
    ]
    ldy = lstm_top + 38
    for item in lstm_items:
        _text(L_X + L_W / 2, ldy, item, size=10, color=C.LIGHT)
        ldy += 22
    lstm_center_y = lstm_top + lstm_h / 2

    # ══════════════════════════════════════════════
    # 6. 输出头 (底部全宽)
    # ══════════════════════════════════════════════
    head_top = 580
    head_h = 64
    head_gap = 8

    # 策略头 0-4 (前5个)
    ph_w = 125
    ph_count = 5
    policy_heads = [
        ("head 0", "button", "12"),
        ("head 1", "action_1", "16"),
        ("head 2", "action_2", "16"),
        ("head 3", "action_3", "16"),
        ("head 4", "action_4", "16"),
    ]
    for i, (hname, hdesc, hdim) in enumerate(policy_heads):
        hx = H_X + i * (ph_w + head_gap)
        _rect(hx, head_top, ph_w, head_h, rx=5, fill=C.HEAD, border=C.HEAD_B)
        _text(hx + ph_w / 2, head_top + 14, f"{hname}: {hdesc}", size=8, bold=True, color=C.HEAD_B)
        _text(hx + ph_w / 2, head_top + 32, f"MLP [512,256,{hdim}]", size=8, color=C.TXT)
        _text(hx + ph_w / 2, head_top + 48, f"输出: {hdim}维", size=8, bold=True, color=C.HEAD_B)

    # Target Attention Head
    th_x = H_X + 5 * (ph_w + head_gap)
    th_w = 280
    _rect(th_x, head_top, th_w, head_h, rx=5, fill=C.ATTR, border=C.ATTR_B)
    _text(th_x + th_w / 2, head_top + 14, "head 5: target (Attention)", size=9, bold=True, color=C.ATTR_B)
    _text(th_x + th_w / 2, head_top + 32, "query(32) · keys(9×32)ᵀ / √32 = logits(9)",
          size=8, color=C.TXT)
    _text(th_x + th_w / 2, head_top + 48, "9 slots: [敌英雄, 己英雄, 小兵×4, 敌塔, 野怪]", size=7, color=C.LIGHT)

    # Value Head
    vh_x = th_x + th_w + head_gap
    vh_w = PW - vh_x - PAD
    _rect(vh_x, head_top, vh_w, head_h, rx=5, fill=C.VAL, border=C.VAL_B)
    _text(vh_x + vh_w / 2, head_top + 16, "Value Head", size=10, bold=True, color=C.VAL_B)
    _text(vh_x + vh_w / 2, head_top + 36, "MLP [512, 64, 1] → V(s)", size=9, color=C.TXT)
    _text(vh_x + vh_w / 2, head_top + 52, "gain=1.0", size=7, color=C.LIGHT)

    # 输出维度标注
    dim_y = head_top + head_h + 12
    out_labels = [("12", C.HEAD_B), ("16", C.HEAD_B), ("16", C.HEAD_B),
                  ("16", C.HEAD_B), ("16", C.HEAD_B), ("9 (target)", C.ATTR_B), ("1 (V)", C.VAL_B)]
    for i, (label, clr) in enumerate(out_labels[:5]):
        hx = H_X + i * (ph_w + head_gap)
        _text(hx + ph_w / 2, dim_y, label, size=9, bold=True, color=clr)
    _text(th_x + th_w / 2, dim_y, out_labels[5][0], size=9, bold=True, color=out_labels[5][1])
    _text(vh_x + vh_w / 2, dim_y, out_labels[6][0], size=9, bold=True, color=out_labels[6][1])

    # ══════════════════════════════════════════════
    # 连接箭头
    # ══════════════════════════════════════════════

    # Features → Encoders
    for i in range(5):
        _path(f"M {F_X+F_W} {feat_centers[i]} Q {E_X-10} {feat_centers[i]} {E_X-2} {enc_centers[i]}",
              c=C.ARROW, w=1.0)
    # context → game_info_encoder
    _path(f"M {F_X+F_W} {feat_centers[1]} Q {E_X-14} {feat_centers[1]+20} {E_X-2} {enc_centers[5]}",
          c=C.ENC_B, w=1.0, dash="4,3")

    # Encoders → Pooling
    for i in range(4):
        _path(f"M {E_X+E_W} {enc_centers[i]} Q {S_X-10} {enc_centers[i]} "
              f"{S_X-2} {pool_centers[i]}", c=C.ARROW, w=1.0)
    # target → keys (dashed)
    _path(f"M {E_X+E_W} {enc_centers[4]} Q {S_X-10} {enc_centers[4]} "
          f"{S_X+S_W/2} {pool_centers[4]}", c=C.ATTR_B, w=1.0, dash="4,3")
    # game_info → concat
    _path(f"M {E_X+E_W} {enc_centers[5]} Q {C_X-14} {enc_centers[5]} "
          f"{C_X-2} {cb_top+cb_h-30}", c=C.ENC_B, w=1.0, dash="4,3")

    # Pooling → Concat
    for i in range(4):
        dest_y = cb_top + 50 + i * 18
        _path(f"M {S_X+S_W} {pool_centers[i]} Q {C_X-10} {pool_centers[i]} "
              f"{C_X-2} {dest_y}", c=C.ARROW, w=1.0)

    # Concat → LSTM
    _path(f"M {C_X+C_W} {cb_center_y} Q {L_X-14} {cb_center_y} "
          f"{L_X-2} {lstm_center_y}", c=C.LSTM_B, w=1.5)

    # LSTM → Output Heads
    lstm_right = L_X + L_W
    lstm_out_y = lstm_top + lstm_h * 0.65
    for i in range(5):
        hx = H_X + i * (ph_w + head_gap)
        _path(f"M {lstm_right} {lstm_out_y} Q {lstm_right+40} {lstm_out_y} "
              f"{hx+ph_w/2} {head_top-2}", c=C.LSTM_B, w=0.9)
    _path(f"M {lstm_right} {lstm_out_y} Q {lstm_right+40} {lstm_out_y} "
          f"{th_x+th_w/2} {head_top-2}", c=C.ATTR_B, w=1.0)
    _path(f"M {lstm_right} {lstm_out_y} Q {lstm_right+40} {lstm_out_y} "
          f"{vh_x+vh_w/2} {head_top-2}", c=C.VAL_B, w=1.0)

    # Target keys → target attention head (dashed)
    _path(f"M {S_X+S_W/2} {pool_centers[4]} Q {S_X+S_W/2} {head_top-20} "
          f"{th_x+th_w/2} {head_top-2}", c=C.ATTR_B, w=1.0, dash="3,2")

    # ══════════════════════════════════════════════
    # 7. 底部信息条
    # ══════════════════════════════════════════════
    bottom_y = PH - 30
    a(f'<text x="{PW/2}" y="{bottom_y}" text-anchor="middle" font-family="{FONT}" '
      f'font-size="9" fill="{C.LIGHT}">'
      f'{_esc("初始化: orthogonal_ | ReLU | 隐藏层 gain=√2 | 策略头 gain=0.01 | 值头 gain=1.0")}'
      f'  |  {_esc("损失: L_value + L_policy(Dual-Clip PPO c=3.0 ε=0.2) + β·L_entropy")}'
      f'  |  {_esc("参数量: ~4.3M")}</text>')

    a('</svg>')
    return "\n".join(rows)


if __name__ == "__main__":
    svg = _svg()
    with open(OUTPUT, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"[OK] {OUTPUT}")
    print(f"     尺寸: {PW} x {PH}")
    print(f"     生成成功，可直接插入 PPT 使用。")
