#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
生成 W3C 标准神经网络架构 SVG 矢量图。
严格基于 final_version model/model.py 实际实现。
所有布局参数化计算，文本不溢出、元素不重叠。
"""

import os

BASE = os.path.dirname(os.path.abspath(__file__))
OUTPUT = os.path.join(BASE, "网络架构图.svg")

# ── 全局布局 ──
PW = 1120
PH = 1050
PAD = 16
COL_GAP = 18

# 列坐标
F_X = PAD;           F_W = 300   # 特征输入
E_X = F_X+F_W+COL_GAP; E_W = 170   # 编码器
P_X = E_X+E_W+COL_GAP; P_W = 130   # Split/Pool
C_X = P_X+P_W+COL_GAP; C_W = 180   # Concat
L_X = C_X+C_W+COL_GAP; L_W = 140   # LSTM
# 输出头在底部全宽展开

class C:
    BG = "#ffffff"
    FEAT = "#d5f5e3";     FEAT_B = "#27ae60"
    ENC = "#d6eaf8";      ENC_B = "#2980b9"
    POOL = "#e8daef";     POOL_B = "#8e44ad"
    LSTM = "#fdebd0";     LSTM_B = "#e67e22"
    HEAD = "#f9ebea";     HEAD_B = "#c0392b"
    ATTR = "#f5e6f8";     ATTR_B = "#7d3c98"
    VAL = "#fef9e7";      VAL_B = "#f1c40f"
    ARROW = "#666666"
    TXT = "#2c3e50"
    LIGHT = "#555555"
    TITLE = "#1a1a1a"


def _esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _svg():
    rows = []
    a = rows.append

    # ── 头部 ──
    a(f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {PW} {PH}"
     width="{PW}" height="{PH}">
  <defs>
    <marker id="arr" markerWidth="7" markerHeight="5" refX="6" refY="2.5"
            orient="auto" markerUnits="strokeWidth">
      <polygon points="0 0, 7 2.5, 0 5" fill="{C.ARROW}"/>
    </marker>
    <filter id="sh" x="-3%" y="-3%" width="106%" height="106%">
      <feDropShadow dx="1" dy="1.5" stdDeviation="1.5" flood-color="#00000018"/>
    </filter>
  </defs>
  <rect width="{PW}" height="{PH}" fill="{C.BG}"/>''')

    # ── 标题 ──
    a(f'<text x="{PW/2}" y="28" text-anchor="middle" '
      f'font-family="sans-serif" font-size="18" font-weight="bold" '
      f'fill="{C.TITLE}">{_esc("王者荣耀1v1 神经网络架构 (PPO + LSTM + Target-Unit Attention)")}</text>')
    a(f'<text x="{PW/2}" y="48" text-anchor="middle" '
      f'font-family="sans-serif" font-size="10" '
      f'fill="{C.LIGHT}">{_esc("702维输入 → 5×Unit Encoder → State/Key Split → Concat (288) → LSTM (512) → 7 输出头")}</text>')

    # ══════════════════════════════════════════════
    # 辅助函数
    # ══════════════════════════════════════════════
    def _rect(x, y, w, h, rx=5, fill=C.BG, border=C.ARROW, sw=1.5):
        a(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
          f'rx="{rx}" ry="{rx}" fill="{fill}" stroke="{border}" '
          f'stroke-width="{sw}" filter="url(#sh)"/>')

    def _text(x, y, text, size=10, bold=False, color=C.TXT, anchor="middle"):
        wt = 'font-weight="bold"' if bold else ""
        a(f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
          f'font-family="sans-serif" font-size="{size}" fill="{color}" {wt}>{_esc(text)}</text>')

    def _path(d, c=C.ARROW, w=1.2, dash=None):
        ds = f'stroke-dasharray="{dash}"' if dash else ""
        a(f'<path d="{d}" stroke="{c}" stroke-width="{w}" fill="none" '
          f'marker-end="url(#arr)" {ds}/>')

    # ══════════════════════════════════════════════
    # 1. 输入特征 (左侧大框)
    # ══════════════════════════════════════════════
    feat_top = 62
    sub_blocks = [
        ("hero_block (209维)", [
            "main_hero_unit (34): hp_rate, atk, def, spd, level, money...",
            "enemy_hero_unit (36): 同上 + is_main_camp + 相对坐标",
            "hero_context (139): 装备6×12+技能4×6+buff4×3+mark2×2"]),
        ("organ_block (299维)", [
            "tower 己17+敌17 | strategic(7) | tower_target(3)",
            "lane_agg(12) | creeps 敌3×24+己3×24",
            "bullet(12) | cake(5) | frame_event(3) | crystals 11+11 | global(9)"]),
        ("meta_part1 (8维)", [
            "reward_basis (7): tower, hp, money, exp, ep, lane, dmg",
            "game_phase (1): frame_no / 20000"]),
        ("target_unit_block (180维)", [
            "9 slots × 20: 存在标志/hp/rel_xyz/dist/in_range",
            "atk/def/range/spd/bounty, attacking_me/enemy",
            "can_last_hit, type(hero/soldier/tower), slot_idx"]),
        ("history_block (6维)", [
            "历史动作 / 结果特征"]),
    ]

    # 先计算总高度
    sb_hs = []
    for name, lines in sub_blocks:
        sb_hs.append(14 + 18 + len(lines) * 14 + 10)
    total_feat_h = sum(sb_hs) + (len(sb_hs) - 1) * 4 + 34  # 34 是总框标题区

    _rect(F_X, feat_top, F_W, total_feat_h, rx=7, fill=C.FEAT, border=C.FEAT_B)
    _text(F_X + F_W/2, feat_top + 16, "输入特征 (702 维)", size=12, bold=True, color=C.FEAT_B)

    sy = feat_top + 30
    sb_positions = []  # 记录每个子块的 y 和 h 供连线使用
    for i, (name, lines) in enumerate(sub_blocks):
        bh = sb_hs[i]
        _rect(F_X + 10, sy, F_W - 20, bh, rx=4, fill="#ffffff50", border=C.FEAT_B, sw=1)
        _text(F_X + 18, sy + 13, name, size=10, bold=True, color=C.TXT, anchor="start")
        for li, line in enumerate(lines):
            _text(F_X + 20, sy + 32 + li * 14, line, size=8, color=C.LIGHT, anchor="start")
        sb_positions.append((sy, bh))
        sy += bh + 4
    feat_bot = sy - 4  # 特征区底部 y

    # ══════════════════════════════════════════════
    # 2. Unit 编码器 (第二列)
    # ══════════════════════════════════════════════
    enc_top = feat_top + 20
    encoders = [
        ("main_hero_encoder", "34 → 128 → 128 → 64", "己方英雄"),
        ("enemy_hero_encoder", "36 → 128 → 128 → 64", "敌方英雄"),
        ("creep_encoder", "24 → 64 → 64 → 64", "小兵 (6槽共享)"),
        ("turret_encoder", "17 → 64 → 64 → 64", "防御塔 (2塔共享)"),
        ("target_slot_encoder", "20 → 64 → 64 → 64", "Target Attention"),
    ]
    enc_h_each = 42
    enc_gap = 8
    ey = enc_top
    enc_centers = []
    for name, dims, desc in encoders:
        _rect(E_X, ey, E_W, enc_h_each, rx=4, fill=C.ENC, border=C.ENC_B)
        # 维度标注
        parts = dims.split(" → ")
        for j, d in enumerate(parts):
            px = E_X + 10 + j * 38
            _rect(px, ey + 10, 32, 22, rx=3, fill="#ffffff40", border=C.ENC_B, sw=0.8)
            _text(px + 16, ey + 25, d, size=7, color=C.TXT)
            if j < len(parts) - 1:
                _text(px + 35, ey + 25, "→", size=6, color="#999")
        _text(E_X + E_W/2, ey - 7, name, size=9, bold=True, color=C.ENC_B)
        _text(E_X + E_W - 6, ey + enc_h_each/2 + 4, desc, size=7, color=C.LIGHT, anchor="end")
        enc_centers.append(ey + enc_h_each / 2)
        ey += enc_h_each + enc_gap

    # game_info_encoder
    gi_y = ey + 12
    _rect(E_X, gi_y, E_W, 34, rx=4, fill=C.ENC, border=C.ENC_B)
    _text(E_X + E_W/2, gi_y - 7, "game_info_encoder", size=9, bold=True, color=C.ENC_B)
    _text(E_X + E_W/2, gi_y + 20, "226 → 128 → 64", size=9, color=C.TXT)

    # ══════════════════════════════════════════════
    # 3. State/Key Split & Pooling (第三列)
    # ══════════════════════════════════════════════
    pool_top = enc_top + 30
    pool_h_total = 210
    _rect(P_X, pool_top, P_W, pool_h_total, rx=6, fill=C.POOL, border=C.POOL_B)
    _text(P_X + P_W/2, pool_top + 16, "State / Key Split", size=11, bold=True, color=C.POOL_B)
    _text(P_X + P_W/2, pool_top + 30, "64 → state(32) + key(32)", size=8, color=C.LIGHT)

    pool_items = [
        "Hero state: 32+32",
        "Creep pool: mean+max → 64",
        "Turret pool: mean+max → 64",
        "Target pool: mean → 32",
    ]
    py = pool_top + 52
    pool_item_centers = []
    for item in pool_items:
        _rect(P_X + 10, py, P_W - 20, 30, rx=3, fill="#ffffff40", border=C.POOL_B, sw=0.8)
        _text(P_X + P_W/2, py + 18, item, size=8, color=C.TXT)
        pool_item_centers.append(py + 15)
        py += 38

    # target keys 流向 attention 的标注
    target_keys_y = py + 6
    _text(P_X + P_W/2, target_keys_y, "Target Keys → attention", size=8, color=C.ATTR_B)

    # ══════════════════════════════════════════════
    # 4. Concat Block (第四列)
    # ══════════════════════════════════════════════
    concat_top = enc_top - 15
    # game info 输出小框
    gi_out_h = 32
    _rect(C_X, concat_top, C_W, gi_out_h, rx=4, fill=C.ENC, border=C.ENC_B)
    _text(C_X + C_W/2, concat_top + 12, "game_info_h (64)", size=10, bold=True, color=C.TXT)
    _text(C_X + C_W/2, concat_top + 26, "上下文编码输出", size=8, color=C.LIGHT)

    # Concat 主框
    cb_top = concat_top + gi_out_h + 14
    cb_h = 210
    _rect(C_X, cb_top, C_W, cb_h, rx=6, fill=C.LSTM, border=C.LSTM_B)
    _text(C_X + C_W/2, cb_top + 16, "Concat Block", size=11, bold=True, color=C.LSTM_B)

    concat_rows = [
        "main_hero_state (32)",
        "enemy_hero_state (32)",
        "creep_pool (64)",
        "turret_pool (64)",
        "target_state_pool (32)",
        "+ game_info_h (64)",
    ]
    cdy = cb_top + 36
    for row in concat_rows:
        _text(C_X + C_W/2, cdy, row, size=9, color=C.LIGHT)
        cdy += 18
    cdy += 2
    _text(C_X + C_W/2, cdy, "= 288 维", size=11, bold=True, color="#c0392b")
    _text(C_X + C_W/2, cdy + 18, "concat_mlp: 288 → 512", size=9, color=C.LSTM_B)
    cb_center_y = cb_top + cb_h / 2

    # ══════════════════════════════════════════════
    # 5. LSTM (第五列)
    # ══════════════════════════════════════════════
    lstm_top = concat_top + 40
    lstm_h = 170
    _rect(L_X, lstm_top, L_W, lstm_h, rx=6, fill=C.LSTM, border=C.LSTM_B)
    _text(L_X + L_W/2, lstm_top + 16, "LSTM", size=12, bold=True, color=C.LSTM_B)
    lstm_items = [
        "input_size: 512",
        "hidden_size: 512",
        "num_layers: 1",
        "batch_first: True",
        "bidirectional: False",
        "train: steps=16 (~3.2s)",
        "eval:  steps=1",
    ]
    ldy = lstm_top + 38
    for item in lstm_items:
        _text(L_X + L_W/2, ldy, item, size=9, color=C.LIGHT)
        ldy += 18
    lstm_center_y = lstm_top + lstm_h / 2
    lstm_out_y = lstm_top + lstm_h / 2 + 50  # LSTM 输出箭头起点

    # ══════════════════════════════════════════════
    # 6. 输出头 (底部全宽)
    # ══════════════════════════════════════════════
    head_top = max(feat_bot, gi_y + 34, cb_top + cb_h, lstm_top + lstm_h) + 48
    head_h = 72
    head_gap = 10

    # 6.1 策略头 0-4
    ph_w = 132
    ph_x_start = PAD
    policy_heads = [
        ("head 0: which_button", "MLP [512, 256, 12]", "选择技能按钮"),
        ("head 1: action_1", "MLP [512, 256, 16]", "Move/Skill X"),
        ("head 2: action_2", "MLP [512, 256, 16]", "Move/Skill Z"),
        ("head 3: action_3", "MLP [512, 256, 16]", "Skill Pos X"),
        ("head 4: action_4", "MLP [512, 256, 16]", "Skill Pos Z"),
    ]
    for i, (title, arch, desc) in enumerate(policy_heads):
        hx = ph_x_start + i * (ph_w + head_gap)
        _rect(hx, head_top, ph_w, head_h, rx=5, fill=C.HEAD, border=C.HEAD_B)
        _text(hx + ph_w/2, head_top + 14, title, size=9, bold=True, color=C.HEAD_B)
        _text(hx + ph_w/2, head_top + 32, arch, size=8, color=C.TXT)
        _text(hx + ph_w/2, head_top + 48, "gain=0.01", size=7, color=C.LIGHT)
        _text(hx + ph_w/2, head_top + 60, desc, size=7, color=C.LIGHT)

    # 6.2 Target Attention Head
    th_x = ph_x_start + 5 * (ph_w + head_gap)
    th_w = 240
    _rect(th_x, head_top, th_w, head_h, rx=5, fill=C.ATTR, border=C.ATTR_B)
    _text(th_x + th_w/2, head_top + 14, "head 5: target (Scaled Dot-Product Attention)",
          size=9, bold=True, color=C.ATTR_B)
    _text(th_x + th_w/2, head_top + 32, "query = Linear(512→32) · keys = 9 slots × 32",
          size=8, color=C.TXT)
    _text(th_x + th_w/2, head_top + 48, "logits = softmax(Q·K^T / sqrt(32)) → 9",
          size=8, color=C.TXT)
    _text(th_x + th_w/2, head_top + 60,
          "9 slots: [空, 敌英雄, 己英雄, 小兵×3, 敌塔, 野怪]", size=7, color=C.LIGHT)

    # 6.3 Value Head
    vh_x = th_x + th_w + head_gap
    vh_w = PW - vh_x - PAD
    _rect(vh_x, head_top, vh_w, head_h, rx=5, fill=C.VAL, border=C.VAL_B)
    _text(vh_x + vh_w/2, head_top + 16, "Value Head", size=10, bold=True, color=C.VAL_B)
    _text(vh_x + vh_w/2, head_top + 36, "MLP [512, 64, 1]", size=9, color=C.TXT)
    _text(vh_x + vh_w/2, head_top + 54, "gain=1.0 → V(s)", size=9, bold=True, color="#c0392b")

    # 6.4 输出维度标注
    dim_y = head_top + head_h + 14
    head_mids = []
    for i in range(5):
        head_mids.append((ph_x_start + i * (ph_w + head_gap) + ph_w/2, C.HEAD_B))
    head_mids.append((th_x + th_w/2, C.ATTR_B))
    head_mids.append((vh_x + vh_w/2, C.VAL_B))
    dim_labels = ["12维", "16维", "16维", "16维", "16维", "9维 (target)", "1维 V(s)"]
    for (mx, clr), label in zip(head_mids, dim_labels):
        _text(mx, dim_y, label, size=10, bold=True, color=clr)

    # 动作空间总览
    _text(PW/2, dim_y + 22, "动作空间: 12 × 16 × 16 × 16 × 16 × 9 ≈ 7,077,888 组合 | 参数量: ~4.3M",
          size=10, color=C.LIGHT)

    # ══════════════════════════════════════════════
    # 连接箭头
    # ══════════════════════════════════════════════

    # Features → Encoders (简化为总框右边缘到编码器列)
    # hero_block → main_hero + enemy_hero encoders
    feat_right = F_X + F_W
    sub1_y = sb_positions[0][0] + sb_positions[0][1]/2
    _path(f"M {feat_right} {sub1_y} Q {E_X-15} {sub1_y} {E_X-2} {enc_centers[0]}",
          c=C.ARROW, w=1.0)
    _path(f"M {feat_right} {sub1_y+20} Q {E_X-20} {sub1_y+20} {E_X-2} {enc_centers[1]}",
          c=C.ARROW, w=1.0)

    # organ_block → creep + turret encoders
    sub2_y = sb_positions[1][0] + sb_positions[1][1]/2
    _path(f"M {feat_right} {sub2_y} Q {E_X-22} {sub2_y} {E_X-2} {enc_centers[2]}",
          c=C.ARROW, w=1.0)
    _path(f"M {feat_right} {sub2_y+30} Q {E_X-22} {sub2_y+30} {E_X-2} {enc_centers[3]}",
          c=C.ARROW, w=1.0)

    # target_unit_block → target_slot_encoder
    sub4_y = sb_positions[3][0] + sb_positions[3][1]/2
    _path(f"M {feat_right} {sub4_y} Q {E_X-24} {sub4_y} {E_X-2} {enc_centers[4]}",
          c=C.ARROW, w=1.0)

    # context (hero_context + organ_context + meta) → game_info_encoder
    _path(f"M {feat_right} {feat_bot-40} Q {E_X-25} {feat_bot-40} {E_X-2} {gi_y+17}",
          c=C.ENC_B, w=1.2)

    # Encoders → Pooling
    enc_right = E_X + E_W
    for i in range(4):  # first 4: hero x2 + creep + turret → state pool
        _path(f"M {enc_right} {enc_centers[i]} Q {P_X-12} {enc_centers[i]} "
              f"{P_X-2} {pool_item_centers[i]}", c=C.ARROW, w=1.0)

    # target_slot_encoder → target keys (dashed, to attention area)
    target_enc_y = enc_centers[4]
    _path(f"M {enc_right} {target_enc_y} Q {P_X-12} {target_enc_y} "
          f"{P_X+P_W/2} {target_keys_y-6}", c=C.ATTR_B, w=1.0, dash="4,3")

    # Pooling → Concat
    pool_right = P_X + P_W
    for i in range(4):
        dest_y = cb_top + 50 + i * 18
        _path(f"M {pool_right} {pool_item_centers[i]} Q {C_X-12} {pool_item_centers[i]} "
              f"{C_X-2} {dest_y}", c=C.ARROW, w=1.0)

    # game_info_encoder output → concat
    _path(f"M {E_X+E_W} {gi_y+17} Q {C_X-15} {gi_y+17} "
          f"{C_X-2} {cb_top+50+90}", c=C.ENC_B, w=1.2)

    # Concat → LSTM
    _path(f"M {C_X+C_W} {cb_center_y} Q {L_X-15} {cb_center_y} "
          f"{L_X-2} {lstm_center_y-20}", c=C.LSTM_B, w=1.5)

    # LSTM → Output Heads
    lstm_right = L_X + L_W
    for mx, _ in head_mids:
        _path(f"M {lstm_right} {lstm_out_y} Q {lstm_right+50} {lstm_out_y} "
              f"{mx} {head_top-2}", c=C.LSTM_B, w=1.0)

    # Target keys → target attention head (dashed vertical)
    _path(f"M {P_X+P_W/2} {target_keys_y} Q {P_X+P_W/2} {head_top-30} "
          f"{th_x+th_w/2} {head_top-2}", c=C.ATTR_B, w=1.0, dash="3,2")

    # ══════════════════════════════════════════════
    # 7. 初始化说明条
    # ══════════════════════════════════════════════
    info_y = dim_y + 42
    _rect(PAD, info_y, PW - 2*PAD, 40, rx=5, fill="#f8f8f8", border="#cccccc")
    _text(PW/2, info_y + 15,
          "初始化: nn.init.orthogonal_ | ReLU | 隐藏层 gain=√2 | 策略头 gain=0.01 | 值头 gain=1.0 | LSTM bias=0",
          size=9, color=C.LIGHT)
    _text(PW/2, info_y + 30,
          "损失: L = L_value (MSE) + L_policy (Dual-Clip PPO, c=3.0, ε=0.2) + β × L_entropy (cosine: 0.01 → 0.003)",
          size=9, color=C.LIGHT)

    # ══════════════════════════════════════════════
    # 8. 图例
    # ══════════════════════════════════════════════
    legend_y = info_y + 56
    legend = [
        (C.FEAT, C.FEAT_B, "输入特征"),
        (C.ENC, C.ENC_B, "编码器"),
        (C.POOL, C.POOL_B, "Split / Pool"),
        (C.LSTM, C.LSTM_B, "Concat / LSTM"),
        (C.HEAD, C.HEAD_B, "策略头"),
        (C.ATTR, C.ATTR_B, "Target Attention"),
        (C.VAL, C.VAL_B, "价值头"),
    ]
    seg = (PW - 2*PAD) / len(legend)
    for i, (fill, border, label) in enumerate(legend):
        lx = PAD + i * seg
        _rect(lx, legend_y, 14, 14, rx=3, fill=fill, border=border)
        _text(lx + 18, legend_y + 10, label, size=9, color=C.LIGHT, anchor="start")

    a('</svg>')
    return "\n".join(rows)


if __name__ == "__main__":
    svg = _svg()
    with open(OUTPUT, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"[OK] {OUTPUT}")
    print(f"     尺寸: {PW} x {PH}")
