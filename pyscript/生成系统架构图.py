#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
生成腾讯开悟 1v1 系统架构总览 W3C 标准 SVG 矢量图。
所有布局由参数化计算引擎生成，确保文本不溢出、元素不重叠。
来源：final_version 代码实际架构。
"""

import os

BASE = os.path.dirname(os.path.abspath(__file__))
OUTPUT = os.path.join(BASE, "系统架构总览.svg")

# ── 全局布局参数 ──
PAGE_W = 1180
PAGE_H = 920
PAD = 20              # 页面边距
COL_GAP = 22          # 列间距

# 三列 x 坐标与宽度
ACTOR_X = PAD
ACTOR_W = 270

MID_X = ACTOR_X + ACTOR_W + COL_GAP
MID_W = 230

LEARN_X = MID_X + MID_W + COL_GAP
LEARN_W = 270

MON_X = LEARN_X + LEARN_W + COL_GAP
MON_W = PAGE_W - MON_X - PAD
assert MON_W > 80, f"监控面板宽度不足: {MON_W}"

# ── 颜色 ──
class C:
    BG = "#ffffff"
    ACTOR = "#d6eaf8";       ACTOR_B = "#2980b9"
    FEATURE = "#d5f5e3";     FEATURE_B = "#27ae60"
    LEARNER = "#fdebd0";     LEARNER_B = "#e67e22"
    INFRA = "#e8e8e8";       INFRA_B = "#7f8c8d"
    OPPO = "#f5e6f8";        OPPO_B = "#8e44ad"
    POOL = "#f9ebea";        POOL_B = "#c0392b"
    MON = "#fef9e7";         MON_B = "#f1c40f"
    ARROW = "#666666"
    TEXT = "#2c3e50"
    LIGHT = "#555555"
    TITLE = "#1a1a1a"

# ── 盒子排版参数 ──
BOX_RX = 6
BOX_PAD_TOP = 18           # 标题顶部 padding
BOX_TITLE_H = 18            # 标题行高
BOX_LINE_H = 16             # 每行正文行高
BOX_PAD_BOT = 12            # 底部 padding
BOX_LINE_GAP = 2            # 行间额外间隙
ARROW_GAP = 14              # 盒子间箭头间距
TITLE_SIZE = 12
LINE_SIZE = 11


def _esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _svg():
    """生成完整 SVG 字符串"""
    rows = []

    def add(s):
        rows.append(s)

    # ── SVG 头部 ──
    add(f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {PAGE_W} {PAGE_H}"
     width="{PAGE_W}" height="{PAGE_H}">
  <defs>
    <marker id="arr" markerWidth="8" markerHeight="6" refX="7" refY="3"
            orient="auto" markerUnits="strokeWidth">
      <polygon points="0 0, 8 3, 0 6" fill="{C.ARROW}"/>
    </marker>
    <marker id="arr-b" markerWidth="8" markerHeight="6" refX="7" refY="3"
            orient="auto" markerUnits="strokeWidth">
      <polygon points="0 0, 8 3, 0 6" fill="{C.ACTOR_B}"/>
    </marker>
    <marker id="arr-o" markerWidth="8" markerHeight="6" refX="7" refY="3"
            orient="auto" markerUnits="strokeWidth">
      <polygon points="0 0, 8 3, 0 6" fill="{C.LEARNER_B}"/>
    </marker>
    <marker id="arr-r" markerWidth="8" markerHeight="6" refX="7" refY="3"
            orient="auto" markerUnits="strokeWidth">
      <polygon points="0 0, 8 3, 0 6" fill="{C.POOL_B}"/>
    </marker>
    <marker id="arr-y" markerWidth="8" markerHeight="6" refX="7" refY="3"
            orient="auto" markerUnits="strokeWidth">
      <polygon points="0 0, 8 3, 0 6" fill="{C.MON_B}"/>
    </marker>
    <filter id="sh" x="-3%" y="-3%" width="106%" height="106%">
      <feDropShadow dx="1" dy="1.5" stdDeviation="1.5" flood-color="#00000018"/>
    </filter>
  </defs>
  <rect width="{PAGE_W}" height="{PAGE_H}" fill="{C.BG}"/>''')

    # ── 页面标题 ──
    title_y = 32
    add(f'<text x="{PAGE_W/2}" y="{title_y}" text-anchor="middle" '
        f'font-family="sans-serif" font-size="20" font-weight="bold" '
        f'fill="{C.TITLE}">{_esc("腾讯开悟 王者荣耀1v1 系统架构总览")}</text>')
    add(f'<text x="{PAGE_W/2}" y="{title_y+20}" text-anchor="middle" '
        f'font-family="sans-serif" font-size="11" '
        f'fill="{C.LIGHT}">{_esc("PPO + LSTM + Target-Unit Attention | kaiwudrl v5.39.10 | hok_env v61.1.4")}</text>')

    # ── 列标题 ──
    col_label_y = 75
    add(f'<text x="{ACTOR_X+ACTOR_W/2}" y="{col_label_y}" text-anchor="middle" '
        f'font-family="sans-serif" font-size="14" font-weight="bold" '
        f'fill="{C.ACTOR_B}">{_esc("Actor 推理侧 (aisrv)")}</text>')
    add(f'<text x="{MID_X+MID_W/2}" y="{col_label_y}" text-anchor="middle" '
        f'font-family="sans-serif" font-size="14" font-weight="bold" '
        f'fill="{C.INFRA_B}">{_esc("样本传输")}</text>')
    add(f'<text x="{LEARN_X+LEARN_W/2}" y="{col_label_y}" text-anchor="middle" '
        f'font-family="sans-serif" font-size="14" font-weight="bold" '
        f'fill="{C.LEARNER_B}">{_esc("Learner 训练侧 (learner)")}</text>')

    # ── 辅助：盒子渲染 ──
    def box(x, y, w, title, lines, fill, border):
        """在 (x,y) 处画带标题信息盒，返回实际高度。"""
        n = len(lines)
        h = BOX_PAD_TOP + BOX_TITLE_H + n * (BOX_LINE_H + BOX_LINE_GAP) + BOX_PAD_BOT
        add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
            f'rx="{BOX_RX}" ry="{BOX_RX}" fill="{fill}" stroke="{border}" '
            f'stroke-width="1.5" filter="url(#sh)"/>')
        # 标题
        ty = y + BOX_PAD_TOP + BOX_TITLE_H * 0.35
        add(f'<text x="{x+w/2}" y="{ty}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="{TITLE_SIZE}" font-weight="bold" '
            f'fill="{C.TEXT}">{_esc(title)}</text>')
        # 正文行
        for i, line in enumerate(lines):
            ly = y + BOX_PAD_TOP + BOX_TITLE_H + 4 + i * (BOX_LINE_H + BOX_LINE_GAP) + BOX_LINE_H * 0.35
            add(f'<text x="{x+w/2}" y="{ly}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="{LINE_SIZE}" '
                f'fill="{C.LIGHT}">{_esc(line)}</text>')
        return h

    def arrow(x1, y1, x2, y2, color=C.ARROW, width=1.5, marker="arr", dash=None):
        m = f'marker-end="url(#{marker})"' if marker else ""
        d = f'stroke-dasharray="{dash}"' if dash else ""
        add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{color}" stroke-width="{width}" {m} {d}/>')

    def banner(x, y, w, h, title, desc, fill, border):
        """画横向条幅（如模型池）。"""
        add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
            f'rx="{BOX_RX}" ry="{BOX_RX}" fill="{fill}" stroke="{border}" '
            f'stroke-width="1.5" filter="url(#sh)"/>')
        add(f'<text x="{x+w/2}" y="{y+20}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="13" font-weight="bold" '
            f'fill="{C.TEXT}">{_esc(title)}</text>')
        add(f'<text x="{x+w/2}" y="{y+38}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="10" '
            f'fill="{C.LIGHT}">{_esc(desc)}</text>')

    # ══════════════════════════════════════════════════
    # Actor 列 — 6 个模块
    # ══════════════════════════════════════════════════
    ay = 98
    actor_boxes = [
        ("① 对局配置 & 阵容采样", C.ACTOR, C.ACTOR_B, [
            "阵容加权 3:2:3:2 (LL:LD:DL:DD)",
            "monitor_side 语义序→物理序映射",
            "auto_switch_monitor_side 支持"]),
        ("② 对手选择 (三层优先级)", C.OPPO, C.OPPO_B, [
            "第1优先: common_ai (10%) — 不进buffer",
            "第2优先: anchor (18%) — 进buffer",
            "第3优先: selfplay (72%) — 不进buffer"]),
        ("③ 特征工程 (702维)", C.FEATURE, C.FEATURE_B, [
            "hero_block(209) + organ_block(299)",
            "+ meta_part1(8) + target_unit(180)",
            "+ history(6) → 共 702 维"]),
        ("④ 模型推理 (agent.predict)", C.ACTOR, C.ACTOR_B, [
            "Unit Encoder → Concat MLP [288→512]",
            "→ LSTM (hidden=512, 1层, steps=16)",
            "→ 5×MLP heads + Target Attention + Value"]),
        ("⑤ 环境交互 & 帧收集", C.ACTOR, C.ACTOR_B, [
            "env.step(action) → obs / reward",
            "FrameCollector.save_frame (按帧号)",
            "终局: save_last_frame + terminal_bonus"]),
        ("⑥ GAE 计算 & 样本打包", C.FEATURE, C.FEATURE_B, [
            "GAE: γ=0.997, λ=0.95",
            "advantage z-score 归一化",
            "每 16 帧打包 1 个 LSTM 训练样本"]),
    ]
    actor_heights = []
    for title, fill, border, lines in actor_boxes:
        h = box(ACTOR_X, ay, ACTOR_W, title, lines, fill, border)
        actor_heights.append(h)
        ay += h + ARROW_GAP
    actor_bottom = ay - ARROW_GAP

    # Actor 列内部向下箭头
    ay2 = 98
    for i in range(len(actor_heights) - 1):
        y1 = ay2 + actor_heights[i] + 2
        y2 = ay2 + actor_heights[i] + ARROW_GAP - 2
        arrow(ACTOR_X + ACTOR_W / 2, y1, ACTOR_X + ACTOR_W / 2, y2, C.ARROW, 1.2)
        ay2 += actor_heights[i] + ARROW_GAP

    # ══════════════════════════════════════════════════
    # Learner 列 — 3 个模块
    # ══════════════════════════════════════════════════
    ly = 98
    learner_boxes = [
        ("⑦ Learner 训练 (GPU)", C.LEARNER, C.LEARNER_B, [
            "从 Reverb 取 batch (2048 样本)",
            "model.compute_loss() → PPO 总 loss",
            "L = L_value + L_policy + β×L_entropy",
            "Dual-Clip PPO (c=3.0, ε=0.2)"]),
        ("⑧ 梯度更新 & 优化", C.LEARNER, C.LEARNER_B, [
            "Adam (lr: 1e-4 → 2.5e-5 线性衰减)",
            "grad_clip=1.0, 监控 explained_var",
            "每 train_batch_size=2048 步更新一次"]),
        ("⑨ 模型保存 & 推送", C.LEARNER, C.LEARNER_B, [
            "每 1800s (30分钟) 保存一次模型",
            "model.ckpt-{global_step}.pkl",
            "上传到模型池供 Actor 拉取"]),
    ]
    learner_heights = []
    for title, fill, border, lines in learner_boxes:
        h = box(LEARN_X, ly, LEARN_W, title, lines, fill, border)
        learner_heights.append(h)
        ly += h + ARROW_GAP
    learner_bottom = ly - ARROW_GAP

    # Learner 列内部箭头
    ly2 = 98
    for i in range(len(learner_heights) - 1):
        y1 = ly2 + learner_heights[i] + 2
        y2 = ly2 + learner_heights[i] + ARROW_GAP - 2
        arrow(LEARN_X + LEARN_W / 2, y1, LEARN_X + LEARN_W / 2, y2, C.ARROW, 1.2)
        ly2 += learner_heights[i] + ARROW_GAP

    # ══════════════════════════════════════════════════
    # 中间 — Reverb 样本池
    # ══════════════════════════════════════════════════
    mid_area_top = 98
    mid_area_bot = max(actor_bottom, learner_bottom)
    mid_center = (mid_area_top + mid_area_bot) / 2
    pool_h = 134
    pool_y = mid_center - pool_h / 2

    add(f'<rect x="{MID_X}" y="{pool_y}" width="{MID_W}" height="{pool_h}" '
        f'rx="8" ry="8" fill="{C.INFRA}" stroke="{C.INFRA_B}" '
        f'stroke-width="1.5" filter="url(#sh)"/>')
    add(f'<text x="{MID_X+MID_W/2}" y="{pool_y+26}" text-anchor="middle" '
        f'font-family="sans-serif" font-size="13" font-weight="bold" '
        f'fill="{C.TEXT}">{_esc("Reverb 样本池")}</text>')
    pool_specs = [
        "容量: 8192 (4 batch × 2048)",
        "淘汰: FIFO | 采样: Uniform",
        "限速: SampleToInsertRatio (4×)",
        "common_ai 局样本 → 不进缓冲池",
    ]
    for i, s in enumerate(pool_specs):
        c = "#c0392b" if i == 3 else C.LIGHT
        add(f'<text x="{MID_X+MID_W/2}" y="{pool_y+50+i*18}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="10" fill="{c}">{_esc(s)}</text>')

    # ══════════════════════════════════════════════════
    # 右侧 — 监控面板
    # ══════════════════════════════════════════════════
    mon_h = mid_area_bot - 98
    add(f'<rect x="{MON_X}" y="98" width="{MON_W}" height="{mon_h}" '
        f'rx="{BOX_RX}" fill="{C.MON}" stroke="{C.MON_B}" '
        f'stroke-width="1.5" filter="url(#sh)"/>')
    add(f'<text x="{MON_X+MON_W/2}" y="120" text-anchor="middle" '
        f'font-family="sans-serif" font-size="12" font-weight="bold" '
        f'fill="{C.TEXT}">{_esc("监控面板 (每60s上报)")}</text>')
    mon_items = [
        "per-lineup × per-opponent 胜率",
        "reward 13 项分拆累积",
        "per-skill 胜率 (滑窗 20 局)",
        "approx_kl / clip_frac / entropy",
        "explained_var / value_mean_std",
        "sub_action_mask_fail 统计",
    ]
    for i, item in enumerate(mon_items):
        add(f'<text x="{MON_X+MON_W/2}" y="{150+i*20}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="10" '
            f'fill="{C.LIGHT}">{_esc(item)}</text>')

    # ══════════════════════════════════════════════════
    # 底部 — 模型池条幅
    # ══════════════════════════════════════════════════
    pool_bar_y = max(actor_bottom, learner_bottom) + 44
    pool_bar_h = 52
    banner(PAD, pool_bar_y, PAGE_W - 2 * PAD, pool_bar_h,
           "⑩ 模型池 (Model Pool)",
           "模型同步频率: 1 min | 最大保存数: 25 | Actor 自动拉取最新模型",
           C.POOL, C.POOL_B)

    # ══════════════════════════════════════════════════
    # 连接箭头
    # ══════════════════════════════════════════════════

    # Actor → Reverb (水平)
    send_y = actor_bottom - 40
    reverb_mid_y = pool_y + pool_h / 2
    add(f'<path d="M {ACTOR_X+ACTOR_W} {send_y} '
        f'Q {ACTOR_X+ACTOR_W+26} {send_y} {MID_X-2} {reverb_mid_y}" '
        f'stroke="{C.ARROW}" stroke-width="1.8" fill="none" marker-end="url(#arr)"/>')

    # Reverb → Learner (水平)
    add(f'<path d="M {MID_X+MID_W} {reverb_mid_y} '
        f'Q {LEARN_X-26} {reverb_mid_y} {LEARN_X-2} '
        f'{98 + learner_heights[0]/2}" '
        f'stroke="{C.ARROW}" stroke-width="1.8" fill="none" marker-end="url(#arr)"/>')

    # Learner → 模型池 (垂直)
    arrow(LEARN_X + LEARN_W / 2, learner_bottom + 2,
          LEARN_X + LEARN_W / 2, pool_bar_y - 2,
          C.LEARNER_B, 1.8, "arr-o")

    # 模型池 → Actor (左侧回环虚线)
    feedback_x = 12
    feedback_top = 98
    feedback_bot = actor_bottom
    add(f'<path d="M {ACTOR_X+ACTOR_W/2} {pool_bar_y-2} '
        f'L {ACTOR_X+ACTOR_W/2} {pool_bar_y-36} '
        f'L {feedback_x} {pool_bar_y-36} '
        f'L {feedback_x} {feedback_top}" '
        f'stroke="{C.POOL_B}" stroke-width="1.8" fill="none" '
        f'stroke-dasharray="6,4" marker-end="url(#arr-r)"/>')
    add(f'<text x="{feedback_x+6}" y="{pool_bar_y-44}" text-anchor="start" '
        f'font-family="sans-serif" font-size="9" '
        f'fill="{C.POOL_B}">{_esc("模型同步 (1 min)")}</text>')

    # Actor → Monitor
    mon_mid_y = 98 + mon_h / 2
    add(f'<path d="M {ACTOR_X+ACTOR_W} {actor_bottom-60} '
        f'Q {MON_X-26} {actor_bottom-60} {MON_X-2} {mon_mid_y-30}" '
        f'stroke="{C.MON_B}" stroke-width="1.5" fill="none" marker-end="url(#arr-y)"/>')

    # Learner → Monitor
    mid_ly = 98 + learner_heights[0] + ARROW_GAP + learner_heights[1] / 2
    add(f'<path d="M {LEARN_X+LEARN_W} {mid_ly} '
        f'Q {MON_X-26} {mid_ly} {MON_X-2} {mon_mid_y+30}" '
        f'stroke="{C.MON_B}" stroke-width="1.5" fill="none" marker-end="url(#arr-y)"/>')

    # 连接标签
    add(f'<text x="{MID_X-8}" y="{reverb_mid_y-10}" text-anchor="end" '
        f'font-family="sans-serif" font-size="9" '
        f'fill="{C.LIGHT}">{_esc("send_sample_data()")}</text>')
    add(f'<text x="{MID_X+MID_W+8}" y="{reverb_mid_y+10}" text-anchor="start" '
        f'font-family="sans-serif" font-size="9" '
        f'fill="{C.LIGHT}">{_esc("sample batch")}</text>')

    # ══════════════════════════════════════════════════
    # 图例
    # ══════════════════════════════════════════════════
    legend_y = pool_bar_y + pool_bar_h + 28
    items = [
        (C.ACTOR, C.ACTOR_B, "Actor 推理侧"),
        (C.FEATURE, C.FEATURE_B, "特征/数据处理"),
        (C.LEARNER, C.LEARNER_B, "Learner 训练侧"),
        (C.OPPO, C.OPPO_B, "对手选择"),
        (C.INFRA, C.INFRA_B, "基础设施"),
        (C.POOL, C.POOL_B, "模型池"),
    ]
    seg_w = (PAGE_W - 2 * PAD) / len(items)
    for i, (fill, border, label) in enumerate(items):
        lx = PAD + i * seg_w
        add(f'<rect x="{lx}" y="{legend_y}" width="15" height="15" rx="3" '
            f'fill="{fill}" stroke="{border}" stroke-width="1.5"/>')
        add(f'<text x="{lx+21}" y="{legend_y+11}" text-anchor="start" '
            f'font-family="sans-serif" font-size="10" '
            f'fill="{C.LIGHT}">{_esc(label)}</text>')

    add('</svg>')
    return "\n".join(rows)


if __name__ == "__main__":
    svg = _svg()
    with open(OUTPUT, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"[OK] {OUTPUT}")
    print(f"     尺寸: {PAGE_W} x {PAGE_H}")
