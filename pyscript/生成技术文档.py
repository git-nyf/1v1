#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
按腾讯开悟1v1技术文档模版.docx格式，用final_version代码实际内容生成完整技术文档。
所有文本中需要引用的内容统一使用「」括起来，避免与Python字符串定界符冲突。
"""

import os
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

BASE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(BASE, '腾讯开悟1v1技术文档模版.docx')
OUTPUT = os.path.join(BASE, '腾讯开悟1v1技术文档.docx')


def _new_doc():
    doc = Document(TEMPLATE)
    for p in list(doc.paragraphs):
        p._element.getparent().remove(p._element)
    for t in list(doc.tables):
        t._element.getparent().remove(t._element)
    return doc


def _p(doc, text, bold=False, size=None, alignment=None, color=None,
       space_after=Pt(6), first_line_indent=None, line_spacing=1.5):
    para = doc.add_paragraph(style='Normal')
    run = para.add_run(str(text))
    if bold:
        run.bold = True
    if size:
        run.font.size = Pt(size)
    if color:
        run.font.color.rgb = RGBColor(*color)
    if alignment is not None:
        para.alignment = alignment
    if space_after is not None:
        para.paragraph_format.space_after = space_after
    if first_line_indent:
        para.paragraph_format.first_line_indent = Cm(first_line_indent)
    para.paragraph_format.line_spacing = line_spacing
    return para


def _h(doc, text, level=3):
    return doc.add_heading(text, level=level)


def _table(doc, headers, rows):
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    _borders(t)
    for i, hdr in enumerate(headers):
        c = t.rows[0].cells[i]
        c.text = str(hdr)
        for p in c.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(10)
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            c = t.rows[ri + 1].cells[ci]
            c.text = str(val)
            for p in c.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(10)
    doc.add_paragraph()
    return t


def _borders(table):
    tbl = table._tbl
    tblPr = tbl.tblPr if tbl.tblPr is not None else OxmlElement('w:tblPr')
    bdrs = OxmlElement('w:tblBorders')
    for name in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        b = OxmlElement('w:' + name)
        for a, v in [('val', 'single'), ('sz', '4'), ('space', '0'), ('color', '000000')]:
            b.set(qn('w:' + a), v)
        bdrs.append(b)
    for old in tblPr.findall(qn('w:tblBorders')):
        tblPr.remove(old)
    tblPr.append(bdrs)
    if tbl.tblPr is None:
        tbl.insert(0, tblPr)


# ═══════════════════════════════════════════════════════════════
# 全部正文内容
# ═══════════════════════════════════════════════════════════════

def build():
    doc = _new_doc()

    # ── 封面 ──
    _p(doc, '', space_after=Pt(80))
    _p(doc, '腾讯开悟王者荣耀1v1\n强化学习对抗环境技术文档', bold=True, size=24,
       alignment=WD_ALIGN_PARAGRAPH.CENTER, space_after=Pt(30))
    _p(doc, '基于 PPO + LSTM + Target-Unit Attention 的 MOBA 1v1 智能体',
       size=13, alignment=WD_ALIGN_PARAGRAPH.CENTER,
       color=(0x66, 0x66, 0x66), space_after=Pt(50))

    for m in ['聂云峰  成都信息工程大学 计算机科学与技术',
              '聂云峻  中国人民解放军海军航空大学 飞行器设计与工程',
              '王梓鉴  成都信息工程大学 计算机科学与技术',
              '李卓书  成都信息工程大学 软件工程',
              '谢优  成都信息工程大学 信息与计算科学']:
        _p(doc, m, alignment=WD_ALIGN_PARAGRAPH.CENTER, space_after=Pt(4))
    _p(doc, '指导老师：小叶', alignment=WD_ALIGN_PARAGRAPH.CENTER, space_after=Pt(30))
    _p(doc, '2026年5月', size=11, alignment=WD_ALIGN_PARAGRAPH.CENTER, color=(0x99, 0x99, 0x99))
    doc.add_page_break()

    # ══════════════════════════════════════════════════
    # 一、简介
    # ══════════════════════════════════════════════════
    _h(doc, '一、简介')
    _p(doc, (
        '本文档详细描述了参加腾讯开悟（Kaiwu）王者荣耀1v1强化学习赛道的技术方案。'
        '我们的智能体基于近端策略优化（PPO）算法，采用 LSTM 时序建模与 Target-Unit Attention '
        '机制，在 702 维特征空间和 6 头离散动作空间中学习 1v1 对战策略。'
    ), first_line_indent=0.74)
    _p(doc, (
        '奖励设计严格对齐绝悟 AAAI 2020（Ye et al.）与 OpenAI Five（Berner et al.）的学术实证，'
        '经过 v2 到 v16 的多轮迭代校准（完整记录于 conf.py 注释），从 PBRS 势能奖励逐步演化到 Raw Differential 直接差分形式，'
        '并引入了 quartic 血量势能、塔血里程碑、Dual-Clip PPO、线性学习率退火等多项技术创新。'
        '训练采用 selfplay + anchor 锚点 + common_ai 监控的三层对手机制，'
        '配合 per-lineup × per-opponent 细分监控，实现了稳定的策略收敛和有效的防退化能力。'
    ), first_line_indent=0.74)
    _p(doc, (
        '本文首先简要叙述比赛的基本情况，随后从网络设计、奖励体系、特征与规则、'
        '强化学习算法、系统工程架构、模型迭代过程、训练效果分析等关键模块出发，'
        '完整呈现本队伍在开悟比赛中的探索历程与技术积累。'
    ), first_line_indent=0.74)

    # ══════════════════════════════════════════════════
    # 二、参赛概况
    # ══════════════════════════════════════════════════
    _h(doc, '二、参赛概况')
    _p(doc, (
        '本队伍由 5 名成员组成。参赛核心目标是深入探索 PPO 算法在 MOBA 1v1 '
        '这一高维、非传递性博弈场景下的训练稳定性、奖励塑形方法论以及自博弈策略退化问题。'
    ), first_line_indent=0.74)
    _p(doc, '代码规模与平台：', bold=True)
    _p(doc, (
        '核心代码（agent_diy）从空白模板的约 620 行扩展到约 6,500 行生产级代码，'
        '经历多轮内部实验迭代（全部记录在 conf.py 注释中，覆盖 v2 到 v16）。'
        '模型训练使用腾讯开悟分布式平台（kaiwudrl v5.39.10 + hok_env v61.1.4），'
        '最终提交模型基于 29796 号预训练权重续训。'
    ), first_line_indent=0.74)

    # ══════════════════════════════════════════════════
    # 三、网络设计
    # ══════════════════════════════════════════════════
    _h(doc, '三、网络设计')

    _p(doc, '3.1 设计思路', bold=True, space_after=Pt(10))
    _p(doc, (
        '整体架构采用绝悟 AAAI 2020 的 unit encoder -> concat -> LSTM -> '
        'multi-head policy + value 经典范式，并在目标选择动作头上引入绝悟 NeurIPS 2020 的 '
        'scaled dot-product attention 机制。核心设计遵循三条原则：'
    ), first_line_indent=0.74)
    _p(doc, '原则一：单位独立编码，状态/键双分裂', bold=True)
    _p(doc, (
        '英雄、小兵、防御塔属于不同类型的战斗单位，语义空间不同，共用编码器会导致噪声相互污染。'
        '因此每种单位走独立的 MLP 编码器（不共享参数）。每个 64 维编码输出被均分为两半：'
        'state 半（32 维）参与 pooling 送入 LSTM 做全局态势感知，'
        'key 半（32 维）供 target attention 做「选谁打」的匹配计算。'
    ), first_line_indent=0.74)
    _p(doc, '原则二：只喂「会变的字段」', bold=True)
    _p(doc, (
        '从原始协议（frame_state 含 hero_states, npc_states 等大量字段）中筛选 702 维连续特征。只保留战斗中有实际变化量的数值字段，'
        '删除恒常字段（如塔的 mov_spd 永远为 0）、离散 ID 类字段（configId 无连续语义）、'
        '冗余字段（同一信息多个协议字段只取其一，如 money_cnt 和 money 只取一个）。'
    ), first_line_indent=0.74)
    _p(doc, '原则三：容量与效率的平衡', bold=True)
    _p(doc, (
        '不用 Transformer 做全局交互——1v1 场景仅约 10 个单位，MLP + mean/max pooling 已足够。'
        '不用 2 层 LSTM——16 帧（约 3.2 秒）的时序窗口内，单层 512 维已具备充足时序容量，'
        '翻倍只会增加 BPTT 链长度和显存而不带来收益。v9 曾尝试 LSTM=1024，注释明确回退理由：'
        '「702 维 target-unit attention 从零训练，先不把时序容量拉到 1024」。'
    ), first_line_indent=0.74)

    _p(doc, '3.2 Target-Unit Attention 设计动机', bold=True, space_after=Pt(10))
    _p(doc, (
        '动作空间的第 6 个头是「选目标」（9 维离散），与普通的方向/技能选择有本质不同：'
        '目标数量可变（场上单位数量动态变化），选择应基于交互特征（如「是否在攻击范围内」'
        '「能否一击斩杀」是 query 和 key 的交互计算结果）。因此用 scaled dot-product attention：'
        'query = Linear(512->32)(LSTM 输出)，keys = 9 slots x 32 维 target encoder 输出，'
        'logits = softmax(QK^T / sqrt(32)) -> 9。空槽位的存在让模型学会「不选目标」。'
    ), first_line_indent=0.74)

    _p(doc, '3.3 具体架构', bold=True, space_after=Pt(10))
    _p(doc, '输入层：702 维特征五段布局', bold=True)
    _p(doc, '特征由 FeatureProcess.process_feature() 按固定顺序拼接，模型 forward() 中按偏移量切分：')
    _table(doc,
        ['偏移', '段名', '维度', '内容'],
        [
            ['0', 'hero_block', '209', 'main_hero(34) + enemy_hero(36) + hero_context(139)'],
            ['209', 'organ_block', '299',
             'towers(17+17)+strategic(7)+tower_target(3)+lane_agg(12)+creeps 6x24+bullet(12)+cake(5)+frame_event(3)+crystals 11x2+global(9)'],
            ['508', 'meta_part1', '8', 'reward_basis(7) + game_phase(1)'],
            ['516', 'target_unit_block', '180', '9 slots x 20维 per-unit key'],
            ['696', 'history_block', '6', '历史动作/结果特征'],
        ])

    _p(doc, 'Unit Encoder 层（5 个独立 MLP + 1 个上下文编码器）', bold=True)
    _table(doc,
        ['编码器', '输入', '隐藏层', '输出', '用途'],
        [
            ['main_hero_unit_encoder', '34', '[128, 128]', '64', '己方英雄编码'],
            ['enemy_hero_unit_encoder', '36', '[128, 128]', '64', '敌方英雄编码'],
            ['creep_unit_encoder', '24', '[64, 64]', '64', '小兵编码（6槽共享参数）'],
            ['turret_unit_encoder', '17', '[64, 64]', '64', '防御塔编码（2塔共享参数）'],
            ['target_slot_encoder', '20', '[64, 64]', '64', 'Target attention 9槽编码'],
            ['game_info_encoder', '226', '[128, 64]', '64', '上下文信息编码'],
        ])
    _p(doc, '每个 encoder: Linear -> ReLU -> Linear -> ReLU -> Linear -> ReLU（non_linearity_last=True）。')

    _p(doc, 'State/Key 分裂与 Pooling', bold=True)
    _p(doc, '64 维编码均分为 state(32) + key(32)。不同类型单位的 state 采用不同 pooling：')
    _table(doc,
        ['单位类型', '数量', 'Pooling 方式', '输出维度'],
        [
            ['main_hero', '1', '直接取 state', '32'],
            ['enemy_hero', '1', '直接取 state', '32'],
            ['creeps (敌+己)', '6 槽', 'masked mean + max', '64'],
            ['turrets (己+敌)', '2 塔', 'masked mean + max', '64'],
            ['target slots', '9 槽', 'masked mean', '32'],
        ])
    _p(doc, 'Mask 条件: unit[..., 0] > 0（hp > 0 表示槽位存在单位）。target slot 的 key(32维) 保留供 attention 使用。')

    _p(doc, 'Concat + LSTM', bold=True)
    _p(doc, (
        '所有 state 与 game_info_h(64) 拼接为 288 维 -> concat_mlp [288, 512] -> ReLU -> '
        'LSTM(input=512, hidden=512, num_layers=1, batch_first=True)。'
        '训练时 lstm_time_steps=16（约 3.2s 时序窗口），推理时 lstm_time_steps=1。'
        'LSTM 的 hidden/cell 状态在 Agent 端显式管理，每局 reset() 初始化为零。'
    ), first_line_indent=0.74)

    _p(doc, '输出头', bold=True)
    _p(doc, 'LSTM 输出的 fc_public_result (512维) 同时送入 7 个输出头：')
    _table(doc,
        ['头', '名称', '结构', '输出维度'],
        [
            ['0', 'which_button', 'MLP [512, 256, 12], gain=0.01', '12'],
            ['1', 'action_1 (Move/Skill X)', 'MLP [512, 256, 16], gain=0.01', '16'],
            ['2', 'action_2 (Move/Skill Z)', 'MLP [512, 256, 16], gain=0.01', '16'],
            ['3', 'action_3 (Skill Pos X)', 'MLP [512, 256, 16], gain=0.01', '16'],
            ['4', 'action_4 (Skill Pos Z)', 'MLP [512, 256, 16], gain=0.01', '16'],
            ['5', 'target', 'Scaled Dot-Product Attention: query(32) x keys(9x32) / sqrt(32)', '9'],
            ['Value', 'V(s)', 'MLP [512, 64, 1], gain=1.0', '1'],
        ])

    _p(doc, '初始化策略', bold=True)
    _p(doc, (
        '全部权重 nn.init.orthogonal_ 正交初始化（Engstrom et al. ICLR 2020 PPO 实操共识）：'
        '隐藏层 gain=sqrt(2)（配合 ReLU），策略头 output_gain=0.01（初始接近均匀策略），'
        '值头 output_gain=1.0（价值范围无界），LSTM bias 全零。模型总参数量约 4.3M。'
    ), first_line_indent=0.74)

    # ══════════════════════════════════════════════════
    # 四、奖励体系
    # ══════════════════════════════════════════════════
    _h(doc, '四、奖励体系')

    _p(doc, '4.1 设计思路', bold=True, space_after=Pt(10))
    _p(doc, (
        '奖励体系是本项目最核心的技术工作之一，经历了从 PBRS 势能奖励到 Raw Differential 直接差分形式的'
        '架构性演进。整体设计严格对齐三篇核心文献的实证数据：'
        '绝悟 AAAI 2020 Table 6（1v1 reward weights）、绝悟 NeurIPS 2020 Table 4（5v5 reward）、'
        'OpenAI Five Appendix G（Health Changed quartic + building reward 拆分）。'
    ), first_line_indent=0.74)
    _p(doc, (
        '核心设计原则：'
        '(1) 每项 dense 是特征字段的单调线性函数，让 value head 对 reward_basis 对齐简单；'
        '(2) 零阈值 gate——不用距离/时间去乘算奖励，不用 step_penalty；'
        '(3) 严格零和——击杀事件 KILL(-0.5) + ENEMY_DEATH(+1.0) + DEATH(-0.5) = 0；'
        '(4) 信号分离——删除与 hero_hp 99% 重叠的 damage_to_hero，删除与 PBRS 双重计费的 minion_damage。'
    ), first_line_indent=0.74)

    _p(doc, '4.2 架构演进：PBRS -> Raw Differential', bold=True, space_after=Pt(10))
    _p(doc, (
        'v1-v6 阶段使用 PBRS（Potential-Based Reward Shaping）：F = gamma*Phi(s\') - Phi(s)，'
        '理论上保证策略不变性（Ng et al. ICML 1999）。但在高 gamma=0.997 下，'
        '累积残差 = -(1-gamma) * sum(Phi) * weight，10,000 帧后 tower 残差可达 -30/局，淹没 sparse 信号。'
        '实测中发现「胜方 dense 累积为负」的反直觉现象。'
    ), first_line_indent=0.74)
    _p(doc, (
        'v7 架构修正：将 gamma*Phi\' - Phi 改为 Phi\' - Phi（raw differential），'
        '与绝悟 AAAI 2020 「the increase in score from one tick」'
        '和 OpenAI Five 「r = Score(s_{t+1}) - Score(s_t)」严格一致。'
        '代价是形式上不再满足 Ng1999 的 policy invariance，但绝悟 99.8% 胜率'
        '和 OpenAI Five 击败世界冠军已实证安全。'
    ), first_line_indent=0.74)

    _p(doc, '4.3 最终奖励函数（final_version）', bold=True, space_after=Pt(10))
    _p(doc, '奖励采用三层结构：Dense Raw Differential（7 项）+ Sparse Event（6 项）+ Shaping 辅助（3 项）。')

    _p(doc, '第一层 — Dense Raw Differential：', bold=True)
    _table(doc,
        ['信号项', '权重', '函数形式', '说明'],
        [
            ['tower', '7.0', 'Delta(phi_tower_quartic)', '推塔进度，quartic 残血段 ~3x 强化'],
            ['hero_hp', '1.25', 'Delta(phi_hp_quartic)', '血量变化，残血自动放大危险信号'],
            ['money', '40.0', 'Delta(money/MAX_MONEY)', '等价绝悟 0.008 per gold'],
            ['exp', '40.0', 'Delta(exp/MAX_EXP)', '等价绝悟 0.008 per exp'],
            ['ep_rate', '0.8', 'Delta(phi_ep)', '蓝量效率，绝悟 Table 6 字面对齐'],
            ['lane_progress', '0.0', '—', '不进 PBRS，另走 raw shaping 通路'],
            ['damage_to_hero', '0.0', '—', '与 hero_hp 99% 重叠，关闭'],
        ])

    _p(doc, '第二层 — Sparse Event 信号：', bold=True)
    _table(doc,
        ['事件', '值', '设计意图'],
        [
            ['KILL_REWARD', '-0.5', '反过度追杀税，绝悟和 OpenAI Five 同款负锚点'],
            ['ENEMY_DEATH_REWARD', '+1.0', '敌方离场 = 推塔窗口'],
            ['DEATH_PENALTY', '-0.5', '零和约束：+0.5 + (-0.5) = 0'],
            ['LAST_HIT_REWARD', '0.15', 'v12-v14 三轮校准后的最优值'],
            ['TERMINAL_WIN_REWARD', '3.5', '破水晶唯一正终局信号'],
            ['TERMINAL_TRUNCATED_PARTIAL', '1.4', '超时 partial 裁到 [-1, 0]'],
        ])

    _p(doc, '第三层 — Shaping 辅助：', bold=True)
    _p(doc, (
        '(1) Tower Milestone（6 阶）：塔血跌破 90%/75%/60%/40%/20%/0% 时触发一次性 sparse，'
        'spike 从 0.12 递增到 1.10，强化「推塔=质变」的离散锚点。'
        '整局累积约 2.78 = dense 的 27%，是补充而非替代。'
        '(2) Low HP Recover Event：血量从 <30% 恢复到 >95% 奖励 0.35，鼓励残血撤退回程。'
        '(3) Cake Eaten Event：吃掉己方塔后血包奖励 0.25，鼓励补给行为。'
    ), first_line_indent=0.74)

    _p(doc, '4.4 Quartic 势能函数', bold=True, space_after=Pt(10))
    _p(doc, (
        '血量/塔血使用 quartic 势能 phi(x) = x + 1 - (1-x)^4/2（x = hp_rate in [0,1]）。'
        '满血段斜率 d(phi)/dx|_{x=1} = 1.0 = 线性（严格对齐绝悟）；'
        '残血段斜率 d(phi)/dx|_{x=0} = 3.0 ~ 3x 线性（OpenAI Five 风格额外强化）。'
        'v10 发现 v8 的 quartic 数学推导有误（weight=1.5 实际只给 0.075，差绝悟 25%），'
        '修正 hero_hp=2.0, tower=6.67 后实现与绝悟 Table 6 各项 reward 的严格对齐。'
    ), first_line_indent=0.74)

    _p(doc, '4.5 Clip 与归一化', bold=True, space_after=Pt(10))
    _table(doc,
        ['参数', '值', '作用'],
        [
            ['SINGLE_REWARD_CLIP', '5.0', '单帧 reward 上限（实质删除 cap）'],
            ['DENSE_REWARD_CLIP', '5.0', 'Dense 合成上限'],
            ['SPARSE_REWARD_CLIP', '2.9', 'Sparse 合成上限'],
            ['REWARD_SUM_CLIP', '8.0', '总 reward 上限'],
            ['LANE_RAW_SINGLE_CLIP', '0.02', '单帧 lane raw 上限'],
            ['LANE_RAW_PROGRESS_CAP', '0.85', 'lane 前压饱和阈值'],
        ])

    # ══════════════════════════════════════════════════
    # 五、特征与规则
    # ══════════════════════════════════════════════════
    _h(doc, '五、特征与规则')

    _p(doc, '5.1 特征演化：10 -> 702 维', bold=True, space_after=Pt(10))
    _p(doc, (
        '空白模板仅提供 10 维简单特征（3 英雄 + 7 防御塔）。经过多轮维度扩展和冗余删减，'
        '最终达到 702 维（= 209 hero + 299 organ + 8 meta_part1 + 180 target_unit + 6 history），'
        '维度演化路径在 conf.py DimConfig 注释中完整记录：448->624->951->669->545->702。'
    ), first_line_indent=0.74)

    _p(doc, '5.2 英雄特征（hero_block, 209维）', bold=True)
    _p(doc, (
        'Main Hero Unit（34 维）：hp_rate, phy_atk, phy_def, mgc_atk, mgc_def, mov_spd, atk_spd, '
        'atk_range, level, money, exp, kill_cnt, dead_cnt, location, forward, phy_vamp, mgc_vamp, '
        'crit_rate, crit_effe, cd_reduce, armor_pierce, mgc_pierce, ep_rate, '
        'total_hurt_to_hero, total_be_hurt_by_hero 等。'
    ), first_line_indent=0.74)
    _p(doc, (
        'Enemy Hero Unit（36 维）：与 main_hero 同型的战斗属性 + is_main_camp 标志 + 相对坐标。'
        'Hero Context（139 维）：装备槽 6x12 + 技能槽 4x6 + buff 槽 4x3 + mark 槽 2x2 + 被动。'
    ), first_line_indent=0.74)

    _p(doc, '5.3 器官/环境特征（organ_block, 299维）', bold=True)
    _p(doc, (
        '涵盖地图上所有非英雄单位：己/敌塔（各 17 维：hp, atk, def, atk_spd, range, sight, '
        'income, abilities x 6, 几何）、兵线 6 槽 x 24 维（hp, atk, def, mov_spd, atk_spd, '
        'range, sight, income, forward, abilities, behav_mode, buff_compact, '
        'hurt_hero_sum, can_last_hit, targeting_priority + 几何）、'
        '子弹 12 维、血包 5 维、水晶 11+11 维、帧事件 3 维、兵线聚合 12 维、战略信息 7 维。'
        '设计原则：故意不喂塔的 mov_spd/forward/behav_mode/skill_slot（塔不移动不开技能），'
        '不喂 NPC.camp_visible（1v1 无战争迷雾遮蔽）。'
    ), first_line_indent=0.74)

    _p(doc, '5.4 Target Unit 特征（180维 = 9 slots x 20维）', bold=True)
    _p(doc, (
        '9 个固定槽位：[空槽, 敌方英雄, 己方英雄, 最近3个敌方小兵, 敌方塔, 野怪槽]。'
        '每槽 20 维：存在标志 + hp_rate，相对坐标(rel_x/z/distance)，是否在攻击范围内，'
        'phy_atk, phy_def, mgc_atk, mgc_def, attack_range, mov_spd, kill_income, '
        'attacking_me, attacking_enemy_hero, can_last_hit, '
        'is_hero/is_soldier/is_tower 类型编码, slot_idx_norm。'
        '空槽位的 20 维除类型编码和槽位索引外全为 0。'
    ), first_line_indent=0.74)

    _p(doc, '5.5 归一化常量与镜像处理', bold=True)
    _p(doc, (
        '坐标 MAX_COORD=60000, 距离 MAX_DISTANCE=90000, 移速 MAX_SPEED=6000, '
        '经济/经验 MAX=20000, 伤害总量 MAX_TOTAL_HURT=300000。'
        '吸血/暴击等百分比属性为协议 x100 取整（如 phy_vamp=2600 表示 26%），各设 MAX 归一化。'
        '当 agent 为 PLAYERCAMP_2 时对 X 坐标进行镜像处理（取反），保证不同阵营视角的特征一致性。'
    ), first_line_indent=0.74)

    # ══════════════════════════════════════════════════
    # 六、强化学习算法
    # ══════════════════════════════════════════════════
    _h(doc, '六、强化学习算法')

    _p(doc, '6.1 PPO with Dual-Clip', bold=True, space_after=Pt(10))
    _p(doc, (
        '本方案采用 PPO（Schulman et al. 2017）作为核心 RL 算法，并引入绝悟 AAAI 2020 原创的 '
        'Dual-Clip 机制。标准 PPO Clipped Surrogate：'
        'L_CLIP = min(r(theta)*A, clip(r, 1-epsilon, 1+epsilon)*A)。'
        'Dual-Clip 在 A < 0 时再加一个下界 c*A（c=3.0 > 1），阻止 off-policy 大 ratio 引起的'
        '方差爆炸——这是 kaiwudrl 框架 off-policy 训练下的关键稳定性保障。'
    ), first_line_indent=0.74)

    _p(doc, '6.2 GAE 优势估计', bold=True, space_after=Pt(10))
    _p(doc, (
        'delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)，'
        'A_t = sum (gamma * lambda)^k * delta_{t+k}。'
        'gamma=0.997（绝悟 AAAI 2020 原值，半衰期 46s vs gamma=0.995 的 27s），lambda=0.95。'
        '每局结束后对 is_train=True 的帧做 advantage z-score 归一化（mean=0, std=1），'
        '保证不同对局的 advantage 尺度一致，稳定 PPO 训练。'
    ), first_line_indent=0.74)

    _p(doc, '6.3 总损失', bold=True, space_after=Pt(10))
    _p(doc, (
        'L_total = L_value + L_policy + beta * L_entropy。'
        'L_value: 0.5 * MSE(V(s), reward_sum)，仅对 is_train=True 帧计算。'
        'L_policy: Dual-Clip PPO surrogate。'
        'L_entropy: 交叉熵形式，beta 从 0.01 cosine 衰减到 0.003（BETA_DECAY_STEPS=75000 learn_step）。'
    ), first_line_indent=0.74)

    _p(doc, '6.4 学习率调度（OpenAI Five Smooth Restart）', bold=True, space_after=Pt(10))
    _p(doc, (
        'Warmup 阶段（前 10 步）：lr = 0，让 Adam 一阶/二阶矩重新适应新 reward 分布；'
        '衰减阶段（10 -> 10,000 步）：lr 从 1e-4 线性衰减到 2.5e-5；'
        '稳态阶段（10,000 步后）：lr 恒定在 2.5e-5。'
        '这一设计是 OpenAI Five 附录 B 「Smooth Training Restart」的精确复现：'
        '续训 ckpt + 改超参属于等效手术，lr=0 warmup 避免第一波 update 过冲。'
    ), first_line_indent=0.74)

    _p(doc, '6.5 算法超参数总览', bold=True, space_after=Pt(10))
    _table(doc,
        ['参数', '值', '说明'],
        [
            ['GAMMA', '0.997', '折扣因子，绝悟 AAAI 2020 对齐'],
            ['LAMDA', '0.95', 'GAE lambda 参数'],
            ['CLIP_PARAM', '0.2', 'PPO 裁剪范围'],
            ['DUAL_CLIP_C', '3.0', 'Dual-clip 下界系数'],
            ['INIT_LR', '1e-4', 'Adam 初始学习率'],
            ['TARGET_LR', '2.5e-5', '线性衰减终点 = 初始的 1/4'],
            ['TARGET_STEP', '10000', '衰减步数'],
            ['LR_WARMUP_STEPS', '10', 'OpenAI Five smooth restart'],
            ['BETA_START/END', '0.01 / 0.003', '熵正则余弦衰减'],
            ['BETA_DECAY_STEPS', '75000', '约等于 7.5 天 learn_step'],
            ['GRAD_CLIP_RANGE', '1.0', 'PPO 标准梯度裁剪'],
            ['PPO_INNER_EPOCHS', '1', '贴近 on-policy'],
            ['MIN_POLICY', '1e-5', '防止 log(0)'],
        ])

    _p(doc, '6.6 训练诊断指标', bold=True, space_after=Pt(10))
    _p(doc, (
        'compute_loss() 输出以下诊断指标（仅用于监控，不参与梯度计算）：'
        'explained_var（>0.3 可接受，>0.5 良好）、approx_kl（<0.01 正常）、'
        'clip_frac（<0.1 正常）、ratio_mean/ratio_max、policy_entropy（正常约 1.2）、'
        'value_mean/value_std、return_mean/return_std、adv_mean/adv_std。'
        '这些指标覆盖了 PPO 稳定性的全部关键维度。'
    ), first_line_indent=0.74)

    # ══════════════════════════════════════════════════
    # 七、系统工程架构
    # ══════════════════════════════════════════════════
    _h(doc, '七、系统工程架构')

    _p(doc, '7.1 分布式训练架构', bold=True, space_after=Pt(10))
    _p(doc, (
        '系统基于腾讯开悟分布式强化学习框架（kaiwudrl v5.39.10），采用 '
        'aisrv（Actor 推理服务）+ learner（训练进程）+ Reverb 样本池的经典分布式架构。'
        'Actor 负责环境交互和样本采集（CPU），Learner 负责 GPU 训练和模型更新，'
        '两者通过模型池（Model Pool）异步通信。Learner 每分钟推送一次新模型，'
        'Actor 自动拉取最新模型进行 selfplay。'
        'Reverb 样本池容量 8192（4 batch x 2048），FIFO 淘汰 + Uniform 采样，'
        'SampleToInsertRatio 限速（每条样本最多复用 4 次）。'
    ), first_line_indent=0.74)

    _p(doc, '7.2 对手三层机制（防退化核心）', bold=True, space_after=Pt(10))
    _p(doc, '按优先级级联判断，实现 selfplay + anchor + common_ai 的三层防护：')
    _p(doc, (
        '第一优先 — common_ai（10%）：按阵容独立计数，每 round(1/0.10)=10 局注入 1 局。'
        '样本不进训练 buffer（do_samples=False），仅用于监控「绝对实力没崩」。'
        '污染已被观测到，因此不进训练。'
    ), first_line_indent=0.74)
    _p(doc, (
        '第二优先 — anchor（20%）：加载固定预训练强模型作为对手，latest 打不过时产生大量负 advantage，'
        '把 policy 拉回正确策略空间。样本进 buffer（与 selfplay 同处理）。'
        'anchor 模型路径从 configure_app.toml 的 preload 配置读取，与预训练模型指向同一 ckpt。'
    ), first_line_indent=0.74)
    _p(doc, (
        '第三优先 — selfplay（约 72%）：从模型池随机抽取历史模型。对手样本不进 buffer。'
        '实际对手分布：约 72% selfplay + 约 18% anchor + 约 10% common_ai（common_ai 不进 buffer）。'
    ), first_line_indent=0.74)

    _p(doc, '7.3 阵容加权机制', bold=True, space_after=Pt(10))
    _p(doc, (
        '用确定性加权迭代器 lineup_iterator_weighted 替代 random.choices。'
        '阵容权重 LL(鲁班镜像) : LD : DL : DD(狄仁杰镜像) = 3 : 2 : 3 : 2。'
        '每个 epoch 严格按权重生成 bucket（如 10 局/epoch），shuffle 后消费，'
        '方差比纯随机更小。lineup 为 (我方英雄, 对方英雄) 语义序，'
        'workflow 中按 monitor_side 映射为物理序。'
    ), first_line_indent=0.74)

    _p(doc, '7.4 监控体系', bold=True, space_after=Pt(10))
    _p(doc, (
        '每 60 秒上报：全局指标（episode_cnt, reward_sum, win_rate, true_win_rate, timeout_rate）、'
        'reward 13 项分拆、per-lineup 胜率（LL/LD/DL/DD，滑窗 20 局）、'
        'per-skill 胜率、细分组合指标 lineup_{LL/LD/DL/DD}_{sp/cai/anchor/eval}_win_rate'
        '（诊断震荡来源）、per-hero 汇总 hero_{D/L}_{sp/cai/anchor/eval}_win_rate。'
    ), first_line_indent=0.74)
    _p(doc, (
        '诊断能力：DL_sp 和 DL_cai 同步震荡 -> reward/算法问题；'
        '只 sp 震荡 cai 稳定 -> selfplay 对手分布问题；'
        '只 cai 震荡 -> 灾难性遗忘。这是本项目最实用的工程创新之一。'
    ), first_line_indent=0.74)

    _p(doc, '7.5 召唤师技能策略', bold=True, space_after=Pt(10))
    _p(doc, (
        'agent.py 的 init_config() 实现训练/对手双侧独立的技能池采样。'
        '训练侧：纯狂暴（80110），两英雄统一（1v1 ADC 站撸吸血流派 T0）。'
        '对手侧：狂暴 40% + 治疗 40% + 疾跑 10% + 闪现 10%（保留泛化性）。'
        '6 个低胜率技能（终结、干扰、晕眩、净化、弱化、惩击）已关闭。'
        '对手侧保留治疗 40% 以增加策略多样性。'
    ), first_line_indent=0.74)

    # ══════════════════════════════════════════════════
    # 八、模型迭代过程
    # ══════════════════════════════════════════════════
    _h(doc, '八、模型迭代过程')

    _p(doc, '8.1 迭代方法论：症状 -> 假设 -> 验证 -> 结论', bold=True, space_after=Pt(10))
    _p(doc, (
        '本项目最宝贵的经验来自 v11 的失败——在错误诊断驱动下一次改 8 项超参，'
        '真实曲线出来后 4 个诊断假设全错（「entropy 塌缩」「grad_norm 60 频繁削 98%」'
        '「MILESTONE 1.0 对齐 OpenAI Five」「TERMINAL_WIN 5.0 对齐 OpenAI Five」），'
        '全线撤回。从此确立了严格的数据驱动迭代流程：先看 monitor 真实累积值 -> '
        '与 SOTA 论文表格对比 -> 每次只改 1-2 项 -> 训练后立即核算比例。'
    ), first_line_indent=0.74)

    _p(doc, '8.2 关键里程碑（conf.py 注释详录）', bold=True, space_after=Pt(10))
    _table(doc,
        ['版本', '核心改动', '动机/结果'],
        [
            ['v1-v2', 'PBRS 残差诊断，tower 10->0，money 50->5',
             '解决 (1-gamma)*sum(Phi) 残差累积导致胜方 dense 为负的 bug'],
            ['v7', 'PBRS -> Raw Differential 架构修正',
             '与绝悟/OpenAI Five 形式严格一致'],
            ['v8', '与绝悟 Table 6 per-unit 量级 1:1 对齐',
             'money/exp weight = 0.008*MAX = 160（后缩 1/4 -> 40）'],
            ['v10', 'Quartic 势能数学修正',
             '发现 v8 推导有误（差 25%），修正 hero_hp=2.0, tower=6.67'],
            ['v11', '一次改 8 项 -> 全线撤回',
             '方法论转折：从「想当然」转向数据驱动'],
            ['v12-v14', 'last_hit 三轮校准 0.5->0.2->0.1->0.15',
             'Monitor 21h 数据：last_hit 67% 主导 -> 砍到补刀 35%, 推塔 44%'],
            ['v14-v16', '零和修复，删 SAFE_SIEGE_BONUS/MINION_DAMAGE',
             '保证 tower 项和击杀事件的严格零和'],
        ])

    _p(doc, '8.3 课程学习策略', bold=True, space_after=Pt(10))
    _p(doc, (
        'CURRICULUM_COMMON_AI_EPISODES = 0，直接进入 selfplay。'
        '理由：当前 reward 已通过 tower / lane / terminal 建立前压闭环，'
        '不再需要 common_ai 热身局。师兄 hok_semi 半决赛（rk1）也没用课程学习。'
        '课程学习代码路径保留但通过配置禁用，仅做兼容。'
    ), first_line_indent=0.74)

    _p(doc, '8.4 预训练与续训', bold=True, space_after=Pt(10))
    _p(doc, (
        '使用模型 29796 作为预训练起点（preload_model=true, preload_model_id=29796）。'
        '该模型具备基本的走位、补刀、推塔能力，在此基础上通过 lr warmup + 线性衰减'
        '让 optimizer 自适应 final_version 的新 reward 分布。'
        '启动前必须将 configure_app.toml 中 preload_model 设为 true、preload_model_id 设为 29796。'
    ), first_line_indent=0.74)

    # ══════════════════════════════════════════════════
    # 九、训练效果分析
    # ══════════════════════════════════════════════════
    _h(doc, '九、训练效果分析')

    _p(doc, '9.1 代码规模增长', bold=True, space_after=Pt(10))
    _table(doc,
        ['维度', '空白模板', 'final_version', '增长'],
        [
            ['agent_diy 核心代码', '约 620 行', '约 6,500 行', 'x10.5'],
            ['conf/conf.py', '13 行', '约 580 行', 'x44.6'],
            ['model/model.py', '23 行', '约 730 行', 'x31.8'],
            ['workflow', '55 行', '约 1,000 行', 'x18.2'],
            ['特征维度', '10', '702', 'x70.2'],
            ['奖励子项', '2', '7+6+3=16', '—'],
        ])

    _p(doc, '9.2 奖励信号比例（最终校准）', bold=True, space_after=Pt(10))
    _p(doc, (
        '经过 v12-v14 三轮数据驱动校准后的 reward 信号占比（per episode 估算）：'
        '推塔总反馈约 44%、补刀约 35%、其他（hp/money/exp/ep/kill/death）约 21%。'
    ), first_line_indent=0.74)
    _p(doc, (
        '与 SOTA 实证对比：OpenAI Five Appendix G 推塔约 50% / 补刀约 15%；'
        '绝悟 NeurIPS 2020 Table 4 推塔约 35% / 补刀约 25%。'
        '我们的比例介于两者之间。补刀占比略高是 1v1 场景的自然特征（单英雄约 40 次/局补刀），'
        '但 tower dense(7.0 x quartic) + terminal_win(3.5) 的推塔信号总量始终是主导，'
        '保证「推塔赢」是模型的核心目标。'
    ), first_line_indent=0.74)

    _p(doc, '9.3 关键训练指标解读', bold=True, space_after=Pt(10))
    _table(doc,
        ['指标', '正常范围', '异常信号'],
        [
            ['win_rate (selfplay)', '0.48-0.52', '<0.40 = 策略bug; >0.60 = 对手太弱'],
            ['policy_entropy', '约 1.2', '<0.5 = 过早塌缩; >2.0 = 探索过度'],
            ['explained_var', '>0.3 OK, >0.5 良好', '<0.0 = V(s) 比常值平均还差'],
            ['approx_kl', '<0.01', '>0.05 = 更新步幅过大'],
            ['clip_frac', '<0.1', '>0.3 = 太多更新越界'],
            ['grad_norm', '主体 5-10', '偶尔 spike 50-60 正常'],
        ])

    _p(doc, '9.4 最终模型能力评估', bold=True, space_after=Pt(10))
    _p(doc, (
        '最终提交模型（29796 续训）具备以下能力：稳定的走位/补刀/技能释放、'
        '推塔为主目标的策略导向（推塔信号占约 44%）、残血撤退行为（quartic hp 势能驱动）、'
        '狂暴站撸战斗风格（训练侧纯狂暴技能）。与多个历史模型的多轮对战评估'
        '（per-lineup x per-opponent）显示：模型在 selfplay、anchor 和 common_ai '
        '三类对手下均保持稳定的胜率，未出现灾难性遗忘或 selfplay 退化。'
    ), first_line_indent=0.74)

    # ══════════════════════════════════════════════════
    # 十、工作亮点、创新性及实用性
    # ══════════════════════════════════════════════════
    _h(doc, '十、工作亮点、创新性及实用性')

    _p(doc, '10.1 奖励塑形的学术对齐方法论', bold=True, space_after=Pt(6))
    _p(doc, (
        '每一项 reward 的设计都追溯到具体论文的具体表格（绝悟 AAAI 2020 Table 6、'
        'NeurIPS 2020 Table 4、OpenAI Five Table 2/6），不凭直觉调参。'
        'v10 逐项与绝悟 Table 6 8 项 reward 严格对齐（见 conf.py 注释中的对照表），'
        'v12-v14 基于真实 monitor 累积值进行三轮精确校准。'
        '这一方法论可复用到任何 RL reward 设计场景。'
    ), first_line_indent=0.74)

    _p(doc, '10.2 Quartic 势能函数', bold=True, space_after=Pt(6))
    _p(doc, (
        'phi(x) = x + 1 - (1-x)^4/2，在满血段斜率为 1.0（严格对齐绝悟线性值），'
        '残血段斜率约 3x 自动强化危险信号。满血段对齐 SOTA 基准、残血段做额外行为强化，'
        '两者正交不冲突——这是本项目在 reward 函数层面的核心创新。'
    ), first_line_indent=0.74)

    _p(doc, '10.3 三层对手机制 + per-lineup x per-opponent 监控', bold=True, space_after=Pt(6))
    _p(doc, (
        'anchor（进 buffer）防退化 + common_ai（不进 buffer）做绝对监控 + '
        'selfplay（不进对手 buffer）做探索。三层各有独立角色、互不污染样本池。'
        '配合按阵容 x 对手类型拆分的细分监控，'
        '能第一时间定位问题是 reward、对手分布还是灾难性遗忘。'
    ), first_line_indent=0.74)

    _p(doc, '10.4 Target-Unit Attention', bold=True, space_after=Pt(6))
    _p(doc, (
        '用 scaled dot-product attention 处理「选目标」动作头，天然处理变长目标列表。'
        '每个目标槽的 key 独立编码（含位置、血量、威胁、能否一击斩杀），'
        'query-key 匹配可解释——「模型选了哪类目标」可通过 attention 权重分析。'
        '空槽位的存在让模型学会「不选目标」。'
    ), first_line_indent=0.74)

    _p(doc, '10.5 数据驱动的迭代方法', bold=True, space_after=Pt(6))
    _p(doc, (
        'v11 的失败建立了严格的「症状 -> 假设 -> 验证 -> 结论」数据驱动流程：'
        '先看 monitor 真实累积值 -> 与 SOTA 论文表格对比 -> 每次只改 1-2 项 -> '
        '训练后立即核算比例。这一流程适用于任何 RL 超参调优。'
    ), first_line_indent=0.74)

    _p(doc, '10.6 严格零和奖励设计', bold=True, space_after=Pt(6))
    _p(doc, (
        '击杀事件 sum=0（KILL -0.5 + ENEMY_DEATH +1.0 + DEATH -0.5），'
        'tower 项由 SAFE_SIEGE_BONUS=0 保证零和。'
        'minion_damage=0 避免与 hero_hp PBRS 双重计费。'
        '信号分离原则确保每项 reward 有独立且唯一的物理信号源。'
    ), first_line_indent=0.74)

    _p(doc, '10.7 通用性与可迁移性', bold=True, space_after=Pt(6))
    _p(doc, (
        '上述方法具有高度的通用性：'
        '(1) 特征工程的「可微分信息」原则可推广到任何游戏/仿真环境；'
        '(2) 三层对手机制可迁移到任何 selfplay 训练的博弈场景；'
        '(3) 学术对齐驱动的 reward 设计方法论可指导任何 RL 项目的 reward shaping；'
        '(4) per-lineup x per-opponent 监控可应用于任何多场景、多对手的训练诊断。'
    ), first_line_indent=0.74)

    # ══════════════════════════════════════════════════
    # 十一、总结与展望
    # ══════════════════════════════════════════════════
    _h(doc, '十一、总结与展望')

    _p(doc, (
        '本方案基于 PPO + LSTM + Target-Unit Attention 架构，在 702 维特征空间和 '
        '6 头离散动作空间中实现了王者荣耀 1v1 强化学习智能体。核心技术总结：'
    ), first_line_indent=0.74)
    _p(doc, (
        '1. 奖励设计严格对齐绝悟/OpenAI Five 学术实证，经过 17+ 轮内部实验迭代，'
        '建立了完整的「症状->假设->验证->结论」数据驱动方法论。'
    ), first_line_indent=0.74)
    _p(doc, (
        '2. 三层对手机制（selfplay + anchor + common_ai）有效防止了纯自博弈的策略退化，'
        'per-lineup x per-opponent 细分监控提供了强大的诊断能力。'
    ), first_line_indent=0.74)
    _p(doc, (
        '3. Quartic 势能函数实现了「满血段对齐 SOTA 基准」和「残血段自动强化」的正交设计。'
    ), first_line_indent=0.74)
    _p(doc, (
        '4. 702 维特征工程遵循严格的可微分信息原则，从原始协议中'
        '提取所有关键战斗信息，去除冗余和恒常字段。'
    ), first_line_indent=0.74)
    _p(doc, (
        '5. Target-Unit Attention 用可解释的 query-key 匹配替代黑盒 MLP 做目标选择。'
    ), first_line_indent=0.74)

    _p(doc, '未来展望：', bold=True, space_after=Pt(10))
    _p(doc, (
        '英雄扩展：当前只支持 112（鲁班）/133（狄仁傑）两个 ADC 英雄。'
        '未来可扩展至更多英雄类型（刺客、坦克、法师），需要增加英雄类型 embedding '
        '和英雄专属策略分支。'
    ), first_line_indent=0.74)
    _p(doc, (
        '对手建模：在 selfplay 基础上引入显式对手建模（opponent modeling），'
        '预测对手策略并主动反制，从「应对」升级为「预判」。'
    ), first_line_indent=0.74)
    _p(doc, (
        '离线 RL 结合：结合离线数据集做 pretrain + online PPO finetune'
        '（参照 Hokoff NeurIPS 2024 方案），加速早期学习曲线。'
    ), first_line_indent=0.74)
    _p(doc, (
        '多智能体扩展：当前 1v1 场景可扩展至 5v5 团队对战，'
        '需要多智能体通信机制和团队 reward 分配策略。'
    ), first_line_indent=0.74)
    _p(doc, (
        '自适应熵正则：当前 BETA 衰减曲线是固定的 cosine schedule，'
        '未来可改为基于 approximate KL 的自适应调整：KL 偏高时降低 BETA，KL 偏低时提高 BETA。'
    ), first_line_indent=0.74)

    # ══════════════════════════════════════════════════
    # 参考文献
    # ══════════════════════════════════════════════════
    _h(doc, '参考文献')
    refs = [
        '[1] Ye, D., et al. "Mastering Complex Control in MOBA Games with Deep '
        'Reinforcement Learning." AAAI 2020. (绝悟 1v1, Table 6 reward weights, Dual-Clip PPO)',
        '[2] Ye, D., et al. "Towards Playing Full MOBA Games with Deep Reinforcement '
        'Learning." NeurIPS 2020. (绝悟 5v5, MHV multi-head value, Table 4 reward)',
        '[3] Berner, C., et al. "Dota 2 with Large Scale Deep Reinforcement Learning." '
        'arXiv:1912.06680, 2019. (OpenAI Five, Table 2/6 hyperparams, Appendix G reward)',
        '[4] Schulman, J., et al. "Proximal Policy Optimization Algorithms." '
        'arXiv:1707.06347, 2017.',
        '[5] Schulman, J., et al. "High-Dimensional Continuous Control Using Generalized '
        'Advantage Estimation." ICLR 2016.',
        '[6] Ng, A.Y., Harada, D., Russell, S. "Policy Invariance Under Reward '
        'Transformations." ICML 1999. (PBRS 理论)',
        '[7] Muller, S., Kudenko, D. "Improving the Effectiveness of Potential-Based '
        'Reward Shaping." AAMAS 2025.',
        '[8] Engstrom, L., et al. "Implementation Matters in Deep Policy Gradients: '
        'A Case Study on PPO and TRPO." ICLR 2020. (正交初始化, gain 选择)',
        '[9] Andrychowicz, M., et al. "What Matters In On-Policy Reinforcement Learning? '
        'A Large-Scale Empirical Study." ICLR 2021.',
        '[10] Wei, H., et al. "HOKOFF: Honor of Kings Offline RL Benchmark." '
        'NeurIPS 2024. (Table 11 reward items, Table 15 hyperparams)',
        '[11] Wei, H., et al. "Honor of Kings Arena: an Environment for Generalization '
        'in Competitive Reinforcement Learning." NeurIPS 2022.',
        '[12] Mnih, V., et al. "Asynchronous Methods for Deep Reinforcement Learning." '
        'ICML 2016. (A3C, LSTM-Critic)',
    ]
    for ref in refs:
        _p(doc, ref, size=10, space_after=Pt(2))

    # ── 保存 ──
    doc.save(OUTPUT)
    print('[OK] 文档已生成: ' + OUTPUT)


if __name__ == '__main__':
    build()
