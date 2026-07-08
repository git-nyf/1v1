#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Clone template slides and populate with defense PPT content."""

import copy
import os
import shutil
from lxml import etree
from pptx import Presentation
from pptx.util import Pt, Emu
from pptx.oxml.ns import qn
from pptx.dml.color import RGBColor

TEMPLATE_PATH = r"d:\kaiwu_1v1\2026腾讯开悟公开赛-线下答辩ppt模版.pptx"
OUTPUT_PATH = r"d:\kaiwu_1v1\output.pptx"

# ============================================================
# Helper functions
# ============================================================

def clone_slide(prs, src_slide):
    """Deep-copy a slide (shapes + image relationships)."""
    slide_layout = src_slide.slide_layout
    new_slide = prs.slides.add_slide(slide_layout)
    # Remove default shapes on new slide
    for shape in list(new_slide.shapes):
        sp = shape._element
        sp.getparent().remove(sp)
    # Copy all shapes from source
    for elem in list(src_slide.shapes._spTree):
        if elem.tag not in {
            qn("p:sp"), qn("p:pic"), qn("p:cxnSp"), qn("p:grpSp"), qn("p:graphicFrame")
        }:
            continue
        new_elem = copy.deepcopy(elem)
        new_slide.shapes._spTree.append(new_elem)
    # Copy image relationships by embedding the image blob into the new slide
    for rId, rel in src_slide.part.rels.items():
        if "image" in rel.reltype:
            image_part = rel.target_part
            # Add the image blob to the new slide's part
            try:
                new_slide.part.relate_to(image_part, rel.reltype)
            except Exception:
                pass  # already exists or incompatible
    return new_slide


def set_textbox_text(shape, text, font_name=None, font_size=None, bold=None, color=None):
    """Replace all text in a shape's text frame."""
    tf = shape.text_frame
    for p in list(tf.paragraphs):
        p._element.getparent().remove(p._element)
    lines = text.split('\n')
    for i, line in enumerate(lines):
        p = tf.add_paragraph()
        run = p.add_run()
        run.text = line
        if font_name:
            run.font.name = font_name
        if font_size is not None:
            run.font.size = font_size
        if bold is not None:
            run.font.bold = bold
        if color is not None:
            run.font.color.rgb = color


def find_shape(slide, name_substr):
    for shape in slide.shapes:
        if name_substr in shape.name:
            return shape
    return None


# ============================================================
# Content data
# ============================================================

TOC_SECTIONS = [
    ('01', '板块一：问题定义与环境建模'),
    ('02', '板块二：特征工程——从10维到702维'),
    ('03', '板块三：网络架构——Unit-Encoder + Target Attention'),
    ('04', '板块四：奖励设计——16项三层精细奖励'),
    ('05', '板块五：训练策略——PPO与对抗体系'),
    ('06', '板块六：实验迭代与工程体系'),
]

# Each entry: (title, body) where body is either a subtitle string or list of bullet lines
SLIDES = [
    # ====== Section 1: Problem & Environment (4 slides) ======
    ('板块一：问题定义与环境建模',
     '赛题规则 · 动作空间 · 核心挑战 · 系统架构'),

    ('赛题规则与动作空间', [
        '【比赛规则】',
        '• 地图：墨家机关道 1v1，镜像对称 | 胜利条件：摧毁敌方防御塔 (sub_type=21) -> hp <= 0',
        '• 对局时长：约 2 分钟，约 3600 帧（每秒约30帧，1 step 约 6 frame 约 200ms）',
        '• 终止类型：terminated (塔破) / truncated (超时截断) / train_test 模式 1000 帧截断',
        '',
        '【6 头离散动作空间】（约 700 万种组合）',
        '• which_button(12) x action_1(16) x action_2(16) x action_3(16) x action_4(16) x target(9)',
        '• 第 6 头 target 条件依赖第 1 头 which_button: legal_action 随 button 选择动态变化',
        '• 空动作 NONE_ACTION = [0, 15, 15, 15, 15, 0]',
        '• 代码出处：conf.py:497 LABEL_SIZE_LIST / definition.py NONE_ACTION',
    ]),

    ('核心挑战与系统架构', [
        '【四大核心挑战】',
        '• 稀疏奖励: 几千帧后才破塔，单帧信号极弱 -> 7 dense + 6 sparse + 3 shaping',
        '• 超大动作空间: 700 万组合，合法动作动态变化 -> Unit-Encoder + Target Attention',
        '• 零和自博弈: 双方策略互相追逐，reward 容易退化 -> 严格零和 + anchor 锚点',
        '• 训练非平稳: 1v1 自博弈高度非平稳 -> Dual-Clip PPO + Beta cosine 退火',
        '',
        '【KaiwuDRL 分布式 Actor-Learner 架构】',
        'Actor: env.reset() -> agent.predict(obs) -> env.step(action) -> FrameCollector -> GAE -> Reverb',
        'Learner: Reverb Uniform 采样 (2048 batch) -> PPO 更新 -> 模型池 -> Actor 每 1min 拉取',
        'Reverb 池容量 8192，Fifo 淘汰，SampleToInsertRatio=4 (代码: configure_app.toml)',
    ]),

    ('项目规模总览：从空白模板到 final_version', [
        '对比维度               | 官方空白模板              | final_version                         | 增长',
        'agent_diy 核心代码      | 约 620 行                 | 约 6,500 行                           | x10.5',
        '特征维度               | 10 (3英雄+7塔)             | 702 (英雄209+场景299+元信息14+目标槽180) | x70',
        '奖励子项               | 2 (tower+forward)         | 16 (7 dense+6 sparse+3 shaping)       | x8',
        '网络架构               | MLP[10,256,256]+LSTM      | Unit-Encoder x4 + LSTM + Target Attention | 重构',
        '内部迭代               | 0                         | 17+ 轮实验 (v2->v18)                   | —',
    ]),

    # ====== Section 2: Feature Engineering (5 slides) ======
    ('板块二：特征工程——从10维到702维',
     '英雄特征 · 场景特征 · 元信息 · 目标槽 · 镜像处理 · 维度演化'),

    ('特征工程全景：702维 = 4大模块', [
        '为什么必须扩特征？基线 10 维只有英雄存活/坐标 + 塔血率/存活/坐标。',
        'AI 不知道技能冷却、不知道小兵位置、不知道经济差——蒙着眼打。',
        '',
        '【702 维拆解】',
        '• 英雄特征 209 维: 己方 34 + 敌方 36 + 技能槽 6x6=36 + buff 10 + 身份 2 + 帧事件 6 + 迷雾缓存',
        '• 场景特征 299 维: 防御塔 17x2 + 水晶 11x2 + 小兵 24x8 + 子弹 6x2 + 血包 5 + 战略 7 + 全局 9 + 仇恨 3 + 聚合 12',
        '• 元信息 14 维: reward_basis 7 + game_phase 1 + history action 6',
        '• 目标槽 180 维: 9 slots x 20 维 per-unit attention key',
        '代码出处: feature_process/__init__.py:131-137 process_feature() 拼接顺序',
    ]),

    ('英雄特征 209 维 + 场景特征 299 维', [
        '【英雄特征 209 维】',
        '• 基础属性 15 维: hp_rate, ep_rate, level, money, location x2, forward x2, mov_spd, atk_spd, range, sight, kill_income, atk, def',
        '• 装备/属性 13 维: vamp, cd_reduce, crit_rate, crit_effe, armor_hurt, ctrl_reduce, hp/ep_recover, revive, total_hurt x3, KDA',
        '• 技能槽 36 维: 6 槽 x (usable, cd_progress, level, skill_type, slot_type, skill_id)',
        '• 故意不喂: 装备 configId (分类 id 无标量语义)、assist_cnt (1v1 恒为 0)、hp_alive (与 hp_rate 重复)',
        '• 历史上删除 -112 维明显有害特征 (conf.py 注释记录)',
        '',
        '【场景特征 299 维 (17 个子模块)】',
        '• 防御塔 17x2 | 水晶 11x2 | 战略特征 7 | 塔仇恨 3 | 兵线聚合 12',
        '• 敌方小兵 24x4 + 己方小兵 24x4 | 子弹 6x2 | 血包 5 | 帧死亡事件 3 | 全局统计 9',
        '• 塔不喂 mov_spd/forward/behav_mode/skill (6 维结构性零已剔除)',
        '• 小兵按距离排序 (非 runtime_id)，保证 action slot 与 obs slot 指向同一兵',
        '代码出处: organ_process.py:160-194 process_vec_organ()',
    ]),

    ('元信息 14 维 + 目标槽 180 维 + 镜像处理', [
        '【元信息 14 维】',
        '• reward_basis 7 维: tower, hero_hp, money, exp, ep_rate, lane_progress, damage_to_hero 的当前势能值',
        '• game_phase 1 维: frame_no/20000 归一化到 [0,1]',
        '• history 6 维: 前 6 帧的 6 头动作 one-hot (帮助 LSTM 更快收敛时序依赖)',
        '',
        '【目标槽 180 维 = 9 slots x 20 维 per-unit key】',
        '• 9 slot 语义: [none占位, enemy_hero, main_hero, enemy_soldier x4, enemy_tower, monster占位]',
        '• 每 slot 20 维: alive, hp_rate, rel_x/z, dist, in_my_range, atk, def, range, mov_spd, kill_income, attacking_me, attacking_enemy_hero, can_last_hit, is_hero, is_soldier, is_tower, slot_idx_norm',
        '• 第 6 头 target 走 Attention，需要每个备选目标的独立 key 向量做 query-key 匹配',
        '代码出处: __init__.py:40-102 _target_unit_vector()',
        '',
        '【镜像处理】_camp_id(camp)==2 时所有 X 坐标取反 -> 无论蓝方/红方视角，特征空间一致',
        '代码出处: organ_process.py:161-163 transform_camp2_to_camp1',
    ]),

    ('特征维度演化史: 448 -> 624 -> 951 -> 669 -> 545 -> 702', [
        '完整路径 (每次增减有精确数字，记录在 conf.py:407-416):',
        '• 448->624 (+176): 加入技能冷却/buff/全局统计',
        '• 624->951 (+327): 加入全量装备/buff/mark slots',
        '• 951->669 (-282): 删除装备configId(12维分类id)、assist_cnt(1v1恒0)、hp_alive重复等',
        '• 669->545 (-124): 技能slots 10->6 (-96维)、buff slots 10->4 (-36维)、mark slots 5->2 (-12维)',
        '• 545->702 (+157): 加入 target_unit 180 维、精简调整',
        '',
        '【三条删特征原则】',
        '1. 分类 id 当 float 标量喂没有语义 -> 删',
        '2. 字段在 1v1 中恒为 0/常数 -> 删',
        '3. 两个字段信息完全重复 -> 保留一个',
    ]),

    # ====== Section 3: Network Architecture (4 slides) ======
    ('板块三：网络架构——Unit-Encoder + LSTM + Target Attention',
     '独立编码器 · Masked Pooling · Scaled Dot-Product Attention · LSTM 16步时序'),

    ('架构总览：从702维到7个输出头', [
        '设计理念: 不同类型实体走独立 encoder (结构先验)，而非把所有 702 维一锅炖给 MLP。',
        '',
        '【前向流程 (代码: model.py:181-248 forward())】',
        '702 维输入 -> 按语义拆 5 段 -> 分别编码:',
        '  Hero Block: main_hero(34)->MLP[34,128,128,64]->state(32)+key(32)',
        '              enemy_hero(36)->MLP[36,128,128,64]->state(32)+key(32)',
        '  Organ Block: creep(24x8)->MLP[24,64,64,64]->state->masked mean/max pool->64',
        '               turret(17x2)->MLP[17,64,64,64]->state->masked mean/max pool->64',
        '               target(20x9)->MLP[20,64,64,64]->state->masked mean pool->32, key(32x9)保留->Attention',
        '  Game Info: hero_context+organ_context+meta->MLP[GAME_INFO_DIM,128,64]->64',
        'concat(32+32+64+64+32+64)=288 -> MLP[288,512] -> LSTM(512,hidden=512,1层,16步)',
        '-> 5xMLP Head[512,256,label] + Target Attention(query@keys/sqrt(32)) + Value Head[512,64,1]',
    ]),

    ('Unit-Encoder: 4种独立编码器 + Masked Pooling', [
        '【四种实体独立编码器 (代码: model.py:107-131)】',
        '• main_hero_unit_encoder:   [34, 128, 128, 64] -> 己方英雄',
        '• enemy_hero_unit_encoder:  [36, 128, 128, 64] -> 敌方英雄',
        '• creep_unit_encoder:       [24, 64, 64, 64]  -> 8个兵共享权重',
        '• turret_unit_encoder:      [17, 64, 64, 64]  -> 2个塔共享权重',
        '• target_slot_encoder:      [20, 64, 64, 64]  -> 9个slot共享权重',
        '每个输出 64 维 -> state(32) + key(32); 仅 target slot 保留 key 给 Attention',
        '',
        '【为什么不用一个大 MLP? 结构先验 (inductive bias)】',
        '把所有 702 维拼一起 -> 网络需自己学哪些维是英雄、哪些是小兵 -> 额外学习成本 + 训练早期错误的跨实体交互。',
        'Unit-Encoder 让网络从第一天就知道英雄和小兵不会混在一起处理。',
        '',
        '【Masked Mean + Max Pooling (代码: model.py:348-362)】',
        '• Mean 捕获整体水平 (兵线平均血量) | Max 捕获最突出个体 (最强/最近的兵)',
        '• 空槽位 mask 掉，不稀释有效信息。两者 concat -> 64 维',
    ]),

    ('Target Attention Head: 第6个动作头的特殊设计', [
        '前 5 个头 (button/move_x/move_z/skill_x/skill_z):',
        '  LSTM_output(512) -> MLP[512, 256, label_size] -> logits  (普通分类头)',
        '',
        '第 6 个头 (target，选攻击目标):',
        '  LSTM_output(512) -> target_query_mlp -> query(32)',
        '  target_keys (9 slots x 32) 保持不变',
        '  target_logits = target_keys @ query / sqrt(32)   <-- Scaled Dot-Product Attention',
        '  (代码: model.py:174-177 query/scale 构建, model.py:231-235 attention 计算)',
        '',
        '【为什么 target 头用 Attention?】',
        '• Permutation Invariant: 目标在 slot 列表中的顺序不影响匹配结果',
        '• 内容寻址: 通过特征相似度匹配，而非硬编码 slot 位置',
        '• 可解释性: attention weights 可直接看 AI 认为哪个目标最值得打',
        '',
        'LSTM 超参: 16 步 ~3.2s 时序上下文 | hidden=512 (试过 1024，退回了 512)',
        '正交初始化: 所有权重 nn.init.orthogonal_，策略头 gain=0.01 (初始分布接近均匀)',
    ]),

    # ====== Section 4: Reward Design (7 slides) ======
    ('板块四：奖励设计——16项三层精细奖励',
     'Raw Differential · 严格零和 · Quartic 势能 · Sparse 事件 · 终局信号'),

    ('奖励设计全景: 16 项 = 7 Dense + 6 Sparse + 3 Shaping', [
        '【Dense 层 (每帧 Raw Differential, 非 PBRS)】',
        '  tower=7 | hero_hp=1.25 | money=40 | exp=40 | ep_rate=0.8 | lane_progress=0 | damage_to_hero=0',
        '  代码出处: conf.py:199-211 REWARD_WEIGHT_DICT',
        '',
        '【Sparse 事件层 (特定帧触发，严格零和)】',
        '  KILL=-0.5 | ENEMY_DEATH=+1.0 | DEATH=-0.5 | LAST_HIT=+0.15',
        '  TOWER_MILESTONE 6阶 (0.12->1.10) | TERMINAL_WIN=+3.5 | TRUNCATED_PARTIAL=1.4(cut to [-1,0])',
        '',
        '【Shaping 事件层 (辅助行为引导)】',
        '  LOW_HP_RECOVER +0.35 (armed-flag: 残血->回满) | CAKE_EATEN +0.25 (三重判定防误触发)',
        '  LANE_RAW_SHAPING (几何前压差分 x7.5，塔射程饱和停止)',
        '',
        '【三层 clip 保护】SINGLE_CLIP=5.0 | SPARSE_CLIP=2.9 | SUM_CLIP=8.0 (conf.py:216-229)',
    ]),

    ('Dense 层: Raw Diff vs PBRS + 绝悟对齐验证', [
        '【为什么不直接用 PBRS (Potential-Based Reward Shaping)?】',
        'PBRS 公式 F = gamma*Phi(s\') - Phi(s)。高 gamma=0.997 下，(1-gamma)=-0.003，',
        '10,000帧累积残差 = -0.003 x 0.5 x weight x 10000 = -15 x weight。tower weight=10 -> 残差约-150/局!',
        '',
        'v7 切换到 Raw Differential: F = Phi\'(s) = Phi(s+1)-Phi(s)，不乘 gamma，无累积残差。',
        '推导记录在 conf.py:65-73',
        '',
        '【5 项 dense 对齐绝悟 AAAI 2020 Table 6】',
        '  tower   w=7    整局推塔总反馈约10.5   vs 绝悟 sparse 10.0 (略低，让击杀相对更重要)',
        '  hero_hp w=1.25 满血 5% loss = 0.0625  vs 绝悟 linear 0.10 (残血 quartic 约3x 自动放大)',
        '  money   w=40   +50金=0.40 = 绝悟 0.40 [check]',
        '  exp     w=40   +50经验=0.40 = 绝悟 0.40 [check]',
        '  ep_rate w=0.8  -10%蓝=0.08 = 绝悟 Table 6 字面 0.8 [check]',
    ]),

    ('稀疏事件层: 严格零和 + 6阶 Tower Milestone', [
        '【零和验证 (代码: conf.py:276-288)】',
        '  我方击杀: KILL(-0.5) + ENEMY_DEATH(+1.0) = +0.5',
        '  对方被杀: DEATH(-0.5) = -0.5',
        '  双方 sum = +0.5 + (-0.5) = 0 [check]  严格零和',
        '',
        '【为什么 KILL 是负的 (-0.5)?】',
        '击杀的正收益已通过 dense 层表达: 敌方死亡 -> hero_hp+0.82+money+0.50+exp+0.30=+1.62。',
        'sparse KILL=-0.5 是过度追杀税: 告诉 AI 追到塔下杀人不值得。',
        '净收益 +1.12 仍为正，不会让 AI 不敢杀人。(绝悟 AAAI 2020 / OpenAI Five 共享设计)',
        '',
        '【6 阶 Tower Milestone (conf.py:258-265)】',
        '  塔血率阈值: 0.90    0.75    0.60    0.40    0.20    0.00(破塔)',
        '  spike 值:   0.12    0.18    0.28    0.44    0.66    1.10',
        '  等比约 1.5x 递增，整局累积 2.78 约 dense 10.5 的 27%，是离散锚点补充而非主导',
    ]),

    ('Quartic 势能 + Shaping 事件层', [
        '【Quartic 势能函数: phi(x) = x + 1 - (1-x)^4 / 2】',
        '  满血段斜率 = 1.0 (与绝悟 linear 对齐) -> 5% loss = 0.05 x 1.25 = 0.0625',
        '  残血段斜率 ~3x (OpenAI Five 风格强化) -> 残血 5% loss 约 0.1875 -> 残血必撤/残塔必推',
        '  v10 发现 v8 weight 算错 25%: weight=1.5 -> 满血 5% loss=0.075 不等于 绝悟 0.10，修正为 2.0 -> v12 降到 1.25',
        '',
        '【LOW_HP_RECOVER (+0.35): armed-flag 事件机制】',
        '  hp<30% -> armed=True -> hp 回到 >95% -> 触发 +0.35 -> armed 复位',
        '  死亡/复活帧 armed 复位 (事件取消)。让 PPO 通过 gamma 折扣自动学撤退回城',
        '',
        '【CAKE_EATEN (+0.25): 三重判定防误触发】',
        '  1. cake 从场上消失  2. 距离消失位置 < 1500  3. 同帧 hp 上涨 > 5%  4. hp_rate < 60% (满血吃浪费)',
        '  全部 shaping 事件可通过 weight=0 关闭——方便做消融实验',
    ]),

    ('终局信号 + 三层 Clip 保护', [
        '【终局信号 (conf.py:370-374)】',
        '  TERMINAL_WIN = +3.5 —— 破水晶是唯一正终局',
        '  TRUNCATED_PARTIAL = 1.4 x clip(tower_hp_diff, -1, 0) -> 输出范围 [-1.4, 0]',
        '  己方塔血领先 -> partial = 0; 己方塔血落后 -> partial 为负 (惩罚没推掉塔)',
        '',
        'v15 关键修正: 旧版反向 partial 会给劣势方正奖励 -> 教会[打不过就拖住]。',
        '修正后裁到 [-1, 0] —— 优势方超时最多 0，劣势方超时受罚。',
        '',
        '【三层 Clip 保护】',
        '  SINGLE_REWARD_CLIP = 5.0 (从旧的 0.1 提到 5.0: Raw Diff 下单帧 Delta 反映真实物理事件，不应被 cap)',
        '  SPARSE_REWARD_CLIP  = 2.9 (6阶 milestone 跨末两阶 1.76+ENEMY_DEATH 1.0+LAST_HIT 0.15=2.91 -> 2.9)',
        '  REWARD_SUM_CLIP     = 8.0 (DENSE 5.0 + SPARSE 2.9 + shaping 约 8.5 -> 8.0)',
        '  代码出处: conf.py:216-229',
    ]),

    # ====== Section 5: Training Strategy (4 slides) ======
    ('板块五：训练策略——PPO与对抗体系',
     'Dual-Clip PPO · 对手混合 · 阵容轮转 · 召唤师技能 · Reverb 样本池'),

    ('PPO 算法与 Dual-Clip', [
        '为什么选 PPO? 1v1 自博弈高度非平稳 -> 必须 on-policy。DQN/SAC (off-policy) 用旧样本->发散。',
        '绝悟 AAAI 2020 + OpenAI Five 在同类问题上均选择 PPO。',
        '',
        '【Loss = value_loss + policy_loss + beta x entropy_loss】',
        '  value_loss  = 0.5 x MSE(V(s), reward_sum)',
        '  policy_loss = -min(ratio x A, clip(ratio, 1-eps, 1+eps) x A)',
        '  entropy     = -Sigma p x log(p)    beta: 0.01 -> 0.003 cosine 衰减 (75k steps)',
        '',
        '【Dual-Clip PPO (绝悟 AAAI 2020 原创, 代码: model.py:482-501)】',
        '  标准 PPO 在 A<0 时不提供下界保护。ratio 极大时 ratio x A -> 巨大负数 -> loss 爆炸。',
        '  Dual-Clip: 在 A<0 时 max(L_clip, c x A)  c=3.0',
        '  直观: 最差也只惩罚到 3 倍 advantage，不会无限放大。',
        '  在 kaiwudrl 分布式框架下 (Actor/Learner 异步)，ratio 离群风险更大 -> Dual-Clip 是关键稳定器',
    ]),

    ('PPO 训练超参数全表', [
        '超参数               | 值         | 来源 / 理由',
        'GAMMA                | 0.997      | 绝悟 AAAI 2020, 半衰期 46s (baseline 0.995 半衰期 27s)',
        'LAMDA (GAE)          | 0.95       | 标准 GAE lambda',
        'CLIP_PARAM (epsilon) | 0.2        | PPO 标准 + 绝悟验证',
        'DUAL_CLIP_C          | 3.0        | 绝悟 AAAI 2020, 与 epsilon=0.2 配合最优',
        'INIT_LR              | 1e-4       | Adam, 绝悟 1v1/5v5 双论文',
        'TARGET_LR            | 2.5e-5     | 线性衰减终点 (1/4 初始), 预训练 fine-tune 用小 LR',
        'TARGET_STEP          | 10000      | 衰减到 TARGET_LR 的步数',
        'LR_WARMUP_STEPS      | 10         | OpenAI Five Sec.B Smooth Restart',
        'BETA_START -> BETA_END| 0.01->0.003| cosine 衰减, 75k steps, 约7.5天探索期',
        'GRAD_CLIP_RANGE      | 1.0        | PPO 标准 (v12 从 5.0 回滚)',
        'PPO_INNER_EPOCHS     | 1          | 贴近 on-policy 假设',
        'Batch Size           | 2048       | Reverb 8192 池容量的 1/4',
        '代码出处: conf.py:422-589 完整 Config 类',
    ]),

    ('对手混合 + 阵容轮转 + 召唤师技能', [
        '【对手混合策略 (conf.py:377-398)】',
        '  selfplay 约72%: 双方加载最新模型 -> 样本进 buffer -> 主训练通道',
        '  anchor 约18%: 对方加载固定预训练模型 -> 样本进 buffer -> 防退化 (负 advantage 拉回策略空间)',
        '  common_ai 约10%: 对方规则 AI -> 样本不进 buffer -> 纯监控锚点',
        '  anchor 为什么不更新? 更新也会退化 -> 固定才提供不变的地面实况',
        '  common_ai 为什么样本不进 buffer? 轨迹分布与 selfplay 完全不同 -> 混入污染梯度(实测观测到震荡)',
        '',
        '【阵容加权 LL:LD:DL:DD = 3:2:3:2 (代码: train_workflow.py:44-55)】',
        '  镜像局 (LL/DD) 权重略高 -> 各自稳定自我对抗锚点; 交叉局 (LD/DL) 均衡',
        '  历史 bug: 语义序直接当物理序传 -> DL 只占 35% 非 60% -> per-lineup 监控发现修复',
        '',
        '【召唤师技能 (agent.py:55-79)】训练侧狂暴 100% | 对手侧狂暴40%+治疗40%+疾跑10%+闪现10%',
    ]),

    ('Reverb 样本池与训练流程', [
        '【样本池参数 (configure_app.toml:3-44)】',
        '  replay_buffer_capacity = 8192   |   preload_ratio = 0.5 (50% 满即开始训练)',
        '  reverb_remover = Fifo (先入先出淘汰) |  reverb_sampler = Uniform (随机均匀采样)',
        '  reverb_samples_per_insert = 4 (每条样本最多被采 4 次) |  train_batch_size = 2048',
        '  model_file_sync_per_minutes = 1 (Actor 每 1 分钟拉取最新模型)',
        '',
        '8192 / 2048 = 4: 池子里存 4 轮 batch，每条样本平均被学 4 次就淘汰。',
        '符合 PPO on-policy 假设的安全上限——既不过时也不浪费。',
        '',
        '【训练流程】',
        'Actor 不停产样本 -> 往 8192 池塞 (满了踢旧) -> Learner 醒来 -> 随机捞 2048 条 ->',
        'PPO 更新 -> 模型推送到模型池 -> Actor 每 1 分钟拉取 -> 继续产样本',
    ]),

    # ====== Section 6: Experiments & Engineering (6 slides) ======
    ('板块六：实验迭代与工程体系',
     '17+ 轮实验 · 数据驱动校准 · 6 层监控 · 方法论闭环'),

    ('17+ 轮迭代全景图', [
        'v2-v8:   PBRS -> Raw Differential 切换 (v7 彻底告别 PBRS 累积残差)',
        'v9-v10:  网络扩容 (LSTM 512->1024->512) + Quartic 数学修正 (v10 发现 v8 weight 算错 25%)',
        'v11:     [错误] 错误诊断驱动一次改 8 项 -> 全面撤回 (方法论转折: 从凭直觉到数据驱动)',
        'v12-v14: 数据驱动三轮精确校准 (发现补刀占 67% 正反馈，推塔只占 26% -> 三刀砍回正轨)',
        'v15-v16: 危险实验教训 + 零和修复 (v15a BASE_PENALTY=-3.0 -> entropy 崩到 12; v16 零和修复)',
        'v17-v18: 监控系统分层构建 + lineup bug 发现修复',
        '',
        '完整版本注释在 conf.py:13-193，以 [症状->假设->验证->结论] 结构记录',
    ]),

    ('实验一: Quartic 数学修正 (v10) + 实验二: 方法论转折 (v11)', [
        '【实验一 (v10): v8 错误推导 weight=1.5，满血 5% loss=0.075 不等于 绝悟 0.10 (差 25%)】',
        '  修正后 5 项对齐验证: hp 0.10=tower 10.0=money 0.40=exp 0.40=ep 0.08 [check] 全部精确对齐绝悟 Table 6',
        '  quartic phi(x)=x+1-(1-x)^4/2 满血斜率=1.0 这个事实是精确对齐的关键',
        '',
        '【实验二 (v11): 在错误诊断下一次性改 8 项。读完 21h 训练曲线后 4 个诊断假设全错】',
        '  1. entropy_1.2=塌缩 -> 实际从 step 0 就是 1.2 (action mask 自然平衡，非衰减)',
        '  2. grad_norm_60_频繁削 98% -> 主体 5-10，仅偶有 spike',
        '  3. MILESTONE_对齐 OpenAI Five -> 那是内部拆分 (同一 reward 的内部分配)，不是额外加',
        '  4. TERMINAL_WIN_5.0_对齐 OpenAI Five -> OpenAI Five 有 time-weighting 0.6^(T/10min)，我们没有',
        '  教训: (1) 每次只改 1-2 个参数 (2) 论文数值不能脱离上下文套用 (3) 真实数据比直觉可靠',
    ]),

    ('实验三: last_hit 三刀砍回正轨 (v12->v14)', [
        '【v12 读 21h 训练曲线发现 (每局 reward 子项累积)】',
        '  last_hit (补刀小兵) +20/局 (67%) [!!!] 绝对主导!',
        '  tower (推塔 dense)  +0.5/局  agent 实际只推 7.5% 塔血',
        '-> 67% 的正反馈来自补刀。SOTA 实证: OpenAI Five 补刀 15%，绝悟补刀 25%，完全反向!',
        '',
        '【三刀砍价过程】',
        '  v11: last_hit=0.5 -> +20/局 (67%) 诊断发现',
        '  v12: last_hit=0.2 -> +8/局 (59%) 按绝悟 NeurIPS 5v5 值砍一刀',
        '  v14: last_hit=0.1 -> +4/局 (约35%) 实测仍占 59%, 再砍半; 同步提升 TERMINAL_WIN 2.5->3.5',
        '  预期新比例: 推塔 44% / 补刀 35% / 其他 21%, 与 SOTA 一致',
        '',
        '根因: 1v1 每局约 40 次补刀 (天然量大)。绝悟 last_hit=0.2 是 5v5 (5英雄分摊, 每人约8次),',
        '等效 1v1 应为 0.04。conf.py:302 最终 LAST_HIT_REWARD=0.15 (tower 主导后回调)',
    ]),

    ('实验四: 惩罚失效 (v15a) + v16 零和修复', [
        '【v15a TRUNCATED_BASE_PENALTY = -3.0 失败】',
        '  意图: 惩罚超时局，鼓励速推',
        '  实际: AI 推算出 EV——破塔不易，不如拖到超时保本 -> 策略坍缩，entropy 崩到 12',
        '  立即撤回。教训: 稀疏惩罚在长视域问题中容易被战略性规避',
        '',
        '【v15 partial 方向 bug 修正】',
        '  旧版: 超时 partial 给劣势方正奖励 -> 教会打不过就拖住',
        '  修正: 裁到 [-1, 0] -> 劣势方超时最高 0，不再奖励拖局',
        '',
        '【v16 零和修复】',
        '  SAFE_SIEGE_BONUS > 0 -> 推敌塔放大、被推己塔不等量放大 -> 破坏严格零和',
        '  _tower_delta 输出与 reward_basis 不同构 -> critic 对齐断裂',
        '  MINION_DAMAGE_PENALTY 关闭 (与 hero_hp 双重计费，破坏零和)',
        '  全部设为 0，零和自动恢复',
    ]),

    ('6 层监控体系 + 关键诊断指标', [
        'L0: Learner 训练指标 -> policy_loss / value_loss / explained_var / clip_frac / approx_kl / entropy',
        'L1: 对局结果 -> win_rate / true_win_rate(只算破塔) / timeout_rate / avg_tower_hp_remaining',
        'L2: Reward 子项(每局累积) -> tower / hero_hp / last_hit / kill / death / terminal / shaping',
        'L3: 按召唤师技能统计 -> 狂暴 / 治疗 / 疾跑 / 闪现 各自 win_rate',
        'L4: 按阵容统计 -> LL / LD / DL / DD 各自 win_rate',
        'L5: 按阵容x对手类型 -> DL_sp / DL_cai / DL_anchor / LD_sp / ...',
        'L6: 按英雄汇总 -> D(狄仁杰) / L(鲁班) vs sp/cai/anchor/eval',
        '',
        '诊断逻辑: DL_sp 与 DL_cai 同步震->算法/reward问题 | 只 sp 震->自博弈过拟合 | 只 cai 震->灾难性遗忘',
        '',
        '4 个最重要指标: explained_var (健康 0.3-0.9, <0=V(s)帮倒忙) | clip_frac (健康 0.01-0.1, >0.3=trust region失效)',
        'approx_kl (健康 0.001-0.01) | policy_entropy (健康 1.0-1.5, <0.5=策略坍缩, >3.0=随机游走)',
        '诊断计算代码: model.py:583-678 _build_diagnostics()',
    ]),

    ('与基线对比总结', [
        '维度             | 官方 PPO 基线              | final_version                        | 提升',
        '特征维度          | 10 (3英雄+7塔)              | 702 (英雄209+场景299+元信息14+目标槽180) | x70',
        '奖励子项          | 2 (tower_hp_point+forward)  | 16 (7 dense+6 sparse+3 shaping)       | x8',
        '网络架构          | MLP[10,256,256]+LSTM        | Unit-Encoderx4+LSTM+Target Attention+6Head | 重构',
        '训练策略          | 纯 selfplay                 | selfplay(72%)+anchor(18%)+cai(10%)    | 防退化',
        '监控体系          | 基本 episode 计数           | 6 层分层 (L0->L6)                      | —',
        '文献对齐          | 无                         | 绝悟 AAAI20/NeurIPS20 + OpenAI Five + HOKOFF | —',
        '内部迭代          | 0                          | 17+ 轮 (v2->v18), 完整决策日志         | —',
        '',
        '核心方法论: 文献驱动 -> 数学驱动 -> 数据驱动 -> 自反思闭环',
    ]),
]


def main():
    # Copy template to a temp working file
    work_path = OUTPUT_PATH + '.working.pptx'
    shutil.copy2(TEMPLATE_PATH, work_path)
    prs = Presentation(work_path)

    slides_list = list(prs.slides)
    cover_slide = slides_list[0]
    toc_slide = slides_list[1]
    content_template = slides_list[2]
    # thanks_slide = slides_list[3] (keep at end)

    # ---- Update cover ----
    cover_info_lines = [
        '赛道信息：D04-竞技模态数据处理-X赛道',
        '参赛团队：KaiwuRL-1v1',
        '团队编号：TXXXXX',
        '演讲人：XXX',
    ]
    for shape in cover_slide.shapes:
        if shape.has_text_frame:
            full_text = shape.text_frame.text
            if '赛道信息' in full_text or 'D04' in full_text:
                set_textbox_text(shape, cover_info_lines[0],
                                 font_name='腾讯体 W3', font_size=Pt(20))
            elif '参赛团队' in full_text:
                set_textbox_text(shape, '\n'.join(cover_info_lines),
                                 font_name='腾讯体 W3', font_size=Pt(20))

    # Remove template note
    for shape in cover_slide.shapes:
        if shape.has_text_frame and '模板说明' in shape.text_frame.text:
            shape._element.getparent().remove(shape._element)
            break

    # ---- Update TOC ----
    toc_num_shapes = []
    toc_title_shapes = []
    for shape in toc_slide.shapes:
        if shape.has_text_frame:
            text = shape.text_frame.text.strip()
            if text in ['01', '02', '03', '04', '05', '06']:
                toc_num_shapes.append(shape)
            elif '在此处填写章节标题' in text:
                toc_title_shapes.append(shape)
    toc_num_shapes.sort(key=lambda s: (s.top, s.left))
    toc_title_shapes.sort(key=lambda s: (s.top, s.left))

    for i, (num, title) in enumerate(TOC_SECTIONS):
        if i < len(toc_num_shapes):
            set_textbox_text(toc_num_shapes[i], num,
                             font_name='Arial', font_size=Pt(48),
                             color=RGBColor(0x1C, 0x26, 0x7A))
        if i < len(toc_title_shapes):
            set_textbox_text(toc_title_shapes[i], title,
                             font_name='Arial', font_size=Pt(24), bold=True,
                             color=RGBColor(0x46, 0x47, 0x4C))

    # ---- Clone and populate content slides ----
    new_content_slides = []
    for _ in range(len(SLIDES)):
        cloned = clone_slide(prs, content_template)
        new_content_slides.append(cloned)

    for i, (title, body) in enumerate(SLIDES):
        slide = new_content_slides[i]

        # Title shape
        title_shape = find_shape(slide, '文本框 5')
        if not title_shape:
            for s in slide.shapes:
                if s.has_text_frame and s.top < 700000 and s.left < 1000000:
                    title_shape = s
                    break
        if title_shape and title_shape.has_text_frame:
            set_textbox_text(title_shape, title,
                             font_name='腾讯体', font_size=Pt(28))

        # Content shape
        content_shape = find_shape(slide, '文本框 4')
        if not content_shape:
            for s in slide.shapes:
                if s.has_text_frame and s.top > 1400000 and s.top < 1800000:
                    content_shape = s
                    break
        if content_shape and content_shape.has_text_frame:
            if isinstance(body, str):
                set_textbox_text(content_shape, body,
                                 font_name='微软雅黑', font_size=Pt(16),
                                 color=RGBColor(0x07, 0x10, 0x31))
            elif isinstance(body, list):
                content_text = '\n'.join(body)
                set_textbox_text(content_shape, content_text,
                                 font_name='微软雅黑', font_size=Pt(10),
                                 color=RGBColor(0x07, 0x10, 0x31))

    # ---- Fix slide order ----
    # Remove original content_template (index 2) and move thanks to end
    sld_id_lst = prs._element.find(qn('p:sldIdLst'))
    sld_entries = list(sld_id_lst)

    # thanks is entry index 3, content_template is index 2
    if len(sld_entries) >= 4:
        ct_rId = sld_entries[2].get(qn('r:id'))
        thanks_rId = sld_entries[3].get(qn('r:id'))

        # Remove content_template entry
        for entry in list(sld_id_lst):
            if entry.get(qn('r:id')) == ct_rId:
                sld_id_lst.remove(entry)
                break

        # Move thanks to end
        thanks_entry = None
        for entry in list(sld_id_lst):
            if entry.get(qn('r:id')) == thanks_rId:
                thanks_entry = entry
                sld_id_lst.remove(entry)
                break
        if thanks_entry is not None:
            sld_id_lst.append(thanks_entry)

    # ---- Save and clean up ----
    prs.save(OUTPUT_PATH)
    try:
        os.remove(work_path)
    except Exception:
        pass
    print(f'PPT generated: {OUTPUT_PATH}')
    print(f'Total slides: {len(prs.slides)}')


if __name__ == '__main__':
    main()
