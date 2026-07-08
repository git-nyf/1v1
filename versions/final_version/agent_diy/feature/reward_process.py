#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
王者 1v1 奖励塑形（当前：连续 raw differential + 少量稀疏锚点 + 终局信号）。

设计参考：
- Hokoff 2024 (HoK1v1 offline benchmark) Table 9: HoK1v1 reward 5 类
  hp/tower/money/ep_rate/exp **dense** + kill/death/last_hit **sparse**（与我们对齐）
- 腾讯绝悟《Mastering Complex Control in MOBA Games with Deep RL》(AAAI 2020) Table 6
  hp 2.0 dense / tower_hp 10.0 sparse / money 0.008 dense / ep_rate 0.8 dense /
  exp 0.008 dense / death -1.0 sparse / **kill -0.5 sparse** / last_hit 0.5 sparse
- 腾讯绝悟《Towards Playing Full MOBA Games with Deep RL》(NeurIPS 2020) Table 4
  hp 3.0 dense / last_hit **0.2** sparse / destroy_home_base **2.5** sparse
  （绝悟自己把 last_hit 0.5 → 0.2 修订，与"补刀主导"症状对应；v13 采用）
- OpenAI Five Dota2 paper §B Smooth Training Restart：surgery 后 lr=0 数小时
- OpenAI Five Dota2 paper Table 6 footnote："building 2/3 连续 + 1/3 离散 lump sum"
  （v13 tower PBRS dense 10.0 + milestone 6×0.5=3.0 = 实证 2:1 比例）
- ADMIRE 2026《Adaptive Milestone Reward for GUI Agents》：milestone 必须"adaptive
  to successful explorations"——v13 阈值前移到 0.95 让早期 agent 就能触发
- Ng, Harada, Russell 1999《Policy Invariance Under Reward Transformations》（PBRS 不变性）
- Müller & Kudenko 2025《Improving the Effectiveness of Potential-Based Reward
  Shaping》（揭示 PBRS 在正势能 + 大权重下的"小改进 → 负 reward"陷阱）

当前实现说明（2026-05-13 调整）：
- KILL_REWARD 回到绝悟 / OpenAI Five 的负锚点（-0.5），DEATH_PENALTY 仍为 -1.0。
  击杀的真实正收益由 hero_hp / money / exp / 推塔窗口表达，避免模型把"追杀"学成终点。
- tower milestone 只保留破塔阈值 `(0.0,)`；多阶 milestone 记录只作为历史调参脉络。
- money / exp 权重已从 160 降到 40，补刀/经济只做 credit assignment，不作为终点。
- 网络侧已回到 512 LSTM；下方 v6/v7/v8/v9 记录保留为历史调参脉络，不代表当前
  每一项都仍按原历史版本取值。

────────────────────────────────────────────────────────
v2 改版动机（v1 16h 训练后观察到的 3 个症状）
1. monitor 上 `reward_lane_progress` 累计走向负值，agent 学会停在 spawn 后方
2. policy_entropy 在 30k step 后骤降到 ~1.0，agent 提前 commit 消极策略
3. kill / death 频次都越来越低 → "不打架"成为局部最优

数学诊断（Müller & Kudenko §5.3 / 我们代码计算，以当前 GAMMA=0.998 为准）：
- γ=0.998 → (1-γ)/γ ≈ 0.002。在 lane 中点 φ=0.5 处，单帧 δ < 0.002*0.5=0.001
  时 PBRS 给出"前进 = 负 reward"。王者 lane 长 ~80000 单位、单帧移动 ~100，
  实际 δ ≈ 0.00125 ≈ 临界值 → 正常前压几乎拿不到正 reward
- 敌塔 φ=1 处 (γ-1)·φ·weight = -0.002*8 ≈ -0.016/帧 = -0.48/秒
  → 贴脸 ~1.5 秒抵消一次击杀奖励，agent 学到"远离敌塔"
- 死亡前 hp 急速下降的数帧：`skip_dense` 若未覆盖则可能 dense 大额负信号 + sparse
  DEATH（当前 DEATH_PENALTY=-1.0）→ 单次被秒 EV 过负，“不打架”成局部最优

────────────────────────────────────────────────────────
v2 设计（按信号性质分 4 层 pipeline）

1. **势能差分层**（tower / hero_hp / money / ep_rate / exp / damage_to_hero：PBRS 零和）
   - 双方标量势能差，dense 走 `_potential_delta`，数学上避免单边 lane 势能类陷阱

2. **战略前压层**（raw shaping，单边）
   - lane_progress 改为单边 raw 差分 F = LANE_RAW_WEIGHT * (φ_now - φ_prev)
   - 这是师兄 hok_semi rk1 50胜8负 forward 信号的真实形式（不是 PBRS）
   - 单帧量级由 GameConfig.LANE_RAW_* clip；整局累计 cap，避免路网刷分

3. **里程碑事件层**（sparse milestone）
   - tower_hp 改 milestone：每跨越 75%/50%/25%/0% 阈值给 ±0.5 sparse
   - 推塔本质是离散事件（一波兵推塔半血、再一波推塔崩），用连续势能反而
     在"贴脸但没破塔"的等待期产生持续负偏置
   - kill / death / last_hit：常量见 GameConfig（当前 KILL_REWARD / DEATH_PENALTY / LAST_HIT_REWARD）

4. **战斗激励层**（damage_to_hero PBRS）
   - 零和差形式 PBRS 数学安全（势能在 0 附近震荡，无 lane 那种单边陷阱）
   - 比"hit/be_hit sparse 事件"更优雅：直接用协议字段 total_hurt_to_hero，
     连续 PBRS 比离散事件方差更小、value head 更易拟合

────────────────────────────────────────────────────────
**死亡帧 dense 屏蔽**（v3：仅死亡 / 复活两类）
- v1：仅 skip 死亡当 1 帧，留下 5 帧 hp 崩盘 dense -5 → 与 sparse DEATH 双重计费 → "不打架"
- v2：在 v1 基础上扩展屏蔽残血下降帧（hp_rate<0.3）→ 但同时屏蔽了"塔下从 0.4→0.2 段"
      关键学习信号 → "越塔不知道撤"
- v3：仅保留死亡 / 复活帧屏蔽；残血段改用 quartic hp 势能（`_hp_potential_quartic`）
      让斜率自然变陡（残血 ~3× 满血），给 actor 强而连续的"塔下危险"反馈。
      死亡帧双扣由 (a) 死亡帧 skip + SPARSE_REWARD_CLIP（见 GameConfig）完整兜底。

**塔下行为信号设计（v3 三件套）**——
1. quartic hp 势能：残血段反馈强度自动放大，连续可微，无需 condition reward
2. 删除残血 skip：让 actor 收得到"塔下从 50%→20%"段的负反馈
3. lane_progress raw 在 LANE_RAW_PROGRESS_CAP（0.85，约塔射程边缘）饱和：
   避免"贴塔贪心 → 持续 +0.001/帧"的塔下正反馈陷阱
三件套各自正交、单独可学，符合"奖励要从特征简单可得 + 连续稠密 + 波动小"原则。

────────────────────────────────────────────────────────
**v6 重设计（按绝悟 Table 6 校准，2026-05-11 训练 16h 曲线诊断后）**
症状：曲线显示 agent "会走中路 + 偶尔 1:1 换命 + 但不补刀/不推塔/乱放技能"
根因诊断：
  1. KILL=+0.8 与 SOTA 反向（绝悟 -0.5 / OpenAI Five -0.6）→ 鼓励"追杀冲动"，
     但自博弈早期"追不上"→ 演化成"乱放技能+空耗"
  2. damage_to_hero PBRS（weight 3.0）与 hero_hp 完全重叠：信号冗余、方差倍增
  3. ep_rate PBRS 在 v4 被错误删除：绝悟实证 weight 0.8 有用，"留蓝" dense 奖励
     与"放技能消耗"负反馈共同驱动"为关键技能留蓝、不空放"
  4. tower 用 milestone 4 阶离散（±0.5）→ 跨阈值跳变引入方差；改 quartic PBRS
     可平滑覆盖且斜率自适应（残半塔 → 残三塔反馈陡 3 倍）

v6 总览（dense PBRS 5 项 + raw 1 项 + sparse 4 项）：
  - dense PBRS：hero_hp 2.0 / tower 1.5 / money 5.0 / ep_rate 0.5 / exp 5.0
  - dense raw： lane_progress 1.0 (cap 0.85, episode_clip 3.0)
  - sparse：    KILL **-0.5** / DEATH -1.0 / LAST_HIT 0.3 / TERMINAL_WIN 1.0
  - 删除：      damage_to_hero / tower_milestone
关键修正：KILL_REWARD +0.8 → **-0.5**（追平 SOTA "反过度追杀"哲学）。

────────────────────────────────────────────────────────
**v7 重设计（2026-05-11 三轮诊断，按绝悟/OpenAI Five 实证形式）**
v6 落地后 10000f 模拟实测发现胜方 dense 累积异常为负：
    money PBRS 累积 = **-2.17**（应正）
    tower PBRS 累积 = **-6.73**
    exp PBRS 累积  = **-3.38**
    hero_hp PBRS 累积 = **-1.14**
根因：PBRS 形式 `F = γΦ' − Φ` 在 γ=0.995 + 单调累积势能下产生
`-(1-γ)·Σ Φ` 残差，理论 policy invariant 但实际给胜方反向激励。

诊断推导（以 money 为例）：
  累积 = Σ_{t=0}^{T-1} (γΦ_{t+1} − Φ_t) ≈ Φ_end − (1-γ)·Σ Φ_t
  胜方 Φ_end ≈ 0.15 (3000g/20000)，Σ Φ_t ≈ 0.075·15000 = 1125
  累积 weight·(0.15 − 0.005·1125) = weight × (−5.475) → 负的！

参考 SOTA：
  - 绝悟 AAAI 2020 §System Setup：rt = "the increase in score from one tick"
  - OpenAI Five Appendix G：r = Score(s_{t+1}) − Score(s_t)  （无 γ）
  两者都用 raw differential，不用 PBRS。

v7 改动：
  1. **`_potential_delta`: γΦ' − Φ → Φ' − Φ**（核心架构修正）
     代价：严格意义上不再 policy invariant（Ng/Russell 1999），但绝悟 99.8%
     胜率 + OpenAI Five 击败世界冠军实证安全。γ=0.995 与 1 极接近时数值差异
     仅 0.5%，但累积方向修正使胜负差异放大 3-4 倍。
  2. **LAST_HIT 0.3 → 0.5**（与绝悟 Table 6 严格对齐）
  3. **ep_rate weight 0.5 → 0.8**（与绝悟 Table 6 严格对齐；v6 折半是
     PBRS 时代的保守，v7 切 raw 后无残差顾虑）

v7 总览：
  - dense raw 差分：hero_hp 2.0 / tower 1.5 / money 5.0 / ep_rate 0.8 / exp 5.0
  - dense raw shaping： lane_progress 1.0 (cap 0.85, episode_clip 3.0)
  - sparse：           KILL -0.5 / DEATH -1.0 / LAST_HIT **0.5** / TERMINAL_WIN 1.0
v7 落地后实测：胜方整局累积 +17 → +54（3.2× 强化），但仔细对比 v8 发现项内
单帧反馈强度仍远低于绝悟（money 1/32、tower 1/7），导致 dense 信号被
sparse last_hit 主导，agent 仍欠"主动击杀/推塔"激励。

────────────────────────────────────────────────────────
**v8 完整对齐（2026-05-11，按绝悟 Table 6 per-unit 量级 1:1）**

关键换算：绝悟用原始 gold/xp 数值，weight 0.008 per unit。
我们用归一化形式 Δgold/MAX_MONEY，要让单帧反馈一致：
    weight = 0.008 × MAX_MONEY = 0.008 × 20000 = **160**

单事件反馈对照表（v8 vs 绝悟 Table 6）：
    事件           v8 单帧反馈   绝悟 Table 6
    hp 5% loss     0.10          0.10
    tower 5% loss  0.45          0.50
    money +50 gold 0.40          0.40
    exp +50 xp     0.40          0.40
    ep -10%        0.08          0.08
    KILL event    -0.50         -0.50
    DEATH event   -1.00         -1.00
    LAST_HIT       0.50          0.50

v8 变更（v7 → v8）：
  - hero_hp weight 2.0 → **1.5**（5% loss 0.15 → 0.10 对齐绝悟）
  - tower weight 1.5 → **6.0**（5% loss 0.075 → 0.45 ≈ 绝悟 0.5）
  - money weight 5.0 → **160.0**（per gold × MAX_MONEY 换算）
  - exp weight 5.0 → **160.0**（同 money）
  - SINGLE_REWARD_CLIP 0.1 → **5.0**（实质删除单帧 cap；绝悟无此限制；
    切 raw differential 后单帧 Δ 反映真实物理事件，不应再 cap）
  - DENSE_REWARD_CLIP 1.5 → **6.0**（容纳击杀帧 hp 1.5 + money 2.0 + exp 1.2 = 4.7）
  - REWARD_SUM_CLIP 3.0 → **7.5**（= DENSE 6.0 + SPARSE 1.5）
  - GAMMA 0.995 → **0.997**（与绝悟 1v1 AAAI'20 严格对齐；切 raw 后无 PBRS 残差顾虑）

预期单次击杀总反馈：hp 1.5 + money 2.0 + exp 1.2 + KILL(-0.5) = **+4.2**
                    （vs v7 ~+0.5；vs 绝悟 +4.1 ≈ 完全对齐）
预期单次死亡总反馈：hp -1.5 + DEATH -1.0 + 复活期持续 ≈ -3 to -5
预期单次补刀总反馈：money 0.4 + exp 0.4 + last_hit 0.5 = **+1.3**
                    （vs 绝悟 +1.3 ≈ 完全对齐）
预期单帧塔伤 5%：tower 0.45（vs v7 0.075，6× 强化；vs 绝悟 0.5）

**clip（GameConfig，v8 与实现对齐）**：`SINGLE_REWARD_CLIP=5.0`（实质删除单帧 cap，
绝悟无此限制；raw differential 反映物理事件不应再 cap）；raw dense 合成裁剪
`DENSE_REWARD_CLIP=6.0`（容纳击杀帧 hp 1.5 + money 2.0 + exp 1.2 ≈ 4.7）；
sparse 裁剪 `SPARSE_REWARD_CLIP=1.5`（同帧极端：KILL −0.5 + DEATH −1.0 = −1.5，
last_hit 0.5 + terminal 1.0 = +1.5）；最终 `REWARD_SUM_CLIP=7.5`（= DENSE + SPARSE）。

────────────────────────────────────────────────────────
**v9（2026-05-11，网络容量与优化器侧 SOTA 对齐）**
v9 只动 `conf.Config` 中的两个超参（detail 见 `conf.py` 注释）：
  1. `LSTM_UNIT_SIZE` 512 → 1024（绝悟 1v1 原值；同步 `concat_mlp` 中间层 512 → 768
     消除 bottleneck）
  2. `INIT_LEARNING_RATE_START` / `TARGET_LR` 双方设为 1e-4，等价于"不衰减"
     （绝悟 1v1 / 5v5 双论文同款；旧版本退火到 3e-5 让后期更新幅度不足）

────────────────────────────────────────────────────────
**v10（2026-05-11，整体质检发现 v8 hp/tower 数学误算，按绝悟 Table 6 字面修正）**
本文件实现无变更，仅 `GameConfig.REWARD_WEIGHT_DICT` 两个 weight 调整：
  - hero_hp 1.5 → **2.0**（满血 5% loss 0.10 = 绝悟 Table 6 hp 2.0 严格对齐）
  - tower    6.0 → **6.67**（整局推塔总反馈 1.5 × 6.67 = 10.0 = 绝悟 Table 6 tower 10.0 严格对齐）

精确推导（quartic 势能 `φ(x) = x + 1 − (1−x)^4/2`）：
  - 满血段斜率 dφ/dx|_{x=1} = 1.0（与 linear 同），5% loss → Δφ = 0.05
  - 残血段斜率 dφ/dx|_{x=0} = 3.0，5% loss → Δφ = 0.15
  - 整局推塔（hp_rate 1.0 → 0.0）Δφ = φ(1) − φ(0) = 2.0 − 0.5 = **1.5**

v8 的误算："5% loss 0.10 → 0.10 ✓"，但 weight=1.5 实际只给 0.075；v10 修正为
weight=2.0 后满血段 5% loss 严格 = 0.10。同理 tower weight 6.67 让整局推塔
总反馈 = 10.0（绝悟 sparse 原值）。残血段 quartic 给 ~3× 额外强化是 OpenAI
Five 风格的附加 bonus，绝悟没有但与绝悟正交、不冲突，保留加强塔下/残塔行为信号。

v10 单事件反馈对照（按绝悟 Table 6 字面）：
    hp 5% loss (满血):   0.10  = 绝悟 0.10 ✓
    tower 推塔整局总:    10.0  = 绝悟 10.0 ✓（sparse）
    money +50:           0.40  = 绝悟 0.40 ✓
    exp +50:             0.40  = 绝悟 0.40 ✓
    ep -10%:             0.08  = 绝悟 0.08 ✓
    KILL:               -0.50  = 绝悟 -0.5 ✓
    DEATH:              -1.00  = 绝悟 -1.0 ✓
    LAST_HIT:            0.50  = 绝悟 0.5  ✓

DENSE_REWARD_CLIP 在 v10 重新核算：击杀帧 dense 总和 ≈ hp 2.0×0.68 + money 2.0
+ exp 1.2 = 4.56，6.0 留 1.4 余量，仍足够。
"""

import math

from agent_diy.conf.conf import Config, GameConfig


TOWER_SUB_TYPE = 21


# 严格按 文档.md 协议（500–565 行）：本届字段全部 snake_case。
# 不引入 camelCase 兜底，避免和 RL_hok1v1-main 等旧协议混淆。
def _frame_no_from(frame_data):
    try:
        return int(frame_data.get("frame_no", 0))
    except (TypeError, ValueError):
        return 0


def _kill_cnt(hero):
    if not hero:
        return 0.0
    try:
        return float(hero.get("kill_cnt", 0))
    except (TypeError, ValueError):
        return 0.0


def _dead_cnt(hero):
    if not hero:
        return 0.0
    try:
        return float(hero.get("dead_cnt", 0))
    except (TypeError, ValueError):
        return 0.0


# 与 hero_process 中的归一化常量保持一致。
MAX_MONEY = 20000.0
MAX_EXP = 20000.0
MAX_HURT_TO_HERO = 80000.0

# Cake 静态刷新点（实测验证训练日志）：
#   红方塔   (13131, 13258)
#   蓝方塔   (-13138, -12940)
#   cake (15340, 15100)  离红方塔 ≈ 2876
#   cake (-15220,-15120) 离蓝方塔 ≈ 2876
# 紧贴塔后 ~2870，是文档"塔后血包"位置。用作 cake_eaten 事件的"己方半场"判定锚点。
_CAKE_STATIC_LOCATIONS = {
    1: {  # PLAYERCAMP_1（蓝方）
        "main": (-15220.0, -15120.0),
        "enemy": (15340.0, 15100.0),
    },
    2: {  # PLAYERCAMP_2（红方）
        "main": (15340.0, 15100.0),
        "enemy": (-15220.0, -15120.0),
    },
}

# 1v1 标准小兵 config_id（真实环境 debug：6800/6803 远程，6801/6804 近战，
# 6802/6805 炮车）。不用 6800-6810 范围，避免河蟹/野怪/未知物件误进兵线和 last_hit。
LANE_SOLDIER_CONFIG_IDS = {6800, 6801, 6802, 6803, 6804, 6805}
RIVER_SPIRIT_CONFIG_ID = 6827
# 文档/平台版本存在枚举差异：社区实测为 11，旧本地环境曾给 13；字符串协议
# 也可能直接给 ACTOR_SUB_SOLDIER。三者都按小兵处理，config_id 再做兜底。
SOLDIER_SUB_TYPE_INTS = {11, 13}
MAX_LEVEL = 15

# 每级累计经验表（每级达到下一级所需的"等级内经验"上限）。
# 协议字段 hero["exp"] 是"当前等级内的经验"，升级时会清零；如果直接拿它做差分，
# 升级帧会产生一次 -1 量级的负 reward 跳变（隐蔽但极伤）。
# 用 累计经验 = sum(每级 max_exp) + 当前 exp 后做差分，单调递增、无跳变。
# 这张表来自 RL_hok1v1-main 师兄实测（去年协议同名字段同语义）。
_MAX_EXP_PER_LEVEL = {
    1: 160,
    2: 298,
    3: 446,
    4: 524,
    5: 613,
    6: 713,
    7: 825,
    8: 950,
    9: 1088,
    10: 1240,
    11: 1406,
    12: 1585,
    13: 1778,
    14: 1984,
}
# 满级（15 级）累计经验上限：sum(1..14) ≈ 13610，留 buffer 到 20000 与 MAX_EXP 一致。
# 这样势能 exp_value = cum_exp / MAX_EXP ∈ [0, 0.68]，仍未饱和也安全。


def _cumulative_exp(hero):
    """累计经验：sum(每级 max_exp, lv=1..level-1) + 当前等级内 exp。

    单调递增、无升级帧清零跳变。
    满级 (level >= MAX_LEVEL) 严格冻结到「14 级累计上限 ≈ 13610」——不再加
    exp_in_level，避免环境某些版本满级后 exp 字段继续累加导致势能漂移。
    """
    if not hero:
        return 0.0
    level = int(hero.get("level", 1))
    cum = 0.0
    for lv in range(1, min(level, MAX_LEVEL)):
        cum += _MAX_EXP_PER_LEVEL.get(lv, 0)
    if level < MAX_LEVEL:
        cum += float(hero.get("exp", 0))
    return cum
# reward_basis：与 critic 对齐的势能键列表（长度 7，与 GameConfig.REWARD_WEIGHT_DICT 键序一致）。
# 每一项在特征里有对应分量，value head 对每个标量信道学线性缩放即可对齐 dense shaping。
REWARD_POTENTIAL_KEYS = ("tower", "hero_hp", "money", "ep_rate", "exp", "lane_progress", "damage_to_hero")


def _camp_id(camp):
    if camp is None:
        return None
    if isinstance(camp, str):
        if camp == "PLAYERCAMP_MID":
            return -1
        if camp.startswith("PLAYERCAMP_"):
            try:
                return int(camp.rsplit("_", 1)[-1])
            except ValueError:
                return None
        try:
            return int(camp)
        except ValueError:
            return None
    try:
        return int(camp)
    except (TypeError, ValueError):
        return None


def _same_camp(a, b):
    camp_a = _camp_id(a)
    camp_b = _camp_id(b)
    return camp_a is not None and camp_b is not None and camp_a == camp_b


def _clip(value, low, high):
    return max(low, min(high, float(value)))


def _clip01(value):
    return _clip(value, 0.0, 1.0)


def _clip11(value):
    return _clip(value, -1.0, 1.0)


def _safe_div(a, b, default=0.0):
    return default if not b else a / b


def _location(unit):
    if not unit:
        return None
    loc = unit.get("location") or {}
    try:
        return float(loc.get("x", 0)), float(loc.get("z", 0))
    except (TypeError, ValueError):
        return None


def _dist(a, b):
    if a is None or b is None:
        return None
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _hp_rate(unit):
    if not unit:
        return 0.0
    return _clip01(_safe_div(float(unit.get("hp", 0)), float(unit.get("max_hp", 0))))


def _hp_potential_quartic(hp_rate):
    """OpenAI Five 同款非线性 hp 势能：x + 1 - (1-x)^4 / 2。

    动机：让"残血每丢 1% hp"的反馈强度远高于"满血每丢 1%"，从而无需显式
    "塔下惩罚 / under_tower" 这类 condition reward，agent 自然学到"残血必撤"。

    关键斜率（dΦ/dx）：
        hp_rate = 1.0 → 1.0   （满血斜率，与原线性等同）
        hp_rate = 0.5 → 1.25
        hp_rate = 0.2 → 2.02  （残血段反馈强度 ≈ 满血 2 倍）
        hp_rate = 0.1 → 2.46
        hp_rate = 0.0 → 3.0   （死亡斜率 = 满血 3 倍）

    输出范围 [0.5, 2.0]，但由于 hero_hp 是零和差 Φ_main−Φ_enemy，常数偏置
    天然抵消，不引入额外 PBRS 漂移；非线性修正项 (1-x)^4 在双方相等时也对称
    抵消，维持稳态 F=0。配合「删除 SKIP_DENSE_HP_THRESHOLD」让残血段 dense
    信号继续给 critic / actor，是「不越塔」最干净的实现路径（参考 OpenAI Five
    arXiv:1912.06680 Appendix G "Health Changed: Solo, weight=2"）。
    """
    x = _clip01(hp_rate)
    return x + 1.0 - (1.0 - x) ** 4 / 2.0


def _money_value(hero):
    """累计金钱归一化（对应"经济发育"势能）。

    用 money_cnt（整局累计金钱，单调递增）/ MAX_MONEY，归一化到 [0,1]。
    单帧 Δ = 该帧获得的金钱（最后一击 ≈ 50, 单帧站桩 ≈ 0）。
    用 money_cnt 而非 money（当前金币）：money 会随买装备扣减，引入伪
    跳变；money_cnt 只在获得金钱时增长，单调安全。
    """
    if not hero:
        return 0.0
    return _clip01(float(hero.get("money_cnt", hero.get("money", 0))) / MAX_MONEY)


def _ep_rate_value(hero):
    """蓝量百分比（对应"蓝量管理"势能）。

    OpenAI Five 0.75 / 绝悟 0.8 都直接用 ep_rate（mana fraction）作为
    势能项。释放技能 → ep 下降 → -reward；自然回蓝 → +reward。配合
    hero_hp / enemy_death / tower damage 的正反馈，鼓励"技能为换血和推塔窗口服务"。
    """
    if not hero:
        return 0.0
    return _clip01(_safe_div(float(hero.get("ep", 0)), float(hero.get("max_ep", 0))))


def _exp_value(hero):
    """累计经验归一化（对应"等级发育"势能）。

    使用 _cumulative_exp（level 累计 + 当前等级内 exp），避免升级帧的清零跳变。
    单帧 Δ = 该帧 XP 收入（补刀 ~50 / 击杀英雄 ~150）。
    满级 (≥15) 时 _cumulative_exp 自动冻结（min(level, MAX_LEVEL) 截断），
    Δ=0 不再贡献 reward，自动避免"一方满级、一方没满级"的非零和漂移。
    """
    if not hero:
        return 0.0
    return _clip01(_cumulative_exp(hero) / MAX_EXP)


def _damage_to_hero_value(hero):
    """累计对英雄伤害归一化（保留为 critic 特征，不直接给 reward）。

    用 total_hurt_to_hero（整局累计对英雄造成的伤害，单调递增）/ MAX 归一化。
    当前 GameConfig 中 damage_to_hero 权重为 0；有效战斗通过 hero_hp 净血量、
    enemy_death 推塔窗口和后续 tower damage 表达，避免 raw 造伤把策略带向打架。
    """
    if not hero:
        return 0.0
    return _clip01(float(hero.get("total_hurt_to_hero", 0)) / MAX_HURT_TO_HERO)


def _safe_siege_score(main_hero, enemy_hero, enemy_tower, main_lane_units=None):
    """连续安全推塔分数 ∈ [0,1]，只用于调制 tower potential。

    组成尽量用网络已能直接看到的连续特征：己方血量、敌方威胁距离/存活、
    己方兵线靠近敌塔程度、敌塔仇恨目标。不产生独立 reward，避免规则化 bonus。
    """
    main_hp_score = _hp_rate(main_hero)

    main_pos = _location(main_hero)
    enemy_pos = _location(enemy_hero)
    enemy_hp = _hp_rate(enemy_hero)
    if enemy_hp <= 0.0:
        enemy_threat_score = 1.0
    else:
        hero_dist = _dist(main_pos, enemy_pos)
        if hero_dist is None:
            enemy_threat_score = 0.5
        else:
            # 近身威胁高，距离拉开后逐渐释放推塔收益；无硬阈值。
            enemy_threat_score = _clip01((hero_dist - 6000.0) / 18000.0)

    tower_pos = _location(enemy_tower)
    tower_range = float(enemy_tower.get("attack_range", 8000.0)) if enemy_tower else 8000.0
    siege_mass = 0.0
    for unit in main_lane_units or []:
        unit_dist = _dist(_location(unit), tower_pos)
        if unit_dist is None:
            continue
        proximity = _clip01(1.0 - unit_dist / max(tower_range * 1.5, 1.0))
        siege_mass += _hp_rate(unit) * proximity
    lane_score = _clip01(siege_mass / 2.0)

    tower_target_score = 0.7
    if enemy_tower:
        try:
            target_id = int(enemy_tower.get("attack_target", 0))
            main_id = int(main_hero.get("runtime_id", 0)) if main_hero else 0
        except (TypeError, ValueError):
            target_id, main_id = 0, 0
        if target_id <= 0:
            tower_target_score = 0.7
        elif main_id > 0 and target_id == main_id:
            tower_target_score = 0.0
        else:
            target_is_minion = False
            for unit in main_lane_units or []:
                try:
                    target_is_minion = int(unit.get("runtime_id", 0)) == target_id
                except (TypeError, ValueError):
                    target_is_minion = False
                if target_is_minion:
                    break
            tower_target_score = 1.0 if target_is_minion else 0.5

    return _clip01(
        0.40 * main_hp_score
        + 0.30 * enemy_threat_score
        + 0.20 * lane_score
        + 0.10 * tower_target_score
    )


def _lane_progress_value(main_hero, main_tower, enemy_tower):
    """沿 lane 轴的归一化进度（v2：raw shaping 单边信号、不进 PBRS pipeline）。

    几何定义：把英雄位置投影到「己塔→敌塔」向量上，比例 = 投影长度 / 全长：
        φ = ((hero − main_tower) · (enemy_tower − main_tower)) / |axis|²
        - 出生点（spawn，在己塔后方）→ ~ −0.5
        - 己方水晶                    → ~ −0.3
        - 己塔                        →   0
        - 中路中点                    →   0.5
        - 敌塔                        →   1.0
        - 敌方水晶                    → ~ +1.3

    **v2 关键变更：lane_progress 不再用 PBRS 形式**（在 _potential_delta 中
    weight=0），改在 GameRewardManager.result() 末尾做 raw 单边差分：
        F_lane = LANE_RAW_WEIGHT * (φ_now - φ_prev)，clip ±LANE_RAW_SINGLE_CLIP

    为什么放弃 PBRS（Müller & Kudenko 2025 §5.3 数学陷阱）：
        γ=0.998, lane 长 80000, 单帧移动 100 → δ ≈ 0.00125
        PBRS 在 δ < (1-γ)/γ × Φ ≈ 0.002 × Φ 时给出"前进 = 负 reward"
        - 中点 φ=0.5 → 临界 δ=0.001 ≈ 实际 0.00125 → 前进 reward 在零附近抖动
        - 敌塔 φ=1.0 → 残差 (γ-1)φ·w 量级约 −0.016/帧，与一次击杀稀疏奖励（KILL_REWARD）
          量级相当，agent 易学到「远离敌塔」
    raw shaping 牺牲 policy invariance 换"前压方向梯度永远正确"——师兄 50胜8负
    forward 信号本质就是这种 raw shaping。

    保留点：
    - **单调线性投影**，神经网络一个权重就能拟合
    - **侧向偏移自然为 0**（投影近似不变），自然实现「沿中路才有奖励」
    - **φ 不按 [0,1] 截断**：spawn 后可 <0；reward 上用 `LANE_RAW_WEIGHT × Δφ` 并逐帧
      `±LANE_RAW_SINGLE_CLIP`、`LANE_RAW_EPISODE_CLIP` 控制累计。
    """
    if not main_hero or not main_tower or not enemy_tower:
        return 0.0
    h_loc = main_hero.get("location") or {}
    m_loc = main_tower.get("location") or {}
    e_loc = enemy_tower.get("location") or {}
    hx, hz = float(h_loc.get("x", 0)), float(h_loc.get("z", 0))
    mx, mz = float(m_loc.get("x", 0)), float(m_loc.get("z", 0))
    ex, ez = float(e_loc.get("x", 0)), float(e_loc.get("z", 0))
    ax, az = ex - mx, ez - mz
    axis_len_sq = ax * ax + az * az
    if axis_len_sq <= 0:
        return 0.0
    return ((hx - mx) * ax + (hz - mz) * az) / axis_len_sq


def calc_potential_from_units(
    main_hero,
    enemy_hero,
    main_tower,
    enemy_tower,
    main_lane_units=None,
    enemy_lane_units=None,
):
    """7 项势能（前 6 项零和差，第 7 项 lane_progress 单边）。

    REWARD_WEIGHT_DICT 与本字典 1-1 对应；权重见 conf.py。
    - tower           : 己塔血量优势 + 安全推塔调制后的敌塔伤害进度。
    - hero_hp         : 双方英雄 quartic(hp_rate) 差（v3：残血段斜率陡）。
    - money           : 双方 money_cnt / MAX_MONEY 差。
    - ep_rate         : 双方 ep_rate 差（v6 恢复 weight 0.5，参考绝悟 0.8）。
    - exp             : 双方累计经验 / MAX_EXP 差（升级清零问题已修）。
    - lane_progress   : 主英雄沿 lane 轴的归一化进度（单边、不做零和差）。
    - damage_to_hero  : 双方 total_hurt_to_hero / MAX 差。
                        **v6: weight=0，保留特征字段供 reward_basis（critic）输入，
                        但不再贡献 reward**——与 hero_hp 完全重叠，绝悟/OpenAI Five
                        都未引入此项；重叠信号增加方差且对 actor 学习无新增量。

    所有项都是模型可见字段的简单连续函数，raw Δφ 单帧量级小、低方差、
    value head 易拟合；safe_siege 只调制 tower，不新增独立 reward。
    """
    del enemy_lane_units
    main_tower_potential = _hp_potential_quartic(_hp_rate(main_tower))
    enemy_tower_damage = _hp_potential_quartic(1.0) - _hp_potential_quartic(_hp_rate(enemy_tower))
    safe_siege = _safe_siege_score(main_hero, enemy_hero, enemy_tower, main_lane_units)
    tower_potential = main_tower_potential + enemy_tower_damage
    return {
        # tower 是主目标：己塔越健康越好，敌塔伤害进度越高越好。
        # safe_siege 只在 _potential_delta 中调制"本帧敌塔掉血增量"，
        # 不调制累计塔伤势能，避免打一点塔后靠拉扯安全分刷 reward。
        "tower": tower_potential,
        "_main_tower_potential": main_tower_potential,
        "_enemy_tower_damage": enemy_tower_damage,
        "_safe_siege": safe_siege,
        # hero_hp 用 quartic 势能：残血段斜率 ~3 倍于满血段，自然形成"塔下危险必撤"
        # 信号，配合下面"删除 SKIP_DENSE_HP_THRESHOLD"使残血 dense 不被屏蔽。
        "hero_hp": _hp_potential_quartic(_hp_rate(main_hero))
        - _hp_potential_quartic(_hp_rate(enemy_hero)),
        "money": _money_value(main_hero) - _money_value(enemy_hero),
        "ep_rate": _ep_rate_value(main_hero) - _ep_rate_value(enemy_hero),
        "exp": _exp_value(main_hero) - _exp_value(enemy_hero),
        "lane_progress": _lane_progress_value(main_hero, main_tower, enemy_tower),
        "damage_to_hero": _damage_to_hero_value(main_hero) - _damage_to_hero_value(enemy_hero),
    }


def _is_tower_subtype(value):
    """sub_type 字符串/整型双兼容判定。

    今年开悟协议在不同封装版本下 sub_type 可能是 int(21) 或 str("ACTOR_SUB_TOWER")。
    旧实现 `int(value) == 21` 在字符串场景下走 except 返回 -1，永远不等于 21 →
    "排除塔"判定形同虚设，会让 last_hit / 兵线统计把塔也算进去。
    """
    if isinstance(value, (int, float)):
        return int(value) == TOWER_SUB_TYPE
    if isinstance(value, str):
        return value == "ACTOR_SUB_TOWER"
    try:
        return int(value) == TOWER_SUB_TYPE
    except (TypeError, ValueError):
        return False


def _is_soldier_subtype(value):
    if isinstance(value, str):
        return value == "ACTOR_SUB_SOLDIER"
    try:
        return int(value) in SOLDIER_SUB_TYPE_INTS
    except (TypeError, ValueError):
        return False


def _is_soldier_unit(unit):
    if not unit:
        return False
    try:
        config_id = int(unit.get("config_id", 0))
    except (TypeError, ValueError):
        config_id = 0
    if config_id == RIVER_SPIRIT_CONFIG_ID:
        return False
    if config_id in LANE_SOLDIER_CONFIG_IDS:
        return True
    # sub_type 只做兜底：若 config_id 已明确不是兵线小兵，不用 sub_type 把未知单位误收进来。
    return config_id <= 0 and _is_soldier_subtype(unit.get("sub_type", -1))


def _runtime_id(unit):
    if not unit:
        return 0
    try:
        return int(unit.get("runtime_id", 0))
    except (TypeError, ValueError):
        return 0


class GameRewardManager:
    def __init__(self, main_hero_runtime_id):
        self.main_hero_player_id = main_hero_runtime_id
        self.main_hero_camp = -1
        self.m_reward_value = {}
        self.time_scale_arg = GameConfig.TIME_SCALE_ARG
        self._last_potential = None
        self._unit_cache = {}
        self._last_hp = {"main_hero": None, "enemy_hero": None}
        self._last_hp_rate = {"main_hero": None, "enemy_hero": None}
        self._last_kill_cnt = None
        self._last_dead_cnt = None
        self._last_enemy_dead_cnt = None
        self._pending_kill_counter_events = 0.0
        self._pending_dead_counter_events = 0.0
        self._pending_enemy_dead_counter_events = 0.0
        self._pending_kill_counter_frame = None
        self._pending_dead_counter_frame = None
        self._pending_enemy_dead_counter_frame = None
        self._last_frame_no = None
        # v2 lane raw shaping：跟踪 φ_prev + 整局累计 cap
        self._last_lane = None
        self._lane_episode_sum = 0.0
        self._lane_episode_positive_sum = 0.0
        # v2 tower milestone：记录上次触发的阈值索引（剩余血量从高到低）
        self._main_tower_milestone_idx = 0
        self._enemy_tower_milestone_idx = 0
        # ── 回程补血 sparse event 状态（armed flag 单变量）──
        # hp < TRIGGER_HP 时 armed=True；armed 期间 hp 涨回 COMPLETE_HP 触发一次 +reward。
        self._low_hp_armed = False
        self._low_hp_event_count = 0
        # ── cake eaten sparse event 状态 ──
        # 上一帧己方半场 cake 位置 set + 上一帧 hp_rate + 整局已触发计数。
        self._last_cake_positions = None
        self._last_my_hp_rate = None
        self._cake_eaten_count = 0
        # 当前帧 frame_data 的引用，供 _calc_sparse_events 读取 dead_action。
        self._current_frame = None

    def result(self, frame_data):
        self._current_frame = frame_data
        units = self._extract_units(frame_data)

        # 仅当「己方」死亡或复活、或濒死(hp_rate<阈值且持续下降)时跳过 dense shaping。
        # v2: skip 窗口扩展到濒死帧，让 hp 崩盘的 dense 不与 sparse DEATH 双重计费。
        skip_dense = self._detect_main_skip_dense(units)

        potential = self._calc_potential(units)
        reward = self._potential_delta(potential, skip_dense=skip_dense)

        # v2 战略前压：lane_progress raw shaping（单边、非 PBRS）
        # 死亡/复活帧也 skip：避免位置瞬变（spawn 复活）刷负 reward
        lane_reward = self._calc_lane_raw_shaping(potential, skip_dense=skip_dense)
        reward["lane_progress"] = lane_reward

        # Sparse 事件：英雄死亡窗口事件 + last_hit 精确归因 + tower milestone。
        # kill_cnt/dead_cnt 只作为 dead_action 缺失时的兼容兜底，避免把计数拼接当主语义。
        sparse_bonus = self._calc_sparse_events(units)
        reward["kill"] = sparse_bonus["kill"]
        reward["death"] = sparse_bonus["death"]
        reward["last_hit"] = sparse_bonus["last_hit"]
        reward["enemy_death"] = sparse_bonus["enemy_death"]
        reward["tower_milestone"] = sparse_bonus["tower_milestone"]
        reward["step_penalty"] = GameConfig.STEP_PENALTY
        time_pressure = self._calc_time_pressure(frame_data)
        reward["time_pressure"] = time_pressure

        # dense: PBRS keys (lane_progress weight 0) + `_calc_lane_raw_shaping`; sparse: kill /
        # death / enemy_death / last_hit / tower_milestone. Plus shaping events:
        # minion_damage / low_hp_recover_event / cake_eaten.
        minion_dmg_penalty = self._calc_minion_damage_penalty(units)
        reward["minion_damage"] = minion_dmg_penalty
        low_hp_bonus = self._calc_low_hp_recovery_bonus(units, potential, skip_dense=skip_dense)
        reward["low_hp_recovery"] = low_hp_bonus
        cake_eaten_bonus = self._calc_cake_eaten_event(units, skip_dense=skip_dense)
        reward["cake_eaten"] = cake_eaten_bonus

        dense_sum = reward["reward_sum"] + lane_reward
        sparse_sum = _clip(
            sparse_bonus["sparse_sum"],
            -GameConfig.SPARSE_REWARD_CLIP,
            GameConfig.SPARSE_REWARD_CLIP,
        )
        reward["reward_sum"] = _clip(
            dense_sum + sparse_sum + GameConfig.STEP_PENALTY + time_pressure
            + minion_dmg_penalty + low_hp_bonus + cake_eaten_bonus,
            -GameConfig.REWARD_SUM_CLIP,
            GameConfig.REWARD_SUM_CLIP,
        )

        # TIME_SCALE_ARG=0（默认）跳过整段 scale 计算，省每帧 frame_no 读取。
        if self.time_scale_arg > 0:
            frame_no = _frame_no_from(frame_data)
            scale = math.pow(0.6, 1.0 * frame_no / self.time_scale_arg)
            for key in reward:
                reward[key] *= scale

        self.m_reward_value = reward
        return self.m_reward_value

    def _calc_time_pressure(self, frame_data):
        frame_no = _frame_no_from(frame_data)
        if self._last_frame_no is None:
            self._last_frame_no = frame_no
            return 0.0
        last_frame_no = self._last_frame_no
        self._last_frame_no = frame_no
        if frame_no <= last_frame_no:
            return 0.0
        start = GameConfig.TIME_PRESSURE_START_FRAME
        active_delta = max(0, frame_no - start) - max(0, last_frame_no - start)
        if active_delta <= 0:
            return 0.0
        return -GameConfig.TIME_PRESSURE_PER_1000F * (active_delta / 1000.0)

    def _calc_lane_raw_shaping(self, potential, skip_dense=False):
        """lane_progress raw 单边差分 shaping（v3：敌方塔射程内饱和）。

        替代 PBRS 形式，避免 (1-γ)/γ × Φ 阈值下的"前进=负 reward"陷阱。
        F = LANE_RAW_WEIGHT * (φ_capped_now - φ_capped_prev)，clip ±LANE_RAW_SINGLE_CLIP。
        整局累计 cap LANE_RAW_EPISODE_CLIP，防止"spawn↔敌塔反复来回"刷分。

        v3 变更：把 φ 在 LANE_RAW_PROGRESS_CAP（默认 0.85，约敌方塔射程边缘）处饱和。
        - φ < 0.85：raw 完整保留（推线 / 中路前压都正反馈）
        - φ ≥ 0.85：进/退都不再产生 lane raw（撤离不会被惩罚，前进不再被奖励）
        - 跨阈值（0.6→0.9 / 0.9→0.6）：只有阈值以下那段产生 raw
        目的：避免"贴塔贪心 → 持续 +0.001/帧 raw"的"塔下正反馈陷阱"。
        塔下危险由 quartic hp 势能（残血段斜率 ~3×）独立施压，actor 自然学会
        "推到塔射程边缘 → 找补刀机会 → 残血必撤"。
        """
        lane_now = potential.get("lane_progress", 0.0)
        if self._last_lane is None or skip_dense:
            self._last_lane = lane_now
            return 0.0
        cap = GameConfig.LANE_RAW_PROGRESS_CAP
        cur_capped = min(lane_now, cap)
        last_capped = min(self._last_lane, cap)
        delta = cur_capped - last_capped
        self._last_lane = lane_now
        raw = GameConfig.LANE_RAW_WEIGHT * delta
        raw = _clip(raw, -GameConfig.LANE_RAW_SINGLE_CLIP, GameConfig.LANE_RAW_SINGLE_CLIP)
        # 累计 cap 只统计"正向领取量"：后退仍给负 reward，但不能释放新的正向额度。
        # 否则在折扣回报下，agent 可能学到前进拿正、后退吃折扣负、再前进的循环套利。
        if raw > 0:
            raw = min(raw, max(0.0, GameConfig.LANE_RAW_EPISODE_CLIP - self._lane_episode_positive_sum))
            self._lane_episode_positive_sum += raw
        self._lane_episode_sum += raw
        return raw

    def _calc_sparse_events(self, units):
        """精确事件归因：hero death window / last_hit / tower_milestone。

        最高胜率推塔视角下，英雄死亡事件的语义是"窗口"：
        - enemy_death：敌方英雄离场，产生推塔窗口；
        - death：己方英雄离场，丢推塔/守塔窗口；
        - kill：只在敌方死亡且 killer 是我方英雄时给追杀税。

        dead_action 是主事件源；kill_cnt/dead_cnt 只在 dead_action 缺失时兜底。
        """
        main_hero = units.get("main_hero")
        enemy_hero = units.get("enemy_hero")
        main_tower = units.get("main_tower")
        enemy_tower = units.get("enemy_tower")
        kill_cnt = _kill_cnt(main_hero)
        dead_cnt = _dead_cnt(main_hero)
        enemy_dead_cnt = _dead_cnt(enemy_hero)

        kill_bonus = 0.0
        death_bonus = 0.0
        enemy_death_bonus = 0.0

        death_events = self._count_hero_death_events(units)
        kill_events = death_events["enemy_killed_by_main"]
        main_death_events = death_events["main_death"]
        enemy_death_events = death_events["enemy_death"]

        if kill_events > 0:
            kill_bonus += kill_events * GameConfig.KILL_REWARD
            self._add_pending_counter_event(
                "_pending_kill_counter_events",
                "_pending_kill_counter_frame",
                kill_events,
            )
        if main_death_events > 0:
            death_bonus += main_death_events * GameConfig.DEATH_PENALTY * self._late_death_scale()
            self._add_pending_counter_event(
                "_pending_dead_counter_events",
                "_pending_dead_counter_frame",
                main_death_events,
            )
        if enemy_death_events > 0:
            enemy_death_bonus += enemy_death_events * GameConfig.ENEMY_DEATH_REWARD
            self._add_pending_counter_event(
                "_pending_enemy_dead_counter_events",
                "_pending_enemy_dead_counter_frame",
                enemy_death_events,
            )

        if self._last_kill_cnt is not None:
            kill_delta = kill_cnt - self._last_kill_cnt
            if kill_delta > 0:
                kill_delta = self._counter_delta_after_pending(
                    kill_delta,
                    "_pending_kill_counter_events",
                    "_pending_kill_counter_frame",
                )
                if kill_delta > 0:
                    # kill_cnt 是 dead_action 缺失时的兜底。既然 kill_cnt 增了，
                    # 就意味着敌方英雄离场，应同时补 enemy_death 推塔窗口收益；
                    # 后续 enemy dead_cnt 若晚到，会被 pending 吃掉避免重复。
                    kill_bonus += kill_delta * GameConfig.KILL_REWARD
                    enemy_death_bonus += kill_delta * GameConfig.ENEMY_DEATH_REWARD
                    self._add_pending_counter_event(
                        "_pending_enemy_dead_counter_events",
                        "_pending_enemy_dead_counter_frame",
                        kill_delta,
                    )
        if self._last_dead_cnt is not None:
            death_delta = dead_cnt - self._last_dead_cnt
            if death_delta > 0:
                death_delta = self._counter_delta_after_pending(
                    death_delta,
                    "_pending_dead_counter_events",
                    "_pending_dead_counter_frame",
                )
                death_bonus += death_delta * GameConfig.DEATH_PENALTY * self._late_death_scale()
        if self._last_enemy_dead_cnt is not None:
            enemy_death_delta = enemy_dead_cnt - self._last_enemy_dead_cnt
            if enemy_death_delta > 0:
                enemy_death_delta = self._counter_delta_after_pending(
                    enemy_death_delta,
                    "_pending_enemy_dead_counter_events",
                    "_pending_enemy_dead_counter_frame",
                )
                enemy_death_bonus += enemy_death_delta * GameConfig.ENEMY_DEATH_REWARD

        self._last_kill_cnt = kill_cnt
        self._last_dead_cnt = dead_cnt
        self._last_enemy_dead_cnt = enemy_dead_cnt

        # last_hit：本帧主英雄击杀的非英雄非塔单位（即小兵）数 × 权重
        last_hit_count = self._count_last_hits(units)
        last_hit_bonus = last_hit_count * GameConfig.LAST_HIT_REWARD

        # v2 新增：tower milestone（推塔/被推塔的离散锚点，与 tower PBRS 互补）
        tower_milestone_bonus = self._calc_tower_milestone(main_tower, enemy_tower)

        sparse_sum = kill_bonus + death_bonus + enemy_death_bonus + last_hit_bonus + tower_milestone_bonus

        return {
            "kill": kill_bonus,
            "death": death_bonus,
            "enemy_death": enemy_death_bonus,
            "last_hit": last_hit_bonus,
            "tower_milestone": tower_milestone_bonus,
            "sparse_sum": sparse_sum,
        }

    def _count_hero_death_events(self, units):
        main_hero = units.get("main_hero")
        enemy_hero = units.get("enemy_hero")
        events = {
            "main_death": 0.0,
            "enemy_death": 0.0,
            "enemy_killed_by_main": 0.0,
        }
        if not main_hero or not self._current_frame:
            return events

        main_rid = _runtime_id(main_hero)
        enemy_rid = _runtime_id(enemy_hero)
        if main_rid <= 0:
            return events

        dead_actions = (
            self._current_frame.get("frame_action", {}) or {}
        ).get("dead_action", []) or []
        for da in dead_actions:
            death = da.get("death", {}) or {}
            death_rid = _runtime_id(death)
            if death_rid <= 0:
                continue
            if death_rid == main_rid:
                events["main_death"] += 1.0
                continue
            if enemy_rid > 0 and death_rid == enemy_rid:
                events["enemy_death"] += 1.0
                killer = da.get("killer", {}) or {}
                if _runtime_id(killer) == main_rid:
                    events["enemy_killed_by_main"] += 1.0
        return events

    def _add_pending_counter_event(self, count_attr, frame_attr, count):
        if count <= 0:
            return
        setattr(self, count_attr, getattr(self, count_attr, 0.0) + float(count))
        setattr(self, frame_attr, _frame_no_from(self._current_frame or {}))

    def _counter_delta_after_pending(self, raw_delta, count_attr, frame_attr):
        delta = max(0.0, float(raw_delta))
        pending = max(0.0, float(getattr(self, count_attr, 0.0)))
        if delta <= 0.0 or pending <= 0.0:
            return delta

        frame_no = _frame_no_from(self._current_frame or {})
        pending_frame = getattr(self, frame_attr, None)
        if pending_frame is not None:
            try:
                expired = frame_no - int(pending_frame) > GameConfig.HERO_DEATH_COUNTER_PENDING_TTL
            except (TypeError, ValueError):
                expired = True
            if expired:
                setattr(self, count_attr, 0.0)
                setattr(self, frame_attr, None)
                return delta

        consumed = min(delta, pending)
        pending -= consumed
        delta -= consumed
        setattr(self, count_attr, pending)
        if pending <= 0.0:
            setattr(self, frame_attr, None)
        return delta

    def _late_death_scale(self):
        frame_no = _frame_no_from(self._current_frame or {})
        start = GameConfig.DEATH_LATE_SCALE_START_FRAME
        end = max(GameConfig.DEATH_LATE_SCALE_END_FRAME, start + 1)
        ratio = _clip01((frame_no - start) / float(end - start))
        return 1.0 + ratio * (GameConfig.DEATH_LATE_SCALE_MAX - 1.0)

    def _calc_tower_milestone(self, main_tower, enemy_tower):
        """塔血跨阈值时给 ±spike 一次性 sparse。

        GameConfig.TOWER_MILESTONE_SCHEDULE = ((hp_rate, reward), ...)：
          - 阈值按降序（如 0.5 → 0.0），塔血首次跌破对应阈值时触发该阈值的 reward。
          - 奖励"非均等"：破塔（hp_rate=0.0）作为离散质变给最大 spike，中间阈值给
            较小 spike 补 credit。详细理由见 conf.py 注释。
          - 每个阈值在整局只触发一次（用 _idx 单调推进）；同帧跨多阈值时累加。

        塔血推进主信号仍走连续 tower potential；milestone 是离散锚点补 critic credit，
        通过 SPARSE_REWARD_CLIP 兜底防止同帧事件反馈过大。
        """
        bonus = 0.0
        schedule = GameConfig.TOWER_MILESTONE_SCHEDULE
        if enemy_tower:
            enemy_hp_rate = _hp_rate(enemy_tower)
            while (
                self._enemy_tower_milestone_idx < len(schedule)
                and enemy_hp_rate <= schedule[self._enemy_tower_milestone_idx][0]
            ):
                bonus += schedule[self._enemy_tower_milestone_idx][1]
                self._enemy_tower_milestone_idx += 1
        if main_tower:
            main_hp_rate = _hp_rate(main_tower)
            while (
                self._main_tower_milestone_idx < len(schedule)
                and main_hp_rate <= schedule[self._main_tower_milestone_idx][0]
            ):
                bonus -= schedule[self._main_tower_milestone_idx][1]
                self._main_tower_milestone_idx += 1
        return bonus

    def _count_last_hits(self, units):
        """统计本帧主英雄击杀的小兵数（不含英雄/塔——这俩各有专属信号）。

        条件：
          - killer.runtime_id == main_hero.runtime_id；
          - death.runtime_id 不等于任一英雄 runtime_id；
          - death.sub_type != TOWER_SUB_TYPE。
        """
        main_hero = units.get("main_hero")
        enemy_hero = units.get("enemy_hero")
        if not main_hero or not self._current_frame:
            return 0
        main_rid = _runtime_id(main_hero)
        if main_rid <= 0:
            return 0
        enemy_rid = _runtime_id(enemy_hero)

        dead_actions = (
            self._current_frame.get("frame_action", {}) or {}
        ).get("dead_action", []) or []
        count = 0
        for da in dead_actions:
            killer = da.get("killer", {}) or {}
            if _runtime_id(killer) != main_rid:
                continue
            death = da.get("death", {}) or {}
            death_rid = _runtime_id(death)
            if death_rid == main_rid or (enemy_rid > 0 and death_rid == enemy_rid):
                continue
            if not _is_soldier_unit(death):
                continue
            count += 1
        return count

    def _extract_units(self, frame_data):
        main_hero, enemy_hero = None, None
        main_tower, enemy_tower = None, None
        main_lane_units, enemy_lane_units = [], []

        # 先扫一遍找到 main_hero 并建立 camp（main_hero_camp 可能尚未初始化）。
        # 文档 line 764：observation["player_id"] = "英雄运行时id"；与 hero["runtime_id"]
        # 对齐。同时也尝试 hero["player_id"]（玩家id），保险匹配。
        try:
            pid = int(self.main_hero_player_id)
        except (TypeError, ValueError):
            pid = 0
        for hero in frame_data.get("hero_states", []):
            try:
                rid = int(hero.get("runtime_id", 0))
                plid = int(hero.get("player_id", rid))
            except (TypeError, ValueError):
                rid, plid = 0, 0
            if rid == pid or plid == pid:
                main_hero = hero
                self.main_hero_camp = hero.get("camp")
                break

        if main_hero is None:
            main_hero = self._unit_cache.get("main_hero")
            if main_hero:
                self.main_hero_camp = main_hero.get("camp")

        if main_hero is None or _camp_id(self.main_hero_camp) is None:
            return {
                "main_hero": main_hero,
                "enemy_hero": self._unit_cache.get("enemy_hero"),
                "main_tower": self._unit_cache.get("main_tower"),
                "enemy_tower": self._unit_cache.get("enemy_tower"),
                "main_lane_units": [],
                "enemy_lane_units": [],
            }

        # 再扫一遍按 camp 区分敌我（必须在 main_hero_camp 已知后做）。
        for hero in frame_data.get("hero_states", []):
            if not _same_camp(hero.get("camp"), self.main_hero_camp):
                enemy_hero = hero
                break

        for npc in frame_data.get("npc_states", []):
            same_camp = _same_camp(npc.get("camp"), self.main_hero_camp)
            if _is_tower_subtype(npc.get("sub_type", -1)):
                if same_camp:
                    main_tower = npc
                else:
                    enemy_tower = npc
                continue
            # 优先按 2026 文档的 ACTOR_SUB_SOLDIER 识别，config_id 范围作为旧环境兜底。
            if npc.get("max_hp", 0) > 0 and _is_soldier_unit(npc):
                if same_camp:
                    main_lane_units.append(npc)
                else:
                    enemy_lane_units.append(npc)

        main_hero = self._cache_unit("main_hero", main_hero)
        enemy_hero = self._cache_unit("enemy_hero", enemy_hero)
        main_tower = self._cache_unit("main_tower", main_tower)
        enemy_tower = self._cache_unit("enemy_tower", enemy_tower)

        return {
            "main_hero": main_hero,
            "enemy_hero": enemy_hero,
            "main_tower": main_tower,
            "enemy_tower": enemy_tower,
            "main_lane_units": main_lane_units,
            "enemy_lane_units": enemy_lane_units,
        }

    def _cache_unit(self, key, unit):
        if unit:
            self._unit_cache[key] = unit
        return self._unit_cache.get(key)

    def _detect_main_skip_dense(self, units):
        """是否跳过本帧 dense shaping。

        触发条件（任一）：
          a. 死亡帧（last_hp > 0 且 cur <= 0）—— 避免与 sparse DEATH 双扣
          b. 复活帧（last_hp <= 0 且 cur > 0）—— hp 跳变伪信号

        v3 变更：**取消 v2 的「濒死下降帧」分支**。
        理由：
          - v2 屏蔽 hp_rate<0.3 的下降帧是为了防"被秒时 dense 巨幅负偏置 + DEATH 双扣"，
            但这同时把"塔下从 0.4→0.2"这段「应该让 actor 学到撤」的关键信号也屏蔽了。
          - 改用 OpenAI Five 同款 quartic hp 势能（`_hp_potential_quartic`），残血段
            斜率自然变陡（~3× 满血），单帧 PBRS Δ 已被 SINGLE_REWARD_CLIP=0.1 与
            DENSE_REWARD_CLIP=1.5 兜底；
          - 死亡当帧的双扣已由 (a) 死亡帧 skip + SPARSE_REWARD_CLIP（GameConfig）完整覆盖；
          - 残血段不再屏蔽后，actor 收到的"塔下挨打"反馈强度 ≈ 一次塔伤 −0.1，
            6-8 次塔伤即触达死亡惩罚同量级 → 学到「先撤再回」远早于真死。

        敌方阵亡 / 敌方复活 / 敌方濒死不 skip：击杀帧需要 Δhero_hp 等连续信号
        与 KILL_REWARD 对齐（敌方 hp 崩盘是我方"打出输出"的正向信号）。
        """
        main_skip = False
        main = units.get("main_hero")
        cur_hp = float(main.get("hp", 0)) if main else 0.0
        max_hp = float(main.get("max_hp", 0)) if main else 0.0
        cur_hp_rate = cur_hp / max_hp if max_hp > 0 else 0.0

        last_main_hp = self._last_hp.get("main_hero")

        if last_main_hp is not None:
            # 死亡帧
            if last_main_hp > 0 and cur_hp <= 0:
                main_skip = True
            # 复活帧
            if last_main_hp <= 0 and cur_hp > 0:
                main_skip = True

        self._last_hp["main_hero"] = cur_hp
        self._last_hp_rate["main_hero"] = cur_hp_rate

        enemy = units.get("enemy_hero")
        self._last_hp["enemy_hero"] = float(enemy.get("hp", 0)) if enemy else 0.0
        if enemy:
            enemy_max = float(enemy.get("max_hp", 0))
            self._last_hp_rate["enemy_hero"] = (
                float(enemy.get("hp", 0)) / enemy_max if enemy_max > 0 else 0.0
            )
        else:
            self._last_hp_rate["enemy_hero"] = None

        return main_skip

    def _calc_potential(self, units):
        return calc_potential_from_units(
            units["main_hero"],
            units["enemy_hero"],
            units["main_tower"],
            units["enemy_tower"],
            units["main_lane_units"],
            units["enemy_lane_units"],
        )

    def _potential_delta(self, potential, skip_dense=False):
        """统一 raw differential 差分（v7：PBRS → raw differential）。

        v6 及之前用 PBRS 形式 `F = γΦ(s′) − Φ(s)`，理论 policy invariant，但在
        γ=0.995 + 单调累积势能（money_cnt / exp 等）下，整局累积存在
        `-(1-γ)·Σ Φ` 残差，导致**胜方 reward 累积反而为负**（10000f 模拟实测
        money -2.17 / tower -6.73 / exp -3.38）。critic 学到错误的 V(state)，
        actor 收到反向激励。

        v7 切换到 raw differential：`F = Φ(s′) − Φ(s)`（去掉 γ 因子），与
        **绝悟 AAAI 2020** "the agent's reward is the increase in score from one
        tick to the next" 和 **OpenAI Five Appendix G** 同款形式。
        累积严格 = Φ_end − Φ_start，无残差陷阱。

        理论代价：严格意义上不再 policy invariant（Ng/Russell 1999 定理需
        `γΦ' − Φ` 形式）。但绝悟 99.8% 胜率、OpenAI Five 击败世界冠军，证明
        实际训练中 raw differential 安全且有效——γ=0.995/0.997 与 1 极接近时，
        两种形式数值差异仅 0.5%，但累积方向修正使胜负差异明显放大。

        其他逻辑保持：value → single_clip → × weight → 累加 → DENSE_CLIP。
        reward dict 中的 dense 分项记录"实际加权贡献"，便于 monitor 直接回答
        "到底奖励了什么"；weight=0 的项保留特征但分项 reward 为 0。
        tower 内部的 safe_siege 是连续调制，不新增条件奖励分支。
        """
        reward = {key: 0.0 for key in GameConfig.REWARD_WEIGHT_DICT}
        reward["reward_sum"] = 0.0

        if self._last_potential is None:
            self._last_potential = potential
            return reward

        # 死亡 / 复活帧：用当前势能覆盖上一帧，让该帧 dense Δφ=0，避开 hp 跳变伪信号；
        # KILL/DEATH 由 sparse 事件信号独立表达。
        if skip_dense:
            self._last_potential = potential
            return reward

        weighted_sum = 0.0
        for key, weight in GameConfig.REWARD_WEIGHT_DICT.items():
            # v7：raw differential `Φ(s') − Φ(s)`（无 γ 因子），消除 PBRS
            # `-(1-γ)·ΣΦ` 残差陷阱。详见函数顶部 docstring。
            if key == "tower":
                value = self._tower_delta(potential, self._last_potential)
            else:
                value = (
                    potential.get(key, 0.0)
                    - self._last_potential.get(key, 0.0)
                )
            value = _clip(value, -GameConfig.SINGLE_REWARD_CLIP, GameConfig.SINGLE_REWARD_CLIP)
            weighted_value = value * weight * GameConfig.REWARD_SCALE
            reward[key] = weighted_value
            weighted_sum += value * weight

        self._last_potential = potential
        reward["reward_sum"] = _clip(
            weighted_sum * GameConfig.REWARD_SCALE,
            -GameConfig.DENSE_REWARD_CLIP,
            GameConfig.DENSE_REWARD_CLIP,
        )
        return reward

    def _calc_minion_damage_penalty(self, units):
        """Per-frame penalty for taking minion damage.

        Reads main hero's take_hurt_infos, classifies each hit by source
        (hero / tower / minion via npc_states sub_type lookup), sums minion-
        sourced hurtValue, then returns PENALTY * sum / NORM.

        Typical minion hit ~80-120 hp → penalty ~-0.012 to -0.018 per frame.
        """
        if GameConfig.MINION_DAMAGE_PENALTY >= 0.0:
            return 0.0
        main_hero = units.get("main_hero")
        if not main_hero or not self._current_frame:
            return 0.0

        # Build runtime_id → kind map from frame_data (same logic as
        # hero_process._frame_event_features but only for the reward path).
        hero_rids = set()
        for h in self._current_frame.get("hero_states", []) or []:
            try:
                hero_rids.add(int(h.get("runtime_id", 0)))
            except (TypeError, ValueError):
                pass
        tower_rids = set()
        for npc in self._current_frame.get("npc_states", []) or []:
            if _is_tower_subtype(npc.get("sub_type", -1)):
                try:
                    tower_rids.add(int(npc.get("runtime_id", 0)))
                except (TypeError, ValueError):
                    pass

        minion_damage = 0.0
        for h in main_hero.get("take_hurt_infos", []) or []:
            atker = int(h.get("atker", 0))
            if atker in hero_rids or atker in tower_rids:
                continue  # hero or tower damage, skip
            hv = float(h.get("hurtValue", 0))
            if hv > 0:
                minion_damage += hv

        if minion_damage <= 0.0:
            return 0.0
        return GameConfig.MINION_DAMAGE_PENALTY * (minion_damage / GameConfig.MINION_DAMAGE_NORM)

    def _calc_low_hp_recovery_bonus(self, units, potential, skip_dense=False):
        """低血回家 sparse event（armed flag 单变量，HEAD 风格极简版）。

        ── 第一性原理 ──
        奖励"低血→满血"完整事件，让 PPO 通过 γ 折扣自动学到撤退/回程动作。
        不引入泉水坐标、不限制刷分次数、不限制触发间隔——完全靠**物理约束**和
        **已有 hero_hp PBRS** 自然抑制 reward hacking：
          - 故意挨打要承受 hero_hp PBRS 残血段 quartic 负反馈（远超事件奖励）
          - 低血→满血需要几百帧（自然时间约束，1 局打不了几次）
          - 期间塔被推 → tower PBRS 负向（自然惩罚）
          - 期间漏刀 → last_hit reward 没拿到（自然惩罚）
          - 期间死亡 → skip_dense reset 状态，事件取消

        ── 触发逻辑 ──
          armed=False，hp < TRIGGER_HP（0.30）→ armed=True
          armed=True，hp ≥ COMPLETE_HP（0.95）→ +EVENT_REWARD，armed=False
          skip_dense（死亡 / 复活）→ armed=False（事件取消）

        参数 `potential` 当前未使用，为保持接口一致保留（未来可加 PBRS 联动）。
        """
        reward_per = float(getattr(GameConfig, "LOW_HP_RECOVER_EVENT_REWARD", 0.0))
        if reward_per <= 0.0:
            return 0.0
        trigger = float(getattr(GameConfig, "LOW_HP_RECOVER_TRIGGER_HP", 0.20))
        complete = float(getattr(GameConfig, "LOW_HP_RECOVER_COMPLETE_HP", 0.95))

        main_hero = units.get("main_hero")
        if not main_hero:
            return 0.0

        # 死亡 / 复活帧：armed 复位，事件取消
        if skip_dense:
            self._low_hp_armed = False
            return 0.0

        hp_rate = _hp_rate(main_hero)
        if hp_rate <= 0.0:
            self._low_hp_armed = False
            return 0.0

        # 进入低血状态
        if hp_rate < trigger:
            self._low_hp_armed = True
            return 0.0

        # 触发事件：曾低血 + 当前满血
        if self._low_hp_armed and hp_rate >= complete:
            self._low_hp_armed = False
            self._low_hp_event_count += 1
            return reward_per

        return 0.0

    def _calc_cake_eaten_event(self, units, skip_dense=False):
        """吃到塔后血包 sparse event（极简版 + hp 上限 gate）。

        触发条件（必须全部满足）：
          1. 上一帧己方半场某 cake 在列表里，本帧消失（cake 真被吃了）
          2. 我离消失位置 < CAKE_EATEN_DETECT_RADIUS（确认是我吃的）
          3. 我 hp_rate 同帧上涨 > CAKE_EATEN_HP_DELTA_MIN（确认真吃到）
          4. 吃前 hp_rate < CAKE_EATEN_HP_RATE_CAP（满血吃 cake 浪费，不奖励）

        每局 cap CAKE_EATEN_MAX_PER_EPISODE 次。
        skip_dense（死亡 / 复活帧）期间不触发，state 也清空避免 spawn 跳变误触发。
        """
        reward_per = float(getattr(GameConfig, "CAKE_EATEN_REWARD", 0.0))
        if reward_per <= 0.0:
            return 0.0
        max_per_episode = int(getattr(GameConfig, "CAKE_EATEN_MAX_PER_EPISODE", 0))
        if self._cake_eaten_count >= max_per_episode:
            return 0.0

        main_hero = units.get("main_hero")
        if not main_hero:
            return 0.0

        # 死亡 / 复活帧：清空 state，本帧不发 reward
        if skip_dense:
            self._last_cake_positions = None
            self._last_my_hp_rate = None
            return 0.0

        main_pos = _location(main_hero)
        cur_hp_rate = _hp_rate(main_hero)

        # 收集"己方半场"当前 cake 位置（与己方静态锚点距离 < 5000 视为同侧）。
        # camp 未知（_camp_id 返回 None）时 my_side_pos 为 None，本帧不参与事件检测，
        # 避免把对方半场 cake 误归己方导致误触发。
        camp_int = _camp_id(self.main_hero_camp)
        static_locs = _CAKE_STATIC_LOCATIONS.get(camp_int)
        my_side_pos = static_locs["main"] if static_locs else None
        if my_side_pos is None:
            # camp 还没识别出来，state 也清空（避免上一帧残留的位置 set 误判）
            self._last_cake_positions = None
            self._last_my_hp_rate = cur_hp_rate
            return 0.0

        cur_cake_positions = set()
        cakes = (self._current_frame or {}).get("cakes", []) or []
        for c in cakes:
            collider = c.get("collider", {}) or {}
            loc = collider.get("location", {}) or {}
            try:
                cx = float(loc.get("x", 100000))
                cz = float(loc.get("z", 100000))
            except (TypeError, ValueError):
                continue
            if cx >= 100000 or cz >= 100000:
                continue
            if _dist((cx, cz), my_side_pos) >= 5000.0:
                continue
            cur_cake_positions.add((round(cx, -1), round(cz, -1)))

        # 首帧：state 还没初始化，本帧不发 reward
        if self._last_cake_positions is None:
            self._last_cake_positions = cur_cake_positions
            self._last_my_hp_rate = cur_hp_rate
            return 0.0

        # 检测"上一帧有但本帧没了"的 cake = 被吃了
        disappeared = self._last_cake_positions - cur_cake_positions
        bonus = 0.0
        if disappeared and main_pos is not None:
            detect_radius = float(getattr(GameConfig, "CAKE_EATEN_DETECT_RADIUS", 1500.0))
            hp_delta_min = float(getattr(GameConfig, "CAKE_EATEN_HP_DELTA_MIN", 0.05))
            hp_rate_cap = float(getattr(GameConfig, "CAKE_EATEN_HP_RATE_CAP", 0.60))
            last_hp = self._last_my_hp_rate if self._last_my_hp_rate is not None else cur_hp_rate
            hp_delta = cur_hp_rate - last_hp

            # hp 上限 gate：满血吃 cake 不奖励（用吃前的 hp 判定）
            if last_hp >= hp_rate_cap:
                self._last_cake_positions = cur_cake_positions
                self._last_my_hp_rate = cur_hp_rate
                return 0.0

            for cake_pos in disappeared:
                d = _dist(main_pos, cake_pos)
                if d is None:
                    continue
                if d <= detect_radius and hp_delta >= hp_delta_min:
                    bonus += reward_per
                    self._cake_eaten_count += 1
                    if self._cake_eaten_count >= max_per_episode:
                        break

        # 更新 state
        self._last_cake_positions = cur_cake_positions
        self._last_my_hp_rate = cur_hp_rate
        return bonus

    def _tower_delta(self, potential, last_potential):
        """塔血主目标的连续增量。

        safe_siege 只调制本帧敌塔真实掉血量；如果敌塔血量没变，仅安全分变化不发 reward。
        """
        main_delta = (
            potential.get("_main_tower_potential", potential.get("tower", 0.0))
            - last_potential.get("_main_tower_potential", last_potential.get("tower", 0.0))
        )
        enemy_damage_delta = (
            potential.get("_enemy_tower_damage", 0.0)
            - last_potential.get("_enemy_tower_damage", 0.0)
        )
        if enemy_damage_delta > 0.0:
            enemy_damage_delta *= 1.0 + GameConfig.SAFE_SIEGE_BONUS * potential.get("_safe_siege", 0.0)
        return main_delta + enemy_damage_delta


__all__ = [
    "TOWER_SUB_TYPE",
    "REWARD_POTENTIAL_KEYS",
    "calc_potential_from_units",
    "GameRewardManager",
]
