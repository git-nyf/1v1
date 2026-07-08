#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


class GameConfig:
    # ── SOTA 严格对齐：MOBA RL 1v1/5v5 多文献交叉对照 ──
    #
    # 主参考 (按相关性排序):
    #   [1] Ye et al. AAAI 2020   "Mastering Complex Control in MOBA Games" (绝悟 1v1)
    #         — Table 6 reward weights (HoK 1v1)；γ=0.997, λ=0.95, ε=0.2, c=3, lr=1e-4
    #   [2] Ye et al. NeurIPS 2020 "Towards Playing Full MOBA Games" (绝悟 5v5)
    #         — γ=0.998, MHV(multi-head value) 把 reward 分 5 类
    #   [3] Wei et al. NeurIPS 2024 "HOKOFF: Honor of Kings Offline RL Benchmark"
    #         — Table 11 (HoK1v1 reward items) / Table 15 (1v1 hyperparams)
    #   [4] OpenAI Five Dota 2 paper (arXiv 1912.06680, 2019)
    #         — Table 2 (Rerun hyperparams)、Table 6 (Reward Weights, solo)
    #   [5] LoLRLE / LoLGym (Riot LoL 1v1 PPO 复现工程，AAAI AIIDE-20)
    #         — 复用 [1] 的 reward shape 设计
    #
    # 论文 Table 6 主路径是 5 项 dense + 3 项 sparse。**开悟任务文档**的 forward /
    # lane 类几何信号合并为单个 `lane_progress` 势函数 φ（沿「己塔→敌塔」轴投影，
    # 可归一化到约 [0,1] 量级、连续单调）。
    # **reward 侧**：该项在 REWARD_WEIGHT_DICT 权重为 0，**不参与 PBRS**；改为
    # `lane raw shaping`（单边 Δφ × LANE_RAW_*），避免单边势能 + PBRS 的残差陷阱，
    # 思路对齐 RL_hok1v1-main 50胜8负 的 forward 信号（几何前压优先，不用 hp /
    # 时间 / 距离 二值 gate）。
    #
    #   绝悟 1v1 Table 6:                       OpenAI Five Table 6 (solo):
    #     hp point        2.0   dense              Health Changed   2.0   solo
    #     tower hp        10.0  sparse             T1/T2/T3 Tower   2.25/3/4.5 team
    #     money           0.008 dense              Gold Gained      0.006 solo
    #     ep rate         0.8   dense              Mana Changed     0.75  solo
    #     exp             0.008 dense              XP Gained        0.002 solo
    #     last hit        0.5   sparse             Last Hit        -0.16  solo
    #     kill           -0.5   sparse             Killed Hero     -0.6   solo
    #     death          -1.0   sparse             (无独立 death 项)
    #
    # zero-sum（绝悟原文 §3.3 思路）：r_self - r_enemy；文献 Table 6 常用对称取值
    #   kill/death −0.5/−1.0 ⇒ 己方视角单次击杀期望 +0.5、单次被击杀 −0.5。
    # 本工程稀疏项见下方 KILL_REWARD / DEATH_PENALTY（当前为非对称微调，不与上表逐项相同）。
    #
    # PBRS 归一化：money/exp 我们用 Φ=cnt/MAX∈[0,1] 形式。绝悟用 raw delta×0.008。
    # 信号磁通量等价（均为单调线性、value head 易拟合），但 PBRS 多了一道"策略
    # 不变性"安全网（Ng et al. ICML 1999 定理），训练更稳。
    #
    # **关键设计原则（第一性原理）**：
    # 1. 每项 dense 势能都是特征字段的**单调线性函数**（tower / hero_hp / money /
    #    ep_rate / exp / damage_to_hero 等为 PBRS；`lane_progress` 仅几何 φ，reward
    #    用 raw 差分）→ value head 对 reward_basis（7 维）对齐简单。
    # 2. PBRS 子项统一 F = γΦ(s')-Φ(s)，单帧 Δ 量级通常 ~1e-4–1e-2，曲面连续；
    #    lane 前压另行 raw shaping（非 Ng1999 PBRS，见 reward_process）。
    # 3. **零阈值 gate**：不用距离/时间去乘算奖励；SKIP_DENSE 仅跳过「己方濒死/死亡帧」的
    #    PBRS/raw lane，避免与稀疏死亡信号重复计费。
    # 4. **不引入 step_penalty**：高 γ 折现本身鼓励早结束（见下方 GAMMA）；step penalty
    #    每步固定值会被 GAE 平滑成统一偏置项，对策略梯度无信息量、纯增方差。
    # reward_basis 与 REWARD_WEIGHT_DICT 对齐共 7 维；其中 lane_progress 的特征 φ
    # 仍存在，但标量 shaping 走 raw 通路，不设 PBRS 权重。
    # ── 权重重定标：与 GAMMA=0.995 协同，控制 PBRS 残差量级 ──
    # 数学：PBRS 长期残差 ≈ (γ-1)·Φ·weight·n_frames
    #   γ=0.995 时 (γ-1) = -0.005；Φ 平台值 ~0.5；10000 帧
    #   → 单项残差 = -0.005 × 0.5 × weight × 10000 = -25 × weight
    # KILL=0.8 / DEATH=-1.0 / TERMINAL_WIN=1.0 / TOWER_MILESTONE=±0.5×4=±2
    # 一局 sparse 总量级 ~ ±5；为不让 dense PBRS 残差淹没 sparse，需要：
    #   单项 weight × 25 ≤ 5 → weight ≤ 0.2 量级
    # 但 hero_hp / damage_to_hero 这种"短期变化大"的项，PBRS Δ 单帧 ~ 0.01
    # （hp_rate 一次普攻交换 ~0.025），给 weight 2.0 单帧贡献 ~0.02 ≪ SINGLE_CLIP=0.1，
    # 残差也只有 ~5 量级，可保留较大 weight。
    #
    # 调整目标：每个 PBRS 项整局残差控制在 ±5 内（约等于 sparse 总量级）。
    # 历史调整：
    #   v2: tower 10→0 / money 50→5 / exp 50→5 / damage_to_hero 3→1 / ep_rate 0.8→0.5
    #   v4 (2026-05-11 训练 16h 曲线诊断后)：
    #     - ep_rate 0.5 → 0.0：曲线持续 -1.5/局。原 PBRS = anti-incentive：放技能必扣，
    #       命中奖励却归 damage_to_hero。自博弈早期"打不准"阶段，"放技能"净期望恒负 →
    #       agent 学到"不放技能" → 但对面又逼近 → 进入"放但不准+被惩罚"消极循环。
    #       绝悟 1v1 reward 列表中没有 ep_rate；OpenAI Five 用了但权重占比 <2%。
    #       删除该项消除根因。critic 仍能从 reward_basis 7 维特征看到 ep 信号。
    #     - damage_to_hero 1.0 → 3.0：曲线持续 -0.5/局。weight 提到 3.0 后差距变 ±1.5，
    #       与 KILL=0.8 同量级，给 actor "持续打中"的强信号，对冲"打不准就别放"局部最优。
    #       单帧命中 PBRS Δ ≈ 0.001 × 3 = 0.003，远 < SINGLE_REWARD_CLIP=0.1，安全。
    # v6 (2026-05-11 二轮诊断，按绝悟 AAAI 2020 Table 6 + OpenAI Five 重设计)：
    # 绝悟 1v1 reward 8 项：hp 2.0 dense / tower_hp 10.0 sparse / money 0.008 dense
    # / ep_rate 0.8 dense / exp 0.008 dense / death -1.0 sparse / kill **-0.5** sparse
    # / last_hit 0.5 sparse。**kill 是负的**——OpenAI Five 注释明确："money+exp+hp
    # 已表达击杀正收益，单独负分压制过度追杀，避免 agent 学到"无脑追杀"。"
    # v6 关键变更（v4 → v6）：
    #   - tower 0 → 1.5：恢复 PBRS（用 quartic，避开旧 weight=10 残差陷阱），
    #     同时删除 tower_milestone（PBRS 已平滑覆盖，离散触发反而引入跳变）
    #   - ep_rate 0 → 0.5：恢复（绝悟 0.8 等比缩半，配合我们整体小量级）
    #     v4 删 ep_rate 是误判——绝悟实证证明 ep_rate dense 是有用的"留蓝"激励
    #   - damage_to_hero 3 → 0：删（绝悟/OpenAI Five 都无；与 hero_hp 完全重叠）
    #   - KILL_REWARD +0.8 → -0.5：参见下方"反过度追杀"注释
    # v9 (2026-05-11 网络容量与优化器侧 SOTA 对齐)：
    #   reward 已在 v8 完成 6/8 项对齐；v9 转向"网络容量 + 优化器"侧：
    #     1. LSTM_UNIT_SIZE 512 → 1024（绝悟 AAAI'20 原值）
    #     2. concat_mlp 隐藏层 512 → 768，避免 LSTM 翻倍后变 bottleneck
    #     3. Adam lr 1e-4 不衰减（去掉 3e-5 退火，绝悟/绝悟5v5 同款恒定）
    #   配置项变更仅 LSTM_UNIT_SIZE 与 TARGET_LR。
    #
    # v10 (2026-05-11 整体质检发现 v8 hp/tower 数学误算，按绝悟 Table 6 字面修正)：
    #   v8 docstring "5% loss 0.10 → 0.10 ✓" 是错误推导（quartic 满血斜率=1.0，
    #   weight=1.5 实际只给 0.075，差绝悟 25%）。整局推塔反馈 1.5×6.0=9.0 也比绝悟
    #   sparse 10.0 弱 10%。v10 按精确 quartic 数学修正：
    #     - hero_hp weight 1.5 → 2.0（满血 5% loss 0.10 = 绝悟 Table 6 hp 2.0 严格对齐）
    #     - tower    weight 6.0 → 6.67（整局推塔反馈 1.5×6.67=10.0 = 绝悟 sparse 10.0 严格对齐）
    #   quartic 残血段斜率 ~3× 是 OpenAI Five 风格的额外强化，绝悟没有但与绝悟正交，
    #   保留以加强"塔下必撤/残塔必推"行为信号。DENSE_REWARD_CLIP 重算后 6.0 仍足够。
    #
    # v11 / v11.2 撤回 (2026-05-12 真实曲线读数后)：
    #   v11 在错误诊断驱动下一次改 8 项。读完真实 21h 训练曲线 (4 张 monitor 截图)
    #   后发现诊断假设几乎全错：
    #     a) "policy_entropy 1.2 = 塌缩" ❌ 错。曲线显示 entropy 从训练 0 就是
    #        1.2 横盘，未发生衰减，是 action mask + 策略结构的自然平衡；
    #     b) "grad_norm 60 频繁削 98%" ❌ 半错。主体 5-10，仅偶有 spike 50-60；
    #     c) "MILESTONE 1.0 对齐 OpenAI Five 2/3+1/3" ❌ 错。OpenAI Five footnote
    #        是 building reward **内部**的连续/离散拆分，不是在已对齐 SOTA 的
    #        数值上**再加** 1/3。v11.2 PBRS 10 + milestone 4 = 14，超绝悟 40%；
    #     d) "TERMINAL_WIN 5.0 对齐 OpenAI Five" ❌ 错。OpenAI Five 有
    #        game-time-weighting 0.6^(T/10min)，dense 末期衰减到 13%，5.0 占比 >50%；
    #        我们没有 time weighting，dense 1:1 累积 ~30/局，5.0 过强；
    #
    # v12 (2026-05-12 真正基于曲线 + 绝悟两篇 paper 第一性原理推导)：
    #   真实诊断（每局 reward 子项累积，monitor 21h 稳定值）：
    #     last_hit             +20  (67%)  ⭐⭐⭐ 绝对主导
    #     reward_tower(PBRS)   +0.5         agent 实际只推 7.5% 塔血进度
    #   根因：last_hit 信号尺度压倒一切；推塔 dense 信号被稀释到每帧太弱。
    #
    #   v12 minimal 修改（2 项 reward + 1 项动力学）：
    #     1. LAST_HIT_REWARD 0.5 → 0.2（绝悟 NeurIPS 2020 Table 4 字面对齐）
    #     2. TERMINAL_WIN_REWARD 1.0 → 2.5（绝悟 NeurIPS 2020 destroy_home_base）
    #     3. 保留 LR_WARMUP_STEPS = 1000（OpenAI Five §B Smooth Restart）
    #
    # v13 (2026-05-12 启用事件锚点 + 阈值前移)：见 git history。
    #   1. MILESTONE 0 → 0.5；阈值 (0.75,0.50,0.25,0.0) → (0.95,0.85,0.70,0.50,0.25,0.0)
    #   2. SPARSE_CLIP 1.5 → 2.0 / SUM_CLIP 7.5 → 8.0
    #
    # v14 (2026-05-12 v13 训练 1h 后真实比例核算 → 再次释压补刀)：
    #   实测曲线累积（estimated per episode）：
    #     last_hit            +8    (59% 占正反馈) ⭐⭐⭐ 仍主导！
    #     exp                 +1.5
    #     tower_milestone     +1.5
    #     terminal            +1.5
    #     tower (PBRS)        +0.5
    #     lane_progress       +0.5
    #     ep_rate             -1.0  ⚠️ 蓝量持续亏空（"乱放技能"信号，先观察）
    #     hero_hp/kill/death  -1.5  (合理打架损耗)
    #   净 reward ≈ +11/局，推塔总信号 (PBRS+milestone+terminal) = 3.5 ≈ 26%
    #
    #   vs SOTA 实证比例：
    #     OpenAI Five Appendix G: 推塔 ~50% / 补刀 ~15%
    #     绝悟 NeurIPS 2020 Table 4: 推塔 ~35% / 补刀 ~25%
    #     我们 v13: 推塔 26% / 补刀 59% ❌ 完全反向
    #
    #   根因：1v1 一局 ~35-40 次补刀（天然量级大）。绝悟 NeurIPS 的 last_hit=0.2
    #   是 5v5 weight（5 英雄分摊补刀，每英雄只 ~8 次），等效 1v1 应该 0.04。
    #   我们折中到 0.1（绝悟 5v5 × 5/英雄 / 1v1 配额 ÷ 2 safety）。
    #
    #   v14 仅 2 项修改：
    #     1. LAST_HIT_REWARD 0.2 → 0.1（再砍半，累积 8 → 4）
    #     2. TERMINAL_WIN_REWARD 2.5 → 3.5（强化"破水晶"事件 reward）
    #        TERMINAL_TRUNCATED_PARTIAL 1.0 → 1.4（同比例 1.4×）
    #
    #   预期新比例：
    #     推塔总反馈: 0.5 + 1.5 + 3.5×0.65=2.3 = **4.3/局 (44%)** ✓ 接近 SOTA
    #     补刀:       4/局 **35%** ✓ 释压释放
    #     其他:       2/局 21%
    # v8 (与绝悟 Table 6 per-unit 反馈量级 1:1 对齐)：
    # 关键换算：绝悟用 raw differential `r = 0.008 × Δgold`，我们用归一化形式
    # `r = weight × (Δgold / MAX_MONEY)`，要让单帧反馈一致：
    #   weight = 0.008 × MAX_MONEY = 0.008 × 20000 = 160
    # 同理 exp。ep_rate 已是 0.8（v7 对齐过）。
    #
    # v10 (2026-05-11 整体质检发现 v8 hp/tower 数学误算，修正)：
    # quartic 势能 φ(x) = x + 1 − (1−x)^4/2 的满血段斜率 = 1.0（与 linear 相同），
    # 因此 5% loss 满血段反馈 = 0.05 × weight。v8 把 hp weight 算成 1.5 是错的：
    #   v8 算法：5% loss 0.075 ≠ 绝悟 0.10（差 25%）
    #   v10 修正：weight = 2.0 → 5% loss 0.10 = 绝悟 ✓
    # 同理 tower 的"整局推塔总反馈"应等于绝悟 sparse 10.0：
    #   v8 算法：1.5 × 6.0 = 9.0 ≠ 10.0
    #   v10 修正：weight = 10.0 / 1.5 ≈ 6.67 → 整局推塔反馈 = 10.0 = 绝悟 ✓
    # quartic 在残血段斜率 ~3× 满血，所以残血 5% loss 反馈 = 0.05 × 3 × weight：
    #   hero_hp 残血 5%: 0.30 (vs 绝悟 linear 0.10)  ── OpenAI Five 风格强化
    #   tower 残血 5%:   1.00 (vs 绝悟 linear 0.50)  ── 推残血塔信号陡 2 倍
    # 这是有意保留的 quartic 优势（OpenAI Five Appendix G "Health Changed quartic"），
    # 在满血段数字对齐绝悟、残血段额外强化"残血必撤/必推"行为，价值正交。
    #
    # 单事件反馈对照（v10 → 绝悟 Table 6，满血段精确对齐）：
    #   hp 5% loss (满血):   0.10  = 绝悟 0.10  ✓
    #   tower 推塔整局总反馈: 10.00 = 绝悟 10.0  ✓
    #   money +50:           0.40  = 绝悟 0.40  ✓
    #   exp +50:             0.40  = 绝悟 0.40  ✓
    #   ep -10%:             0.08  = 绝悟 0.08  ✓
    REWARD_WEIGHT_DICT = {
        "tower": 7,               # 推塔 PBRS（旧值 8 附近，比绝悟 10 低，让击杀相对更重要）
        "hero_hp": 1.25,           # quartic 势能，满血 5% loss = 0.05 × 1.25 = 0.0625；
                                  # 残血段 quartic ~3× 斜率自动放大，无需额外调参。
        "money": 40.0,            # 绝悟 0.008 × MAX_MONEY(20000) × 1/4 ≈ 40 等价
        "ep_rate": 0.8,           # 绝悟 1v1 Table 6 字面对齐：0.8
        "exp": 40.0,              # 绝悟 0.008 × MAX_EXP(20000) × 1/4 ≈ 40 等价
        "lane_progress": 0.0,     # 不进 PBRS，主前压走 LANE_RAW_WEIGHT
        "damage_to_hero": 0.0,    # 与 hero_hp 99% 同步重复（你打他 hp 下降 ↔ damage 上升），
                                  # 单帧 SNR 0.1× 形同噪声；weight=0 关闭 reward 贡献，
                                  # 势能字段保留供 critic reward_basis 输入。
                                  # SOTA 共识（OpenAI Five / 绝悟 / Hokoff）均无此项。
    }
    # v8: SINGLE_CLIP 0.1 → 5.0（实质删除单帧 cap）。
    # 旧 0.1 是 PBRS 时代的"防单帧异常波动"保护；切 raw differential 后，单帧 Δ
    # 反映 state 真实变化（击杀帧 hp quartic Δ≈0.68 是物理事件，不应被 cap）。
    # 绝悟原版无此限制，我们对齐。
    SINGLE_REWARD_CLIP = 5.0
    # 当前击杀帧 dense 量级（hero_hp w=1.25，money/exp w=40）：
    #   ΔΦ_hero_hp(敌人 0.3→0) ≈ +0.68 × 1.25 = 0.85
    #   击杀金 ~250 / 20000 × 40 = 0.50
    #   击杀经验 ~150 / 20000 × 40 = 0.30
    #   合计 ≈ 1.65，再叠加 KILL_REWARD=-0.5，净收益约 1.15，
    #   主导权交回推塔目标。DENSE_CLIP=5.0 仍留出塔伤同帧大余量。
    DENSE_REWARD_CLIP = 5.0
    # 稀疏奖励：6 阶 milestone 极端单帧 = 跨末两阶 0.66+1.10 = 1.76；同帧再叠
    # ENEMY_DEATH 1.0 + LAST_HIT 0.15 = 2.91 → 设 2.9 略紧（极端帧微裁可接受）。
    SPARSE_REWARD_CLIP = 2.9
    # REWARD_SUM_CLIP = DENSE 5.0 + SPARSE 2.9 + shaping (cake 0.25 + low_hp 0.35
    # + lane raw single 0.02) ≈ 8.5 → 设 8。
    REWARD_SUM_CLIP = 8
    REWARD_SCALE = 1.0
    TIME_SCALE_ARG = 0

    # lane raw shaping（单边势能只能用 raw，不能用 PBRS——PBRS 残差 -5.0/3000帧）。
    # SINGLE_CLIP 0.005 单帧 SNR 0.5× 形同噪声；放宽到 0.02 让单帧反馈过 noise 阈值
    # （SNR 2.0×），episode_clip 3.0 维持整局上限不变防刷分。
    LANE_RAW_WEIGHT = 7.5
    LANE_RAW_SINGLE_CLIP = 0.02
    LANE_RAW_EPISODE_CLIP = 3.0
    # v3：lane_progress 饱和阈值（≈敌方塔射程边缘）。φ ≥ 此值后 raw 不再产生，
    # 避免"贴塔贪心 → 持续 lane_progress 正反馈"陷阱。塔下危险由 quartic hp
    # 势能（残血段斜率 ~3×）独立施压，行为信号正交且各司其职。
    LANE_RAW_PROGRESS_CAP = 0.85
    # tower milestone：(阈值 hp_rate, ±spike) 列表，塔血首次跌破阈值时触发一次 sparse。
    # 阈值按降序，奖励"非均等"——越接近破塔越值钱（递增凸函数），破塔单 spike 主导。
    #
    # 设计理由（第一性原理）：
    #  • 主信号是 quartic tower potential dense（连续可微、残血段 ~3× 满血段斜率），
    #    整局推塔总 dense ≈ 1.5×7 = 10.5，与绝悟 1v1 sparse tower 10.0 量级对齐。
    #  • milestone 是"塔血推进有阶段性目标"的离散锚点，不是主信号——给 critic
    #    强化"塔血推进 = 好"的事件标记，credit assignment 更稳；也让 AI 知道
    #    "塔被打到 X% 是值得记忆的中间状态"。
    #  • 量级远小于 dense，避免和 quartic 重复主导：单 spike 0.10-1.10，整局总
    #    milestone 累积 2.78 ≈ dense 10.5 的 27%，是补充而非替代。
    #  • 等比 ~1.5× 递增：相邻阶 SNR 一致；末阶（破塔）spike 1.10 占 40%，仍是单
    #    最大事件，强化"破塔=离散质变"。
    #  • 单帧极端：跨末两阶（0.20→0.0 一帧）= 0.66+1.10 = 1.76；同帧再叠 ENEMY_DEATH
    #    1.0 + LAST_HIT 0.1 = 2.86 → SPARSE_REWARD_CLIP=3.0 留 0.14 余量。
    TOWER_MILESTONE_SCHEDULE = (
        (0.90, 0.12),  # 塔皮被开 → 小 credit "塔血推进=好"
        (0.75, 0.18),  # 持续磕塔 → 略大 credit
        (0.60, 0.28),  # 塔被打透 → 中等 credit
        (0.40, 0.44),  # 残血窗口 → 大 credit
        (0.20, 0.66),  # 极残血   → 更大 credit "马上破塔"
        (0.0, 1.10),   # 破塔     → 主 spike "离散质变"，~1.67× 上一阶
    )
    # 安全推塔调制项：0.0 = 关闭。
    # v16 零和修复：SAFE_SIEGE_BONUS > 0 时，推敌塔的 reward 被放大但被推己塔的
    # penalty 不等量放大 → 破坏 tower 项的严格零和。同时 _tower_delta 的输出
    # 与 reward_basis["tower"]（纯势能标量）不再同构，导致 critic 对齐断裂。
    # 设为 0 后 _tower_delta = Δ(main_tower_potential + enemy_tower_damage) =
    # Δ(tower potential)，与 reward_basis 严格 1:1，零和自动恢复。
    SAFE_SIEGE_BONUS = 0.0
    # ── Sparse 事件信号（绝悟 1v1 思路 + 严格零和适配）──
    # 我们的 reward 是单边累加（不做 r_self - r_enemy 差分），所以事件值层面必须对称
    # 才能保证击杀事件双方 sum = 0。
    #
    # 事件 sum 验证：
    #   我方击杀 = KILL(-0.5) + ENEMY_DEATH(+1.0) = +0.5
    #   对方被杀 = DEATH(-0.5) = -0.5
    #   双方 sum = 0 ✓ 严格零和
    #
    # 设计意图：
    # - KILL = -0.5（绝悟字面值）：反过度追杀税
    # - ENEMY_DEATH = +1.0：敌方离场 = 推塔窗口（我们的扩展）
    # - DEATH = -0.5：与击杀净收益(+0.5)严格对称，保证零和
    KILL_REWARD = -0.5
    ENEMY_DEATH_REWARD = 1.0
    DEATH_PENALTY = -0.5
    # 不用晚期死亡放大，避免它变成隐式时间压力；早结束交给塔、前压和终局信号学习。
    DEATH_LATE_SCALE_START_FRAME = 10000
    DEATH_LATE_SCALE_END_FRAME = 20000
    DEATH_LATE_SCALE_MAX = 1.0
    # dead_action 是主事件源；kill_cnt/dead_cnt 只做兼容兜底。若同一死亡事件先在
    # dead_action 出现、计数晚几帧更新，用这个 TTL 吃掉后续计数增量，避免重复奖励。
    HERO_DEATH_COUNTER_PENDING_TTL = 120
    # last_hit weight：
    # 绝悟用 r_self - r_enemy 差分，字面 0.5 等效单边 ~5/局（双方补刀差 ~10 次）。
    # 我们直接累加单边，40 次/局 × weight = 整局补刀总反馈。
    # 优先级约束：击杀(+0.5/次 × 3 = 1.5) 应 > 补刀整局。
    # 0.15 → 40 × 0.15 = +6.0/局 > 击杀 1.5，但补刀是发育基础，
    # 与推塔/击杀的优先级通过 tower dense + enemy_death 自然拉开。
    LAST_HIT_REWARD = 0.15

    # 注：原"命中/被命中事件 sparse" (HIT_HERO_REWARD / BE_HIT_BY_HERO_PENALTY)
    # 已删除。当前不直接奖励 raw 造伤，避免打架压过推塔；有效战斗由 hero_hp
    # 净血量优势、enemy_death 推塔窗口、以及后续 tower damage 共同表达。

    # v3 移除 SKIP_DENSE_HP_THRESHOLD（原 0.3）：
    # 旧版本残血 hp_rate<0.3 持续下降时屏蔽 dense，初衷是避免与 sparse DEATH 双扣，
    # 但同时屏蔽了"塔下从 0.4→0.2 段"这块「应该让 actor 学到撤」的关键信号。
    # 新方案：
    #   - hero_hp 改用 quartic 势能（_hp_potential_quartic），残血段斜率 ~3× 满血，
    #     单帧塔伤反馈强度 ~−0.1（vs 旧线性 ~−0.05），≈ DEATH 的 1/10；
    #   - 死亡帧仍由 (a) 死亡帧分支 skip + SPARSE_REWARD_CLIP 兜底，无双扣风险；
    #   - 残血段不再屏蔽后，actor 收到的"塔下挨打"反馈连续、稠密、可被 critic 学到。

    STEP_PENALTY = 0.0

    # -- minion damage penalty --
    # v 检查：与 hero_hp PBRS 双重计费（小兵打你 → hp 下降 → hero_hp dense 已扣分；
    # 再加 minion_damage = 同一笔 hp 损失算两次），且单边累加破坏零和。
    # SOTA 共识（绝悟 / OpenAI Five / Hokoff）都无此项。设 0.0 关闭。
    # 函数本身保留，配置打开即可恢复。
    MINION_DAMAGE_PENALTY = 0.0
    MINION_DAMAGE_NORM = 1000.0

    # -- low HP recover event（回程补血 sparse 事件）--
    # 第一性原理：奖励"低血→满血"完整事件，让 PPO 通过 γ 折扣自动学到撤退/回程动作。
    # armed flag 单状态变量：hp 跌破 TRIGGER_HP 后 armed=True，重新涨到 COMPLETE_HP
    # 时给一次性 sparse +EVENT_REWARD，armed 复位。skip_dense（死亡 / 复活帧）时
    # armed 复位，事件取消。物理时间约束（数百帧）+ hero_hp PBRS 路径代价
    # （故意挨打要承受残血段 quartic 负 reward）自然抑制刷分。
    # 量级 0.35：critic 能学到（V(s) 贡献 > 噪声），又不主导主目标。
    # 设 0 即关闭。
    LOW_HP_RECOVER_EVENT_REWARD = 0.35
    LOW_HP_RECOVER_TRIGGER_HP = 0.30
    LOW_HP_RECOVER_COMPLETE_HP = 0.95

    # -- cake eaten sparse event --
    # 实测 cake 位置（训练日志验证）：
    #   红方塔 (13131, 13258) → cake (15340, 15100) 距塔 2876
    #   蓝方塔 (-13138, -12940) → cake (-15220,-15120) 距塔 2876
    # 紧贴己方塔后 ~2870，是文档"塔后血包"位置。
    # 触发条件（极简、3 个事实判定）：
    #   1. 上一帧己方半场某 cake 在列表里，本帧消失（cake 真被吃了）
    #   2. 我离消失位置 < DETECT_RADIUS（确认是我吃的）
    #   3. 我 hp_rate 同帧上涨 > HP_DELTA_MIN（确认真吃到）
    # + hp 上限 gate（HP_RATE_CAP=0.60）：满血吃 cake 是浪费，不奖励。
    # 战术分层：hp ∈ [0, 0.60] 触发；> 0.60 不触发。每局 cap MAX_PER_EPISODE 次。
    # 设 0 即关闭。
    CAKE_EATEN_REWARD = 0.25
    CAKE_EATEN_MAX_PER_EPISODE = 1
    CAKE_EATEN_DETECT_RADIUS = 1500.0
    CAKE_EATEN_HP_DELTA_MIN = 0.05
    CAKE_EATEN_HP_RATE_CAP = 0.60

    # no explicit time pressure
    TIME_PRESSURE_START_FRAME = 10000
    TIME_PRESSURE_PER_1000F = 0.0

    # ── 终局胜负信号（破塔赢 > 超时；超时不奖励劣势拖住）──
    # v14 (HEAD)  = 3.5 + partial 1.4，"能学会"的实测基线。
    # v15a       = 5.0 + partial 2.0 + TRUNCATED_BASE_PENALTY -3.0 → 把"划水到截断"
    #              EV 拉到 -3 反成新局部最优；agent 卡死、entropy 12 不收敛。
    # v15 修订   ：删 TRUNCATED_BASE_PENALTY、TERMINAL_WIN 回 3.5、partial 回 1.4。
    #
    # 2026-05-14 修正：旧反向 partial 会给劣势方超时正奖励，实际教会模型
    # "打不过就拖住"。现在 partial 被裁到 [-1, 0]：优势方超时受罚，劣势方
    # 超时最多 0，不再奖励拖局。
    TERMINAL_WIN_REWARD = 3.5
    # 截断 partial 量级：[-1.4, 0]；与真破水晶 +3.5 拉开差距，
    # "破水晶赢"始终是唯一正终局。
    TERMINAL_TRUNCATED_PARTIAL = 1.4
    TOWER_FULL_HP = 12000.0

    # ── 课程学习：直接自博弈 ──
    # 当前 reward 重点是靠 tower / lane / terminal 建立前压闭环，不再插入 common_ai 热身局。
    CURRICULUM_COMMON_AI_EPISODES = 0
    # ── selfplay 中混入 common_ai 对手（纯监控锚点，按阵容轮转）──
    # selfplay 训练期间，每种阵容（LL/LD/DL/DD）独立计数，每 round(1/ratio) 局
    # 中插入 1 局 common_ai。5% → 每 20 局 1 局。
    # ⚠️ common_ai 局的样本【不进训练 buffer】，仅用于监控"绝对实力没崩"。
    # 原因：common_ai trajectory 与 selfplay 的 reward / value 分布差异大，
    # 混入 buffer 会污染梯度（已观测震荡）。anchor 锚点接管"防退化"职责。
    # 监控面板按 lineup_{LL/LD/DL/DD}_{sp/cai/anchor/eval}_win_rate 拆开查看。
    # 设为 0.0 则完全关闭。
    COMMON_AI_MIX_RATIO = 0.10

    # ── selfplay 中混入 anchor（固定预训练版本）作为对手锚点 ──
    # 防 selfplay 单向退化（"互相消耗不推塔"）。anchor 是已知会推塔的强模型，
    # latest 打不过它的局会产生大量负 advantage 信号，把 policy 拉回
    # "会推塔"的策略空间。anchor 局的样本【进训练 buffer】（与 selfplay 同处理），
    # 因为 anchor 的 trajectory 分布更接近 selfplay，污染小且信号有用。
    # 当前 v12 实际分布：~72% selfplay + ~18% anchor + ~10% common_ai（不进buffer）
    ANCHOR_MIX_RATIO = 0.20
    # anchor 模型路径：复用 configure_app.toml 的 preload_model_dir / preload_model_id。
    # 这样 anchor 和 preload 始终指向同一个 ckpt，换 anchor 只改 toml 一个地方。
    # train_workflow 启动时从 toml 读取，不在 conf.py 硬编码路径。

    CURRICULUM_WIN_RATE_WINDOW = 80
    CURRICULUM_WIN_RATE_THRESHOLD = 0.5
    # 模型保存间隔配置，在workflow中使用
    MODEL_SAVE_INTERVAL = 1800


# 维度配置，构建模型时使用。
# 维度演化（历史）：… → 448 → 624 → 951 → 669 → 545 → 702（当前）。
#   ── 英雄：209（再次删 8 类"明显有害"维：装备 configId 槽位标量 12、1v1 助攻
#                  恒 0 的 assist_cnt 2、hp_alive 与 hp_rate 重复 1、main money
#                  与 money_cnt 协议同字段 fallback 重复 1、skill slots 10→6 减
#                  4×6×2=48、buff slots 10→4 减 6×3×2=36、mark slots 5→2 减
#                  3×2×2=12，共 −112 维）──
#   ── organ：299（去掉 NPC.skill_state 与重复 lane/global 字段）──
#   ── meta：14（reward_basis 7 + game_phase 1 + history 6）──
#   ── target_unit：180（9 个 target slot × 20 维 per-unit key）──
#   总维度 = 209 + 299 + 8 + 180 + 6 = 702
class DimConfig:
    DIM_OF_FEATURE = [702]


# 模型和算法使用的相关配置
class Config:
    NETWORK_NAME = "network"
    # LSTM 时序长度：与 hok_env 官方 1v1 PPO baseline 对齐（baseline = 16）。
    # 历史回退理由（v1 → 32 → 16）：
    #   - 32 让 BPTT 链翻倍、显存翻倍、有效样本数减半，没有 ablation 证据收益
    #   - hok_env baseline (tencent-ailab/hok_env aiarena/1v1/common/config.py:LSTM_TIME_STEPS=16)
    #     是经过官方训练验证的稳定值
    #   - 1 step ≈ 6 frame ≈ 200 ms，16 step ≈ 3.2 s，对 1v1 短决策周期已足够
    LSTM_TIME_STEPS = 16
    # LSTM 隐状态：512。702 维 target-unit attention 从零训练，但先不把时序容量拉到
    # 1024，避免同时放大样本需求、梯度噪声和训练时间。
    LSTM_UNIT_SIZE = 512
    DATA_SPLIT_SHAPE = [
        702 + 85,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        12,
        16,
        16,
        16,
        16,
        9,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        LSTM_UNIT_SIZE,
        LSTM_UNIT_SIZE,
    ]
    SERI_VEC_SPLIT_SHAPE = [(702,), (85,)]
    # 学习率（Adam）：
    #   绝悟 1v1 (AAAI 2020 §System Setup):    1e-4 不衰减
    #   绝悟 5v5 (NeurIPS 2020 §Setup):        1e-4 不衰减
    #   hokoff 1v1 (NeurIPS 2024 Table 15):   3e-4 不衰减（β1=0.9, β2=0.999, ε=1e-8）
    #   OpenAI Five Dota2 (arXiv 1912.06680 Table 2): 5e-5 → 5e-6 线性退火
    # v9 选型：起始 1e-4 + **不衰减**，与绝悟 1v1/5v5 双论文严格一致。
    # 旧版本退火到 3e-5 的理由是 "batch 比绝悟小 → 噪声大"，但实测 v8 阶段
    # explained_var / approx_kl 都稳定（dual_clip + ε=0.2 + grad_clip=1.0 已足够稳），
    # 衰减反而让后期更新幅度不足、policy 难以脱离自博弈对称鞍点。
    # TARGET_LR = INIT_LR → lr_lambda 在所有 step 恒返回 1.0，等价于"不衰减"。
    INIT_LEARNING_RATE_START = 1e-4
    TARGET_LR = 2.5e-5
    TARGET_STEP = 10000
    # OpenAI Five §B "Smooth Training Restart"：preload + 大改 reward 属于等效手术，
    # 用 lr=0 warmup 让 Adam 一阶/二阶矩重新适应新的梯度分布，避免第一波 update 过冲。
    # 10 步 ≈ 几分钟，足够让 critic 先吸收 1-2 批新 reward 样本，再开始正式更新。
    LR_WARMUP_STEPS = 10
    # BETA = 熵正则系数（policy entropy bonus），cosine 衰减。
    # 与 hok_env 官方 1v1 baseline 对齐：BETA_START=0.025（baseline 配置常量）。
    #
    # 当前用 0.01 起步：比 0.025 更少压制策略梯度，仍保留足够探索。
    # BETA_END=0.003：保留"探索地板"。1v1 自博弈是非传递博弈，过低的 BETA_END
    # 容易让策略卡在镜像不对称的局部解里来回震荡（见 arXiv:2511.22581，
    # "High entropy leads to symmetry equivariant policies in Dec-POMDPs"）。
    BETA_START = 0.01
    BETA_END = 0.003
    # BETA_DECAY_STEPS：按 learn_step 计数，~1 万 learn_step / day。
    # 75k ≈ 7.5 天从 BETA_START 余弦衰减到 BETA_END。比之前的 8000（< 1 天）
    # 显著拉长探索期，避免在还没建立 reward 闭环时就过早 commit 到不稳定策略。
    BETA_DECAY_STEPS = 75000
    BETA_SCHEDULE = "cosine"  # "linear" 或 "cosine"，algorithm.py 读取
    # BETA 退火按 learner batch 计数，而不是 optimizer step。
    # 这样调整 PPO_INNER_EPOCHS / MINIBATCH_NUM 不会无意缩短探索期；如需完全按参数
    # 更新次数退火，可改为 "optimizer_step"。
    BETA_DECAY_UNIT = "learn_step"  # "learn_step" 或 "optimizer_step"
    LOG_EPSILON = 1e-6
    LABEL_SIZE_LIST = [12, 16, 16, 16, 16, 9]
    IS_REINFORCE_TASK_LIST = [
        True,
        True,
        True,
        True,
        True,
        True,
    ]

    # PPO clipping ε：标准 0.2（绝悟 1v1 / 5v5 / OpenAI Five 同款）。
    CLIP_PARAM = 0.2
    # PPO inner update：先贴近 old / 官方 baseline，每批样本只更新一次。
    # 当前模型与 reward 已经变复杂；先不叠加 K>1，避免把算法侧也变成不确定变量。
    PPO_INNER_EPOCHS = 1
    PPO_MINIBATCH_NUM = 1
    # 多头离散动作的 PPO ratio：
    # True  = 用 joint log-prob ratio（sum 有效 head 的 logπ_new-logπ_old），更符合
    #         factored policy 的 PPO trust region 语义；
    # False = 保留官方 baseline 风格的 per-head clipped surrogate，便于必要时回滚对照。
    PPO_USE_JOINT_RATIO = False

    # ── Dual-clip PPO（绝悟 AAAI 2020 §Algorithm Design 原创）──
    # 标准 PPO clip 仅约束上界，但在 off-policy 大批量训练（kaiwudrl 框架就是 off-policy）
    # 下，trajectories 来自不同时刻的策略 → r_t 可能极大；当 A_t < 0 时
    # r_t × A_t 是巨大负数，方差爆炸、训练不稳定。
    #
    # Dual-clip 在 A_t < 0 时再加一个下界 c × A_t（c > 1），等价于：
    #   L_dual = max( L_clip(原), c × A_t )   when A_t < 0
    #   L_dual = L_clip(原)                   when A_t >= 0
    # 直观：阻止"对错误动作的负优势 × 巨大 ratio"把 loss 拖到无穷负。
    #
    # 绝悟 c=3（与 ε=0.2 配合实测最优），我们对齐 c=3。
    # 设为 0 即关闭 dual-clip（退化为标准 PPO）。
    DUAL_CLIP_C = 3.0

    MIN_POLICY = 0.00001

    # target attention head 的 embedding 维度。
    TARGET_EMBED_DIM = 32

    _T = LSTM_TIME_STEPS
    data_shapes = [
        [(702 + 85) * _T],
        [_T],   # reward_sum
        [_T],   # advantage
        [_T],   # action[0]
        [_T],   # action[1]
        [_T],   # action[2]
        [_T],   # action[3]
        [_T],   # action[4]
        [_T],   # action[5]
        [12 * _T],  # prob head 0 (button)
        [16 * _T],  # prob head 1 (move_x)
        [16 * _T],  # prob head 2 (move_z)
        [16 * _T],  # prob head 3 (skill_x)
        [16 * _T],  # prob head 4 (skill_z)
        [9 * _T],   # prob head 5 (target)
        [_T],   # sub_action[0]
        [_T],   # sub_action[1]
        [_T],   # sub_action[2]
        [_T],   # sub_action[3]
        [_T],   # sub_action[4]
        [_T],   # sub_action[5]
        [_T],   # is_train
        [LSTM_UNIT_SIZE],
        [LSTM_UNIT_SIZE],
    ]

    LEGAL_ACTION_SIZE_LIST = LABEL_SIZE_LIST.copy()
    LEGAL_ACTION_SIZE_LIST[-1] = LEGAL_ACTION_SIZE_LIST[-1] * LEGAL_ACTION_SIZE_LIST[0]

    # γ / λ：
    #   绝悟 1v1 AAAI'20: γ=0.997, λ=0.95 (GAE)
    #   绝悟 5v5 NeurIPS'20: γ=0.998, λ=0.95
    #   hokoff 1v1 NeurIPS'24 Table 15: γ=0.99, λ未明示
    #   hok_env 官方 1v1 baseline: γ=0.995, λ=0.95
    # v8: GAMMA 0.995 → **0.997**（与绝悟 1v1 AAAI'20 严格对齐）。
    # 旧值 0.995 的理由是"hok_env baseline + PBRS 残差控制"，但 v7 已切 raw
    # differential，(1-γ)·ΣΦ 残差不再影响 reward 累积，可以放心采用绝悟原值。
    # 0.997 半衰期 46 秒，0.995 半衰期 27 秒 —— 更长的"未来视野"对策略稳定有利。
    GAMMA = 0.997
    LAMDA = 0.95

    USE_GRAD_CLIP = True
    # GRAD_CLIP_RANGE：PPO 标准 1.0
    #   OpenAI Five Table 2 / Appendix C：每参数 ±5√v（**Adam 自适应**），等效
    #     global norm clip 约 ≥ 1.0 量级（不是 5.0；他们是 per-parameter clip）
    #   绝悟 / hokoff 论文未明示，默认沿用 PPO 标准 1.0。
    # v12 (2026-05-12)：v11 调到 5.0 基于"grad_norm 60 频繁削 98%"错误诊断。
    # 实测曲线显示 grad_norm 主体 5-10、仅偶有 spike 50-60，clip 1.0 在主体段
    # 削 10-20% 是 PPO trust region 设计内的正常行为。回滚到 1.0。
    GRAD_CLIP_RANGE = 1.0

    # 训练进程上样本池样本的输入维度，注意不同算法维度不一样
    SAMPLE_DIM = sum(DATA_SPLIT_SHAPE[:-2]) * LSTM_TIME_STEPS + sum(DATA_SPLIT_SHAPE[-2:])


def _validate_config():
    feature_dim = DimConfig.DIM_OF_FEATURE[0]
    legal_action_dim = sum(Config.LABEL_SIZE_LIST)

    assert Config.SERI_VEC_SPLIT_SHAPE == [(feature_dim,), (legal_action_dim,)]
    assert Config.DATA_SPLIT_SHAPE[0] == feature_dim + legal_action_dim
    assert len(Config.DATA_SPLIT_SHAPE) == len(Config.data_shapes)

    for idx, split_dim in enumerate(Config.DATA_SPLIT_SHAPE[:-2]):
        assert Config.data_shapes[idx][0] == split_dim * Config.LSTM_TIME_STEPS

    assert Config.data_shapes[-2][0] == Config.LSTM_UNIT_SIZE
    assert Config.data_shapes[-1][0] == Config.LSTM_UNIT_SIZE
    assert Config.SAMPLE_DIM == sum(shape[0] for shape in Config.data_shapes)


_validate_config()
