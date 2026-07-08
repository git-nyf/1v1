# 王者荣耀 1v1 强化学习 AI — 答辩 PPT 大纲计划（v2）

> 6 大板块 | 预计 35-45 页 | 汇报 15 分钟 | 每个技术点标注代码出处

---

## 板块一：问题定义与环境建模（5-6 页，2.5 分钟）

### 页 1 — 封面

- 标题：王者荣耀 1v1 强化学习 AI 设计与实现
- 副标题：基于 PPO 的 702 维特征工程 × Unit-Encoder 架构 × 严格零和奖励体系
- 平台：腾讯开悟 Kaiwu v5.39.10 / hok_env v61.1.4
- 英雄：鲁班七号(112) / 狄仁杰(133)

### 页 2 — 赛题规则

**一页讲清规则**：

- 地图：墨家机关道 1v1，镜像对称
- 胜利条件：摧毁敌方防御塔（`sub_type=21`）→ hp ≤ 0
- 对局时长：约 2 分钟，约 3600 帧（每秒 ~30 帧，1 step ≈ 6 frame ≈ 200ms）
- 终止类型：terminated（塔破，正常结束）/ truncated（超时截断）/ train_test 模式 1000 帧提前终止
- 代码出处：[train_workflow.py](versions/final_version/agent_diy/workflow/train_workflow.py) `_detect_outcome`

**视觉**：地图示意图（双方塔位置、英雄初始位置、中路兵线路径）

### 页 3 — 动作空间

**6 头离散动作，约 700 万种组合，每帧输出一个 6 维向量**：

| 头索引 | 含义 | 维度 | 说明 |
|--------|------|:---:|------|
| 0 | which_button | 12 | 按钮类型（移动/普攻/技能1-4/回城等） |
| 1 | action_1 | 16 | 参数 1（移动方向/技能方向 x） |
| 2 | action_2 | 16 | 参数 2（移动方向/技能方向 z） |
| 3 | action_3 | 16 | 参数 3（技能位置 x） |
| 4 | action_4 | 16 | 参数 4（技能位置 z） |
| 5 | target | 9 | 攻击目标（敌方英雄/4敌兵/4己兵） |

- 第 6 头（target）条件依赖第 1 头（which_button）——legal_action 随 button 选择动态变化
- 空动作（NONE_ACTION）：`[0, 15, 15, 15, 15, 0]`
- 代码出处：[conf.py:497](versions/final_version/agent_diy/conf/conf.py#L497) `LABEL_SIZE_LIST`，[definition.py](versions/final_version/agent_diy/feature/definition.py) `NONE_ACTION`

**视觉**：6 头动作分解示意图 + 合法动作 mask 条件依赖示意

### 页 4 — 核心挑战

| 挑战 | 为什么难 | 本项目的应对 |
|------|---------|------------|
| 稀疏奖励 | 几千帧后才破塔，单帧信号极弱 | 7 dense + 6 sparse + 3 shaping，16 项精细奖励 |
| 超大动作空间 | 700 万组合，合法动作随游戏状态动态变化 | Unit-Encoder + Target Attention 解耦 |
| 零和自博弈 | 双方策略互相追逐，reward 容易退化 | 严格零和设计 + anchor 锚点防退化 |
| 对手多样性 | eval 面对任意技能/英雄组合 | 对手侧 4 技能全覆盖 + 4 阵容轮转 |
| 训练非平稳 | 1v1 自博弈高度非平稳 | Dual-Clip PPO + Beta cosine 退火 + 分层监控 |

### 页 5 — 系统架构与数据流

**KaiwuDRL 分布式 Actor-Learner 架构**：

```
Actor 进程（多个并行）:
  env.reset() → agent.reset() → 循环:
    agent.predict(obs) → 6 维 action → env.step(action) → 新 obs + reward
    → FrameCollector.save_frame() 收集每帧数据
  对局结束 → GAE 计算 → SampleData（16 帧 LSTM 序列打包）
  → agent.send_sample_data() → Reverb 样本池

Learner 进程:
  Reverb 采样（Uniform, 2048 batch）→ agent.learn() → PPO 更新
  → 模型推送到模型池 → Actor 每 1 分钟拉取最新模型
```

- 代码出处：[train_workflow.py:32-80](versions/final_version/agent_diy/workflow/train_workflow.py#L32-L80) `workflow()`，[configure_app.toml](versions/final_version/conf/configure_app.toml) 样本池配置
- Reverb 池容量 8192，Fifo 淘汰，Uniform 采样，SampleToInsertRatio=4

**视觉**：Actor-Learner 数据流图，标注各阶段的样本维度变化

### 页 6 — 项目规模总览

| 维度 | 官方空白模板 | final_version | 增长 |
|------|:----------:|:------------:|:---:|
| agent_diy 核心代码 | ~620 行 | ~6,500 行 | ×10.5 |
| 特征维度 | 10 | 702（英雄209+场景299+元信息14+目标槽180） | ×70 |
| 奖励子项 | 2（tower + forward） | 16（7 dense + 6 sparse + 3 shaping） | ×8 |
| 网络架构 | MLP + LSTM | Unit-Encoder ×4 + LSTM + Target Attention + 6 Head | 重构 |
| 内部迭代 | — | 17+ 轮实验（v2→v18） | — |

---

## 板块二：特征工程（6-7 页，3 分钟）★ 核心板块一

### 页 7 — 特征工程全景：从 10 维到 702 维

**为什么必须扩特征？**

基线 10 维只有英雄存活/坐标 + 塔血率/存活/坐标。AI 不知道技能冷却、不知道小兵位置、不知道经济差——"蒙着眼打"。

**702 维 = 4 大模块**：

```
702 维 = 英雄 209 + 场景 299 + 元信息 14 + 目标槽 180
        ───────   ───────   ────────   ─────────
        己方+敌方  塔+兵+子    reward     Target Attention
        全量信息  弹+水晶     basis+      9 slot × 20 维
                           历史动作      per-unit key
```

- 代码出处：[feature_process/__init__.py:131-137](versions/final_version/agent_diy/feature/feature_process/__init__.py#L131-L137) `process_feature()` 拼接顺序
- 维度常量：[hero_process.py:31-60](versions/final_version/agent_diy/feature/feature_process/hero_process.py) 归一化常量；[organ_process.py:74-96](versions/final_version/agent_diy/feature/feature_process/organ_process.py#L74-L96) 场景维度汇总

**视觉**：702 维拆解树状图（4 个一级分支 → 逐级展开到叶子维度）

### 页 8 — 英雄特征 209 维

**己方英雄 34 维 + 敌方英雄 36 维 + 共同上下文 139 维 = 209 维**：

| 子模块 | 维度 | 内容 |
|--------|:---:|------|
| 基础属性 | 15 | hp_rate, ep_rate, level, money, location×2, forward×2, mov_spd, atk_spd, attack_range, sight_area, kill_income, phy_atk, phy_def, mgc_atk, mgc_def |
| 装备/属性 | 13 | vamp, cd_reduce, crit_rate, crit_effe, armor_hurt, ctrl_reduce, hp_recover, ep_recover, revive_time, total_hurt, total_hurt_to_hero, total_be_hurt_by_hero, kill_cnt, dead_cnt, assist_cnt |
| 技能槽 | 6槽×6维=36 | usable, cd_progress, level, skill_type, slot_type, skill_id |
| Buff 摘要 | 10 | buff 个数 + 印记最大层数 ×2（己+敌） |
| 身份特征 | 2 | hero_id, camp_id |
| 帧事件 | 6 | kill_cnt_delta, dead_cnt_delta, 等等 |
| 战争迷雾缓存 | 若干 | 敌方不可见时保留最后已知位置 + visible flag |

**设计原则**：
- 故意不喂的字段：装备 configId（分类 id 当标量无语义）、助攻计数 assist_cnt（1v1 恒为 0）、hp_alive 与 hp_rate 重复
- 历史上删除过 -112 维"明显有害"特征（conf.py 注释记录）
- 代码出处：[hero_process.py](versions/final_version/agent_diy/feature/feature_process/hero_process.py) `HeroProcess.process_vec_hero()`

**视觉**：英雄特征分组柱状图，标注"己方/敌方/共享"

### 页 9 — 场景特征 299 维

| 子模块 | 维度 | 内容 |
|--------|:---:|------|
| 己方防御塔 | 17 | hp_rate, location×2, rel_x/z, dist, atk, def, atk_spd, range, sight, kill_income, abilities_cc |
| 敌方防御塔 | 17 | 同上（镜像处理） |
| 己方水晶 | 11 | hp_rate, rel_x/z, dist, range, atk, def, kill_income, forward×2 |
| 敌方水晶 | 11 | 同上 |
| 战略特征 | 7 | progress, own_progress, main_dist, enemy_dist, tower_range_norm, hp_diff, under_enemy_tower(0/1) |
| 塔仇恨 | 3 | target_is_me, target_is_my_minion, has_target |
| 兵线聚合 | 12 | 双方兵数量/平均血量/最近兵距离/相对坐标/数量差/血量差/总血量 |
| 敌方小兵槽 | 24×4=96 | 4 个最近敌兵，每兵 24 维（hp/dist/rel/atk/def/mov/atk_spd/ep/forward/range/sight/kill_income/abilities_cc/behav_mode/can_last_hit/targeting_pri/buff_cnt/buff_mark/hurt_sum） |
| 己方小兵槽 | 24×4=96 | 4 个最近己兵，schema 同敌方 |
| 子弹 | 6×2=12 | 最近 2 颗子弹（rel_x/z/dist/is_enemy/slot_type/source_is_enemy_hero） |
| 血包 | 5 | 最近血包（rel_x/z/dist/radius/n_total） |
| 帧死亡事件 | 3 | enemy_hero_died, main_hero_died, enemy_tower_died（0/1） |
| 全局统计 | 9 | gold_diff, exp_diff, level_diff, kill_diff, dead_diff, total_hurt_diff, hurt_to_hero_diff, main_be_hurt, money_raw_diff |

**设计要点**：
- 塔故意不喂 mov_spd/forward/behav_mode/skill（塔不动不转向不开技能，6 维结构性零已剔除）
- 小兵槽按距离排序（非 runtime_id），保证 action.target slot 和 obs slot 指向同一个兵
- 子弹只取最近 2 颗，source_is_enemy_hero 比 source_actor id 强得多
- 代码出处：[organ_process.py:160-194](versions/final_version/agent_diy/feature/feature_process/organ_process.py#L160-L194) `process_vec_organ()`

**视觉**：场景特征分组表，游戏截图标注"这些信息都编码进了特征"

### 页 10 — 元信息 14 维 + 目标槽 180 维

**元信息 14 维**：

| 子模块 | 维度 | 内容 |
|--------|:---:|------|
| reward_basis | 7 | tower, hero_hp, money, exp, ep_rate, lane_progress, damage_to_hero 的当前势能值 |
| game_phase | 1 | frame_no / 20000，归一化到 [0,1] |
| history | 6 | 前 6 帧的 6 头动作 one-hot（帮助 LSTM 更快收敛） |

**目标槽 180 维 = 9 slots × 20 维**：

9 个 target slot 的语义：`[none（占位）, enemy_hero, main_hero, enemy_soldier×4, enemy_tower, monster（占位）]`

每 slot 20 维 key 特征：alive, hp_rate, rel_x, rel_z, dist, in_my_range, phy_atk, phy_def, mgc_atk, mgc_def, attack_range, mov_spd, kill_income, attacking_me, attacking_enemy_hero, can_last_hit, is_hero, is_soldier, is_tower, slot_idx_norm

**为什么 target slot 要单独编码？**
因为第 6 个动作头（target）走 Target Attention，需要每个备选目标的独立 key 向量来做 query-key 匹配。这些 180 维不进 LSTM 上下文，专门给 Attention 用。

- 代码出处：[feature_process/__init__.py:40-102](versions/final_version/agent_diy/feature/feature_process/__init__.py#L40-L102) `_target_unit_vector()`，145-185 `process_target_unit_features()`

**视觉**：9 个 target slot 的网格示意图

### 页 11 — 镜像处理与坐标归一化

**镜像处理的必要性**：

己方在蓝方（PLAYERCAMP_1）和己方在红方（PLAYERCAMP_2）时，地图是镜像的。如果不处理，同一个"向前推塔"行为在蓝方视角是 +x，在红方视角是 -x——网络要学两套。

**方案**：当 `_camp_id(camp) == 2` 时，所有 X 坐标取反（Z 不变）。保证无论哪一方视角，特征空间一致。

- 代码出处：[organ_process.py:161-163](versions/final_version/agent_diy/feature/feature_process/organ_process.py#L161-L163) `transform_camp2_to_camp1`

**归一化策略**：
- 坐标/距离用 max 值线性归一化（MAX_COORD=60000, MAX_DISTANCE=90000）
- 属性值按实测上限留余量（如 MAX_SPEED=6000 覆盖鲁班 4200 + 狄仁杰被动 4716）
- 代码出处：[hero_process.py:31-60](versions/final_version/agent_diy/feature/feature_process/hero_process.py#L31-L60) 全部归一化常量

**视觉**：蓝方/红方镜像对比图 + 归一化公式

### 页 12 — 特征维度演化史

**448 → 624 → 951 → 669 → 545 → 702 的完整路径**：

| 版本 | 维度 | 变化 | 原因 |
|------|:---:|------|------|
| 初始 | 448 | — | 第一版完整特征 |
| 扩展 | 624 | +176 | 加入技能冷却/buff/全局统计 |
| 峰值 | 951 | +327 | 加入全量装备/buff/mark slots |
| 精简1 | 669 | -282 | 删除装备 configId（12 维分类 id）、assist_cnt（1v1 恒 0）等 |
| 精简2 | 545 | -124 | 删技能 slots 10→6（-96 维）、buff slots 10→4（-36 维）、mark slots 5→2（-12 维） |
| 最终 | **702** | +157 | 加入 target_unit 180 维、精简调整 |

**三条删特征原则**：
1. 分类 id 当 float 标量喂没有语义 → 删
2. 字段在 1v1 中恒为 0/常数 → 删
3. 两个字段信息完全重复 → 保留一个

- 代码出处：全部增减记录在 [conf.py:407-416](versions/final_version/agent_diy/conf/conf.py#L407-L416) `DimConfig` 注释

**视觉**：折线图 448→702，标注每次增减的原因标签

---

## 板块三：网络架构（5-6 页，2.5 分钟）★ 核心板块二

### 页 13 — 架构总览：Unit-Encoder + LSTM + Target Attention

**设计理念**：不同类型实体走独立 encoder（结构先验），而非把所有 702 维一锅炖给 MLP。

```
702 维输入 → 按语义拆分为 5 段 → 分别编码 → concat → LSTM → 7 个输出头

Hero Block (209):
  ├─ main_hero_unit (34) → MainHeroEncoder [34,128,128,64] → state(32) + key(32)
  ├─ enemy_hero_unit (36) → EnemyHeroEncoder [36,128,128,64] → state(32) + key(32)
  └─ hero_context (139) ─────────────────────────────────────────────┐
                                                                      │
Organ Block (299):                                                     │
  ├─ turret units (17×2) → TurretEncoder [17,64,64,64] → state(32) → mean/max pool → 64
  ├─ creep units (24×8)  → CreepEncoder [24,64,64,64] → state(32) → mean/max pool → 64
  ├─ target units (20×9) → TargetSlotEncoder [20,64,64,64] → state(32) → mean pool → 32
  │                        └─ key(32×9) 保留 → Target Attention ──────────────┐
  └─ organ_context + strategic + global ... ──────────────────────┐           │
                                                                   │           │
Meta Block (14): reward_basis(7) + game_phase(1) + history(6) ────┤           │
                                                                   ↓           │
                                            game_info_encoder [GAME_INFO_DIM,128,64]
                                                                   ↓           │
concat = state(32×2) + creep_pool(64) + turret_pool(64) + target_pool(32) + game_h(64) = 288
                                                                   ↓
                                            concat_mlp [288, 512] → 512
                                                                   ↓
                                            LSTM(512, hidden=512, 1层, 16 time steps)
                                                                   ↓
                        ┌──────────┬──────────┬──────────┬──────────┼──────────┬──────────┐
                     Head0     Head1     Head2     Head3     Head4    Head5     Value
                     MLP       MLP       MLP       MLP       MLP      Target    MLP
                   [512,256, [512,256, [512,256, [512,256, [512,256, Attention [512,64,1]
                      12]       16]       16]       16]       16]    query@keys
                                                                       =9]
```

- 代码出处：[model.py:74-181](versions/final_version/agent_diy/model/model.py#L74-L181) 完整 `Model.__init__()` + `forward()`
- 每层维度精确到代码行：[model.py:107-131](versions/final_version/agent_diy/model/model.py#L107-L131) encoder 定义；[model.py:138-149](versions/final_version/agent_diy/model/model.py#L138-L149) concat_block_dim 计算；[model.py:151-159](versions/final_version/agent_diy/model/model.py#L151-L159) LSTM 定义

**视觉**：完整的数据流图（从 702 维输入到 7 个输出），标注每层维度

### 页 14 — Unit-Encoder：4 种独立编码器

**为什么不把所有 702 维拼一起？——结构先验（inductive bias）**

| 编码器 | 输入 | MLP 结构 | 输出 | 作用 |
|--------|------|---------|------|------|
| main_hero_unit_encoder | 34 维 | [34,128,128,64] | 64 | 己方英雄编码 |
| enemy_hero_unit_encoder | 36 维 | [36,128,128,64] | 64 | 敌方英雄编码 |
| creep_unit_encoder | 24 维 | [24,64,64,64] | 64 | 兵线单位编码（8 个兵共享权重） |
| turret_unit_encoder | 17 维 | [17,64,64,64] | 64 | 防御塔编码（2 个塔共享权重） |
| target_slot_encoder | 20 维 | [20,64,64,64] | 64 | 目标槽编码（9 个 slot 共享权重） |

每个 encoder 输出 64 维向量，拆分为 state(32) + key(32)：
- **state 半区** → pooling → concat → 进入 LSTM 做时序上下文
- **key 半区**（仅 target slot）→ 保留为 target_keys，给 Target Attention 做匹配

- 代码出处：[model.py:107-131](versions/final_version/agent_diy/model/model.py#L107-L131) 5 个 encoder；[model.py:344-346](versions/final_version/agent_diy/model/model.py#L344-L346) `_split_unit()`

**视觉**：4 种实体的编码流程对比图，强调"同类型实体共享权重"

### 页 15 — Masked Mean/Max Pooling

**问题**：小兵槽和塔槽都有空位（战场上可能不足 4 个兵，塔可能已被摧毁）。空位的全 0 向量不能简单参与平均——会稀释有效信息。

**方案**：Masked Mean + Max Pooling

```python
# Mean Pool: 只对存活单位（mask>0）求平均
weight = mask.unsqueeze(-1)
count = weight.sum(dim=1).clamp_min(1.0)
mean_pool = (unit_state * weight).sum(dim=1) / count

# Max Pool: 空位 mask 掉（填 -1e9），取 max 后用 where 把全空槽归 0
masked_state = unit_state.masked_fill(~weight, -1e9)
max_pool = masked_state.max(dim=1).values
has_any = mask.any(dim=1, keepdim=True)
max_pool = torch.where(has_any, max_pool, torch.zeros_like(max_pool))

# 最终: concat(mean_pool, max_pool) → 64 维
```

- 代码出处：[model.py:348-362](versions/final_version/agent_diy/model/model.py#L348-L362) `_masked_mean_pool()` + `_masked_mean_max_pool()`

**为什么同时用 mean 和 max？**
- mean 捕获"整体水平"（兵线平均血量）
- max 捕获"最突出个体"（最近/最强的那个兵）
- 两者互补，是 set encoder 的标准做法

**视觉**：masked pooling 计算过程示意图

### 页 16 — Target Attention Head（第 6 个头）

**普通 head vs Attention head 的区别**：

前 5 个头：`LSTM_output → MLP [512,256,label_size] → logits`（普通分类头）

第 6 个头（target）：
```
LSTM_output (512) → target_query_mlp → query (32)
target_keys (9 slots × 32) 保持不变
target_logits = target_keys @ query / √32   ← Scaled Dot-Product Attention
```

**为什么 target 头要用 Attention？**

选目标是"匹配"问题——"当前战局需要我打什么"（query）与"9 个候选目标各自是什么"（keys）做匹配。Attention 天然适合做这种检索/匹配。

三个优势：
1. **Permutation Invariant**：目标在 slot 列表中的顺序不影响匹配结果
2. **内容寻址**：通过特征相似度匹配，而非硬编码 slot 位置
3. **可解释性**：attention weights 可以直接看"AI 认为哪个目标最值得打"

- 代码出处：[model.py:174-177](versions/final_version/agent_diy/model/model.py#L174-L177) query/scale 构建；[model.py:231-235](versions/final_version/agent_diy/model/model.py#L231-L235) attention 计算
- TARGET_EMBED_DIM = 32：[conf.py:536](versions/final_version/agent_diy/conf/conf.py#L536)

**视觉**：query-key 点积匹配示意图，9 个 key 分别和 query 算分数

### 页 17 — LSTM 与关键超参数

**LSTM 的作用**：让 AI 有"记忆"。16 步 ≈ 3.2 秒的时序上下文。

| 参数 | 值 | 理由 |
|------|-----|------|
| LSTM_TIME_STEPS | 16 | hok_env 官方 baseline 验证值。试过 32，显存翻倍、样本减半、无性能提升 |
| LSTM_UNIT_SIZE | 512 | 702 维 target attention 从零训练，先不扩到 1024（避免同时放大样本需求和训练时间） |
| concat_block_dim | 288 | 32×2(hero) + 64(creep) + 64(turret) + 32(target) + 64(game) |
| concat_mlp | [288, 512] | 在 LSTM 前做一次压缩，避免 LSTM 输入维度过高 |

**输出头**：

| 头 | 结构 | 输出维度 | 初始化 |
|----|------|:---:|------|
| Head 0-4 | MLP [512, 256, label_size] | 12/16/16/16/16 | output_gain=0.01（初始分布接近均匀） |
| Head 5 (target) | Attention query@keys | 9 | query gain=1.0 |
| Value | MLP [512, 64, 1] | 1 | output_gain=1.0 |

**正交初始化**：所有权重用 `nn.init.orthogonal_` 初始化，隐藏层 gain=√2（配合 ReLU），策略头 gain=0.01（初始 logits≈0，动作分布近似均匀）。

- 代码出处：[model.py:689-706](versions/final_version/agent_diy/model/model.py#L689-L706) `make_fc_layer()`；[model.py:708-732](versions/final_version/agent_diy/model/model.py#L708-L732) `MLP` 类

**视觉**：LSTM 16 步展开示意图 + 7 个输出头并行结构

---

## 板块四：奖励设计（7-8 页，3 分钟）★ 核心板块三

### 页 18 — 奖励设计全景：16 项三层结构

```
Dense 层（每帧 Raw Differential Φ'）         Sparse 事件层（特定帧触发）
┌─────────────────────────────┐    ┌──────────────────────────────┐
│ tower          weight=7     │    │ KILL             -0.5        │
│ hero_hp        weight=1.25  │    │ ENEMY_DEATH      +1.0        │
│ money          weight=40    │    │ DEATH            -0.5        │
│ exp            weight=40    │    │ LAST_HIT         +0.15       │
│ ep_rate        weight=0.8   │    │ TOWER_MILESTONE  6阶(0.12→1.10)│
│ lane_progress  weight=0     │    │ TERMINAL_WIN     +3.5        │
│ damage_to_hero weight=0     │    │ TRUNCATED_PARTIAL 1.4(cut)   │
└─────────────────────────────┘    └──────────────────────────────┘

Shaping 事件层（辅助行为引导）
┌──────────────────────────────────┐
│ LOW_HP_RECOVER  +0.35（残血→回满）│
│ CAKE_EATEN      +0.25（吃血包）   │
│ LANE_RAW_SHAPING（几何前压差分）   │
└──────────────────────────────────┘
```

每帧总奖励：`Dense(最多 5 项同时生效) + Sparse(偶发) + Shaping(偶发)`，经过 SINGLE_CLIP(5.0) / SPARSE_CLIP(2.9) / SUM_CLIP(8.0) 三层裁剪。

- 代码出处：全部权重定义在 [conf.py:199-211](versions/final_version/agent_diy/conf/conf.py#L199-L211) `REWARD_WEIGHT_DICT`

**视觉**：三层奖励的层级示意图，标注叠加关系

### 页 19 — Dense 层：Raw Differential vs PBRS

**为什么不直接用 PBRS（势能奖励塑形）？**

PBRS 公式：`F = γ×Φ(s') - Φ(s)`，理论保证策略不变性。但在 Gamma=0.997、horizon=3000+ 帧下：

```
单步残差 = (γ-1) × Φ × weight = -0.003 × Φ × weight
10,000 帧累积 = -0.003 × 0.5 × weight × 10000 = -15 × weight
```

tower weight=10 时，PBRS 残差约 -150/局——凭空产生的偏置淹没了真实推塔信号。

**v7 切换到 Raw Differential**：`F = Φ'(s) = Φ(s+1) - Φ(s)`，不乘 γ，无累积残差。

- 代码出处：推导记录在 [conf.py:65-73](versions/final_version/agent_diy/conf/conf.py#L65-L73)

**5 项 dense 对齐绝悟 AAAI 2020 Table 6**：

| 项 | weight | 单事件反馈验证 | 与绝悟对比 |
|----|:---:|------|:---:|
| tower | 7 | 整局推塔总反馈 ≈ 10.5 | 绝悟 sparse 10.0，略低让击杀相对更重要 |
| hero_hp | 1.25 | 满血 5% loss = 0.0625，残血 quartic ~3× 自动放大 | 绝悟 linear 0.10（满血段接近） |
| money | 40 | +50 金 = 0.40 | 绝悟 0.008 × 20000 / 4 = 0.40 ✓ |
| exp | 40 | +50 经验 = 0.40 | 绝悟 0.008 × 20000 / 4 = 0.40 ✓ |
| ep_rate | 0.8 | -10% 蓝 = 0.08 | 绝悟 Table 6 字面 0.8 ✓ |

### 页 20 — 稀疏事件层：严格零和设计

**零和原则**：所有事件在双方视角的 reward sum = 0。

```
我方击杀事件: KILL(-0.5) + ENEMY_DEATH(+1.0) = +0.5（我方视角净收益）
对方被击杀:   DEATH(-0.5) = -0.5（对方视角损失）
双方 sum = +0.5 + (-0.5) = 0 ✓ 严格零和
```

**为什么 KILL 是负的（-0.5）？**

击杀的正收益已经通过 dense 层表达了：敌方死亡 → hero_hp 势能 +0.82 + money 势能 +0.50 + exp 势能 +0.30 = +1.62。在 sparse 层给 KILL=-0.5，总净收益约 +1.12。"-0.5 是过度追杀税——告诉 AI：追到塔下杀人但自己差点死了，这不值得。"（绝悟 AAAI 2020 / OpenAI Five 共享设计）

- 代码出处：[conf.py:276-288](versions/final_version/agent_diy/conf/conf.py#L276-L288) KILL/ENEMY_DEATH/DEATH 定义

**6 阶 Tower Milestone**：塔血首次跌破阈值时触发一次 sparse spike。

| 阈值 | 0.90 | 0.75 | 0.60 | 0.40 | 0.20 | **0.00**（破塔） |
|------|:---:|:---:|:---:|:---:|:---:|:---:|
| spike | 0.12 | 0.18 | 0.28 | 0.44 | 0.66 | **1.10** |

等比 ~1.5× 递增，整局累积 2.78 ≈ dense 10.5 的 27%，是离散锚点补充而非主导。

- 代码出处：[conf.py:258-265](versions/final_version/agent_diy/conf/conf.py#L258-L265) `TOWER_MILESTONE_SCHEDULE`

**视觉**：塔血率 1.0→0 的进度条，标注 6 个阈值和 spike 值

### 页 21 — Quartic 势能函数

**定义**：`φ(x) = x + 1 - (1-x)⁴ / 2`，其中 x = hp_rate ∈ [0, 1]。

**为什么不用线性？**

| 区域 | Quartic 斜率 | 线性斜率 | 差异 |
|------|:---:|:---:|------|
| 满血段（x≈1） | 1.0 | 1.0 | 相同，与绝悟对齐 |
| 半血段（x≈0.5） | ~1.5 | 1.0 | 1.5×，额外强化 |
| 残血段（x≈0） | ~3.0 | 1.0 | 3×，"残血必撤/残塔必推"强信号 |

**数学验证**（v10 发现 v8 算错了）：
```
v8 错误: weight=1.5, 5% loss = 0.05 × 1.0(斜率) × 1.5 = 0.075 ≠ 绝悟 0.10（差 25%）
v10 修正: weight=2.0, 5% loss = 0.05 × 1.0 × 2.0 = 0.10 = 绝悟 ✓
后续 v12 降到 1.25: 满血段 5% loss = 0.0625，但残血段 quartic ~3× = 0.1875 仍强
```

- 代码出处：推导在 [conf.py:179-191](versions/final_version/agent_diy/conf/conf.py#L179-L191)；实现在 `reward_process.py` `_hp_potential_quartic()`

**视觉**：quartic vs linear 函数曲线对比图，标注"满血段对齐绝悟，残血段 OpenAI Five 风格强化"

### 页 22 — Shaping 事件层 + 配置开关设计

**LOW_HP_RECOVER（+0.35）**：armed-flag 事件机制

```
hp < 30% → armed = True → hp 回到 > 95% → 触发 +0.35 → armed 复位
死亡/复活帧 → armed 复位，事件取消
```

设计意图：奖励完整"残血撤退→回城补满"事件，让 PPO 通过 γ 折扣自动学撤退。

**CAKE_EATEN（+0.25）**：三重判定防止误触发
1. cake 从场上消失
2. 我方距离消失位置 < 1500
3. 同帧 hp 上涨 > 5%
4. hp_rate < 60% 才触发（满血吃是浪费，不奖励）

**LANE_RAW_SHAPING**：几何前压差分 `Δφ × 7.5`，在塔射程边缘（φ≥0.85）自动饱和停止。

**配置开关设计**：所有 shaping 事件可通过设 weight=0 关闭——方便做消融实验。

- 代码出处：[conf.py:327-355](versions/final_version/agent_diy/conf/conf.py#L327-L355) LOW_HP/CAKE 参数

**视觉**：LOW_HP_RECOVER 的 armed-flag 状态机图 + CAKE_EATEN 三重判定流程图

### 页 23 — 终局信号 + Partial Credit

| 信号 | 值 | 设计意图 |
|------|:---:|------|
| TERMINAL_WIN（破塔赢） | +3.5 | "破水晶"是唯一正终局 |
| TRUNCATED_PARTIAL | 1.4 | 超时 partial 裁到 [-1, 0] |

**关键修正**（v15）：旧版超时 partial 会给劣势方正奖励——教会模型"打不过就拖住"。修正后裁到 [-1, 0]：优势方超时最多得 0（不奖励拖局），劣势方超时得负值（惩罚没推掉塔）。

```
超时 partial = 1.4 × clip(tower_hp_diff, -1, 0)
→ 己方塔血领先 → partial = 0
→ 己方塔血落后 → partial = -1.4（惩罚）
```

- 代码出处：[conf.py:370-374](versions/final_version/agent_diy/conf/conf.py#L370-L374) TERMINAL_WIN + TRUNCATED_PARTIAL

### 页 24 — 三层 Reward Clip 保护

| Clip 层 | 值 | 作用范围 |
|---------|:---:|------|
| SINGLE_REWARD_CLIP | 5.0 | 单帧 dense 输出上限（实质删除单帧 cap） |
| SPARSE_REWARD_CLIP | 2.9 | 单帧 sparse 事件叠加上限 |
| REWARD_SUM_CLIP | 8.0 | 单帧总奖励上限 = DENSE(5.0) + SPARSE(2.9) + shaping(≈0.12) |

**为什么 SINGLE_REWARD_CLIP 从旧的 0.1 提到 5.0？**

旧值 0.1 是 PBRS 时代的"防单帧异常波动"保护。切换到 Raw Differential 后，单帧 Δ 反映 state 真实变化——击杀帧 hp quartic Δ≈0.68 是物理事件，不应该被 cap。绝悟原版无此限制。

- 代码出处：[conf.py:216-229](versions/final_version/agent_diy/conf/conf.py#L216-L229)

**视觉**：三层 clip 的管道示意图

---

## 板块五：训练策略与 PPO 算法（5-6 页，2.5 分钟）

### 页 25 — PPO 算法与 Dual-Clip

**选型理由**：
- 1v1 自博弈高度非平稳 → 必须 on-policy
- DQN/SAC（off-policy）用旧样本在变化的环境中训练 → 发散
- 绝悟 AAAI 2020 + OpenAI Five 在同类问题上选择 PPO

**标准 PPO 损失**：
```
Loss = value_loss + policy_loss + β × entropy_loss

value_loss  = 0.5 × MSE(V(s), reward_sum)
policy_loss = -min(ratio×A, clip(ratio, 1-ε, 1+ε)×A)
entropy     = -Σ p×log(p)   β 从 0.01 cosine 衰减到 0.003
```

**Dual-Clip PPO**（绝悟 AAAI 2020 原创）：

标准 PPO 在 A<0 时不提供下界保护。如果 ratio 极大（旧策略中概率极低的坏动作现在给了高概率），`ratio×A` 是巨大负数 → loss 向 -∞ 爆炸。

```
Dual-Clip 在 A<0 时加: L = max(L_clip, c×A)   c = 3.0
```

直观：最差也只惩罚到 3 倍 advantage，不会无限放大。

在 kaiwudrl 分布式框架下（Actor/Learner 异步，样本可能来自几百步前的策略），ratio 离群风险更大，Dual-Clip 是关键稳定器。

- 代码出处：[model.py:482-501](versions/final_version/agent_diy/model/model.py#L482-L501) Dual-Clip 实现；[conf.py:519-531](versions/final_version/agent_diy/conf/conf.py#L519-L531) `DUAL_CLIP_C=3.0` 配置

**视觉**：ratio-A 平面上标准 PPO vs Dual-Clip 的对比图（surrogate 函数形状差异）

### 页 26 — PPO 训练超参数全表

| 参数 | 值 | 来源/理由 |
|------|-----|------|
| GAMMA | 0.997 | 绝悟 AAAI'20，半衰期 46 秒（vs baseline 0.995 半衰期 27 秒） |
| LAMDA (GAE) | 0.95 | 标准 GAE λ |
| CLIP_PARAM (ε) | 0.2 | PPO 标准 + 绝悟验证 |
| DUAL_CLIP_C | 3.0 | 绝悟 AAAI'20，与 ε=0.2 配合最优 |
| INIT_LR | 1e-4 | Adam，绝悟 1v1/5v5 双论文 |
| TARGET_LR | 2.5e-5 | 线性衰减终点（1/4 初始），预训练 fine-tune 用小 LR 防破坏 |
| TARGET_STEP | 10000 | 衰减到 TARGET_LR 的步数 |
| LR_WARMUP_STEPS | 10 | OpenAI Five §B Smooth Restart |
| BETA_START | 0.01 | 熵正则起始（比 baseline 0.025 更少压制 policy gradient） |
| BETA_END | 0.003 | 熵正则终点（保留"探索地板"，防自博弈非传递博弈局部最优） |
| BETA_DECAY_STEPS | 75000 | cosine 衰减，~7.5 天 |
| GRAD_CLIP_RANGE | 1.0 | PPO 标准（v12 从 5.0 回滚） |
| PPO_INNER_EPOCHS | 1 | 贴近 on-policy 假设 |
| MINIBATCH_NUM | 1 | 同上 |
| PPO_USE_JOINT_RATIO | False | 使用 per-head clipped surrogate |
| MIN_POLICY | 1e-5 | 最小概率防除零 |

- 代码出处：[conf.py:422-589](versions/final_version/agent_diy/conf/conf.py#L422-L589) 完整 Config 类

**视觉**：参数表分三列：参数名 | 值 | 设计理由

### 页 27 — 对手混合策略

| 对手类型 | 比例 | 样本进 buffer | 加载方式 | 目的 |
|---------|:---:|:---:|------|------|
| selfplay | ~72% | ✓ | 双方加载最新模型 | 主训练通道 |
| anchor（预训练） | ~18% | ✓ | 对方加载固定预训练模型 | 防退化——负 advantage 拉回策略空间 |
| common_ai | ~10% | ✗ | 对方不加载模型 | 纯监控锚点——"绝对实力没崩"验证 |

**为什么 anchor 样本进 buffer，common_ai 不进？**

- anchor = 先前的 selfplay checkpoint → trajectory 分布和当前策略接近 → 混入后分布变化平滑，信号有用
- common_ai = 规则 AI → 行为模式完全不同于神经网络策略 → 分布差异大 → 混入会污染梯度（实测观测到震荡）

**anchor 防退化原理**：anchor 是固定的强模型（会推塔）。当 latest 模型用"混日子"策略面对 anchor 时，anchor 主动推塔 → latest 被大量负 advantage 信号惩罚 → 策略被拉回"会推塔"的方向。anchor 不更新（固定），避免它也跟着退化。

- 代码出处：[conf.py:377-398](versions/final_version/agent_diy/conf/conf.py#L377-L398) `ANCHOR_MIX_RATIO=0.20` + `COMMON_AI_MIX_RATIO=0.10`

**视觉**：三个对手的饼图 + "锚点防退化"示意图

### 页 28 — 阵容轮转与召唤师技能

**4 种阵容加权**：

```
LL (鲁班镜像): LD (鲁班vs狄仁杰): DL (狄仁杰vs鲁班): DD (狄仁杰镜像)
   = 3      :      2        :      3        :       2
```

镜像局权重略高→各自稳定自我对抗锚点；交叉局均衡分布。

**历史 bug**：旧代码直接把 (我方, 对方) 语义序当物理序（蓝, 红）传，被 `auto_switch_monitor_side` 翻转后 DL 实际只占 35% 而非 60%。通过 per-lineup 监控发现 games 数量不对，修复为语义序→物理序映射。

- 代码出处：[train_workflow.py:44-55](versions/final_version/agent_diy/workflow/train_workflow.py#L44-L55) 阵容加权 + bug 注释

**召唤师技能**：

| 位置 | 配置 | 理由 |
|------|------|------|
| 训练侧 | 狂暴 100% | ADC 站撸吸血 T0，train/test 零 gap |
| 对手侧 | 狂暴 40% + 治疗 40% + 疾跑 10% + 闪现 10% | 保留多样性，维持泛化性 |
| 推理时 mask | 条件触发 | 狂暴需敌人在范围×1.5，治疗需 hp<80%，闪现需 hp<50% |

- 代码出处：[agent.py:55-79](versions/final_version/agent_diy/agent.py#L55-L79) 技能权重定义

**视觉**：阵容 2×2 矩阵 + 技能饼图

### 页 29 — Reverb 样本池与训练流程

**样本池参数**：

| 参数 | 值 | 说明 |
|------|:---:|------|
| replay_buffer_capacity | 8192 | 池子容量 |
| preload_ratio | 0.5 | 池子 50% 满即开始训练 |
| reverb_remover | Fifo | 先入先出淘汰 |
| reverb_sampler | Uniform | 随机均匀采样 |
| reverb_rate_limiter | SampleToInsertRatio | 采样/插入比例控制 |
| reverb_samples_per_insert | 4 | 每条样本最多被采样 4 次 |
| train_batch_size | 2048 | 每次训练捞 2048 条 |
| model_file_sync_per_minutes | 1 | Actor 每 1 分钟拉取最新模型 |

**8192 ÷ 2048 = 4**：池子里存 4 轮 batch 的量，每条样本平均被学 4 次就淘汰。符合 PPO on-policy 假
设的安全上限。

- 代码出处：[configure_app.toml:3-44](versions/final_version/conf/configure_app.toml#L3-L44)

**视觉**：Reverb 池循环示意图（Actor 写入 → Learner 采样 → 淘汰旧样本）

---

## 板块六：实验迭代与工程体系（7-8 页，2.5 分钟）

### 页 30 — 17+ 轮迭代全景图

```
v2-v8:   PBRS → Raw Differential 切换
         关键转折: v7 彻底告别 PBRS 累积残差
v9-v10:  网络扩容（LSTM 512→1024→512）+ Quartic 数学修正
         关键转折: v10 发现 v8 的 quartic weight 算错 25%
v11:     ❌ 错误诊断驱动一次改 8 项 → 全面撤回
         关键转折: 方法论从"凭直觉调参"转向"数据驱动"
v12-v14: 数据驱动三轮精确校准
         关键转折: v14 发现补刀占 67% 正反馈，推塔只占 26%
v15-v16: 危险实验教训 + 零和修复
         v15a TRUNCATED_BASE_PENALTY=-3.0 → entropy 崩到 12 → 撤回
v17-v18: 监控系统分层构建
         lineup bug 发现和修复
```

- 代码出处：完整版本注释在 [conf.py:13-193](versions/final_version/agent_diy/conf/conf.py#L13-L193)

**视觉**：时间线图，成功标记绿色、失败标记红色，标注关键转折点

### 页 31 — 实验一：Quartic 数学修正（v10）

**问题**：v8 用 quartic 势能时 weight 推导错误。

```
v8 错误推导：满血 5% loss = 0.05 × 1.5 = 0.075 ≠ 绝悟 0.10（差 25%）
v10 修正：   weight = 2.0 → 5% loss = 0.10 = 绝悟 ✓
```

**5 项对齐验证**（v10 修正后→绝悟 Table 6）：

| 指标 | v10 值 | 绝悟值 | 对照 |
|------|:---:|:---:|:---:|
| hp 5% loss（满血段） | 0.10 | 0.10 | ✓ |
| tower 整局推塔总反馈 | 10.0 | 10.0 | ✓ |
| money +50 | 0.40 | 0.40 | ✓ |
| exp +50 | 0.40 | 0.40 | ✓ |
| ep -10% | 0.08 | 0.08 | ✓ |

**教训**：直觉推导需要数学验证。quartic φ(x)=x+1-(1-x)⁴/2 满血斜率=1.0 这个事实是精确对齐的关键。

### 页 32 — 实验二：方法论转折（v11 失败）

**v11 在错误诊断下一次性改 8 项参数**。读完真实 21h 训练曲线后，4 个诊断假设全错：

| 假设 | 实际 |
|------|------|
| "policy_entropy 1.2 = 策略塌缩" | entropy 从训练 step 0 就是 1.2 横盘，是 action mask 的自然平衡，不是衰减 |
| "grad_norm 60 频繁削 98%" | 主体 5-10，仅偶有 spike 50-60 |
| "MILESTONE 对齐 OpenAI Five" | OpenAI Five footnote 是内部拆分（building 2/3 连续 + 1/3 离散 lump sum = 同一个 tower reward 的内部分配方式），不是额外加 |
| "TERMINAL_WIN 5.0 对齐 OpenAI Five" | OpenAI Five 有 game-time-weighting 0.6^(T/10min)，dense 末期衰减到 13%。我们没有 time weighting，dense 1:1 累积 ~30/局 → 5.0 占比过高 |

**教训**：
1. 每次只改 1-2 个参数，读完曲线再判断下一个
2. 论文数值不能脱离上下文盲目套用
3. 真实数据比直觉可靠——从 v12 开始每轮都先读曲线再决策

### 页 33 — 实验三：last_hit 三刀砍回正轨（v12→v14）

**v12 读 21h 训练曲线发现**：

```
每局 reward 子项累积（monitor 21h 稳定值）：
  last_hit（补刀小兵）   +20/局  (67%)  ⭐⭐⭐ 绝对主导
  tower（推塔 dense）    +0.5/局         agent 只推了 7.5% 塔血
```

67% 的正反馈来自补刀。SOTA 实证比例（OpenAI Five: 补刀 15%，绝悟: 补刀 25%）完全不一样。

**三刀砍价过程**：

| 轮次 | last_hit weight | 累积/局 | 占正反馈 | 动作 |
|------|:---:|:---:|:---:|------|
| v11 | 0.5 | +20 | 67% | 诊断发现 |
| v12 | 0.2 | +8 | 59% | 砍到绝悟 NeurIPS 5v5 值 |
| v14 | **0.1** | +4 | **~35%** | 实测仍占 59%，再砍半 |

**v14 同步提升 TERMINAL_WIN 2.5→3.5**：拉高破塔奖励，强化"推塔是终点"信号。

**预期新比例**：推塔总反馈 44% / 补刀 35% / 其他 21%，与 SOTA 实证一致。

- 代码出处：[conf.py:302](versions/final_version/agent_diy/conf/conf.py#L302) `LAST_HIT_REWARD=0.15`（最终回调值，见下页）

### 页 34 — 实验四：惩罚失效 + v16 零和修复

**v15a TRUNCATED_BASE_PENALTY = -3.0 失败**：

- 意图：惩罚超时局，鼓励速推
- 实际：AI 推算出 EV ——"破塔很难，不如拖到超时保本"→ 策略坍缩，entropy 直接崩到 12
- 立即撤回，删除 BASE_PENALTY，TERMINAL_WIN 回 3.5

**v15 partial 方向 bug 修正**：旧版超时 partial 会给劣势方正奖励 → 教会"打不过就拖住"。改为裁到 [-1, 0]。

**v16 SAFE_SIEGE_BONUS 零和修复**：
- SAFE_SIEGE_BONUS > 0 时推敌塔放大、被推己塔不等量放大 → 破坏严格零和
- _tower_delta 输出与 reward_basis["tower"] 不同构 → critic 对齐断裂
- MINION_DAMAGE_PENALTY 关闭（与 hero_hp 双重计费）

### 页 35 — 6 层监控体系

```
L0: Learner 训练指标
    policy_loss / value_loss / explained_var / clip_frac / approx_kl / entropy
    
L1: 对局结果
    win_rate / true_win_rate（只算破塔）/ timeout_rate / avg_tower_hp_remaining
    
L2: Reward 子项（每局累积）
    tower / hero_hp / last_hit / kill / death / terminal / lane_progress / cake / low_hp
    
L3: 按召唤师技能统计
    狂暴 / 治疗 / 疾跑 / 闪现 各自的 win_rate
    
L4: 按阵容统计
    LL / LD / DL / DD 各自的 win_rate
    
L5: 按阵容×对手类型统计
    LL_sp / LL_cai / LL_anchor / LD_sp / LD_cai / LD_anchor / ...
    
L6: 按英雄汇总
    D（狄仁杰）vs sp/cai/anchor/eval / L（鲁班）vs sp/cai/anchor/eval
```

**诊断逻辑示例**：
```
DL_sp 和 DL_cai 同步震 → 算法/reward 问题（不是对手分布）
只 sp 震、cai 稳       → 自博弈过拟合/对手分布变化
只 cai 震              → 灾难性遗忘（忘掉了怎么打 common_ai）
```

- 代码出处：[train_workflow.py](versions/final_version/agent_diy/workflow/train_workflow.py) 监控上报逻辑

**视觉**：6 层金字塔图，每层标注"诊断什么"

### 页 36 — 关键诊断指标速查

| 指标 | 健康范围 | 警戒信号 |
|------|:---:|------|
| explained_var | 0.3-0.9 | < 0（V(s) 比猜均值还差）或持续下降 |
| clip_frac | 0.01-0.1 | > 0.3 持续（trust region 约束失效） |
| approx_kl | 0.001-0.01 | > 0.05（更新过冲）或 < 0.0001（策略没在学） |
| policy_entropy | 1.0-1.5 | < 0.5（策略坍缩）或 > 3.0（随机游走） |
| ratio_mean | 0.9-1.1 | 远离 1.0（策略偏移过大） |
| value_mean | 与 return_mean 接近 | 系统性偏离（value head 漂移） |

**explained_var 为什么是最重要的指标？**

```
explained_var = 1 - Var(reward - V(s)) / Var(reward)
```

V(s) 是整个 PPO 训练链路的地基。V(s) 用来算 advantage → advantage 驱动 policy update → policy 决定动作。如果 V(s) 已经不准了（explained_var < 0），advantage 方向就是错的——policy 被错误梯度更新，整个训练发散。

- 代码出处：[model.py:583-678](versions/final_version/agent_diy/model/model.py#L583-L678) `_build_diagnostics()` 全部诊断指标计算

### 页 37 — 与基线对比总结

| 维度 | 官方 PPO 基线 | final_version | 提升 |
|------|-------------|-------------|------|
| 特征维度 | 10（3 英雄 + 7 塔） | 702（英雄209+场景299+元信息14+目标槽180） | ×70 |
| 奖励子项 | 2（tower_hp_point + forward） | 16（7 dense + 6 sparse + 3 shaping） | ×8 |
| 网络架构 | MLP [10,256,256] + LSTM | Unit-Encoder×4 + LSTM + Target Attention + 6 Head | 重构 |
| 训练策略 | 纯 selfplay | selfplay(72%) + anchor(18%) + common_ai(10%) | 防退化 |
| 监控体系 | 基本 episode 计数 | 6 层分层监控（L0→L6） | — |
| 文献对齐 | 无 | 绝悟 AAAI'20/NeurIPS'20 + OpenAI Five + HOKOFF | — |
| 内部迭代 | 0 | 17+ 轮（v2→v18），完整决策日志 | — |

---

## 附录：答辩策略建议

### 时间分配
```
2.5 min → 板块一：问题定义（页1-6）
3.0 min → 板块二：特征工程（页7-12）★
2.5 min → 板块三：网络架构（页13-17）★
3.0 min → 板块四：奖励设计（页18-24）★
2.5 min → 板块五：训练策略（页25-29）
2.5 min → 板块六：实验工程（页30-37）
────────────────────────────
~16 min 总时长（预留切换时间）
```

### 每页 PPT 原则
- 一页一个观点
- 表格 > 段落，图 > 表
- 每个数值标注来源（论文编号 / 代码位置）
- 失败用红色，成功用绿色
- 代码出处用页脚小字标注

### 关键叙事线
1. **从问题出发**：10 维特征 + 2 项奖励 → AI "蒙着眼、没方向"
2. **三大核心技术**：特征工程（看的全）→ 网络架构（理得清）→ 奖励设计（方向对）
3. **数据驱动迭代**：v11 失败教训 → v12-v14 三刀砍回正轨 → 方法论闭环
4. **工程严谨性**：17+ 轮决策日志 + 6 层监控 + 严格零和 + 文献对齐
