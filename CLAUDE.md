# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 回答语言

所有回答必须使用中文。

## 项目概述

腾讯开悟（Kaiwu）— **王者荣耀1v1强化学习对战环境**（hok1v1）。基于 NeurIPS 2022 论文 "Honor of Kings Arena" 的 MOBA 1v1 RL 竞技平台。

- **框架**: kaiwudrl（开悟分布式强化学习框架），v5.39.10
- **环境**: hok_env v61.1.4
- **胜利条件**: 摧毁敌方防御塔（`sub_type=21`）
- **英雄**: 112（鲁班七号）、133（狄仁傑）
- **动作空间**: 6头离散动作 — `[which_button(12), action_1(16), action_2(16), action_3(16), action_4(16), target(9)]`
- **详细文档**: `开发指南与计划文档.md`

## 重要说明

- **实际工作代码**: `versions/final_version/` — 这是当前最新的、实际使用的代码。所有回答必须基于此目录下的代码内容。
- **参考代码**: `code-hok1v1/` 目录下的代码是**原始参考代码**，不是实际工作代码。不要以它为准。
- **版本演化**: 所有历史版本（v2~v16）的改动和设计决策，均以 `versions/final_version/agent_diy/conf/conf.py` 中的注释为准。这些注释记录了从 v2 到 v16 的完整参数演化路径和每次修改的原因。回答版本相关问题时，严格参照这些注释，不要自行推断。
- **文档**: `版本演化分析.md`、`答辩问答准备.md`、`答辩PPT大纲计划.md` 均为辅助文档，已更新至与 final_version 对齐。

## 参考代码架构

`code-hok1v1/` 中有两套 agent 实现：

| 目录 | 用途 |
|------|------|
| `code-hok1v1/agent_ppo/` | PPO 基线实现（完整可运行，参考用） |
| `code-hok1v1/agent_diy/` | 自定义算法模板（骨架代码，需自行填充） |

两套实现遵循相同的模块结构：`agent.py`、`algorithm/algorithm.py`、`model/model.py`、`conf/conf.py`、`feature/definition.py`、`workflow/train_workflow.py`。

算法到类的映射配置在 `code-hok1v1/conf/algo_conf_hok1v1.toml`。

### 核心数据流

```
env.reset() → agent.reset() → [agent.predict(obs) → env.step(action) → FrameCollector.save_frame()] × N 帧
→ GAE 计算 → SampleData → agent.send_sample_data() → Reverb 样本池 → Learner.learn()
```

### 数据结构（定义在 `agent_ppo/feature/definition.py`）

- **ObsData**: feature 向量 + legal_action + LSTM hidden/cell 状态
- **ActData**: action + d_action + 概率 + d_prob + value + LSTM 状态
- **SampleData**: 扁平化的训练样本张量
- **FrameCollector**: 逐帧收集数据，执行 GAE，将每 16 帧打包为一个 LSTM 训练样本

### 模型架构

```
输入: feature (dim=10) + legal_action (dim=85)
  → MLP [10, 256, 256] + ReLU
  → LSTM (hidden=512, 1 层，需显式管理 hidden/cell 状态)
  → 6 个策略头 (MLP [256, 256, label_size]) + 1 个价值头 (MLP [256, 256, 1])
```

同一个模型用于推理和训练 — `set_eval_mode()` 设置 `lstm_time_steps=1`；`set_train_mode()` 设置 `lstm_time_steps=16`。

### 特征工程

10 维特征向量：3 维英雄特征（is_alive, location_x, location_z）+ 7 维防御塔特征（hp_rate, is_alive, belong_to_main_camp, location_x, location_z, relative_location_x, relative_location_z）。当 agent 为 `PLAYERCAMP_2` 时对 X 坐标进行镜像处理。特征归一化配置在 `.ini` 文件中。

### 关键约束

- **模型文件名必须包含 `model.ckpt-{id}`** — 框架通过文件名解析 checkpoint ID
- **LSTM 状态**: 每 16 帧打包一个训练样本；`LSTM_TIME_STEPS` 在模型、配置、FrameCollector 中必须一致
- **样本维度**: `Config.DATA_SPLIT_SHAPE` 描述每帧样本布局；`Config.data_shapes` 描述完整的 16 帧样本。修改特征后两者必须同步更新
- **Target 动作依赖**: 第 6 个动作头（target）的 legal_action 是条件依赖的 — mask 取决于 which_button（头 0）的选择
- **对手模型**: 使用指定模型 ID 作为对手时，ID 必须在 `kaiwu.json` 的 `model_pool` 中存在
- **`torch.set_num_threads(1)`** 和 `torch.set_num_interop_threads(1)` 在 agent.py 模块级别设置，不要删除
- **`channels_last` 内存格式** — 框架要求的性能优化

## 本地运行

```bash
# 修改 train_test.py 中的 algorithm_name 为 "ppo" 或 "diy"
/d/Python/python.exe code-hok1v1/train_test.py
```

## final_version 关键参数速查

以下参数来自 `versions/final_version/agent_diy/conf/conf.py`，是经过 v2~v16 迭代后的最终值：

### Reward 权重
| 参数 | 值 | 说明 |
|------|-----|------|
| `REWARD_WEIGHT_DICT.tower` | 7 | 推塔 PBRS |
| `REWARD_WEIGHT_DICT.hero_hp` | 1.25 | quartic 势能，满血 5% loss = 0.0625 |
| `REWARD_WEIGHT_DICT.money` | 40.0 | 等价绝悟 0.008 × MAX_MONEY |
| `REWARD_WEIGHT_DICT.exp` | 40.0 | 等价绝悟 0.008 × MAX_EXP |
| `REWARD_WEIGHT_DICT.ep_rate` | 0.8 | 绝悟 1v1 Table 6 字面对齐 |
| `REWARD_WEIGHT_DICT.lane_progress` | 0.0 | 不进 PBRS，走 raw shaping |
| `REWARD_WEIGHT_DICT.damage_to_hero` | 0.0 | 与 hero_hp 99% 重叠，关闭 |

### 稀疏事件
| 参数 | 值 | 说明 |
|------|-----|------|
| `KILL_REWARD` | -0.5 | 反过度追杀税 |
| `ENEMY_DEATH_REWARD` | 1.0 | 敌方离场 = 推塔窗口 |
| `DEATH_PENALTY` | -0.5 | 与击杀净收益严格对称，保证零和 |
| `LAST_HIT_REWARD` | 0.15 | v14 从 0.5→0.1 砍到 0.1 后回调 |
| `TERMINAL_WIN_REWARD` | 3.5 | 破水晶唯一正终局 |
| `TERMINAL_TRUNCATED_PARTIAL` | 1.4 | 超时 partial 裁到 [-1,0] |

### PPO 超参
| 参数 | 值 | 说明 |
|------|-----|------|
| `GAMMA` | 0.997 | 绝悟 AAAI'20 对齐 |
| `LAMDA` | 0.95 | GAE |
| `CLIP_PARAM` | 0.2 | PPO 标准 |
| `DUAL_CLIP_C` | 3.0 | 绝悟原创 dual-clip |
| `INIT_LEARNING_RATE_START` | 1e-4 | Adam 初始 |
| `TARGET_LR` | 2.5e-5 | 线性衰减终点（1/4 初始） |
| `TARGET_STEP` | 10000 | 衰减到 TARGET_LR 的步数 |
| `LR_WARMUP_STEPS` | 10 | OpenAI Five smooth restart |
| `BETA_START` | 0.01 | 熵正则起始 |
| `BETA_END` | 0.003 | 熵正则终点 |
| `BETA_DECAY_STEPS` | 75000 | 余弦衰减步数 |

### 对手混合
| 参数 | 值 | 说明 |
|------|-----|------|
| `ANCHOR_MIX_RATIO` | 0.20 | anchor 对手占比 |
| `COMMON_AI_MIX_RATIO` | 0.10 | common_ai 监控锚点占比 |
| 实际分布 | ~72% sp + ~18% anchor + ~10% cai | common_ai 样本不进 buffer |

### 召唤师技能
- 训练侧：纯狂暴 (80110)，两英雄统一
- 对手侧：狂暴 40% + 治疗 40% + 疾跑 10% + 闪现 10%

### 阵容权重 (train_workflow.py)
- LL (鲁班镜像) : LD : DL : DD (狄仁杰镜像) = 3 : 2 : 3 : 2

### 启动前必须修改
- `versions/final_version/conf/configure_app.toml`: `preload_model = false` → `true`，`preload_model_id = 1000` → `29796`

## Python 环境

- Python 路径: `/d/Python/python.exe` (Python 3.13.7)
- pip 路径: `/d/Python/Scripts/pip.exe`
- 不要使用 WindowsApps 下的 python/python3（那是 MS Store 跳转存根，实际不可用）
