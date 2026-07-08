#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


class GameConfig:
    # Set the weight of each reward item and use it in reward_manager
    # 设置各个回报项的权重，在reward_manager中使用
    REWARD_WEIGHT_DICT = {
        # Main objective: push the enemy tower while preserving our own.
        "tower_hp_point": 8.0,
        "tower_destroy": 2.5,
        # Dense potentials that make tower pressure easier to learn.
        "safe_siege": 1.0,
        "forward": 0.5,
        # Supporting factors. These must not dominate the tower objective.
        "hp_point": 0.25,
        "money": 0.4,
        "exp": 0.25,
        "ep_rate": 0.05,
        # Kills are not an objective; deaths are only punished for ourselves.
        "death": -1.0,
        "kill": 0.0,
        "last_hit": 0.05,
    }
    REMOVE_FORWARD_AFTER = None  # forward is now a clipped potential, not an early-game rule.
    REWARD_ITEM_CLIP = 1.0
    REWARD_SUM_CLIP = 5.0
    TERMINAL_WIN_REWARD = 4.0
    TERMINAL_LOSE_REWARD = -4.0
    TIMEOUT_BASE_PENALTY = -1.0
    TIMEOUT_TOWER_LEAD_SCALE = 1.0
    # Time decay factor, used in reward_manager
    # 时间衰减因子，在reward_manager中使用
    TIME_SCALE_ARG = 8000
    # 跳过衰减的奖励
    REWARD_WITHOUT_TIME_SCALE = {
        "tower_hp_point",
        "tower_destroy",
        "safe_siege",
        "forward",
    }
    # Model save interval configuration, used in workflow
    # 模型保存间隔配置，在workflow中使用
    MODEL_SAVE_INTERVAL = 1800
    # 训练的英雄阵容 (2026年只有2个英雄)
    CAMP_HEROES = [
        [112],  # 鲁班七号
        [133],  # 狄仁杰
    ]

    # 召唤师技能ID列表 (2026新增, 10选1)
    # 与文档 L48-58 严格对齐：
    #   80102 治疗术, 80103 晕眩, 80104 惩击, 80105 干扰, 80107 净化,
    #   80108 终结, 80109 疾跑, 80110 狂暴, 80115 闪现, 80121 弱化
    SUMMONER_SKILL_IDS = [
        80102, 80103, 80104, 80105, 80107,
        80108, 80109, 80110, 80115, 80121,
    ]

    TRAIN_TEST_MAX_FRAMES = 4000

class Args:
    ### Observation Builder 配置 ###
    # 单位通用特征
    RELATIVE_DISTANCE_UNIT_SIZE = 600  # 相对距离单位大小 (向上取整)
    RELATIVE_DISTANCE_MAX_SIZE = 24600  # 相对距离最大大小
    DIM_RELATIVE_DISTANCE = (RELATIVE_DISTANCE_MAX_SIZE // RELATIVE_DISTANCE_UNIT_SIZE + 2) * 2 + 1
    WHOLE_DISTANCE_UNIT_SIZE = 5000  # 全局距离单位大小 (向下取整)
    WHOLE_DISTANCE_MAX_SIZE = int(9e4)  # 全局距离最大大小
    DIM_WHOLE_DISTANCE = (WHOLE_DISTANCE_MAX_SIZE // WHOLE_DISTANCE_UNIT_SIZE) * 2 + 2
    DIM_DISTANCE = DIM_RELATIVE_DISTANCE + DIM_WHOLE_DISTANCE
    HP_UNIT_SIZE = 100  # 生命值单位大小
    HP_MAX_SIZE = 2400  # 生命值最大大小 (向上取整)
    # 26年印记buff (真实训练日志会输出 [BUFF_SCAN]，按日志回填鲁班/狄仁杰 buff_marks)
    # 命名规律：前三位为英雄id，第四位 0~3 表示被动/1/2/3 技能，后两位区分
    #   鲁班七号(112): 11200(被动), 11210(1), 11220(2), 11230(3)
    #   狄仁杰(133):   13300(被动), 13310(1), 13320(2), 13330(3)
    # TODO(2026): 跑真实环境 → 看 [BUFF_SCAN] 日志 → 把真实 id 与最大层数
    # 回填到下方字典，例如 {16900: 3, 16901: 2} 表示出现 16900 印记最高 3 层，16901 最高 2 层。
    # 当前空字典只意味着印记特征段都为 0，不影响训练能跑通但损失这部分信息。
    MARK_ID_LAYERS = {}  # type: ignore[var-annotated]
    DIM_MARK = sum([v + 1 for v in MARK_ID_LAYERS.values()]) + 1  # 所有层数都加上0层, 以及一个未知空位
    DIM_UNIT = int(
        DIM_DISTANCE +
        HP_MAX_SIZE // HP_UNIT_SIZE + 3 +
        DIM_MARK
    )
    # 英雄专属特征
    HERO_CONFIG_ID = [112, 133]  # 映射config id到编号: 0=鲁班七号, 1=狄仁杰
    HERO_BEHAVE = ['State_Dead', 'State_Idle',
    'Direction_Move', 'Normal_Attack', 'State_Revive',
    'UseSkill_1', 'UseSkill_2', 'UseSkill_3']  # 映射behave到编号
    EP_UNIT_SIZE = 30  # 法术单位大小
    EP_MAX_SIZE = 240  # 法术最大大小 (向下取整)
    CD_UNIT_SIZE = 1  # 冷却单位大小
    CD_MAX_SIZE = 10  # 冷却最大大小 (向上取整)
    LEVEL_MAX = 15  # 最大等级
    MONEY_UNIT_SIZE = 20  # 金币获得单位大小
    MONEY_MAX_SIZE = 300  # 金币获得最大大小 (向下取整)
    # 26年 BUFFS：已根据 2026-05-13 真实环境 [BUFF_SCAN] 回填
    #   鲁班七号：112001, 112890
    #   狄仁杰：133001
    # 后续若扫描到新的 unknown id，再按日志继续补入。
    BUFFS = [
        # 通用 buff 候选（需用 26 环境帧实测校正）
        90015,  # 泉水的回复buff
        10000,  # 点回复技能时候产生的buff (1.2s先消失)
        10010,  # 回复技能产生的恢复buff (5.8s)
        11001,  # 加速buff
        11002,  # 减速buff
        11010,  # 净化buff
        # 鲁班七号(112)
        112000, 112001, 112010, 112020, 112040,
        112100, 112200, 112250,
        112890, 112900, 112910, 112920, 112950, 112999,
        # 狄仁杰(133)
        133000, 133001, 133010, 133020, 133040,
        133100, 133200, 133250,
        133900, 133910, 133920, 133950, 133999,
        # 一些可能存在的未知buff占位 (跑通后用 [BUFF_SCAN] 补全)
        911220, 911290, 914110, 914210, 914211, 914250,
    ]
    DIM_BUFF = len(BUFFS) + 1
    # 2026: 召唤师技能 one-hot 维度 (10个可选 + 1个"未知/未匹配")
    DIM_SUMMONER = 10 + 1
    DIM_HERO = (
        DIM_UNIT + 1 + len(HERO_BEHAVE) + 1 +
        EP_MAX_SIZE // EP_UNIT_SIZE + 2 +
        (CD_MAX_SIZE // CD_UNIT_SIZE + 4) * 5 +
        LEVEL_MAX +
        MONEY_MAX_SIZE // MONEY_UNIT_SIZE + 3 +  # 离散化金钱变化, 金钱变化是否在0~20, 总金钱
        1 +  # 是否在草丛
        2 +  # 是否在塔攻击范围内, 是否为塔的攻击目标
        DIM_BUFF +
        DIM_SUMMONER  # 2026新增: 召唤师技能ID one-hot
    )
    # 小兵专属特征
    SOLDIER_MAX_NUM = 4  # 考虑的最大小兵数目
    SOLDIER_BEHAVE = ['State_Dead', 'Attack_Path']  # 映射behave到编号
    SOLDIER_CONFIG_ID = [[6801, 6804], [6800, 6803], [6802, 6805]]  # 近战, 远程, 炮车
    DIM_SOLDIER = (
        DIM_UNIT + len(SOLDIER_BEHAVE) + 1 + len(SOLDIER_CONFIG_ID) +
        2  # 是否在塔的攻击范围内, 是否为塔的攻击目标
    )
    DIM_SOLDIERS = DIM_SOLDIER * SOLDIER_MAX_NUM
    # 河蟹专属特征
    RIVER_CRAB_BEHAVE = ['State_Dead', 'State_Auto', 'State_Revive', 'State_Born']
    DIM_RIVER_CRAB = DIM_UNIT + len(RIVER_CRAB_BEHAVE) + 1
    # 防御塔专属特征
    DIM_ORGAN = DIM_UNIT + 3 + 2  # (3,)攻击目标, (2,)塔后是否有血包, 血包生成剩余时间
    # 全部单位特征
    DIM_ALL_UNITS = (
        DIM_HERO * 2 + DIM_SOLDIERS * 2 +
        DIM_RIVER_CRAB + DIM_ORGAN * 2
    )
    # 子弹特征
    BULLET_MAX_NUM = 10  # 最大子弹数量, 9个英雄子弹, 1个防御塔子弹
    BULLET_SLOT = ['SLOT_SKILL_0', 'SLOT_SKILL_1', 'SLOT_SKILL_2', 'SLOT_SKILL_3', 'SLOT_SKILL_VALID']
    DIM_BULLET = (
        len(BULLET_SLOT) +
        DIM_DISTANCE
    )
    DIM_BULLETS = DIM_BULLET * BULLET_MAX_NUM
    # 与 reward 势能对齐的全局状态特征:
    # enemy_tower_damage, self_tower_hp, lane_progress, safe_siege, hero_hp, frame_progress
    DIM_GLOBAL = 6
    # 全部特征
    DIM_ALL = DIM_ALL_UNITS + DIM_BULLETS + DIM_GLOBAL

# Dimension configuration, used when building the model
# 维度配置，构建模型时使用
class DimConfig:
    # main camp hero
    DIM_OF_HERO_FRD = [Args.DIM_HERO]
    # enemy camp hero
    DIM_OF_HERO_EMY = [Args.DIM_HERO]
    # main camp soldier
    DIM_OF_SOLDIER_1_4 = [Args.DIM_SOLDIER] * 4
    # enemy camp soldier
    DIM_OF_SOLDIER_5_8 = [Args.DIM_SOLDIER] * 4
    # river crab
    DIM_OF_RIVER_CRAB = [Args.DIM_RIVER_CRAB]
    # main camp organ
    DIM_OF_ORGAN_1 = [Args.DIM_ORGAN]
    # enemy camp organ
    DIM_OF_ORGAN_2 = [Args.DIM_ORGAN]
    # bullet
    DIM_OF_BULLET_1_9 = [Args.DIM_BULLET] * 9
    DIM_OF_BULLET_10 = [Args.DIM_BULLET]

# Configuration related to model and algorithms used
# 模型和算法使用的相关配置
class Config:
    NETWORK_NAME = "network"
    LSTM_DROPOUT = 0
    LSTM_TIME_STEPS = 16
    LSTM_UNIT_SIZE = 512
    DIM_PUBLIC = 512  # 将LSTM和旁路MLP的结果合并后执行MLP到512维
    MULTI_HEAD = False  # 2026: 只有2个英雄，默认使用单输出头 PPO

    DATA_SPLIT_SHAPE = [
        Args.DIM_ALL + 85,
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
    SERI_VEC_SPLIT_SHAPE = [(Args.DIM_ALL,), (85,)]
    # 26 PPO 使用更大的自研特征向量，直接沿用官方 1e-3 偏激进；
    # 这里与 agent_diy 当前稳定值对齐，保持常数学习率便于先验证流转。
    INIT_LEARNING_RATE_START = 1e-4
    TARGET_LR = 1e-4
    TARGET_STEP = 5000
    # 保留适度 entropy bonus，避免早期策略过快坍缩到固定 button/target。
    BETA_START = 0.01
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

    CLIP_PARAM = 0.2

    MIN_POLICY = 0.00001

    TARGET_EMBED_DIM = 32

    data_shapes = [
        [(Args.DIM_ALL + 85) * 16],
        [16],
        [16],
        [16],
        [16],
        [16],
        [16],
        [16],
        [16],
        [192],
        [256],
        [256],
        [256],
        [256],
        [144],
        [16],
        [16],
        [16],
        [16],
        [16],
        [16],
        [16],
        [512],
        [512],
    ]

    LEGAL_ACTION_SIZE_LIST = LABEL_SIZE_LIST.copy()
    LEGAL_ACTION_SIZE_LIST[-1] = LEGAL_ACTION_SIZE_LIST[-1] * LEGAL_ACTION_SIZE_LIST[0]

    GAMMA = 0.995
    LAMDA = 0.95

    USE_GRAD_CLIP = True
    GRAD_CLIP_RANGE = 0.5

    # The input dimension of samples on the learner from Reverb varies depending on the algorithm used.
    # learner上reverb样本的输入维度, 注意不同的算法维度不一样
    SAMPLE_DIM = sum(DATA_SPLIT_SHAPE[:-2]) * LSTM_TIME_STEPS + sum(DATA_SPLIT_SHAPE[-2:])
