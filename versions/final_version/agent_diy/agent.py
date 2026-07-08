#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


import torch
import os

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

from agent_diy.model.model import Model
from agent_diy.feature.definition import *
import numpy as np
try:
    # 分布式训练必须继承 kaiwudrl.interface.agent.BaseAgent，框架会在这里接入
    # send_sample_data / predict 统计 / learner 通信。none_agent 只适合纯本地调试，
    # 用在平台分布式会导致 sample_receive_cnt/train_global_step 一直为 0。
    from kaiwudrl.interface.agent import BaseAgent
except (ModuleNotFoundError, ImportError):
    try:
        from kaiwudrl.interface.none_agent import BaseAgent
    except (ModuleNotFoundError, ImportError):
        class BaseAgent:  # type: ignore[no-redef]
            def __init__(self, *args, **kwargs):
                pass

from agent_diy.conf.conf import Config
from agent_diy.feature.reward_process import GameRewardManager
from torch.optim.lr_scheduler import LambdaLR
from agent_diy.algorithm.algorithm import Algorithm
from agent_diy.feature.feature_process import FeatureProcess


# ── 召唤师技能 ID 映射（全部 10 种，仅做名称查询）──
SUMMONER_SKILL_MAP = {
    80102: "治疗",
    80109: "疾跑",
    80104: "惩击",
    80108: "终结",
    80110: "狂暴",
    80105: "干扰",
    80103: "晕眩",
    80107: "净化",
    80121: "弱化",
    80115: "闪现",
}
# ── 训练侧 & 推理侧技能池：只带狂暴 ──
# 1v1 ADC 站撸吸血流派 T0：狂暴加双吸，训练/推理零 gap。
TRAINING_SKILL_WEIGHTS_BY_HERO = {
    133: {80110: 1},  # 狄仁杰 → 狂暴
    112: {80110: 1},  # 鲁班   → 狂暴
}
# 兜底
TRAINING_SKILL_WEIGHTS = {80110: 1}
# ── 对手侧技能池：狂暴/治疗五五开，保留泛化性 ──
_OPPONENT_ALL_TEN = {
    80110: 0.40,  # 狂暴
    80102: 0.40,  # 治疗
    80109: 0.10,  # 疾跑
    80115: 0.10,  # 闪现
    80108: 0.0,   # 终结
    80105: 0.0,   # 干扰
    80103: 0.0,   # 晕眩
    80107: 0.0,   # 净化
    80121: 0.0,   # 弱化
    80104: 0.0,   # 惩击
}
OPPONENT_SKILL_WEIGHTS_BY_HERO = {
    112: dict(_OPPONENT_ALL_TEN),  # 鲁班（作为对手）
    133: dict(_OPPONENT_ALL_TEN),  # 狄仁杰（作为对手）
}
OPPONENT_SKILL_WEIGHTS = dict(_OPPONENT_ALL_TEN)
DEFAULT_SUMMONER_SKILL_ID = 80110  # 狂暴


def _best_available_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _resolve_device(device):
    if device is None:
        return _best_available_device()

    requested = torch.device(device)
    if requested.type == "cuda":
        index = requested.index if requested.index is not None else 0
        if torch.cuda.is_available() and index < torch.cuda.device_count():
            return requested
        return _best_available_device()
    if requested.type == "mps":
        index = requested.index if requested.index is not None else 0
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() and index == 0:
            return requested
        return _best_available_device()
    return requested


class Agent(BaseAgent):
    def __init__(self, agent_type="player", device=None, logger=None, monitor=None):
        self.cur_model_name = ""
        resolved_device = _resolve_device(device)
        self.device = resolved_device
        # 创建模型, 将模型转换为通道后内存格式，以获得更好的性能。
        self.model = Model().to(self.device)
        self.model = self.model.to(memory_format=torch.channels_last)

        # 配置信息
        self.lstm_unit_size = Config.LSTM_UNIT_SIZE
        self.lstm_hidden = np.zeros([self.lstm_unit_size])
        self.lstm_cell = np.zeros([self.lstm_unit_size])
        self.label_size_list = Config.LABEL_SIZE_LIST
        self.legal_action_size = Config.LEGAL_ACTION_SIZE_LIST
        self.seri_vec_split_shape = Config.SERI_VEC_SPLIT_SHAPE

        # 环境信息
        self.hero_camp = 0
        self.player_id = 0
        self.last_action = NONE_ACTION

        # 学习信息
        self.train_step = 0
        self.learn_step = 0
        self.lr = Config.INIT_LEARNING_RATE_START
        # Adam epsilon = 1e-5 是 OpenAI baselines / 37-detail 的 PPO 标配
        # （PyTorch 默认 1e-8 在 PPO 上经验上偏小，Engstrom et al. 2020 确认要匹配）。
        self.optimizer = torch.optim.Adam(
            params=self.model.parameters(), lr=self.lr, betas=(0.9, 0.999), eps=1e-5
        )
        self.target_lr = Config.TARGET_LR
        self.target_step = Config.TARGET_STEP
        self.scheduler = LambdaLR(self.optimizer, lr_lambda=self.lr_lambda)

        # 工具
        self.reward_manager = None
        self.logger = logger
        self.monitor = monitor
        if device is not None and torch.device(device) != self.device and self.logger:
            self.logger.warning(f"requested device {device} is unavailable, fallback to {self.device}")

        # v14：每局 init_config 选的召唤师技能（int skill_id），供 train_workflow
        # 按技能统计胜率。1v1 单英雄场景；None = 还没选过。
        self.selected_skill_id = None

        self.algorithm = Algorithm(self.model, self.optimizer, self.scheduler, self.device, self.logger, self.monitor)

        super().__init__(agent_type, device, logger, monitor)
        self.device = resolved_device

    def lr_lambda(self, step):
        """学习率调度：warmup（前 LR_WARMUP_STEPS 步 lr=0）+ 线性退火到 target_lr。

        v11 新增 warmup：续训 ckpt + 改超参属于 OpenAI Five "等效 surgery"，按论文
        §B "Smooth Training Restart" 用 lr=0 让 Adam 一阶/二阶矩重新适应新 BETA /
        grad_clip / terminal_reward 组合后的梯度分布，避免第一波 update 过冲。
        """
        warmup_steps = int(getattr(Config, "LR_WARMUP_STEPS", 0))
        if warmup_steps > 0 and step < warmup_steps:
            return 0.0
        if step > self.target_step:
            return self.target_lr / self.lr
        else:
            return 1.0 - ((1.0 - self.target_lr / self.lr) * step / self.target_step)

    def init_config(self, config_data):
        """根据双方英雄阵容，为己方每个英雄选择召唤师技能。

        训练侧 / 推理侧（is_training_side=True 或未指定，即推理也走同一分布）：
          从 TRAINING_SKILL_WEIGHTS_BY_HERO 按英雄 sample，当前 治疗/狂暴 50/50。
        对手侧 (is_training_side=False)：
          从 OPPONENT_SKILL_WEIGHTS_BY_HERO 按英雄选；多样性让训练策略更鲁棒。
        找不到英雄专属池时回退到通用池。

        推理 = 训练分布（不再固定单技能），保证零 train/test gap，
        模型容量同时学治疗反打和狂暴站撸两种场景。
        """
        import random

        is_training_side = True
        hero_id = 0
        if isinstance(config_data, dict):
            is_training_side = config_data.get("is_training_side", True)
            hero_id = config_data.get("hero_id", 0)

        # 按英雄选池
        if is_training_side:
            pool = TRAINING_SKILL_WEIGHTS_BY_HERO.get(hero_id, TRAINING_SKILL_WEIGHTS)
        else:
            pool = OPPONENT_SKILL_WEIGHTS_BY_HERO.get(hero_id, OPPONENT_SKILL_WEIGHTS)

        skill_ids = list(pool.keys())
        weights = list(pool.values())
        skill_id = int(random.choices(skill_ids, weights=weights, k=1)[0])
        self.selected_skill_id = skill_id

        hero_ids = []
        if isinstance(config_data, dict):
            hero_ids = list(config_data.get("my_heroes") or [])
            if not hero_ids:
                lineups = config_data.get("lineups") or []
                if isinstance(lineups, list):
                    for entry in lineups:
                        hid = entry.get("hero_id") if isinstance(entry, dict) else None
                        if hid is not None:
                            hero_ids.append(int(hid))
        elif isinstance(config_data, list):
            for entry in config_data:
                hid = entry.get("hero_id") if isinstance(entry, dict) else None
                if hid is not None:
                    hero_ids.append(int(hid))

        if not hero_ids:
            return skill_id
        return {int(hero_id): skill_id for hero_id in hero_ids}

    def reset(self, observation):
        # 重置函数，每局开始时调用
        self.hero_camp = observation.get("player_camp", observation.get("camp"))
        self.player_id = observation["player_id"]
        if self.hero_camp is None:
            frame_state = observation.get("frame_state", {}) or {}
            for hero in frame_state.get("hero_states", []) or []:
                if hero.get("runtime_id") == self.player_id:
                    self.hero_camp = hero.get("camp")
                    break
        self.lstm_hidden = np.zeros([self.lstm_unit_size])
        self.lstm_cell = np.zeros([self.lstm_unit_size])
        self.last_action = NONE_ACTION
        self.reward_manager = GameRewardManager(self.player_id)
        self.feature_processes = FeatureProcess(self.hero_camp)

    def _model_inference(self, list_obs_data):
        # 使用网络进行推理
        feature = [obs_data.feature for obs_data in list_obs_data]
        legal_action = [obs_data.legal_action for obs_data in list_obs_data]
        lstm_cell = [obs_data.lstm_cell for obs_data in list_obs_data]
        lstm_hidden = [obs_data.lstm_hidden for obs_data in list_obs_data]

        input_list = [np.array(feature), np.array(lstm_cell), np.array(lstm_hidden)]
        torch_inputs = [torch.from_numpy(nparr).to(self.device, dtype=torch.float32) for nparr in input_list]
        for i, data in enumerate(torch_inputs):
            data = data.reshape(-1)
            torch_inputs[i] = data.float()

        feature, lstm_cell, lstm_hidden = torch_inputs
        feature_vec = feature.reshape(-1, self.seri_vec_split_shape[0][0])
        lstm_hidden_state = lstm_hidden.reshape(-1, self.lstm_unit_size)
        lstm_cell_state = lstm_cell.reshape(-1, self.lstm_unit_size)

        format_inputs = [feature_vec, lstm_hidden_state, lstm_cell_state]

        self.model.set_eval_mode()
        with torch.no_grad():
            output_list = self.model(format_inputs, inference=True)

        np_output = []
        for output in output_list:
            np_output.append(output.detach().cpu().numpy())

        logits, value, _lstm_cell, _lstm_hidden = np_output[:4]

        _lstm_cell = _lstm_cell.squeeze(axis=0)
        _lstm_hidden = _lstm_hidden.squeeze(axis=0)

        list_act_data = list()
        for i in range(len(legal_action)):
            prob, d_prob, action, d_action = self._sample_masked_action(logits[i], legal_action[i])
            list_act_data.append(
                ActData(
                    action=action,
                    d_action=d_action,
                    prob=prob,
                    d_prob=d_prob,
                    value=value,
                    lstm_cell=_lstm_cell[i],
                    lstm_hidden=_lstm_hidden[i],
                )
            )
        return list_act_data

    def predict(self, observation):
        # 预测函数，通常在训练时调用，返回随机采样动作
        obs_data = self.observation_process(observation)
        act_data = self._model_inference([obs_data])[0]
        action = self.action_process(observation, act_data, True)
        self.update_status(obs_data, act_data, last_action=action)
        return action

    def exploit(self, observation):
        # 利用函数，在评估时调用，返回最大概率动作
        obs_data = self.observation_process(observation)
        act_data = self._model_inference([obs_data])[0]
        d_action = self.action_process(observation, act_data, False)
        self.update_status(obs_data, act_data, last_action=d_action)
        return d_action

    def observation_process(self, observation):
        feature = self.feature_processes.process_feature(observation)
        feature = feature + self._history_feature()
        assert len(feature) == self.seri_vec_split_shape[0][0], (
            f"feature length mismatch: {len(feature)}/{self.seri_vec_split_shape[0][0]}"
        )
        legal_action = observation["legal_action"]
        # ── 召唤师技能 legal mask：宽松模式 ──
        # 只 mask 掉"完全不合理"的使用（如满血用治疗），其余放行。
        legal_action = self._apply_summoner_skill_mask(legal_action, observation)
        return ObsData(
            feature=feature, legal_action=legal_action, lstm_cell=self.lstm_cell, lstm_hidden=self.lstm_hidden
        )

    # ── 召唤师技能 Legal Mask ──
    # button=8 对应召唤师技能。根据当前选的技能 ID 和场景条件决定是否 mask。
    # 规则：
    #   狂暴(80110)：敌方英雄在视野内（hero_states 里有敌方英雄）
    #   疾跑(80109)：无限制（随时可用）
    #   治疗(80102)：己方血量 < 70%
    #   闪现(80115)：己方血量 < 40% 或 敌方英雄距离 < 3000
    #   其他技能：不额外限制（保持环境原始 legal）
    SUMMONER_BUTTON_INDEX = 8

    def _apply_summoner_skill_mask(self, legal_action, observation):
        """对召唤师技能 button 施加场景条件 mask。"""
        import numpy as np
        la = np.asarray(legal_action, dtype=np.float32).reshape(-1)
        # 如果环境已经 mask 掉了（CD 没好），不需要额外处理
        if la.size <= self.SUMMONER_BUTTON_INDEX:
            return la
        if la[self.SUMMONER_BUTTON_INDEX] < 0.5:
            return la  # 环境说不能用，直接返回

        # 获取场景信息
        skill_id = getattr(self, "selected_skill_id", None)
        if skill_id is None:
            return la  # 没选技能，不限制

        frame_state = observation.get("frame_state", {}) or {}
        hero_states = frame_state.get("hero_states", []) or []

        my_hero = None
        enemy_hero = None
        for hero in hero_states:
            if hero.get("runtime_id") == self.player_id:
                my_hero = hero
            else:
                # 非己方英雄即为敌方（1v1 只有两个英雄）
                enemy_hero = hero

        # ── 调试：分阶段打印物理量（开局/中期/塔战阶段各采样一次）──
        # 让我们能验证整个生命周期所有归一化常量是否合理
        try:
            frame_state = observation.get("frame_state", {}) or {}
            frame_no = int(frame_state.get("frame_no", 0))
            # 三个采样点：第 1 帧（开局）、第 5000 帧（对线中）、第 10000 帧（塔战期）
            sample_points = [1, 5000, 10000]
            sampled = getattr(self, "_debug_sampled_frames", set())
            should_log = False
            for sp in sample_points:
                if sp not in sampled and abs(frame_no - sp) < 50:
                    sampled.add(sp)
                    self._debug_sampled_frames = sampled
                    should_log = True
                    break

            if should_log and my_hero and self.logger:
                self._dump_physics_debug(observation, my_hero, enemy_hero, frame_no)
        except Exception as e:
            if self.logger:
                self.logger.warning(f"[debug_physics] sample failed: {e}")

        # 根据技能类型判断是否应该 mask
        should_allow = self._check_summoner_condition(skill_id, my_hero, enemy_hero)
        if not should_allow:
            la = la.copy()
            la[self.SUMMONER_BUTTON_INDEX] = 0.0
        return la

    def _check_summoner_condition(self, skill_id, my_hero, enemy_hero):
        """根据技能 ID 和场景判断是否允许使用召唤师技能。

        实测：1v1 同线对峙距离 ~87000，attack_range 在 8000-10000 之间动态变化（受装备/状态影响）。
        87000 是"两边各自补刀"的非交锋状态——这时按狂暴/疾跑都是浪费 CD。
        阈值用 attack_range 的倍数动态计算，自适应不同英雄/装备状态。

        阈值设计：
        - 狂暴: dist < attack_range × 1.5 (进入或即将进入射程)
        - 疾跑: dist < attack_range × 2.5 (中距离接近，准备追击/逃跑)
        - 闪现: dist < attack_range × 1.5 (近身保命/追杀)
        - 治疗: 看血量不看距离
        """
        skill_id = int(skill_id)

        if skill_id == 80110:
            # 狂暴: 敌方进入或即将进入攻击范围
            if enemy_hero is None or my_hero is None:
                return False
            atk_range = float(my_hero.get("attack_range", 10000.0))
            dist = self._hero_distance(my_hero, enemy_hero)
            return dist < atk_range * 1.5

        if skill_id == 80109:
            # 疾跑: 中距离接近，准备追击或逃跑
            if enemy_hero is None or my_hero is None:
                return False
            atk_range = float(my_hero.get("attack_range", 10000.0))
            dist = self._hero_distance(my_hero, enemy_hero)
            return dist < atk_range * 2.5

        if skill_id == 80102:
            # 治疗：血量 < 80%，不看距离
            if my_hero is None:
                return True
            hp = float(my_hero.get("hp", 0))
            max_hp = float(my_hero.get("max_hp", 1))
            return (hp / max(max_hp, 1.0)) < 0.8

        if skill_id == 80115:
            # 闪现: 血量 < 50% 或 敌方近身（< attack_range × 1.5）
            if my_hero is None:
                return True
            hp = float(my_hero.get("hp", 0))
            max_hp = float(my_hero.get("max_hp", 1))
            if (hp / max(max_hp, 1.0)) < 0.5:
                return True
            if enemy_hero is not None:
                atk_range = float(my_hero.get("attack_range", 10000.0))
                dist = self._hero_distance(my_hero, enemy_hero)
                return dist < atk_range * 1.5
            return False

        # 其他技能：不限制
        return True

    @staticmethod
    def _hero_distance(hero_a, hero_b):
        """计算两个英雄之间的距离。"""
        loc_a = hero_a.get("location", {}) or {}
        loc_b = hero_b.get("location", {}) or {}
        ax = float(loc_a.get("x", 0))
        az = float(loc_a.get("z", 0))
        bx = float(loc_b.get("x", 0))
        bz = float(loc_b.get("z", 0))
        return ((ax - bx) ** 2 + (az - bz) ** 2) ** 0.5

    def _dump_physics_debug(self, observation, my_hero, enemy_hero, frame_no):
        """全量打印关键物理量，验证归一化常量是否合理。"""
        # ── 英雄基础属性 ──
        my_loc = my_hero.get("location", {}) or {}
        my_fwd = my_hero.get("forward", {}) or {}
        msg_lines = [
            f"[debug_physics fno={frame_no}] === HERO BASIC ===",
            f"  config_id={my_hero.get('config_id')} runtime_id={my_hero.get('runtime_id')} "
            f"level={my_hero.get('level')}",
            f"  hp={my_hero.get('hp')}/{my_hero.get('max_hp')} "
            f"ep={my_hero.get('ep')}/{my_hero.get('max_ep')} "
            f"money={my_hero.get('money_cnt') or my_hero.get('money')} "
            f"revive_time={my_hero.get('revive_time')}",
            f"  location=({my_loc.get('x')}, {my_loc.get('y')}, {my_loc.get('z')}) "
            f"forward=({my_fwd.get('x')}, {my_fwd.get('z')}) "
            f"mov_spd={my_hero.get('mov_spd')}",
            f"[debug_physics] === HERO COMBAT ===",
            f"  attack_range={my_hero.get('attack_range')} "
            f"sight={my_hero.get('sight_area')} "
            f"atk_spd={my_hero.get('atk_spd')}",
            f"  phy_atk={my_hero.get('phy_atk')} mgc_atk={my_hero.get('mgc_atk')} "
            f"phy_def={my_hero.get('phy_def')} mgc_def={my_hero.get('mgc_def')}",
            f"  phy_vamp={my_hero.get('phy_vamp')} mag_vamp={my_hero.get('mag_vamp')} "
            f"cd_reduce={my_hero.get('cd_reduce')} ctrl_reduce={my_hero.get('ctrl_reduce')}",
            f"  crit_rate={my_hero.get('crit_rate')} crit_effe={my_hero.get('crit_effe')} "
            f"phy_armor_hurt={my_hero.get('phy_armor_hurt')} mgc_armor_hurt={my_hero.get('mgc_armor_hurt')}",
            f"  hp_recover={my_hero.get('hp_recover')} ep_recover={my_hero.get('ep_recover')}",
            f"[debug_physics] === HERO STATS ===",
            f"  total_hurt_to_hero={my_hero.get('total_hurt_to_hero')} "
            f"total_be_hurt_by_hero={my_hero.get('total_be_hurt_by_hero')} "
            f"total_hurt={my_hero.get('total_hurt')} "
            f"total_dead={my_hero.get('total_dead')}",
            f"  kill_cnt={my_hero.get('kill_cnt')} dead_cnt={my_hero.get('dead_cnt')} "
            f"assist_cnt={my_hero.get('assist_cnt')} "
            f"is_in_grass={my_hero.get('is_in_grass')} "
            f"can_buy_equip={my_hero.get('can_buy_equip')}",
        ]

        # 技能 / Buff / 装备 状态
        skill_state = my_hero.get("skill_state", {}) or {}
        slot_states = skill_state.get("slot_states", []) or []
        msg_lines.append(f"[debug_physics] === HERO SKILLS (slots={len(slot_states)}) ===")
        for i, slot in enumerate(slot_states[:7]):
            msg_lines.append(
                f"  slot[{i}]: configId={slot.get('configId') or slot.get('config_id')} "
                f"slot_type={slot.get('slot_type')} "
                f"level={slot.get('level')} "
                f"usable={slot.get('usable')} "
                f"cool_down={slot.get('cool_down')}/{slot.get('cool_down_max')} "
                f"used_times={slot.get('used_times')} "
                f"hit_hero_times={slot.get('hit_hero_times')}"
            )

        buff_state = my_hero.get("buff_state", {}) or {}
        buff_skills = buff_state.get("buff_skills", []) or []
        buff_marks = buff_state.get("buff_marks", []) or []
        msg_lines.append(
            f"[debug_physics] === HERO BUFFS === "
            f"buff_skills_count={len(buff_skills)} buff_marks_count={len(buff_marks)}"
        )
        for i, buff in enumerate(buff_skills[:5]):
            msg_lines.append(
                f"  buff[{i}]: configId={buff.get('configId') or buff.get('config_id')} "
                f"times={buff.get('times')}"
            )

        equip_state = my_hero.get("equip_state", {}) or {}
        equips = equip_state.get("equips", []) or [] if isinstance(equip_state, dict) else []
        msg_lines.append(f"[debug_physics] === HERO EQUIPS (count={len(equips)}) ===")
        for i, eq in enumerate(equips[:6]):
            msg_lines.append(
                f"  equip[{i}]: configId={eq.get('configId') or eq.get('config_id')} "
                f"amount={eq.get('amount')} cost={eq.get('cost')}"
            )

        # 敌方英雄
        if enemy_hero:
            enemy_loc = enemy_hero.get("location", {}) or {}
            dist = self._hero_distance(my_hero, enemy_hero)
            msg_lines.append(f"[debug_physics] === ENEMY HERO ===")
            msg_lines.append(
                f"  config_id={enemy_hero.get('config_id')} "
                f"hp={enemy_hero.get('hp')}/{enemy_hero.get('max_hp')} "
                f"level={enemy_hero.get('level')} "
                f"loc=({enemy_loc.get('x')}, {enemy_loc.get('z')}) "
                f"dist_to_me={dist:.0f}"
            )

        # NPC（塔/小兵/水晶/野怪）
        frame_state = observation.get("frame_state", {}) or {}
        npcs = frame_state.get("npc_states", []) or []
        msg_lines.append(f"[debug_physics] === NPCs (count={len(npcs)}) ===")
        for i, npc in enumerate(npcs[:12]):
            sub_type = npc.get("sub_type")
            config_id = npc.get("config_id")
            npc_loc = npc.get("location", {}) or {}
            npc_dist = self._hero_distance(my_hero, npc)
            msg_lines.append(
                f"  npc[{i}]: sub_type={sub_type} config_id={config_id} "
                f"hp={npc.get('hp')}/{npc.get('max_hp')} "
                f"attack_range={npc.get('attack_range')} "
                f"sight={npc.get('sight_area')} "
                f"phy_atk={npc.get('phy_atk')} "
                f"loc=({npc_loc.get('x')}, {npc_loc.get('z')}) "
                f"dist={npc_dist:.0f} "
                f"kill_income={npc.get('kill_income')} "
                f"camp={npc.get('camp')}"
            )

        # Bullets / Cakes / Frame action
        bullets = frame_state.get("bullets", []) or []
        cakes = frame_state.get("cakes", []) or []
        frame_action = frame_state.get("frame_action", {}) or {}
        dead_actions = frame_action.get("dead_action", []) or []
        msg_lines.append(
            f"[debug_physics] === GLOBAL === "
            f"bullets={len(bullets)} cakes={len(cakes)} "
            f"dead_actions={len(dead_actions)} "
            f"frame_no={frame_state.get('frame_no')}"
        )

        # 输出（每行单独打 warning，避免单条日志过长被截断）
        for line in msg_lines:
            self.logger.warning(line)

    def action_process(self, observation, act_data, is_stochastic):
        if is_stochastic:
            # 采用随机采样动作 action
            return act_data.action
        else:
            # 采用最大概率动作 d_action
            return act_data.d_action

    def learn(self, list_sample_data):
        result = self.algorithm.learn(list_sample_data)
        self.train_step = self.algorithm.train_step
        self.learn_step = self.algorithm.learn_step
        return result

    def save_model(self, path=None, id="1"):
        # 保存模型, 可以是多个文件, 需要确保每个文件名里包括了model.ckpt-id字段
        path = path or "."
        os.makedirs(path, exist_ok=True)
        model_file_path = os.path.join(path, f"model.ckpt-{str(id)}.pkl")
        model_state_dict_cpu = {k: v.clone().cpu() for k, v in self.model.state_dict().items()}
        torch.save(model_state_dict_cpu, model_file_path)
        if self.logger:
            self.logger.info(f"save model {model_file_path} successfully")

    def load_model(self, path=None, id="1"):
        # 加载模型, 可以加载多个文件, 注意每个文件名需要和save_model时保持一致
        #
        # v13 修复 (2026-05-12)：原实现用 `cur_model_name == path` 做 cache 跳过加载，
        # 但 `id="latest"` 时路径固定 `model.ckpt-latest.pkl`，训练侧 save_model 覆盖
        # 文件后路径**不变**，导致 reset_agents 每局 load 时永远 skip → selfplay 对手
        # 始终是启动时的旧模型，永远不更新！v10 训练 21h 不收敛的可能原因之一。
        # 修复：cache key 改用 (path, mtime)，文件被覆盖更新 mtime 变化时 cache 失效
        # → 重新加载新权重。文件不变时仍走 cache 跳过（保留性能优化）。
        path = path or "."
        model_file_path = os.path.join(path, f"model.ckpt-{str(id)}.pkl")
        try:
            mtime = os.path.getmtime(model_file_path)
            cache_key = (model_file_path, mtime)
        except OSError:
            if str(id) == "latest":
                if self.logger:
                    self.logger.warning(f"model {model_file_path} not found, skip load latest")
                return False
            raise
        if cache_key is not None and self.cur_model_name == cache_key:
            if self.logger:
                self.logger.info(f"current model is {model_file_path} (mtime={mtime}), so skip load model")
        else:
            state_dict = torch.load(
                model_file_path,
                map_location=self.device,
            )
            try:
                self.model.load_state_dict(state_dict)
            except RuntimeError as exc:
                if str(id) == "latest":
                    if self.logger:
                        self.logger.warning(
                            f"model {model_file_path} is incompatible with current network, skip load latest: {exc}"
                        )
                    return False
                raise
            if cache_key is not None:
                self.cur_model_name = cache_key
            if self.logger:
                self.logger.info(f"load model {model_file_path} (mtime={mtime}) successfully")
        return True

    def load_opponent_agent(self, id="1"):
        # 框架提供的加载对手模型功能，无需实现函数内容
        if self.logger:
            self.logger.warning(
                f"load_opponent_agent(id={id}) is provided by hosted runtime; local stub did not load a model"
            )
        return False

    def update_status(self, obs_data, act_data, last_action=None):
        self.obs_data = obs_data
        self.act_data = act_data
        self.lstm_cell = act_data.lstm_cell
        self.lstm_hidden = act_data.lstm_hidden
        self.last_action = act_data.action if last_action is None else last_action

    def _history_feature(self):
        action_scale = [11.0, 15.0, 15.0, 15.0, 15.0, 8.0]
        return [
            max(0.0, min(1.0, float(action) / scale))
            for action, scale in zip(self.last_action, action_scale)
        ]

    def _sample_masked_action(self, logits, legal_action):
        """从 logits + legal_action mask 中采样层次化动作。

        返回 (prob, d_prob, action, d_action)：
        - prob/d_prob 为长度 6 的列表，与 LABEL_SIZE_LIST 各 head  softmax 向量对齐，
          供 FrameCollector 按 head 写入样本（与 Config.data_shapes 一致）。
        - action/d_action 是 6 维离散动作（button + 4 个方向 + target）
        """
        prob_heads = []
        d_prob_heads = []
        action_list = []
        d_action_list = []
        label_split_size = [sum(self.label_size_list[: index + 1]) for index in range(len(self.label_size_list))]
        legal_prefix, raw_target_legal_action = self._split_legal_action(legal_action)
        legal_actions = np.split(
            legal_prefix,
            [sum(self.label_size_list[: index + 1]) for index in range(len(self.label_size_list) - 1)][:-1],
        )
        logits_split = np.split(logits, label_split_size[:-1])
        for index in range(0, len(self.label_size_list) - 1):
            probs = self._legal_soft_max(logits_split[index], legal_actions[index])
            probs = np.asarray(probs, dtype=np.float32).reshape(-1)
            prob_heads.append(probs)
            d_prob_heads.append(probs.copy())
            sample_action = self._legal_sample(probs, use_max=False)
            action_list.append(sample_action)
            d_action = self._legal_sample(probs, use_max=True)
            d_action_list.append(d_action)

        # 处理最后的预测，目标
        index = len(self.label_size_list) - 1
        target_legal_action = self._target_legal_action(raw_target_legal_action, action_list[0])

        probs = self._legal_soft_max(logits_split[-1], target_legal_action)
        probs = np.asarray(probs, dtype=np.float32).reshape(-1)
        prob_heads.append(probs)
        sample_action = self._legal_sample(probs, use_max=False)
        action_list.append(sample_action)

        target_legal_action_d = self._target_legal_action(raw_target_legal_action, d_action_list[0])

        probs_d = self._legal_soft_max(logits_split[-1], target_legal_action_d)
        probs_d = np.asarray(probs_d, dtype=np.float32).reshape(-1)
        d_prob_heads.append(probs_d)

        d_action = self._legal_sample(probs_d, use_max=True)
        d_action_list.append(d_action)

        return prob_heads, d_prob_heads, action_list, d_action_list

    def _split_legal_action(self, legal_action):
        legal_action = np.asarray(legal_action, dtype=np.float32).reshape(-1)
        target_size = self.label_size_list[-1]
        flat_size = sum(self.label_size_list)
        prefix_size = flat_size - target_size
        conditioned_size = prefix_size + self.legal_action_size[0] * target_size

        if legal_action.size == flat_size:
            return legal_action[:prefix_size], legal_action[prefix_size:]
        if legal_action.size == conditioned_size:
            return legal_action[:prefix_size], legal_action[prefix_size:]
        raise ValueError(
            f"2026 legal_action must be flat size {flat_size} or conditioned size "
            f"{conditioned_size}, got {legal_action.size}"
        )

    def _target_legal_action(self, target_legal_action, button):
        target_legal_action = np.asarray(target_legal_action, dtype=np.float32).reshape([-1])
        target_size = self.label_size_list[-1]
        conditioned_size = self.legal_action_size[0] * target_size
        try:
            button = int(button)
        except (TypeError, ValueError):
            button = -1
        if target_legal_action.size == conditioned_size:
            if button < 0 or button >= self.legal_action_size[0]:
                return np.zeros([target_size], dtype=np.float32)
            return target_legal_action.reshape([self.legal_action_size[0], target_size])[button]
        if target_legal_action.size == target_size:
            return target_legal_action
        raise ValueError(
            f"target legal_action must be size {target_size} or {conditioned_size}, "
            f"got {target_legal_action.size}"
        )

    def _legal_soft_max(self, input_hidden, legal_action):
        # 在非法动作上减去一个极大常数，使其在 softmax 后概率近似 0。
        _lsm_const_w = 1e20
        _lsm_const_e = 1e-5
        legal_action = np.asarray(legal_action, dtype=np.float32)
        legal_sum = np.sum(legal_action, keepdims=True)
        if legal_sum.item() <= 0:
            raise ValueError(f"legal_action mask has no valid action: shape={legal_action.shape}")

        tmp = input_hidden - _lsm_const_w * (1.0 - legal_action)
        tmp_max = np.max(tmp, keepdims=True)
        tmp = np.clip(tmp - tmp_max, -_lsm_const_w, 1)
        tmp = (np.exp(tmp) + _lsm_const_e) * legal_action
        probs = tmp / np.sum(tmp, keepdims=True)
        return probs

    def _legal_sample(self, probs, use_max=False):
        # 根据概率采样；在 float64 下归一化后用 CDF 反演，避免 multinomial 对 pvals 的严格校验
        # （float32 softmax 转 float64 后可能出现 sum(pvals[:-1])>1 而抛错）。
        p = np.asarray(probs, dtype=np.float64).reshape(-1)
        if use_max:
            return int(np.argmax(p))
        p = np.clip(p, 0.0, None)
        s = float(p.sum())
        if s <= 0.0:
            return int(np.argmax(p))
        p /= s
        cdf = np.minimum(np.cumsum(p), 1.0)
        cdf[-1] = 1.0
        x = np.random.random()
        idx = int(np.searchsorted(cdf, x, side="right"))
        return min(idx, p.size - 1)
