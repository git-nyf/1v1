#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


import math
from typing import List

import numpy as np
import torch
import torch.nn as nn
from torch.nn import ModuleDict

from agent_diy.conf.conf import DimConfig, Config
from agent_diy.feature.feature_process import (
    TARGET_SLOT_COUNT,
    TARGET_UNIT_FEAT_DIM,
    TARGET_UNIT_FEATURE_DIM_TOTAL,
)
from agent_diy.feature.feature_process.hero_process import HERO_FEATURE_DIM
from agent_diy.feature.feature_process.organ_process import (
    BULLET_FEATURE_EACH_DIM,
    CAKE_FEATURE_DIM,
    CRYSTAL_FEATURE_DIM,
    LANE_UNIT_FEATURE_DIM,
    LANE_UNIT_SLOT_COUNT,
    ORGAN_FEATURE_DIM,
    TOWER_FEATURE_DIM,
)

META_PART1_DIM = 7 + 1  # reward_basis + game_phase
HISTORY_DIM = 6
META_FEATURE_DIM = META_PART1_DIM + HISTORY_DIM
ASSERTED_TOTAL_FEATURE_DIM = (
    HERO_FEATURE_DIM
    + ORGAN_FEATURE_DIM
    + META_PART1_DIM
    + TARGET_UNIT_FEATURE_DIM_TOTAL
    + HISTORY_DIM
)

MAIN_HERO_UNIT_DIM = 34
ENEMY_HERO_UNIT_DIM = 36
HERO_CONTEXT_DIM = HERO_FEATURE_DIM - MAIN_HERO_UNIT_DIM - ENEMY_HERO_UNIT_DIM

STRATEGIC_DIM = 7
TOWER_TARGET_DIM = 3
LANE_AGG_DIM = 12
BULLET_DIM = BULLET_FEATURE_EACH_DIM * 2
FRAME_EVENT_DIM = 3
GLOBAL_INFO_DIM = 9
ORGAN_CONTEXT_DIM = (
    STRATEGIC_DIM
    + TOWER_TARGET_DIM
    + LANE_AGG_DIM
    + BULLET_DIM
    + CAKE_FEATURE_DIM
    + FRAME_EVENT_DIM
    + CRYSTAL_FEATURE_DIM * 2
    + GLOBAL_INFO_DIM
)

UNIT_EMBED_DIM = 64
UNIT_STATE_DIM = UNIT_EMBED_DIM // 2
UNIT_KEY_DIM = UNIT_EMBED_DIM - UNIT_STATE_DIM
GAME_INFO_DIM = HERO_CONTEXT_DIM + ORGAN_CONTEXT_DIM + META_FEATURE_DIM


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        # 特征配置参数
        self.model_name = Config.NETWORK_NAME
        self.data_split_shape = Config.DATA_SPLIT_SHAPE
        self.lstm_time_steps = Config.LSTM_TIME_STEPS
        self.lstm_unit_size = Config.LSTM_UNIT_SIZE
        self.seri_vec_split_shape = Config.SERI_VEC_SPLIT_SHAPE
        self.m_learning_rate = Config.INIT_LEARNING_RATE_START
        self.m_var_beta = Config.BETA_START
        self.log_epsilon = Config.LOG_EPSILON
        self.label_size_list = Config.LABEL_SIZE_LIST
        self.is_reinforce_task_list = Config.IS_REINFORCE_TASK_LIST
        self.min_policy = Config.MIN_POLICY
        self.clip_param = Config.CLIP_PARAM
        self.restore_list = []
        self.var_beta = self.m_var_beta
        self.learning_rate = self.m_learning_rate
        self.target_embed_dim = Config.TARGET_EMBED_DIM
        self.cut_points = [value[0] for value in Config.data_shapes]
        self.legal_action_size = Config.LEGAL_ACTION_SIZE_LIST

        self.feature_dim = int(DimConfig.DIM_OF_FEATURE[0])
        assert self.feature_dim == ASSERTED_TOTAL_FEATURE_DIM, (
            f"feature_dim {self.feature_dim} != hero+organ+meta_part1+target_unit+history = "
            f"{ASSERTED_TOTAL_FEATURE_DIM}; "
            "改特征布局时记得同步 model.py 顶部的常量。"
        )

        # ── Official-style unit encoder：单位独立编码 → pooling / split → LSTM + target keys ──
        # 维度不照抄图，但结构照图：PlayerHero / EnemyHero / Creeps / Turrets 各自 FC，
        # encoded unit 一分为二：state half 参与 pooling 给 LSTM，key half 给 target attention。
        self.main_hero_unit_encoder = MLP(
            [MAIN_HERO_UNIT_DIM, 128, 128, UNIT_EMBED_DIM],
            "main_hero_unit_encoder",
            non_linearity_last=True,
        )
        self.enemy_hero_unit_encoder = MLP(
            [ENEMY_HERO_UNIT_DIM, 128, 128, UNIT_EMBED_DIM],
            "enemy_hero_unit_encoder",
            non_linearity_last=True,
        )
        self.creep_unit_encoder = MLP(
            [LANE_UNIT_FEATURE_DIM, 64, 64, UNIT_EMBED_DIM],
            "creep_unit_encoder",
            non_linearity_last=True,
        )
        self.turret_unit_encoder = MLP(
            [TOWER_FEATURE_DIM, 64, 64, UNIT_EMBED_DIM],
            "turret_unit_encoder",
            non_linearity_last=True,
        )
        self.target_slot_encoder = MLP(
            [TARGET_UNIT_FEAT_DIM, 64, 64, UNIT_EMBED_DIM],
            "target_slot_encoder",
            non_linearity_last=True,
        )
        self.game_info_encoder = MLP(
            [GAME_INFO_DIM, 128, 64],
            "game_info_encoder",
            non_linearity_last=True,
        )

        concat_block_dim = (
            UNIT_STATE_DIM * 2      # main / enemy hero
            + UNIT_STATE_DIM * 2    # creep mean / max pooling
            + UNIT_STATE_DIM * 2    # turret mean / max pooling
            + UNIT_STATE_DIM        # target-slot state pooling
            + 64                    # game state info
        )
        self.concat_mlp = MLP(
            [concat_block_dim, self.lstm_unit_size],
            "concat_mlp",
            non_linearity_last=True,
        )

        self.lstm = torch.nn.LSTM(
            input_size=self.lstm_unit_size,
            hidden_size=self.lstm_unit_size,
            num_layers=1,
            bias=True,
            batch_first=True,
            dropout=0,
            bidirectional=False,
        )

        # 策略输出层用 gain=0.01：让初始 logits 接近 0 → 动作分布近似均匀。
        # 前 5 个 head 走普通 MLP；target head 走 per-unit attention。
        self.label_mlp = ModuleDict(
            {
                "hero_label{0}_mlp".format(label_index): MLP(
                    [self.lstm_unit_size, 256, self.label_size_list[label_index]],
                    "hero_label{0}_mlp".format(label_index),
                    output_gain=0.01,
                )
                for label_index in range(len(self.label_size_list) - 1)
            }
        )

        self.target_slot_count = TARGET_SLOT_COUNT
        self.target_unit_total_dim = TARGET_UNIT_FEATURE_DIM_TOTAL
        self.target_query_mlp = make_fc_layer(self.lstm_unit_size, self.target_embed_dim, gain=1.0)
        self.target_scale = self.target_embed_dim ** 0.5

        self.value_mlp = MLP([self.lstm_unit_size, 64, 1], "hero_value_mlp", output_gain=1.0)

    def forward(self, data_list, inference=False):
        feature_vec, lstm_hidden_init, lstm_cell_init = data_list
        if feature_vec.shape[1] != self.feature_dim:
            raise ValueError(f"feature dim mismatch: {feature_vec.shape[1]} != {self.feature_dim}")
        if feature_vec.shape[0] % self.lstm_time_steps != 0:
            raise ValueError(
                f"feature batch {feature_vec.shape[0]} is not divisible by lstm_time_steps {self.lstm_time_steps}"
            )

        self.lstm_hidden_output = lstm_hidden_init.unsqueeze(0)
        self.lstm_cell_output = lstm_cell_init.unsqueeze(0)

        result_list = []

        # ── 五段 split：hero / organ / meta_part1 / target_unit / history ──
        # 切分顺序与 feature_process/__init__.py + agent.observation_process 拼接顺序严格对齐：
        #   hero_block + organ_block + meta_part1 + target_unit_block + history_block。
        _off_hero_end = HERO_FEATURE_DIM
        _off_organ_end = _off_hero_end + ORGAN_FEATURE_DIM
        _off_meta1_end = _off_organ_end + META_PART1_DIM
        _off_target_end = _off_meta1_end + self.target_unit_total_dim

        hero_block = feature_vec[:, :_off_hero_end]
        organ_block = feature_vec[:, _off_hero_end:_off_organ_end]
        meta_part1_block = feature_vec[:, _off_organ_end:_off_meta1_end]
        target_unit_block = feature_vec[:, _off_meta1_end:_off_target_end]
        history_block = feature_vec[:, _off_target_end:]
        if history_block.shape[1] != HISTORY_DIM:
            raise ValueError(f"history split size mismatch: {history_block.shape[1]} != {HISTORY_DIM}")

        unit_state, target_keys = self._encode_observation_units(
            hero_block=hero_block,
            organ_block=organ_block,
            meta_part1_block=meta_part1_block,
            target_unit_block=target_unit_block,
            history_block=history_block,
        )

        h_pre_lstm = self.concat_mlp(unit_state)
        batch = h_pre_lstm.shape[0] // self.lstm_time_steps
        lstm_input = h_pre_lstm.reshape(batch, self.lstm_time_steps, self.lstm_unit_size)
        h0 = lstm_hidden_init.reshape(batch, self.lstm_unit_size).unsqueeze(0)
        c0 = lstm_cell_init.reshape(batch, self.lstm_unit_size).unsqueeze(0)
        lstm_output, (self.lstm_hidden_output, self.lstm_cell_output) = self.lstm(lstm_input, (h0, c0))
        fc_public_result = lstm_output.reshape(-1, self.lstm_unit_size)

        for label_index in range(len(self.label_size_list) - 1):
            label_mlp_out = self.label_mlp["hero_label{0}_mlp".format(label_index)](fc_public_result)
            result_list.append(label_mlp_out)

        target_query = self.target_query_mlp(fc_public_result)
        target_logits = torch.matmul(
            target_keys, target_query.unsqueeze(-1)
        ).squeeze(-1) / self.target_scale
        result_list.append(target_logits)

        # 输出价值
        value_result = self.value_mlp(fc_public_result)
        result_list.append(value_result)

        # 准备推理图
        logits = torch.flatten(torch.cat(result_list[:-1], 1), start_dim=1)
        value = result_list[-1]

        if inference:
            return [logits, value, self.lstm_cell_output, self.lstm_hidden_output]
        else:
            return result_list

    def _encode_observation_units(
        self,
        *,
        hero_block,
        organ_block,
        meta_part1_block,
        target_unit_block,
        history_block,
    ):
        main_hero_unit = hero_block[:, :MAIN_HERO_UNIT_DIM]
        enemy_hero_unit = hero_block[:, MAIN_HERO_UNIT_DIM:MAIN_HERO_UNIT_DIM + ENEMY_HERO_UNIT_DIM]
        hero_context = hero_block[:, MAIN_HERO_UNIT_DIM + ENEMY_HERO_UNIT_DIM:]

        off = 0
        main_tower = organ_block[:, off:off + TOWER_FEATURE_DIM]
        off += TOWER_FEATURE_DIM
        enemy_tower = organ_block[:, off:off + TOWER_FEATURE_DIM]
        off += TOWER_FEATURE_DIM
        strategic = organ_block[:, off:off + STRATEGIC_DIM]
        off += STRATEGIC_DIM
        tower_target = organ_block[:, off:off + TOWER_TARGET_DIM]
        off += TOWER_TARGET_DIM
        lane_agg = organ_block[:, off:off + LANE_AGG_DIM]
        off += LANE_AGG_DIM
        enemy_creeps = organ_block[:, off:off + LANE_UNIT_FEATURE_DIM * LANE_UNIT_SLOT_COUNT]
        off += LANE_UNIT_FEATURE_DIM * LANE_UNIT_SLOT_COUNT
        bullet = organ_block[:, off:off + BULLET_DIM]
        off += BULLET_DIM
        cake = organ_block[:, off:off + CAKE_FEATURE_DIM]
        off += CAKE_FEATURE_DIM
        frame_event = organ_block[:, off:off + FRAME_EVENT_DIM]
        off += FRAME_EVENT_DIM
        friendly_creeps = organ_block[:, off:off + LANE_UNIT_FEATURE_DIM * LANE_UNIT_SLOT_COUNT]
        off += LANE_UNIT_FEATURE_DIM * LANE_UNIT_SLOT_COUNT
        crystals = organ_block[:, off:off + CRYSTAL_FEATURE_DIM * 2]
        off += CRYSTAL_FEATURE_DIM * 2
        global_info = organ_block[:, off:off + GLOBAL_INFO_DIM]

        main_hero_encoded = self.main_hero_unit_encoder(main_hero_unit)
        enemy_hero_encoded = self.enemy_hero_unit_encoder(enemy_hero_unit)
        main_hero_state, _main_hero_key = self._split_unit(main_hero_encoded)
        enemy_hero_state, _enemy_hero_key = self._split_unit(enemy_hero_encoded)

        creep_units = torch.cat([enemy_creeps, friendly_creeps], dim=1).reshape(
            -1, LANE_UNIT_SLOT_COUNT * 2, LANE_UNIT_FEATURE_DIM
        )
        creep_encoded = self.creep_unit_encoder(creep_units)
        creep_state, _creep_key = self._split_unit(creep_encoded)
        creep_mask = creep_units[..., 0] > 0
        creep_pool = self._masked_mean_max_pool(creep_state, creep_mask)

        turret_units = torch.stack([main_tower, enemy_tower], dim=1)
        turret_encoded = self.turret_unit_encoder(turret_units)
        turret_state, _turret_key = self._split_unit(turret_encoded)
        turret_mask = turret_units[..., 0] > 0
        turret_pool = self._masked_mean_max_pool(turret_state, turret_mask)

        target_units = target_unit_block.reshape(-1, self.target_slot_count, TARGET_UNIT_FEAT_DIM)
        target_encoded = self.target_slot_encoder(target_units)
        target_state, target_keys = self._split_unit(target_encoded)
        target_mask = target_units[..., 0] > 0
        target_state_pool = self._masked_mean_pool(target_state, target_mask)

        meta_block = torch.cat([meta_part1_block, history_block], dim=1)
        game_info = torch.cat(
            [
                hero_context,
                strategic,
                tower_target,
                lane_agg,
                bullet,
                cake,
                frame_event,
                crystals,
                global_info,
                meta_block,
            ],
            dim=1,
        )
        game_h = self.game_info_encoder(game_info)

        unit_state = torch.cat(
            [
                main_hero_state,
                enemy_hero_state,
                creep_pool,
                turret_pool,
                target_state_pool,
                game_h,
            ],
            dim=1,
        )
        return unit_state, target_keys

    @staticmethod
    def _split_unit(encoded):
        return encoded[..., :UNIT_STATE_DIM], encoded[..., UNIT_STATE_DIM:]

    @staticmethod
    def _masked_mean_pool(unit_state, mask):
        weight = mask.unsqueeze(-1).to(unit_state.dtype)
        count = weight.sum(dim=1).clamp_min(1.0)
        return (unit_state * weight).sum(dim=1) / count

    @staticmethod
    def _masked_mean_max_pool(unit_state, mask):
        mean_pool = Model._masked_mean_pool(unit_state, mask)
        weight = mask.unsqueeze(-1)
        masked_state = unit_state.masked_fill(~weight, -1e9)
        max_pool = masked_state.max(dim=1).values
        has_any = mask.any(dim=1, keepdim=True)
        max_pool = torch.where(has_any, max_pool, torch.zeros_like(max_pool))
        return torch.cat([mean_pool, max_pool], dim=1)

    def compute_loss(self, data_list, rst_list):
        device = rst_list[-1].device
        seri_vec = data_list[0].reshape(-1, self.data_split_shape[0])
        usq_reward = data_list[1].reshape(-1, self.data_split_shape[1])
        usq_advantage = data_list[2].reshape(-1, self.data_split_shape[2])
        usq_is_train = data_list[-3].reshape(-1, self.data_split_shape[-3])

        usq_label_list = data_list[3 : 3 + len(self.label_size_list)]
        for shape_index in range(len(self.label_size_list)):
            usq_label_list[shape_index] = (
                usq_label_list[shape_index].reshape(-1, self.data_split_shape[3 + shape_index]).long()
            )

        old_label_probability_list = data_list[3 + len(self.label_size_list) : 3 + 2 * len(self.label_size_list)]
        for shape_index in range(len(self.label_size_list)):
            old_label_probability_list[shape_index] = old_label_probability_list[shape_index].reshape(
                -1, self.data_split_shape[3 + len(self.label_size_list) + shape_index]
            )

        usq_weight_list = data_list[3 + 2 * len(self.label_size_list) : 3 + 3 * len(self.label_size_list)]
        for shape_index in range(len(self.label_size_list)):
            usq_weight_list[shape_index] = usq_weight_list[shape_index].reshape(
                -1,
                self.data_split_shape[3 + 2 * len(self.label_size_list) + shape_index],
            )

        # 压缩张量
        reward = usq_reward.squeeze(dim=1)
        advantage = usq_advantage.squeeze(dim=1)
        label_list = []
        for ele in usq_label_list:
            label_list.append(ele.squeeze(dim=1))
        weight_list = []
        for weight in usq_weight_list:
            weight_list.append(weight.squeeze(dim=1))
        frame_is_train = usq_is_train.squeeze(dim=1)

        label_result = rst_list[:-1]

        value_result = rst_list[-1]

        _, split_feature_legal_action = torch.split(
            seri_vec,
            [
                np.prod(self.seri_vec_split_shape[0]),
                np.prod(self.seri_vec_split_shape[1]),
            ],
            dim=1,
        )
        feature_legal_action_shape = list(self.seri_vec_split_shape[1])
        feature_legal_action_shape.insert(0, -1)
        feature_legal_action = split_feature_legal_action.reshape(feature_legal_action_shape)

        legal_action_flag_list = torch.split(feature_legal_action, self.label_size_list, dim=1)

        # 值网络的损失
        fc2_value_result_squeezed = value_result.squeeze(dim=1)
        new_advantage = reward - fc2_value_result_squeezed
        value_weight = frame_is_train.float()
        value_weight_sum = torch.sum(value_weight)
        if value_weight_sum.item() > 0:
            self.value_cost = 0.5 * torch.sum(torch.square(new_advantage) * value_weight) / value_weight_sum
        else:
            self.value_cost = torch.sum(fc2_value_result_squeezed * 0.0)

        # 用于熵损失计算
        label_probability_list = []
        ratio_diag_list = []

        epsilon = 1e-5

        # 策略损失：PPO剪辑损失
        self.policy_cost = torch.tensor(0.0, device=device)
        use_joint_ratio = bool(getattr(Config, "PPO_USE_JOINT_RATIO", False))
        joint_log_ratio = torch.zeros_like(advantage, device=device)
        joint_active_weight = torch.zeros_like(advantage, device=device)
        for task_index in range(len(self.is_reinforce_task_list)):
            if self.is_reinforce_task_list[task_index]:
                boundary = torch.pow(torch.tensor(10.0, device=device), torch.tensor(20.0, device=device))
                one_hot_actions = nn.functional.one_hot(label_list[task_index].long(), self.label_size_list[task_index])

                legal_action_flag_list_max_mask = (1 - legal_action_flag_list[task_index]) * boundary

                label_logits_subtract_max = torch.clamp(
                    label_result[task_index]
                    - torch.max(
                        label_result[task_index] - legal_action_flag_list_max_mask,
                        dim=1,
                        keepdim=True,
                    ).values,
                    -boundary,
                    1,
                )

                label_exp_logits = (
                    torch.exp(label_logits_subtract_max) + self.min_policy
                ) * legal_action_flag_list[task_index]

                label_sum_exp_logits = label_exp_logits.sum(1, keepdim=True).clamp_min(epsilon)

                label_probability = 1.0 * label_exp_logits / label_sum_exp_logits
                label_probability_list.append(label_probability)

                policy_p = (one_hot_actions * label_probability).sum(1)
                policy_log_p = torch.log(policy_p + epsilon)
                old_policy_p = (one_hot_actions * old_label_probability_list[task_index]).sum(1)
                old_policy_log_p = torch.log(old_policy_p + epsilon)
                log_ratio = policy_log_p - old_policy_log_p
                ratio = torch.exp(log_ratio)
                train_weight = weight_list[task_index].float() * frame_is_train
                if use_joint_ratio:
                    component_weight = weight_list[task_index].float()
                    joint_log_ratio = joint_log_ratio + log_ratio * component_weight
                    joint_active_weight = torch.maximum(joint_active_weight, component_weight)
                    continue

                ratio_diag_list.append((ratio.detach(), log_ratio.detach(), train_weight.detach()))

                # ── Dual-clip PPO（绝悟 AAAI 2020 §Algorithm Design）──
                # 标准 PPO surrogate = min(r·A, clip(r, 1±ε)·A)
                # 当 A < 0 时再加下界 c·A 防止 off-policy 大 ratio 引起方差爆炸：
                #   L_dual = max( L_clip, c·A )   when A < 0
                #   L_dual = L_clip               when A ≥ 0
                # 配置 DUAL_CLIP_C=0 时退化为标准单 clip。
                surr1 = ratio * advantage
                surr2 = ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param) * advantage
                surrogate = torch.minimum(surr1, surr2)
                dual_clip_c = float(getattr(Config, "DUAL_CLIP_C", 0.0))
                if dual_clip_c > 1.0:
                    # 仅在 A < 0 区域应用下界 c·A（c > 1 → c·A 比原 surrogate 更不负，
                    # 等价于"不让 loss 跌得过深"）。
                    dual_lower = dual_clip_c * advantage
                    surrogate = torch.where(
                        advantage < 0,
                        torch.maximum(surrogate, dual_lower),
                        surrogate,
                    )
                temp_policy_loss = -torch.sum(
                    surrogate * train_weight
                ) / torch.maximum(
                    torch.sum(train_weight),
                    torch.tensor(1.0, device=device),
                )

                self.policy_cost = self.policy_cost + temp_policy_loss

        if use_joint_ratio:
            # Factored multi-discrete action 的 joint probability 是各有效 head 概率相乘；
            # 因此 PPO ratio 应使用有效 head log-ratio 之和。无关 head（sub_action mask=0）
            # 不进入 joint ratio，避免让未执行的动作分量污染 trust region。
            ratio = torch.exp(joint_log_ratio)
            train_weight = (joint_active_weight > 0).float() * frame_is_train
            ratio_diag_list.append((ratio.detach(), joint_log_ratio.detach(), train_weight.detach()))

            surr1 = ratio * advantage
            surr2 = ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param) * advantage
            surrogate = torch.minimum(surr1, surr2)
            dual_clip_c = float(getattr(Config, "DUAL_CLIP_C", 0.0))
            if dual_clip_c > 1.0:
                dual_lower = dual_clip_c * advantage
                surrogate = torch.where(
                    advantage < 0,
                    torch.maximum(surrogate, dual_lower),
                    surrogate,
                )
            self.policy_cost = -torch.sum(
                surrogate * train_weight
            ) / torch.maximum(
                torch.sum(train_weight),
                torch.tensor(1.0, device=device),
            )

        # 交叉熵损失
        current_entropy_loss_index = 0
        entropy_loss_list = []
        for task_index in range(len(self.is_reinforce_task_list)):
            if self.is_reinforce_task_list[task_index]:
                temp_entropy_loss = -torch.sum(
                    label_probability_list[current_entropy_loss_index]
                    * legal_action_flag_list[task_index]
                    * torch.log(label_probability_list[current_entropy_loss_index] + epsilon),
                    dim=1,
                )

                temp_entropy_loss = -torch.sum(
                    (temp_entropy_loss * weight_list[task_index].float() * frame_is_train)
                ) / torch.maximum(
                    torch.sum(weight_list[task_index].float() * frame_is_train),
                    torch.tensor(1.0, device=device),
                )

                entropy_loss_list.append(temp_entropy_loss)
                current_entropy_loss_index = current_entropy_loss_index + 1
            else:
                temp_entropy_loss = torch.tensor(0.0, device=device)
                entropy_loss_list.append(temp_entropy_loss)

        self.entropy_cost = torch.tensor(0.0, device=device)
        for entropy_element in entropy_loss_list:
            self.entropy_cost = self.entropy_cost + entropy_element

        self.entropy_cost_list = entropy_loss_list

        self.loss = self.value_cost + self.policy_cost + self.var_beta * self.entropy_cost
        diagnostics = self._build_diagnostics(
            reward=reward,
            advantage=advantage,
            value_result=fc2_value_result_squeezed,
            frame_is_train=frame_is_train,
            entropy_cost=self.entropy_cost,
            ratio_diag_list=ratio_diag_list,
        )

        return self.loss, [
            self.loss,
            [self.value_cost, self.policy_cost, self.entropy_cost],
            diagnostics,
        ]

    def _build_diagnostics(
        self,
        reward,
        advantage,
        value_result,
        frame_is_train,
        entropy_cost,
        ratio_diag_list,
    ):
        """构建训练诊断指标，只用于日志和监控，不参与反向传播。"""
        with torch.no_grad():
            train_mask = frame_is_train.detach() > 0
            if torch.any(train_mask).item():
                target = reward.detach()[train_mask]
                pred = value_result.detach()[train_mask]
                adv = advantage.detach()[train_mask]
            else:
                target = reward.detach()[:0]
                pred = value_result.detach()[:0]
                adv = advantage.detach()[:0]

            if target.numel() > 1:
                target_var = torch.var(target, unbiased=False)
                if target_var.item() > 1e-8:
                    explained_var = 1.0 - torch.var(target - pred, unbiased=False) / target_var
                    explained_var = torch.clamp(explained_var, -5.0, 1.0)
                else:
                    explained_var = torch.tensor(0.0, device=reward.device)
                return_std = torch.std(target, unbiased=False)
            else:
                explained_var = torch.tensor(0.0, device=reward.device)
                return_std = torch.tensor(0.0, device=reward.device)

            # value head 分布诊断（参考 OpenAI Five Appendix C / 绝悟 MHV §3.2）：
            # 监控 V(s) 预测的均值/标准差，可在 explained_var 失控前抓到 value
            # head 的"漂移 / 爆炸"，与 return_mean 对照可看是否系统性偏差。
            if pred.numel() > 1:
                value_mean = torch.mean(pred)
                value_std = torch.std(pred, unbiased=False)
            elif pred.numel() == 1:
                value_mean = pred.mean()
                value_std = torch.tensor(0.0, device=reward.device)
            else:
                value_mean = torch.tensor(0.0, device=reward.device)
                value_std = torch.tensor(0.0, device=reward.device)

            if adv.numel() > 1:
                adv_mean = torch.mean(adv)
                adv_std = torch.std(adv, unbiased=False)
            else:
                adv_mean = torch.tensor(0.0, device=reward.device)
                adv_std = torch.tensor(0.0, device=reward.device)

            ratio_weight_sum = torch.tensor(0.0, device=reward.device)
            ratio_sum = torch.tensor(0.0, device=reward.device)
            kl_sum = torch.tensor(0.0, device=reward.device)
            clip_sum = torch.tensor(0.0, device=reward.device)
            ratio_max = torch.tensor(0.0, device=reward.device)

            for ratio, log_ratio, train_weight in ratio_diag_list:
                valid_weight = torch.clamp(train_weight, min=0.0)
                valid_sum = torch.sum(valid_weight)
                if valid_sum.item() <= 0:
                    continue
                ratio_weight_sum += valid_sum
                ratio_sum += torch.sum(ratio * valid_weight)
                kl_sum += torch.sum(((ratio - 1.0) - log_ratio) * valid_weight)
                clip_sum += torch.sum(((ratio - 1.0).abs() > self.clip_param).float() * valid_weight)
                valid_ratio = ratio[valid_weight > 0]
                if valid_ratio.numel() > 0:
                    ratio_max = torch.maximum(ratio_max, torch.max(torch.abs(valid_ratio)))

            if ratio_weight_sum.item() > 0:
                ratio_mean = ratio_sum / ratio_weight_sum
                approx_kl = kl_sum / ratio_weight_sum
                clip_frac = clip_sum / ratio_weight_sum
            else:
                ratio_mean = torch.tensor(1.0, device=reward.device)
                approx_kl = torch.tensor(0.0, device=reward.device)
                clip_frac = torch.tensor(0.0, device=reward.device)

            return {
                "explained_var": float(explained_var.item()),
                "approx_kl": float(approx_kl.item()),
                "clip_frac": float(clip_frac.item()),
                "ratio_mean": float(ratio_mean.item()),
                "ratio_max": float(ratio_max.item()),
                "policy_entropy": float((-entropy_cost.detach()).item()),
                "return_mean": float(torch.mean(target).item()) if target.numel() > 0 else 0.0,
                "return_std": float(return_std.item()),
                "adv_mean": float(adv_mean.item()),
                "adv_std": float(adv_std.item()),
                "value_mean": float(value_mean.item()),
                "value_std": float(value_std.item()),
                "train_frame_frac": float(torch.mean(frame_is_train.detach()).item()),
            }

    def set_train_mode(self):
        self.lstm_time_steps = Config.LSTM_TIME_STEPS
        self.train()

    def set_eval_mode(self):
        self.lstm_time_steps = 1
        self.eval()


SQRT_TWO = math.sqrt(2.0)


def make_fc_layer(in_features: int, out_features: int, use_bias=True, gain=SQRT_TWO):
    """构造一个正交初始化的 Linear 层。

    gain 参考 PPO 实操共识 (Engstrom et al. 2020, Andrychowicz et al. 2021)：
      - 隐藏层（接 ReLU）: gain = sqrt(2)（默认）
      - 策略输出层: gain = 0.01（让初始动作分布接近均匀）
      - 值输出层: gain = 1.0
      - 嵌入/注意力等辅助层: gain = 1.0
    """
    fc_layer = nn.Linear(in_features, out_features, bias=use_bias)
    nn.init.orthogonal_(fc_layer.weight, gain=gain)
    if use_bias:
        nn.init.zeros_(fc_layer.bias)
    return fc_layer


class MLP(nn.Module):
    """多层感知机；可分别指定隐藏层与最后输出层的初始化 gain。"""

    def __init__(
        self,
        fc_feat_dim_list: List[int],
        name: str,
        non_linearity: nn.Module = nn.ReLU,
        non_linearity_last: bool = False,
        hidden_gain: float = SQRT_TWO,
        output_gain: float = SQRT_TWO,
    ):
        super(MLP, self).__init__()
        self.fc_layers = nn.Sequential()
        last_idx = len(fc_feat_dim_list) - 2  # 最后一个 Linear 的索引
        for i in range(len(fc_feat_dim_list) - 1):
            is_last = i == last_idx
            gain = output_gain if is_last else hidden_gain
            fc_layer = make_fc_layer(fc_feat_dim_list[i], fc_feat_dim_list[i + 1], gain=gain)
            self.fc_layers.add_module("{0}_fc{1}".format(name, i + 1), fc_layer)
            if i + 1 < len(fc_feat_dim_list) - 1 or non_linearity_last:
                self.fc_layers.add_module("{0}_non_linear{1}".format(name, i + 1), non_linearity())

    def forward(self, data):
        return self.fc_layers(data)
