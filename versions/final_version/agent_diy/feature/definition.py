#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


from common_python.utils.common_func import create_cls, Frame
import numpy as np
import collections
import random
from agent_diy.conf.conf import Config
from agent_diy.feature.feature_process.hero_process import _same_camp
import itertools

# 循环返回camps, 每次大循环前对camps进行shuffle
def _lineup_iterator_shuffle_cycle(camps):
    while True:
        random.shuffle(camps)
        for camp in camps:
            yield camp


# 指定单边多智能体阵容，两两组合循环
def lineup_iterator_roundrobin_camp_heroes(camp_heroes=None):
    if not camp_heroes:
        raise Exception(f"camp_heroes is empty")

    camps = []
    for lineups in itertools.product(camp_heroes, camp_heroes):
        camp = []
        for lineup in lineups:
            camp.append(lineup)
        camps.append(camp)
    return _lineup_iterator_shuffle_cycle(camps)


def lineup_iterator_weighted(weighted_lineups):
    """按权重预生成一批阵容后 shuffle 循环消费。

    weighted_lineups: list[(lineup, weight)]，weight 为非负整数。
    每个 epoch 严格按权重分配局数（例如 1:4:4:1 → 10 局/epoch），shuffle
    顺序后消费。比 random.choices 方差更小，避免短期权重失衡导致前 N 局
    全是同一个阵容。

    common_ai 混入是在 lineup 抽完之后才替换 opponent_agent，所以这里
    的权重对 selfplay 和 common_ai 锚点都生效。
    """
    if not weighted_lineups:
        raise Exception("weighted_lineups is empty")
    bucket = []
    for lineup, weight in weighted_lineups:
        try:
            weight = int(weight)
        except (TypeError, ValueError):
            raise Exception(f"lineup weight must be int, got {weight!r}")
        if weight < 0:
            raise Exception(f"lineup weight must be non-negative, got {weight}")
        for _ in range(weight):
            # 每条单独 list(...) 副本，避免 random.shuffle in-place 时
            # 多个引用指向同一对象引起的副作用。
            bucket.append(list(lineup))
    if not bucket:
        raise Exception("no lineups with positive weight")
    return _lineup_iterator_shuffle_cycle(bucket)


ObsData = create_cls("ObsData", feature=None, legal_action=None, lstm_cell=None, lstm_hidden=None)

# ActData 需要包含确定动作和动作概率，用于可视化智能体预测概率
ActData = create_cls(
    "ActData",
    action=None,
    d_action=None,
    prob=None,
    d_prob=None,
    value=None,
    lstm_cell=None,
    lstm_hidden=None,
)

# SampleData 用于训练，总维度是所有数据形状的总和
SampleData = create_cls(
    "SampleData",
    sample=sum([shape[0] for shape in Config.data_shapes]),
)

NONE_ACTION = [0, 15, 15, 15, 15, 0]
_SUB_ACTION_MASK_FAIL_CLOSED = collections.Counter()


def sample_process(collector):
    return collector.sample_process()


def get_and_reset_sub_action_mask_fail_closed_counts():
    counts = dict(_SUB_ACTION_MASK_FAIL_CLOSED)
    _SUB_ACTION_MASK_FAIL_CLOSED.clear()
    return counts


def _zero_sub_action_mask(reason):
    _SUB_ACTION_MASK_FAIL_CLOSED[reason] += 1
    return np.zeros([len(Config.LABEL_SIZE_LIST)], dtype=np.float32)


# 创建当前帧的样本
def build_frame(agent, observation):
    obs_data, act_data = agent.obs_data, agent.act_data
    is_train = False
    frame_state = observation["frame_state"]
    hero_list = frame_state["hero_states"]
    frame_no = frame_state["frame_no"]
    for hero in hero_list:
        hero_camp = hero["camp"]
        hero_hp = hero["hp"]
        if _same_camp(hero_camp, agent.hero_camp):
            is_train = True if hero_hp > 0 else False

    if obs_data.feature is not None:
        feature_vec = np.array(obs_data.feature)
    else:
        feature_vec = np.array(observation["observation"])

    reward = observation["reward"]["reward_sum"]

    sub_action_mask = observation["sub_action_mask"]

    prob, value, action = act_data.prob, act_data.value, act_data.action
    sub_action = _select_sub_action_mask(sub_action_mask, action[0])
    lstm_cell, lstm_hidden = act_data.lstm_cell, act_data.lstm_hidden

    legal_action = _update_legal_action(observation["legal_action"], action)
    frame = Frame(
        frame_no=frame_no,
        feature=feature_vec.reshape([-1]),
        legal_action=legal_action.reshape([-1]),
        action=action,
        reward=reward,
        reward_sum=0,
        value=value.flatten()[0],
        next_value=0,
        advantage=0,
        prob=prob,
        sub_action=sub_action,
        lstm_info=np.concatenate([lstm_cell.flatten(), lstm_hidden.flatten()]).reshape([-1]),
        is_train=False if action[0] < 0 else is_train,
    )
    return frame


# 根据实际采用的action，构建legal_action
def _update_legal_action(original_la, action):
    target_size = Config.LABEL_SIZE_LIST[-1]
    top_size = Config.LABEL_SIZE_LIST[0]
    expected_flat_size = sum(Config.LABEL_SIZE_LIST)
    conditioned_size = expected_flat_size - target_size + target_size * top_size
    original_la = np.asarray(original_la, dtype=np.float32).reshape(-1)
    if original_la.size == expected_flat_size:
        return original_la
    if original_la.size != conditioned_size:
        raise ValueError(
            f"2026 legal_action must be flat size {expected_flat_size} or conditioned size "
            f"{conditioned_size}, got {original_la.size}"
        )
    fix_part = original_la[: expected_flat_size - target_size]
    target_la = original_la[expected_flat_size - target_size :]
    try:
        button = int(action[0])
    except (TypeError, ValueError):
        button = -1
    if button < 0 or button >= top_size:
        target_la = np.zeros([target_size], dtype=original_la.dtype)
    else:
        target_la = target_la.reshape([top_size, target_size])[button]
    return np.concatenate([fix_part, target_la], axis=0)


def _select_sub_action_mask(sub_action_mask, button):
    """按实际 button 选择 6 个 head 的训练 mask；异常输入 fail-closed。"""
    try:
        button = int(button)
    except (TypeError, ValueError):
        button = -1
    if button < 0:
        return _zero_sub_action_mask("invalid_button")

    if isinstance(sub_action_mask, dict):
        mask = sub_action_mask.get(str(button), sub_action_mask.get(button))
    elif isinstance(sub_action_mask, (list, tuple)):
        mask = sub_action_mask[button] if button < len(sub_action_mask) else None
    else:
        return _zero_sub_action_mask("bad_type")
    if mask is None:
        return _zero_sub_action_mask("missing_button")
    try:
        mask = np.asarray(mask, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        return _zero_sub_action_mask("bad_value")
    if mask.size != len(Config.LABEL_SIZE_LIST):
        return _zero_sub_action_mask("bad_size")
    return mask


class FrameCollector:
    def __init__(self, num_agents):
        self._data_shapes = Config.data_shapes
        self._LSTM_FRAME = Config.LSTM_TIME_STEPS

        self.num_agents = num_agents
        self.rl_data_map = [collections.OrderedDict() for _ in range(num_agents)]
        self.m_replay_buffer = [[] for _ in range(num_agents)]

        self.gamma = Config.GAMMA
        self.lamda = Config.LAMDA

    def reset(self, num_agents):
        self.num_agents = num_agents
        self.rl_data_map = [collections.OrderedDict() for _ in range(self.num_agents)]
        self.m_replay_buffer = [[] for _ in range(self.num_agents)]

    def save_frame(self, rl_data_info, agent_id):
        # 样本必须按帧号顺序保存。
        # 注意 reward 是「上一帧动作产生的奖励」（n+1 帧的 reward_sum，已在
        # reward_process.result() 内 clip 到 ±REWARD_SUM_CLIP），这里直接倒推
        # 写到上一帧；无需重复 clip。
        reward = float(rl_data_info.reward)

        if len(self.rl_data_map[agent_id]) > 0:
            last_key = list(self.rl_data_map[agent_id].keys())[-1]
            last_rl_data_info = self.rl_data_map[agent_id][last_key]
            last_rl_data_info.next_value = rl_data_info.value
            last_rl_data_info.reward = reward

        rl_data_info.reward = 0
        self.rl_data_map[agent_id][rl_data_info.frame_no] = rl_data_info

    def save_last_frame(self, reward, agent_id, terminal_bonus=0.0):
        if len(self.rl_data_map[agent_id]) == 0:
            return

        last_key = list(self.rl_data_map[agent_id].keys())[-1]
        last_rl_data_info = self.rl_data_map[agent_id][last_key]
        last_rl_data_info.next_value = 0
        last_rl_data_info.reward = reward

        # 终局胜负 bonus 必须落在最后一个 is_train=True 的帧上，否则会被
        # value/policy loss 的 is_train mask 掉（例如英雄已死的最后几帧）。
        if terminal_bonus != 0.0:
            for key in reversed(list(self.rl_data_map[agent_id].keys())):
                info = self.rl_data_map[agent_id][key]
                if getattr(info, "is_train", False):
                    info.reward = float(info.reward) + float(terminal_bonus)
                    break

    def sample_process(self):
        self._calc_reward()
        self._format_data()
        return self.m_replay_buffer

    def _calc_reward(self):
        """
        计算累积奖励和优势函数（GAE）。
        reward_sum: 用于值损失
        advantage: 用于策略损失
        V(s) 这里是目标网络的近似值
        """
        for i in range(self.num_agents):
            reversed_keys = list(self.rl_data_map[i].keys())
            reversed_keys.reverse()
            gae, last_gae = 0.0, 0.0
            for j in reversed_keys:
                rl_info = self.rl_data_map[i][j]
                delta = -rl_info.value + rl_info.reward + self.gamma * rl_info.next_value
                gae = gae * self.gamma * self.lamda + delta
                rl_info.advantage = gae
                rl_info.reward_sum = gae + rl_info.value
            self._normalize_advantage(i)

    def _normalize_advantage(self, agent_id):
        advantages = [
            rl_info.advantage
            for rl_info in self.rl_data_map[agent_id].values()
            if rl_info.is_train
        ]
        if len(advantages) < 2:
            return
        mean = float(np.mean(advantages))
        std = float(np.std(advantages))
        if std < 1e-6:
            return
        for rl_info in self.rl_data_map[agent_id].values():
            if rl_info.is_train:
                rl_info.advantage = (rl_info.advantage - mean) / (std + 1e-6)

    # 每LSTM_TIME_STEPS个样本，需要拼接1个lstm状态
    def _reshape_lstm_batch_sample(self, sample_batch, sample_lstm):
        sample = np.zeros([np.prod(sample_batch.shape) + np.prod(sample_lstm.shape)])
        idx, s_idx = 0, 0

        sample[-sample_lstm.shape[0] :] = sample_lstm
        for split_shape in self._data_shapes[:-2]:
            one_shape = split_shape[0] // self._LSTM_FRAME
            sample[s_idx : s_idx + split_shape[0]] = sample_batch[:, idx : idx + one_shape].reshape([-1])
            idx += one_shape
            s_idx += split_shape[0]
        return sample.astype(np.float32)

    # 根据LSTM_TIME_STEPS，组合送入样本池的样本
    def _format_data(self):
        sample_one_size = np.sum(self._data_shapes[:-2]) // self._LSTM_FRAME
        sample_lstm_size = np.sum(self._data_shapes[-2:])

        for i in range(self.num_agents):
            sample_lstm = np.zeros([sample_lstm_size])
            sample_batch = np.zeros([self._LSTM_FRAME, sample_one_size])
            cnt = 0
            for j in self.rl_data_map[i]:
                rl_info = self.rl_data_map[i][j]

                idx, dlen = 0, 0

                dlen = rl_info.feature.shape[0]
                sample_batch[cnt, idx : idx + dlen] = rl_info.feature
                idx += dlen

                dlen = rl_info.legal_action.shape[0]
                sample_batch[cnt, idx : idx + dlen] = rl_info.legal_action
                idx += dlen

                sample_batch[cnt, idx] = rl_info.reward_sum
                idx += 1
                sample_batch[cnt, idx] = rl_info.advantage
                idx += 1

                dlen = 6
                sample_batch[cnt, idx : idx + dlen] = rl_info.action
                idx += dlen

                for p in rl_info.prob:
                    dlen = len(p)
                    sample_batch[cnt, idx : idx + dlen] = p
                    idx += dlen

                dlen = 6
                sample_batch[cnt, idx : idx + dlen] = rl_info.sub_action
                idx += dlen

                sample_batch[cnt, idx] = rl_info.is_train
                idx += 1

                assert idx == sample_one_size, "Sample check failed, {}/{}".format(idx, sample_one_size)

                cnt += 1
                if cnt == self._LSTM_FRAME:
                    cnt = 0
                    self._append_sample(i, sample_batch, sample_lstm)
                    sample_lstm = rl_info.lstm_info
                    sample_batch = np.zeros([self._LSTM_FRAME, sample_one_size])

            # 局末不足 LSTM_TIME_STEPS 的尾段用 0 padding，padding 行 is_train=0，
            # 避免最后几帧，尤其是 terminal bonus 所在片段被静默丢弃。
            if cnt > 0:
                self._append_sample(i, sample_batch, sample_lstm)

    def _append_sample(self, agent_id, sample_batch, sample_lstm):
        sample_array = self._reshape_lstm_batch_sample(sample_batch, sample_lstm)
        self.m_replay_buffer[agent_id].append(SampleData(sample=sample_array))

    def __len__(self):
        return max([len(agent_samples) for agent_samples in self.rl_data_map])
