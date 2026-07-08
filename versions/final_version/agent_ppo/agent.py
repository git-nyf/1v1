#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

import os
import random
from agent_ppo.model.model import Model
from agent_ppo.feature.definition import *
import numpy as np
try:
    from kaiwudrl.interface.agent import BaseAgent
except (ModuleNotFoundError, ImportError):
    class BaseAgent:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            pass

from agent_ppo.conf.conf import Args, Config, GameConfig
from agent_ppo.feature.reward_manager import GameRewardManager
from torch.optim.lr_scheduler import LambdaLR
from agent_ppo.algorithm.algorithm import Algorithm
from agent_ppo.feature.unpack_state_dict import Info
from agent_ppo.feature.obs_builder import ObsBuilder


class Agent(BaseAgent):
    def __init__(self, agent_type="player", device=None, logger=None, monitor=None):
        self.cur_model_name = ""
        self.device = self._resolve_device(device)
        # Create Model and convert the model to achannel-last memory format to achieve better performance.
        # 创建模型, 将模型转换为通道后内存格式，以获得更好的性能。
        self.model = Model().to(self.device)
        self.model = self.model.to(memory_format=torch.channels_last)

        # config info
        # 配置信息
        self.lstm_unit_size = Config.LSTM_UNIT_SIZE
        self.lstm_hidden = np.zeros([self.lstm_unit_size])
        self.lstm_cell = np.zeros([self.lstm_unit_size])
        self.label_size_list = Config.LABEL_SIZE_LIST
        self.legal_action_size = Config.LEGAL_ACTION_SIZE_LIST
        self.seri_vec_split_shape = Config.SERI_VEC_SPLIT_SHAPE

        # env info
        # 环境信息
        self.hero_camp = 0
        self.player_id = 0
        self.env_id = None
        self.selected_skill_id = None
        self.init_camp_index = None
        self._seen_buff_skill_ids = set()
        self._seen_buff_mark_layers = {}

        # learning info
        # 学习信息
        self.train_step = 0
        self.lr = Config.INIT_LEARNING_RATE_START
        parameters = self.model.parameters()
        self.optimizer = torch.optim.Adam(params=parameters, lr=self.lr, betas=(0.9, 0.999), eps=1e-8)
        self.parameters = [p for param_group in self.optimizer.param_groups for p in param_group["params"]]
        self.target_lr = Config.TARGET_LR
        self.target_step = Config.TARGET_STEP
        self.scheduler = LambdaLR(self.optimizer, lr_lambda=self.lr_lambda)

        # tools
        # 工具
        self.reward_manager = None
        self.logger = logger
        self.monitor = monitor

        self.info = Info()
        self.obs_builder = ObsBuilder()

        self.algorithm = Algorithm(self.model, self.optimizer, self.scheduler, self.device, self.logger, self.monitor)

        super().__init__(agent_type, self.device, logger, monitor)

    @staticmethod
    def _resolve_device(device=None):
        if device is not None:
            device_str = str(device).lower()
            if device_str in ("gpu", "cuda") and torch.cuda.is_available():
                return torch.device("cuda")
            if device_str.startswith("cuda") and torch.cuda.is_available():
                return torch.device(device)
            if device_str == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            if device_str in ("cpu", "none"):
                return torch.device("cpu")

        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def lr_lambda(self, step):
        if step > self.target_step:
            return self.target_lr / self.lr
        return 1.0 - ((1.0 - self.target_lr / self.lr) * step / self.target_step)

    def init_config(self, lineups) -> int:
        """2026 新增接口：在对局初始化阶段选择召唤师技能, 发生在 env.reset() 之前。

        Args:
            lineups: 双方英雄ID信息。支持 [blue_hero_id, red_hero_id]，
                也支持 workflow 传入的 {"camp_index": 0/1, "my_hero_id": ...}。

        Returns:
            int: summoner_skill_id, 取自 GameConfig.SUMMONER_SKILL_IDS

        2026 协议允许 10 个召唤师技能任选其一；这里均匀随机，让训练覆盖完整技能空间。
        """
        skill_id = random.choice(GameConfig.SUMMONER_SKILL_IDS)

        self.selected_skill_id = skill_id
        if self.logger is not None:
            try:
                self.logger.info(
                    f"[init_config] strategy=random_10, lineups={lineups}, picked summoner_skill_id={skill_id}"
                )
            except Exception:
                pass
        return skill_id

    def reset(self, observation):
        # Reset function, called at the beginning of each episode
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
        self.reward_manager = GameRewardManager(self.player_id)

        self.info.reset()
        self.obs_builder.reset()

    def _model_inference(self, list_obs_data):
        # Using the network for inference
        # 使用网络进行推理
        feature = [obs_data.feature for obs_data in list_obs_data]
        legal_action = [obs_data.legal_action for obs_data in list_obs_data]
        lstm_cell = [obs_data.lstm_cell for obs_data in list_obs_data]
        lstm_hidden = [obs_data.lstm_hidden for obs_data in list_obs_data]

        input_list = [np.array(feature), np.array(lstm_cell), np.array(lstm_hidden)]
        torch_inputs = [torch.from_numpy(nparr).to(device=self.device, dtype=torch.float32) for nparr in input_list]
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
        # Prediction function, usually called during training
        # Returns a random sampling action
        # 预测函数，通常在训练时调用，返回随机采样动作
        obs_data = self.observation_process(observation)
        act_data = self._model_inference([obs_data])[0]
        self.update_status(obs_data, act_data)
        action = self.action_process(observation, act_data, True)
        return action

    def exploit(self, observation):
        # Exploitation function, usually called during evaluation
        # Returns the action with the highest probability
        # 利用函数，在评估时调用，返回最大概率动作
        obs_data = self.observation_process(observation)
        act_data = self._model_inference([obs_data])[0]
        self.update_status(obs_data, act_data)
        d_action = self.action_process(observation, act_data, False)
        return d_action

    def observation_process(self, observation):
        self.info.update(observation)
        self._log_buff_mark_ids(observation)
        feature = self.obs_builder.build_observation(self.info)
        feature_vec, legal_action = (
            feature,
            observation["legal_action"],
        )
        return ObsData(
            feature=feature_vec, legal_action=legal_action, lstm_cell=self.lstm_cell, lstm_hidden=self.lstm_hidden
        )

    def _log_buff_mark_ids(self, observation):
        frame_state = observation["frame_state"]
        frame_no = frame_state["frame_no"]
        for hero in frame_state["hero_states"]:
            hero_id = hero.get("config_id")
            camp = hero.get("camp")
            buff_state = hero.get("buff_state") or {}
            for buff in buff_state.get("buff_skills", []):
                buff_id = buff.get("configId", buff.get("config_id"))
                if buff_id is None:
                    continue
                key = (hero_id, int(buff_id))
                if key in self._seen_buff_skill_ids:
                    continue
                self._seen_buff_skill_ids.add(key)
                known = int(buff_id) in Args.BUFFS
                if not known:
                    self._log_runtime_scan(
                        f"[BUFF_SCAN] frame={frame_no} hero_id={hero_id} camp={camp} "
                        f"buff_skill_id={int(buff_id)} known={known}"
                    )

            for mark in buff_state.get("buff_marks", []):
                mark_id = mark.get("configId", mark.get("config_id"))
                if mark_id is None:
                    continue
                layer = int(mark.get("layer", 0) or 0)
                key = (hero_id, int(mark_id))
                if layer <= self._seen_buff_mark_layers.get(key, -1):
                    continue
                self._seen_buff_mark_layers[key] = layer
                configured_layer = Args.MARK_ID_LAYERS.get(int(mark_id))
                if configured_layer is None or layer > configured_layer:
                    self._log_runtime_scan(
                        f"[BUFF_SCAN] frame={frame_no} hero_id={hero_id} camp={camp} "
                        f"buff_mark_id={int(mark_id)} layer={layer} configured_layer={configured_layer}"
                    )

    def _log_runtime_scan(self, message):
        message = f"[debug]{message}"
        if self.logger is not None:
            self.logger.info(message)
        else:
            print(message)

    def action_process(self, observation, act_data, is_stochastic):
        if is_stochastic:
            # Use stochastic sampling action
            # 采用随机采样动作 action
            return act_data.action
        else:
            # Use the action with the highest probability
            # 采用最大概率动作 d_action
            return act_data.d_action

    def learn(self, list_sample_data):
        return self.algorithm.learn(list_sample_data)

    def save_model(self, path=None, id="1"):
        # To save the model, it can consist of multiple files, and it is important to ensure that
        #  each filename includes the "model.ckpt-id" field.
        # 保存模型, 可以是多个文件, 需要确保每个文件名里包括了model.ckpt-id字段
        path = path or "."
        os.makedirs(path, exist_ok=True)
        model_file_path = os.path.join(path, f"model.ckpt-{str(id)}.pkl")
        model_state_dict_cpu = {k: v.clone().cpu() for k, v in self.model.state_dict().items()}
        torch.save(model_state_dict_cpu, model_file_path)
        if self.logger:
            self.logger.info(f"save model {model_file_path} successfully")

    def load_model(self, path=None, id="1"):
        # When loading the model, you can load multiple files, and it is important to ensure that
        # each filename matches the one used during the save_model process.
        # 加载模型, 可以加载多个文件, 注意每个文件名需要和save_model时保持一致
        path = path or "."
        model_file_path = os.path.join(path, f"model.ckpt-{str(id)}.pkl")
        try:
            mtime = os.path.getmtime(model_file_path)
            cache_key = (model_file_path, mtime)
        except OSError:
            mtime = None
            cache_key = None
        if cache_key is not None and self.cur_model_name == cache_key:
            if self.logger:
                self.logger.info(f"current model is {model_file_path} (mtime={mtime}), so skip load model")
        else:
            load_dict = torch.load(model_file_path, map_location=self.device)
            self.model.load_state_dict(load_dict)
            if cache_key is not None:
                self.cur_model_name = cache_key
            if self.logger:
                self.logger.info(f"load model {model_file_path} (mtime={mtime}) successfully")

    def load_opponent_agent(self, id="1"):
        # Framework provides loading opponent agent function, no need to implement function content
        # 框架提供的加载对手模型功能，无需实现函数内容
        pass

    def update_status(self, obs_data, act_data):
        self.obs_data = obs_data
        self.act_data = act_data
        self.lstm_cell = act_data.lstm_cell
        self.lstm_hidden = act_data.lstm_hidden

    def _sample_masked_action(self, logits, legal_action):
        """
        Sample actions from predicted logits and legal actions
        return: probability, stochastic and deterministic actions with additional list
        """
        """
        从预测的logits和合法动作中采样动作
        返回：以列表形式概率、随机和确定性动作
        """

        prob_list = []
        d_prob_list = []
        action_list = []
        d_action_list = []
        label_split_size = [sum(self.label_size_list[: index + 1]) for index in range(len(self.label_size_list))]
        legal_action = self._expand_flat_legal_action(legal_action)
        legal_action_split_size = [
            sum(self.legal_action_size[: index + 1]) for index in range(len(self.legal_action_size))
        ]
        legal_actions = np.split(legal_action, legal_action_split_size[:-1])
        logits_split = np.split(logits, label_split_size[:-1])
        for index in range(0, len(self.label_size_list) - 1):
            probs = self._legal_soft_max(logits_split[index], legal_actions[index])
            prob_list += list(probs)
            d_prob_list += list(probs)
            sample_action = self._legal_sample(probs, use_max=False)
            action_list.append(sample_action)
            d_action = self._legal_sample(probs, use_max=True)
            d_action_list.append(d_action)

        # deals with the last prediction, target
        # 处理最后的预测，目标
        index = len(self.label_size_list) - 1
        target_legal_action_o = np.reshape(
            legal_actions[index],
            [
                self.legal_action_size[0],
                self.legal_action_size[-1] // self.legal_action_size[0],
            ],
        )
        one_hot_actions = np.eye(self.label_size_list[0])[action_list[0]]
        one_hot_actions = np.reshape(one_hot_actions, [self.label_size_list[0], 1])
        target_legal_action = np.sum(target_legal_action_o * one_hot_actions, axis=0)

        legal_actions[index] = target_legal_action
        probs = self._legal_soft_max(logits_split[-1], target_legal_action)
        prob_list += list(probs)
        sample_action = self._legal_sample(probs, use_max=False)
        action_list.append(sample_action)

        one_hot_actions = np.eye(self.label_size_list[0])[d_action_list[0]]
        one_hot_actions = np.reshape(one_hot_actions, [self.label_size_list[0], 1])
        target_legal_action_d = np.sum(target_legal_action_o * one_hot_actions, axis=0)

        probs = self._legal_soft_max(logits_split[-1], target_legal_action_d)
        d_prob_list += list(probs)

        d_action = self._legal_sample(probs, use_max=True)
        d_action_list.append(d_action)

        return [prob_list], [d_prob_list], action_list, d_action_list

    def _expand_flat_legal_action(self, legal_action):
        """Flat (85) or V61 conditioned (184); latter matches split layout used in _sample_masked_action."""
        legal_action = np.asarray(legal_action, dtype=np.float32).reshape(-1)
        flat_size = sum(self.label_size_list)
        target_size = self.label_size_list[-1]
        top_size = self.label_size_list[0]
        conditioned_size = flat_size - target_size + target_size * top_size

        if legal_action.size == conditioned_size:
            return legal_action
        if legal_action.size == flat_size:
            fix_part = legal_action[:-target_size]
            target_part = legal_action[-target_size:]
            return np.concatenate([fix_part, np.tile(target_part, top_size)], axis=0)
        if self.logger:
            self.logger.warning(
                f"legal_action size {legal_action.size} unexpected, fallback to all-legal mask "
                f"(expected {flat_size} or {conditioned_size})"
            )
        return np.ones([conditioned_size], dtype=np.float32)

    def _legal_soft_max(self, input_hidden, legal_action):
        _lsm_const_w, _lsm_const_e = 1e20, 1e-5
        _lsm_const_e = 0.00001
        input_hidden = np.asarray(input_hidden, dtype=np.float64).reshape(-1)
        legal_action = np.asarray(legal_action, dtype=np.float64).reshape(-1)
        if legal_action.size != input_hidden.size:
            legal_action = np.ones_like(input_hidden, dtype=np.float64)
        if np.sum(legal_action) <= 0:
            legal_action = np.ones_like(input_hidden, dtype=np.float64)

        tmp = input_hidden - _lsm_const_w * (1.0 - legal_action)
        tmp_max = np.max(tmp, keepdims=True)
        tmp = np.clip(tmp - tmp_max, -_lsm_const_w, 1)
        tmp = (np.exp(tmp) + _lsm_const_e) * legal_action
        probs = tmp / np.sum(tmp, keepdims=True)
        return self._normalize_probs(probs)

    def _legal_sample(self, probs, legal_action=None, use_max=False):
        # Sample with probability, input probs should be 1D array
        # 根据概率采样，输入的probs应该是一维数组
        probs = self._normalize_probs(probs)
        if use_max:
            return np.argmax(probs)

        return int(np.random.choice(len(probs), p=probs))

    @staticmethod
    def _normalize_probs(probs):
        probs = np.asarray(probs, dtype=np.float64).reshape(-1)
        probs = np.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
        probs = np.clip(probs, 0.0, 1.0)
        total = float(np.sum(probs))
        if total <= 0:
            probs = np.ones_like(probs, dtype=np.float64) / max(probs.size, 1)
        else:
            probs = probs / total
        if probs.size > 1:
            prefix_sum = float(np.sum(probs[:-1]))
            if prefix_sum >= 1.0:
                probs[:-1] *= (1.0 - 1e-12) / prefix_sum
            probs[-1] = max(0.0, 1.0 - float(np.sum(probs[:-1])))
        elif probs.size == 1:
            probs[0] = 1.0
        return probs
