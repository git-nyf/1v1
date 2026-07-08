#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


import os
import time
import random
from agent_ppo.feature.definition import (
    sample_process,
    build_frame,
    FrameCollector,
    NONE_ACTION,
)
from agent_ppo.conf.conf import Config, GameConfig
from agent_ppo.workflow.env_conf_manager import EnvConfManager
from tools.model_pool_utils import get_valid_model_pool
from tools.metrics_utils import get_training_metrics
from agent_ppo.workflow.lineup_heros import lineup_iterator_roundrobin_camp_heroes


def workflow(envs, agents, logger=None, monitor=None, *args, **kwargs):
    # Whether the agent is training, corresponding to do_predicts
    # 智能体是否进行训练
    do_learns = [True] * len(agents)
    last_save_model_time = time.time()

    # Create environment configuration manager instance
    # 创建对局配置管理器实例
    env_conf_manager = EnvConfManager(
        config_path="agent_ppo/conf/train_env_conf.toml",
        logger=logger,
    )

    # Create EpisodeRunner instance
    # 创建 EpisodeRunner 实例
    episode_runner = EpisodeRunner(
        env=envs[0],
        agents=agents,
        logger=logger,
        monitor=monitor,
        env_conf_manager=env_conf_manager,
    )

    while True:
        # Run episodes and collect data
        # 运行对局并收集数据
        for g_data in episode_runner.run_episodes():
            for index, (d_learn, agent) in enumerate(zip(do_learns, agents)):
                if d_learn and len(g_data[index]) > 0:
                    # The learner trains in a while true loop, here learn actually sends samples
                    # learner 采用 while true 训练，此处 learn 实际为发送样本
                    _send_or_learn(agent, g_data[index])
            g_data.clear()

            now = time.time()
            if now - last_save_model_time > GameConfig.MODEL_SAVE_INTERVAL:
                agents[0].save_model()
                last_save_model_time = now


def _send_or_learn(agent, samples):
    try:
        return agent.send_sample_data(samples)
    except (RuntimeError, AttributeError) as e:
        if isinstance(e, RuntimeError) and "send_sample_data" not in str(e):
            raise
        return agent.learn(samples)


class EpisodeRunner:
    def __init__(self, env, agents, logger, monitor, env_conf_manager):
        self.env = env
        self.agents = agents
        self.logger = logger
        self.monitor = monitor
        self.env_conf_manager = env_conf_manager
        self.agent_num = len(agents)
        if self.agent_num not in (1, 2):
            raise ValueError(f"King 1v1 PPO supports 1 or 2 agents, got {self.agent_num}")
        self.episode_cnt = 0
        self.predict_success_count = 0
        self.load_model_success_count = 0
        self.last_report_monitor_time = 0
        self.last_report_train_reward_monitor_time = 0
        self.lineup_iter = lineup_iterator_roundrobin_camp_heroes(GameConfig.CAMP_HEROES)
        self.agent_env_slots = list(range(self.agent_num))
    def run_episodes(self):
        # Single environment process
        # 单局流程
        while True:
            # Retrieving training metrics
            # 获取训练中的指标
            training_metrics = get_training_metrics()
            if training_metrics:
                for key, value in training_metrics.items():
                    if key == "env":
                        for env_key, env_value in value.items():
                            self.logger.info(f"training_metrics {key} {env_key} is {env_value}")
                    else:
                        self.logger.info(f"training_metrics {key} is {value}")

            # Update environment configuration
            # Can use a list of length 2 to pass in the lineup id of the current game
            # 更新对局配置, 可以用长度为2的列表传入当前对局的阵容id
            current_lineup = next(self.lineup_iter)
            usr_conf, is_eval, monitor_side = self.env_conf_manager.update_config(current_lineup)
            # 2026 新增: 在 env.reset() 之前调用 agent.init_config 选择召唤师技能。
            # 先 update_config 拿到本局 monitor_side，再注入技能，兼容平台只创建
            # 1 个 Agent 的分布式采样进程。
            summoner_skill_ids = self._call_init_config(current_lineup, monitor_side)

            # Start a new environment
            # 启动新对局，返回初始环境状态
            env_obs = self.env.reset(usr_conf=usr_conf)
            if self._handle_disaster_recovery(env_obs):
                break
            observation = env_obs["observation"]
            self._validate_observation_protocol(observation)

            # Reset agents
            # 重置智能体
            self.reset_agents(observation)
            monitor_report_idx = self._monitor_report_agent_idx(monitor_side)

            # Reset environment frame collector
            # 重置环境帧收集器
            frame_collector = FrameCollector(self.agent_num)

            # Game variables
            # 对局变量
            self.episode_cnt += 1
            frame_no = 0
            reward_sum_dict = {
                'reward_sum': [0] * self.agent_num,
                'hp_point_weight': [0] * self.agent_num,
                'kill_weight': [0] * self.agent_num,
                'death_weight': [0] * self.agent_num,
                'money_weight': [0] * self.agent_num,
                'last_hit_weight': [0] * self.agent_num,
                'tower_hp_point_weight': [0] * self.agent_num,
                'tower_destroy_weight': [0] * self.agent_num,
                'safe_siege_weight': [0] * self.agent_num,
                'forward_weight': [0] * self.agent_num,
            }
            is_train_test = os.environ.get("is_train_test", "False").lower() == "true"
            self.logger.info(f"Episode {self.episode_cnt} start, usr_conf is {usr_conf}")

            # Reward initialization
            # 回报初始化
            for i, (do_sample, agent) in enumerate(zip(self.do_samples, self.agents)):
                if do_sample:
                    agent_obs = self._agent_observation(observation, i)
                    reward = agent.reward_manager.result(agent_obs["frame_state"])
                    agent_obs["reward"] = reward
                    for key in reward_sum_dict.keys():
                        reward_sum_dict[key][i] += reward.get(key, 0)


            while True:
                # Initialize the default actions. If the agent does not make a decision, env.step uses the default action.
                # 初始化默认的actions，如果智能体不进行决策，则env.step使用默认action
                actions = [list(NONE_ACTION) for _ in range(self._env_action_count(observation))]

                for index, (do_predict, do_sample, agent) in enumerate(
                    zip(self.do_predicts, self.do_samples, self.agents)
                ):
                    if do_predict:
                        agent_obs = self._agent_observation(observation, index)
                        if not self._can_control(agent_obs):
                            continue
                        try:
                            raw_action = agent.predict(agent_obs) if not is_eval else agent.exploit(agent_obs)
                        except Exception as e:
                            if self.logger:
                                self.logger.error(f"agent_{index} predict/exploit failed, fallback NONE_ACTION: {e}")
                            raw_action = list(NONE_ACTION)
                        actions[self._agent_env_slot(index)] = self._action_from_result(raw_action)
                        self.predict_success_count += 1

                        # Only sample when do_sample=True and is_eval=False
                        # 评估对局数据不采样，不是训练中最新模型产生的数据不采样
                        if not is_eval and do_sample:
                            frame = build_frame(agent, agent_obs)
                            if frame is not None:
                                frame_collector.save_frame(frame, agent_id=index)

                # Step forward
                # 推进环境到下一帧，得到新的状态
                env_reward, env_obs = self.env.step(actions)
                if self._handle_disaster_recovery(env_obs):
                    break
                frame_no = env_obs["frame_no"]
                observation = env_obs["observation"]
                self._validate_observation_protocol(observation)
                terminated = env_obs["terminated"]
                truncated = env_obs["truncated"]
                # Reward generation
                # 计算回报，作为当前环境状态observation的一部分
                for i, (do_sample, agent) in enumerate(zip(self.do_samples, self.agents)):
                    if do_sample:
                        agent_obs = self._agent_observation(observation, i)
                        reward = agent.reward_manager.result(agent_obs["frame_state"])
                        agent_obs["reward"] = reward
                        for key in reward_sum_dict.keys():
                            reward_sum_dict[key][i] += reward.get(key, 0)

                now = time.time()
                if self.monitor and now - self.last_report_monitor_time >= 60:
                    monitor_data = {
                        "actor_predict_succ_cnt": self.predict_success_count,
                        "actor_load_last_model_succ_cnt": self.load_model_success_count,
                    }
                    self.monitor.put_data({os.getpid(): monitor_data})
                    self.last_report_monitor_time = now

                # Normal end or timeout exit, run train_test will exit early
                # 正常结束或超时退出，运行train_test时会提前退出
                is_timeout = truncated or (
                    is_train_test and frame_no >= GameConfig.TRAIN_TEST_MAX_FRAMES and not terminated
                )
                is_gameover = terminated or is_timeout
                if is_gameover:
                    self.logger.info(
                        f"episode_{self.episode_cnt} terminated in fno_{frame_no}, truncated:{is_timeout}, eval:{is_eval}, reward_sum:{reward_sum_dict['reward_sum'][monitor_report_idx]}"
                    )
                    # Reward for saving the last state of the environment
                    # 保存环境最后状态的reward
                    for i, (do_sample, agent) in enumerate(zip(self.do_samples, self.agents)):
                        if not is_eval and do_sample:
                            terminal_obs = self._agent_observation(observation, i)
                            frame_collector.save_last_frame(
                                agent_id=i,
                                reward=(
                                    terminal_obs["reward"]["reward_sum"]
                                    + self._terminal_outcome_reward(terminal_obs, is_timeout)
                                ),
                            )

                    monitor_data = {}
                    if self.monitor and is_eval:
                        monitor_data["reward"] = round(reward_sum_dict['reward_sum'][monitor_report_idx], 2)
                        monitor_data["diy_5"] = round(reward_sum_dict['hp_point_weight'][monitor_report_idx], 2)
                        self.monitor.put_data({os.getpid(): monitor_data})
                    
                    now = time.time()
                    if self.monitor and not is_eval and now - self.last_report_train_reward_monitor_time >= 60:
                        for i, do_sample in enumerate(self.do_samples):
                            if do_sample:
                                monitor_data['diy_1'] = round(reward_sum_dict['reward_sum'][i], 2)
                                monitor_data['diy_2'] = round(reward_sum_dict['hp_point_weight'][i], 2)
                                monitor_data['diy_3'] = round(reward_sum_dict['money_weight'][i], 2)
                                monitor_data['diy_4'] = round(reward_sum_dict['tower_hp_point_weight'][i], 2)
                                monitor_data['tower_destroy_reward'] = round(
                                    reward_sum_dict['tower_destroy_weight'][i], 2
                                )
                                monitor_data['safe_siege_reward'] = round(reward_sum_dict['safe_siege_weight'][i], 2)
                                monitor_data['forward_reward'] = round(reward_sum_dict['forward_weight'][i], 2)
                                self.monitor.put_data({os.getpid(): monitor_data})
                                break
                        self.last_report_train_reward_monitor_time = now

                    # ── env 环境指标：每局都 put_data，不做 60s 节流 ──
                    # 文档 L274-282 明确：win_rate / self_tower_hp / enemy_tower_hp /
                    # frame / money_per_frame / kill / death / hurt_by_hero / hurt_to_hero
                    # 必须由用户代码 push（带 model_id label 区分 selfplay / common_ai /
                    # {model_id}），平台不会自动生成。否则面板永远是兜底默认值（胜率 0.5
                    # 塔血 12000 kill 0），训练完全无法判断模型水平。
                    # 必须每局 put_data：单局是平台聚合（avg）最小数据点，节流会丢短局。
                    if self.monitor:
                        episode_metrics = self._collect_episode_metrics(
                            self._observation_by_slot(observation, monitor_side),
                            frame_no=frame_no,
                            truncated=is_timeout,
                        )
                        env_metrics_data = {
                            "win_rate": round(float(episode_metrics["win_rate"]), 4),
                            "self_tower_hp": round(float(episode_metrics["self_tower_hp"]), 1),
                            "enemy_tower_hp": round(float(episode_metrics["enemy_tower_hp"]), 1),
                            "frame": int(episode_metrics["frame"]),
                            "kill": float(episode_metrics["kill"]),
                            "death": float(episode_metrics["death"]),
                            "money_per_frame": round(float(episode_metrics["money_per_frame"]), 4),
                            "hurt_to_hero": round(float(episode_metrics["hurt_to_hero"]), 4),
                            "hurt_by_hero": round(float(episode_metrics["hurt_by_hero"]), 4),
                        }
                        # model_id label 决定平台面板归属：
                        #   - is_eval=True → eval_opponent_type（"common_ai" / {model_id}）
                        #   - is_eval=False → 训练对手（selfplay / {model_id}）
                        if is_eval:
                            opponent_label = self.env_conf_manager.get_eval_opponent_type()
                        else:
                            opponent_label = self.env_conf_manager.get_opponent_agent()
                        self.monitor.put_data(
                            {
                                os.getpid(): env_metrics_data,
                                "model_id": str(opponent_label),
                            }
                        )

                    # Sample process
                    # 进行样本处理，准备训练
                    if len(frame_collector) > 0 and not is_eval:
                        list_agents_samples = sample_process(frame_collector)
                        yield list_agents_samples
                    break

    def _call_init_config(self, current_lineup, monitor_side):
        """Call init_config before env.reset and write 2026 summoner_skill_id."""
        summoner_skill_ids = [self._random_summoner_skill_id(), self._random_summoner_skill_id()]
        camp_keys = ("blue_camp", "red_camp")
        if self.agent_num == 1:
            local_camp_idx = self._camp_index_from_slot(monitor_side)
            camp_agent_pairs = [(0, self.agents[0]), (1, self.agents[0])]
        else:
            local_camp_idx = 0
            camp_agent_pairs = [(agent_idx, agent) for agent_idx, agent in enumerate(self.agents[:2])]

        for camp_idx, agent in camp_agent_pairs:
            camp_idx = 0 if camp_idx <= 0 else 1
            my_hero_id = int(current_lineup[camp_idx])
            opponent_hero_id = int(current_lineup[1 - camp_idx])
            setattr(agent, "init_camp_index", camp_idx)
            config_data = {
                "camp_index": camp_idx,
                "my_camp": camp_keys[camp_idx],
                "my_hero_id": my_hero_id,
                "my_heroes": [my_hero_id],
                "opponent_heroes": [opponent_hero_id],
                "lineups": list(current_lineup),
            }
            skill_id = self._skill_id_from_init_result(agent.init_config(config_data))
            summoner_skill_ids[camp_idx] = skill_id

        if self.agent_num == 1:
            local_camp_idx = 0 if local_camp_idx <= 0 else 1
            setattr(self.agents[0], "init_camp_index", local_camp_idx)
            setattr(self.agents[0], "selected_skill_id", summoner_skill_ids[local_camp_idx])

        self.env_conf_manager.inject_summoner_skill_ids(summoner_skill_ids)
        if self.logger:
            self.logger.info(f"init_config summoner_skill_ids={summoner_skill_ids}, lineup={current_lineup}")
        return summoner_skill_ids

    @staticmethod
    def _skill_id_from_init_result(init_result):
        if isinstance(init_result, dict):
            values = [v for v in init_result.values() if v is not None]
            if values:
                return int(values[0])
            return EpisodeRunner._random_summoner_skill_id()
        try:
            return int(init_result)
        except (TypeError, ValueError):
            return EpisodeRunner._random_summoner_skill_id()

    @staticmethod
    def _random_summoner_skill_id():
        return random.choice(GameConfig.SUMMONER_SKILL_IDS)

    def reset_agents(self, observation):
        opponent_agent = self.env_conf_manager.get_opponent_agent()
        monitor_side = self.env_conf_manager.get_monitor_side()
        self._configure_agent_env_slots(observation, monitor_side)
        train_slot_idx = 0 if self.agent_num == 1 else self._local_agent_idx_for_slot(monitor_side)
        is_train_test = os.environ.get("is_train_test", "False").lower() == "true"

        # The 'do_predicts' specifies which agents are to perform model predictions.
        # do_predicts 指定哪些智能体要进行模型预测
        # The 'do_samples' specifies which agents are to perform training sampling.
        # do_samples 指定哪些智能体要进行训练采样
        n = len(self.agents)
        self.do_predicts = [True] * n
        self.do_samples = [True] * n

        # Load model according to the configuration
        # 根据对局配置加载模型
        for i, agent in enumerate(self.agents):
            # Report the latest model in the training camp to the monitor
            # 训练中最新模型所在阵营上报监控
            if i == train_slot_idx:
                # monitor_side uses the latest model
                # monitor_side 使用最新模型
                agent.load_model(id="latest")
            else:
                if opponent_agent == "common_ai":
                    # common_ai does not need to load a model, no need to predict
                    # 如果对手是 common_ai 则不需要加载模型, 也不需要进行预测
                    self.do_predicts[i] = False
                    self.do_samples[i] = False
                elif opponent_agent == "selfplay":
                    # Training model, "latest" - latest model, "random" - random model from the model pool
                    # 加载训练过的模型，可以选择最新模型，也可以选择随机模型 "latest" - 最新模型, "random" - 模型池中随机模型
                    agent.load_model(id="latest")
                    self.load_model_success_count += 1
                else:
                    # Opponent model, model_id is checked from kaiwu.json
                    # 选择kaiwu.json中设置的对手模型, model_id 即 opponent_agent，必须设置正确否则报错
                    eval_candidate_model = get_valid_model_pool(self.logger)
                    if int(opponent_agent) not in eval_candidate_model:
                        raise Exception(f"opponent_agent model_id {opponent_agent} not in {eval_candidate_model}")
                    else:
                        if is_train_test:
                            # Run train_test, cannot get opponent agent, so replace with latest model
                            # 运行 train_test 时, 无法获取到对手模型，因此将替换为最新模型
                            self.logger.info(f"Run train_test, cannot get opponent agent, so replace with latest model")
                            agent.load_model(id="latest")
                        else:
                            agent.load_opponent_agent(id=opponent_agent)
                        self.do_samples[i] = False
            # Reset agent
            # 重置agent
            agent.reset(self._agent_observation(observation, i))

    @staticmethod
    def _numeric_observation_slots(observation):
        slots = []
        for key in observation.keys():
            try:
                slots.append(int(key))
            except (TypeError, ValueError):
                continue
        return sorted(set(slots))

    @staticmethod
    def _observation_by_slot(observation, slot):
        for key in (str(slot), slot):
            if key in observation:
                return observation[key]
        if len(observation) == 1:
            return next(iter(observation.values()))
        raise KeyError(f"observation slot {slot} not found, keys={list(observation.keys())}")

    def _configure_agent_env_slots(self, observation, monitor_side):
        slots = self._numeric_observation_slots(observation)
        if self.agent_num == 1:
            monitor_slot = int(monitor_side)
            if monitor_slot in slots:
                self.agent_env_slots = [monitor_slot]
            else:
                self.agent_env_slots = [slots[0] if slots else 0]
            return
        self.agent_env_slots = []
        for agent_idx in range(self.agent_num):
            if not slots or agent_idx in slots:
                self.agent_env_slots.append(agent_idx)
            else:
                self.agent_env_slots.append(slots[min(agent_idx, len(slots) - 1)])

    def _agent_env_slot(self, agent_idx):
        if agent_idx < len(self.agent_env_slots):
            return self.agent_env_slots[agent_idx]
        return agent_idx

    def _agent_observation(self, observation, agent_idx):
        return self._observation_by_slot(observation, self._agent_env_slot(agent_idx))

    def _local_agent_idx_for_slot(self, slot):
        try:
            return self.agent_env_slots.index(int(slot))
        except ValueError:
            return min(int(slot), max(self.agent_num - 1, 0))

    def _monitor_report_agent_idx(self, slot):
        try:
            return self._local_agent_idx_for_slot(slot)
        except KeyError:
            return 0

    @staticmethod
    def _camp_index_from_slot(slot):
        return 0 if int(slot) <= 0 else 1

    def _env_action_count(self, observation):
        slots = self._numeric_observation_slots(observation)
        if slots:
            return max(max(slots) + 1, self.agent_num)
        return max(len(observation), self.agent_num)

    @staticmethod
    def _validate_observation_protocol(observation):
        slots = EpisodeRunner._numeric_observation_slots(observation)
        if not slots:
            raise KeyError(f"no numeric observation slots found, keys={list(observation.keys())}")

        labels = Config.LABEL_SIZE_LIST
        legal_flat = sum(labels)
        legal_conditioned = legal_flat - labels[-1] + labels[-1] * labels[0]
        button_size = labels[0]
        head_count = len(labels)
        for slot in slots:
            player_obs = EpisodeRunner._observation_by_slot(observation, slot)
            frame_state = player_obs["frame_state"]
            frame_state["hero_states"]
            frame_state["npc_states"]

            legal_action = player_obs["legal_action"]
            la_len = len(legal_action)
            if la_len == 0:
                continue
            if la_len not in (legal_flat, legal_conditioned):
                raise ValueError(
                    f"observation[{slot}] legal_action must be {legal_flat} (flat) or "
                    f"{legal_conditioned} (conditioned), got {la_len}"
                )

            sub_action_mask = player_obs["sub_action_mask"]
            if not isinstance(sub_action_mask, (dict, list, tuple)) or len(sub_action_mask) != button_size:
                raise ValueError(
                    f"observation[{slot}] sub_action_mask must be {button_size}x{head_count}, "
                    f"got {type(sub_action_mask).__name__} len={len(sub_action_mask) if hasattr(sub_action_mask, '__len__') else 'NA'}"
                )
            for button in range(button_size):
                if isinstance(sub_action_mask, dict):
                    mask = sub_action_mask.get(str(button), sub_action_mask.get(button))
                else:
                    mask = sub_action_mask[button]
                if mask is None:
                    raise ValueError(f"observation[{slot}] sub_action_mask missing button {button}")
                if len(mask) != head_count:
                    raise ValueError(
                        f"observation[{slot}] sub_action_mask[{button}] must have {head_count} heads, got {len(mask)}"
                    )

    @staticmethod
    def _action_from_result(result):
        if isinstance(result, tuple) and result:
            result = result[0]
        while isinstance(result, list) and len(result) == 1 and (
            result[0] is None or isinstance(result[0], (list, tuple))
        ):
            result = result[0]
        if result is None:
            return list(NONE_ACTION)
        if isinstance(result, tuple):
            result = list(result)
        if not (isinstance(result, list) and len(result) == len(NONE_ACTION)):
            return list(NONE_ACTION)
        if any(x is None for x in result):
            return list(NONE_ACTION)
        return [int(x) for x in result]

    @staticmethod
    def _can_control(player_obs):
        legal_action = player_obs.get("legal_action", [])
        return legal_action is not None and len(legal_action) > 0

    @staticmethod
    def _camp_id(camp):
        if camp is None:
            return None
        return int(camp)

    @staticmethod
    def _same_camp(a, b):
        camp_a = EpisodeRunner._camp_id(a)
        camp_b = EpisodeRunner._camp_id(b)
        return camp_a is not None and camp_a == camp_b

    @staticmethod
    def _observer_camp(player_obs):
        camp = player_obs.get("player_camp", player_obs.get("camp"))
        if camp is not None:
            return camp
        player_id = player_obs.get("player_id")
        frame_state = player_obs.get("frame_state", {}) or {}
        for hero in frame_state.get("hero_states", []) or []:
            if hero.get("runtime_id") == player_id:
                return hero.get("camp")
        return None

    @staticmethod
    def _terminal_outcome_reward(player_obs, truncated):
        """Terminal shaping: winning by tower is valuable; timing out is not."""
        self_tower_rate, enemy_tower_rate = EpisodeRunner._tower_hp_rates(player_obs)
        win_flag = player_obs.get("win")
        if win_flag == 1:
            return GameConfig.TERMINAL_WIN_REWARD
        if win_flag == 0 and not truncated:
            return GameConfig.TERMINAL_LOSE_REWARD
        if enemy_tower_rate is not None and enemy_tower_rate <= 0.0:
            return GameConfig.TERMINAL_WIN_REWARD
        if self_tower_rate is not None and self_tower_rate <= 0.0:
            return GameConfig.TERMINAL_LOSE_REWARD
        if not truncated:
            return 0.0

        if self_tower_rate is not None and enemy_tower_rate is not None:
            tower_lead = max(-1.0, min(1.0, self_tower_rate - enemy_tower_rate))
        else:
            tower_lead = 0.0
        timeout_reward = GameConfig.TIMEOUT_BASE_PENALTY + GameConfig.TIMEOUT_TOWER_LEAD_SCALE * tower_lead
        return min(0.0, timeout_reward)

    @staticmethod
    def _tower_hp_rates(player_obs):
        my_camp = EpisodeRunner._observer_camp(player_obs)
        self_tower_rate, enemy_tower_rate = None, None
        frame_state = player_obs.get("frame_state", {}) or {}
        for npc in frame_state.get("npc_states", []) or []:
            sub_type = npc.get("sub_type")
            if sub_type != "ACTOR_SUB_TOWER" and sub_type != 21:
                continue
            hp_rate = float(npc.get("hp", 0)) / max(float(npc.get("max_hp") or 1), 1.0)
            if EpisodeRunner._same_camp(npc.get("camp"), my_camp):
                self_tower_rate = hp_rate
            else:
                enemy_tower_rate = hp_rate
        return self_tower_rate, enemy_tower_rate

    def _handle_disaster_recovery(self, env_obs):
        # Handle disaster recovery logic
        # 处理容灾逻辑
        extra_info = env_obs.get("extra_info", env_obs) if isinstance(env_obs, dict) else {}
        result_code = extra_info.get("result_code", 0)
        result_message = extra_info.get("result_message", "")
        if result_code < 0:
            self.logger.error(f"Env run error, result_code: {result_code}, result_message: {result_message}")
            raise RuntimeError(result_message)
        elif result_code > 0:
            return True
        return False

    @staticmethod
    def _collect_episode_metrics(player_obs, frame_no=0, truncated=False):
        """从终局帧提取文档定义的 env 面板 9 个指标（monitor_side 视角）。

        Args:
            player_obs: observation[monitor_side]，含 player_camp / player_id / frame_state / win
            frame_no: 终局帧号（=对局总帧数）
            truncated: 是否超时

        Returns:
            dict: 9 个 env 指标
                - win_rate: 胜=1 / 败=0 / 超时/未判定=0.5
                - self_tower_hp / enemy_tower_hp: monitor_side 视角双方塔血
                - frame: 总帧数
                - money_per_frame: monitor_side 累计金币 / 总帧数
                - kill / death: monitor_side 英雄击杀/死亡次数
                - hurt_to_hero / hurt_by_hero: monitor_side 视角对/受英雄总伤害 / 总帧数

        字段命名（按 2026 文档 L510-565 协议）：
            - hero / npc 都是 **扁平结构**（runtime_id / camp / hp / max_hp / sub_type 直接在顶层）
            - 计数字段是 **snake_case**：kill_cnt / dead_cnt / money_cnt /
              total_hurt_to_hero / total_be_hurt_by_hero
            - 旧协议的嵌套 Actor 结构已不再使用
            - 与 agent_diy/workflow/train_workflow.py::_collect_episode_metrics 保持一致

        实现说明：
            - 直接从 frame_state 拉数据，不依赖任何缓存（PPO workflow 不缓存终局单位）
            - hp / hurt 等字段缺失时给 0 / 兜底值，避免 KeyError
        """
        my_camp = EpisodeRunner._observer_camp(player_obs)
        player_id = player_obs.get("player_id")
        frame_state = player_obs.get("frame_state", {}) or {}

        # 定位 monitor_side 英雄与敌方英雄（hero 扁平结构，camp/runtime_id 直接在顶层）
        main_hero, enemy_hero = None, None
        for hero in frame_state.get("hero_states", []) or []:
            hero_camp = hero.get("camp")
            # 优先按 player_id 精确匹配（避免 camp 字符串/整型差异）
            if player_id is not None and hero.get("runtime_id") == player_id:
                main_hero = hero
                if my_camp is None:
                    my_camp = hero_camp
            elif my_camp is not None and EpisodeRunner._same_camp(hero_camp, my_camp):
                main_hero = hero
            else:
                enemy_hero = hero

        # 定位双方防御塔（sub_type 可能是字符串 'ACTOR_SUB_TOWER' 或 int 枚举）
        main_tower_hp, enemy_tower_hp = None, None
        for npc in frame_state.get("npc_states", []) or []:
            sub_type = npc.get("sub_type", -1)
            if sub_type != "ACTOR_SUB_TOWER" and sub_type != 21:
                continue
            hp = float(npc.get("hp", 0))
            if EpisodeRunner._same_camp(npc.get("camp"), my_camp):
                main_tower_hp = hp
            else:
                enemy_tower_hp = hp

        # win_rate：先看塔血，再看 win 字段，最后看 truncated
        if enemy_tower_hp is not None and enemy_tower_hp <= 0:
            win_rate = 1.0
        elif main_tower_hp is not None and main_tower_hp <= 0:
            win_rate = 0.0
        elif truncated:
            win_rate = 0.5
        else:
            win_flag = player_obs.get("win", None)
            win_rate = 1.0 if win_flag == 1 else (0.0 if win_flag == 0 else 0.5)

        # 如果终局只给 win 字段但缺失被摧毁塔对象，用胜负补齐塔血。
        if not truncated and win_rate == 1.0 and enemy_tower_hp is None:
            enemy_tower_hp = 0.0
        elif not truncated and win_rate == 0.0 and main_tower_hp is None:
            main_tower_hp = 0.0
        if main_tower_hp is None:
            main_tower_hp = 0.0
        if enemy_tower_hp is None:
            enemy_tower_hp = 0.0

        # 英雄统计（snake_case 2026 文档协议；main_hero 可能为 None，给安全默认）
        if main_hero is not None:
            kill = float(main_hero.get("kill_cnt", 0))
            death = float(main_hero.get("dead_cnt", 0))
            money = float(main_hero.get("money_cnt", main_hero.get("money", 0)))
            hurt_to_hero_total = float(main_hero.get("total_hurt_to_hero", 0))
            hurt_by_hero_total = float(main_hero.get("total_be_hurt_by_hero", 0))
        else:
            kill = death = money = hurt_to_hero_total = hurt_by_hero_total = 0.0

        denom = max(int(frame_no), 1)
        return {
            "win_rate": win_rate,
            "self_tower_hp": main_tower_hp,
            "enemy_tower_hp": enemy_tower_hp,
            "frame": int(frame_no),
            "money_per_frame": money / denom,
            "kill": kill,
            "death": death,
            "hurt_to_hero": hurt_to_hero_total / denom,
            "hurt_by_hero": hurt_by_hero_total / denom,
        }
