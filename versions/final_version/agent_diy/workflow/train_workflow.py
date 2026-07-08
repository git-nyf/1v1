#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


import collections
import os
import random
import time
from agent_diy.feature.definition import (
    sample_process,
    build_frame,
    FrameCollector,
    NONE_ACTION,
    lineup_iterator_weighted,
    get_and_reset_sub_action_mask_fail_closed_counts,
)
from agent_diy.conf.conf import GameConfig
from agent_diy.feature.feature_process.hero_process import _same_camp
from agent_diy.feature.feature_process.organ_process import _is_tower_subtype
from tools.env_conf_manager import EnvConfManager
from tools.model_pool_utils import get_valid_model_pool
from tools.metrics_utils import get_training_metrics
from common_python.utils.workflow_disaster_recovery import handle_disaster_recovery


def workflow(envs, agents, logger=None, monitor=None, *args, **kwargs):
    # 智能体是否进行训练（与 agents 数量对齐，避免分布式单进程只挂 1 个 Agent 时长度失配）
    do_learns = [True] * len(agents)
    last_save_model_time = time.time()

    # 创建对局配置管理器实例
    env_conf_manager = EnvConfManager(
        config_path="agent_diy/conf/train_env_conf.toml",
        logger=logger,
    )

    # 阵容加权采样（112:鲁班， 133:狄仁杰）。
    # ⚠️ 这里 lineup 用 (我方英雄, 对方英雄) 语义序，不是 (蓝, 红) 物理序！
    # workflow 里会根据下一帧的 monitor_side 把语义序映射到正确的蓝红位置，
    # 这样 auto_switch_monitor_side 翻转蓝红时，加权采样仍按"我方视角"生效。
    # LL : LD : DL : DD = 3 : 2 : 3 : 2（L=鲁班112, D=狄仁杰133；首位=我方）
    # 对称加权：镜像对局（LL/DD）权重略高，保证两英雄各自有稳定的自我对抗锚点；
    # 交叉对局（LD/DL）均衡分布，不偏重某一英雄。
    #   LL = 鲁班镜像（对称锚点）
    #   LD = 我鲁班 vs 对面狄仁杰
    #   DL = 我狄仁杰 vs 对面鲁班
    #   DD = 狄仁杰镜像（对称锚点）
    # 历史 bug：之前 lineup 直接当物理序传，被 auto_switch 平均成 1:3.5:3.5:2，
    # DL 实际只占 35% 不是设计的 60%，加权根本没生效（胜率监控横盘的根因）。
    lineup_iterator = lineup_iterator_weighted(
        [
            ([112, 112], 3),  # LL: 我鲁 vs 对鲁
            ([112, 133], 2),  # LD: 我鲁 vs 对狄
            ([133, 112], 3),  # DL: 我狄 vs 对鲁
            ([133, 133], 2),  # DD: 我狄 vs 对狄
        ]
    )

    # 创建 EpisodeRunner 实例
    episode_runner = EpisodeRunner(
        env=envs[0],
        agents=agents,
        logger=logger,
        monitor=monitor,
        env_conf_manager=env_conf_manager,
        lineup_iterator=lineup_iterator,
    )

    while True:
        # 运行对局并收集数据
        for g_data in episode_runner.run_episodes():
            for index, (d_learn, agent) in enumerate(zip(do_learns, agents)):
                if d_learn and len(g_data[index]) > 0:
                    # 训练进程侧常驻训练，此处 learn 实际为发送样本
                    _send_or_learn(agent, g_data[index])
            g_data.clear()

            now = time.time()
            if now - last_save_model_time > GameConfig.MODEL_SAVE_INTERVAL:
                agents[episode_runner.last_train_agent_idx].save_model()
                last_save_model_time = now


def _send_or_learn(agent, samples):
    try:
        return agent.send_sample_data(samples)
    except (RuntimeError, AttributeError) as e:
        if isinstance(e, RuntimeError) and "send_sample_data" not in str(e):
            raise
        return agent.learn(samples)


class EpisodeRunner:
    def __init__(self, env, agents, logger, monitor, env_conf_manager, lineup_iterator):
        self.env = env
        self.agents = agents
        self.logger = logger
        self.monitor = monitor
        self.env_conf_manager = env_conf_manager
        self.lineup_iterator = lineup_iterator
        self.agent_num = len(agents)
        self.episode_cnt = 0
        self.last_report_monitor_time = 0
        self.last_train_agent_idx = 0
        self.agent_env_slots = list(range(self.agent_num))
        # 课程晋级状态：滑动窗口胜率 + 一次性晋级开关。
        self._curriculum_win_history = collections.deque(maxlen=GameConfig.CURRICULUM_WIN_RATE_WINDOW)
        self._curriculum_promoted = False
        self._curriculum_promoted_episode = -1
        # v14：按召唤师技能统计胜率（滑窗最近 20 局）。
        # key = skill_id，deque 存最近 20 局的 outcome（0/0.5/1.0）。
        self._skill_recent_outcomes = collections.defaultdict(
            lambda: collections.deque(maxlen=20)
        )
        # v15：按 (我方英雄, 对方英雄) 阵容拆胜率。
        # key ∈ {"LL","LD","DL","DD"}（L=鲁班112, D=狄仁杰133）。
        # 只保留滑窗（最近 20 局），反映最新训练状态；混合训练面板不计 eval。
        self._lineup_recent_outcomes = collections.defaultdict(
            lambda: collections.deque(maxlen=20)
        )
        # v18：按阵容轮转注入 common_ai 的计数器（替代全局随机）。
        self._common_ai_lineup_counters = collections.defaultdict(int)
        # v18：per-lineup × per-opponent 拆分胜率。
        # key 格式如 "DL_cai" / "DL_sp" / "DL_eval"。
        # 拆分作用：诊断震荡来源——若 DL_sp 与 DL_cai 同步震 → reward/算法
        # 问题；只 sp 震 cai 稳 → selfplay 对手分布问题；只 cai 震 → 灾难性遗忘。
        self._lineup_opponent_recent_outcomes = collections.defaultdict(
            lambda: collections.deque(maxlen=20)
        )
        # 每局状态标记（run_episodes 每局开头重置）
        self._episode_is_common_ai = False
        self._episode_is_anchor = False

    def _log_info(self, message):
        if self.logger:
            self.logger.info(message)

    def _log_warning(self, message):
        if self.logger:
            self.logger.warning(message)

    def _load_model_checked(self, agent, model_id, role):
        loaded = agent.load_model(id=model_id)
        if loaded is False:
            self._log_warning(f"{role} load_model(id={model_id}) skipped or failed; continuing with current weights")
        return loaded

    def _call_init_config(self, usr_conf):
        """Call init_config on both agents to get summoner skill selections,
        then inject the results into usr_conf.
        调用双方 agent 的 init_config 获取召唤师技能选择，并注入 usr_conf。

        分布式下 aisrv 有时只创建 1 个 Agent，仅能跑一轮 init_config；环境在
        enable_select_skill=true 时要求蓝/红 lineup 均带 select_skill，故在
        agent 数不足 2 时先为双方写入默认技能占位，再由现有 Agent 覆盖己方。
        """
        if len(self.agents) < 2:
            for camp_key in ("blue_camp", "red_camp"):
                EnvConfManager.inject_select_skills(usr_conf, camp_key, None)

        blue_hero_ids, red_hero_ids = EnvConfManager.extract_hero_ids_from_usr_conf(usr_conf)

        camp_keys = ["blue_camp", "red_camp"]
        monitor_side = int(self.env_conf_manager.get_monitor_side())

        for agent_idx, agent in enumerate(self.agents):
            # 确定该 agent 控制哪个阵营
            if len(self.agents) == 1:
                camp_idx = monitor_side if monitor_side in (0, 1) else 0
                my_hero_ids = blue_hero_ids if camp_idx == 0 else red_hero_ids
                opponent_hero_ids = red_hero_ids if camp_idx == 0 else blue_hero_ids
                camp_key = camp_keys[camp_idx]
                is_training_side = True
            elif agent_idx == 0:
                my_hero_ids = blue_hero_ids
                opponent_hero_ids = red_hero_ids
                camp_key = camp_keys[0]
                is_training_side = (monitor_side == 0)
            else:
                my_hero_ids = red_hero_ids
                opponent_hero_ids = blue_hero_ids
                camp_key = camp_keys[1]
                is_training_side = (monitor_side == 1)

            config_data = {
                "my_camp": camp_key,
                "my_heroes": my_hero_ids,
                "opponent_heroes": opponent_hero_ids,
                "is_training_side": is_training_side,
                "hero_id": my_hero_ids[0] if my_hero_ids else 0,
            }

            select_skills = agent.init_config(config_data)
            EnvConfManager.inject_select_skills(usr_conf, camp_key, select_skills)
            self._log_info(f"Agent[{agent_idx}] init_config: camp={camp_key}, training={is_training_side}, select_skills={select_skills}")

    def run_episodes(self):
        # 单局流程
        while True:
            # 获取训练中的指标
            training_metrics = get_training_metrics()
            if training_metrics:
                for key, value in training_metrics.items():
                    if key == "env":
                        for env_key, env_value in value.items():
                            self._log_info(f"training_metrics {key} {env_key} is {env_value}")
                    else:
                        self._log_info(f"training_metrics {key} is {value}")

            # 更新对局配置, 可以用长度为2的列表传入当前对局的阵容id
            # lineup 在迭代器里是 (我方, 对方) 语义序；这里需要根据"下一帧的
            # monitor_side"把它映射成 (blue, red) 物理序传给 EnvConfManager。
            # auto_switch_monitor_side=true 时 EnvConfManager 内会再翻转一次
            # monitor_side（lineup 写入之后），所以这里要预测翻转后的值。
            semantic_lineup = next(self.lineup_iterator)
            next_monitor_side = self.env_conf_manager.get_monitor_side()
            if self.env_conf_manager.auto_switch_monitor_side:
                next_monitor_side = 1 - next_monitor_side
            # next_monitor_side 0=蓝 1=红，即"我方"在物理序的哪一端：
            #   monitor_side=0 → 我方=蓝 → blue=semantic[0], red=semantic[1]
            #   monitor_side=1 → 我方=红 → red =semantic[0], blue=semantic[1]
            if next_monitor_side == 0:
                physical_lineup = [semantic_lineup[0], semantic_lineup[1]]
            else:
                physical_lineup = [semantic_lineup[1], semantic_lineup[0]]
            usr_conf, is_eval, monitor_side = self.env_conf_manager.update_config(physical_lineup)
            # 保存 semantic_lineup 用于 per-lineup 监控（不再需要 monitor_side 反推）
            lineup = semantic_lineup
            monitor_report_idx = min(int(monitor_side), max(self.agent_num - 1, 0))

            # ── 课程学习：CURRICULUM_COMMON_AI_EPISODES = 0 时直接禁用 ──
            # 师兄 hok_semi 半决赛（rk1）也没用课程学习，直接 selfplay 拿冠军。
            # 这里保留代码路径仅做兼容，CURRICULUM_COMMON_AI_EPISODES = 0 时
            # 立即标记晋级，opponent_agent 直接走 toml 里的 selfplay 配置。
            if not is_eval and not self._curriculum_promoted:
                if GameConfig.CURRICULUM_COMMON_AI_EPISODES <= 0:
                    self._promote_curriculum(reason="curriculum_disabled")
                elif self.episode_cnt >= GameConfig.CURRICULUM_COMMON_AI_EPISODES:
                    self._promote_curriculum(reason="episode_cap")
                else:
                    usr_conf["episode"]["opponent_agent"] = "common_ai"

            # ── selfplay 中混入对手（按优先级：common_ai 轮转 > anchor 随机 > selfplay）──
            # 对手分布：~72% selfplay + ~18% anchor + ~10% common_ai
            # common_ai：纯监控锚点，样本不进训练 buffer（do_samples=False）
            # anchor：行为锚点，样本进训练 buffer（防退化的核心机制）
            mix_ratio_cai = getattr(GameConfig, "COMMON_AI_MIX_RATIO", 0.0)
            mix_ratio_anchor = getattr(GameConfig, "ANCHOR_MIX_RATIO", 0.0)
            self._episode_is_common_ai = False  # 标记本局是否 common_ai（用于 do_samples）
            self._episode_is_anchor = False     # 标记本局是否 anchor
            if (
                not is_eval
                and self._curriculum_promoted
            ):
                # 1. common_ai 按阵容轮转（优先判断）
                if mix_ratio_cai > 0.0:
                    lineup_key = self._lineup_label(lineup, monitor_side) or "unknown"
                    self._common_ai_lineup_counters[lineup_key] += 1
                    period_cai = max(1, round(1.0 / mix_ratio_cai))
                    if self._common_ai_lineup_counters[lineup_key] % period_cai == 0:
                        usr_conf["episode"]["opponent_agent"] = "common_ai"
                        self._episode_is_common_ai = True

                # 2. anchor 随机抽签（common_ai 没命中时）
                if not self._episode_is_common_ai and mix_ratio_anchor > 0.0:
                    if random.random() < mix_ratio_anchor:
                        # anchor 走 selfplay 通道加载（reset_agents 里特殊处理）
                        self._episode_is_anchor = True

            # 调用 agent 的 init_config 获取召唤师技能选择，注入 usr_conf
            self._call_init_config(usr_conf)

            # 启动新对局，返回初始环境状态

            env_obs = self.env.reset(usr_conf=usr_conf)
            # 容灾
            if handle_disaster_recovery(env_obs, self.logger):
                break

            observation = env_obs["observation"]

            # 重置智能体
            self.reset_agents(observation)
            monitor_report_idx = self.last_train_agent_idx

            # 重置环境帧收集器
            frame_collector = FrameCollector(self.agent_num)

            # 对局变量
            self.episode_cnt += 1
            frame_no = 0
            reward_sum_list = [0] * self.agent_num
            reward_item_sum_list = [
                {
                    **{k: 0.0 for k in GameConfig.REWARD_WEIGHT_DICT},
                    "kill": 0.0,
                    "death": 0.0,
                    "enemy_death": 0.0,
                    "last_hit": 0.0,
                    "tower_milestone": 0.0,  # v13：显式初始化避免依赖兜底逻辑
                    "step_penalty": 0.0,
                    "time_pressure": 0.0,
                    "terminal": 0.0,  # v13：监控 TERMINAL_WIN / TRUNCATED_PARTIAL 实际触发量
                }
                for _ in range(self.agent_num)
            ]
            is_train_test = os.environ.get("is_train_test", "False").lower() == "true"
            self._log_info(f"Episode {self.episode_cnt} start, usr_conf is {usr_conf}")
            self._log_info(
                f"[diy_episode] episode={self.episode_cnt} is_eval={is_eval} "
                f"inference={'exploit' if is_eval else 'predict'} "
                f"(eval uses exploit; platform predict_succ_cnt usually counts predict only)"
            )

            # 回报初始化
            for i, (do_sample, agent) in enumerate(zip(self.do_samples, self.agents)):
                if do_sample:
                    agent_obs = self._agent_observation(observation, i)
                    reward = agent.reward_manager.result(agent_obs["frame_state"])
                    agent_obs["reward"] = reward
                    self._record_reward(reward, reward_sum_list, reward_item_sum_list, i)

            while True:
                # 初始化默认的actions，如果智能体不进行决策，则env.step使用默认action
                actions = [list(NONE_ACTION) for _ in range(self._env_action_count(observation))]

                for index, (do_predict, do_sample, agent) in enumerate(
                    zip(self.do_predicts, self.do_samples, self.agents)
                ):
                    if do_predict:
                        agent_obs = self._agent_observation(observation, index)
                        if not is_eval:
                            actions[self._agent_env_slot(index)] = self._action_from_result(agent.predict(agent_obs))
                        else:
                            actions[self._agent_env_slot(index)] = self._action_from_result(agent.exploit(agent_obs))

                        # 评估对局数据不采样，不是训练中最新模型产生的数据不采样。
                        # （scripted 出泉水已删除，保留 getattr 兼容旧 checkpoint。）
                        if (
                            not is_eval
                            and do_sample
                            and not getattr(agent, "_scripted_phase", False)
                        ):
                            frame = build_frame(agent, agent_obs)
                            frame_collector.save_frame(frame, agent_id=index)

                # 推进环境到下一帧，得到新的状态
                env_reward, env_obs = self.env.step(actions)
                # 容灾
                if handle_disaster_recovery(env_obs, self.logger):
                    break

                frame_no = env_obs["frame_no"]
                observation = env_obs["observation"]
                terminated = env_obs["terminated"]
                truncated = env_obs["truncated"]

                # 计算回报，作为当前环境状态observation的一部分
                for i, (do_sample, agent) in enumerate(zip(self.do_samples, self.agents)):
                    if do_sample:
                        agent_obs = self._agent_observation(observation, i)
                        reward = agent.reward_manager.result(agent_obs["frame_state"])
                        agent_obs["reward"] = reward
                        self._record_reward(reward, reward_sum_list, reward_item_sum_list, i)

                # 正常结束或超时退出，运行train_test时会提前退出
                is_gameover = terminated or truncated or (is_train_test and frame_no >= 1000)
                if is_gameover:
                    self._log_info(
                        f"episode_{self.episode_cnt} terminated in fno_{frame_no}, truncated:{truncated}, eval:{is_eval}, reward_sum:{reward_sum_list[monitor_report_idx]}"
                    )
                    # 终局胜负 sparse bonus：
                    # - 正常结束（terminated and not truncated）：±TERMINAL_WIN_REWARD × outcome。
                    # - 超时（truncated）：TERMINAL_TRUNCATED_PARTIAL × partial，其中 partial
                    #   被裁到 [-1, 0]；优势方超时被罚，劣势方超时不给正奖励。
                    #   详见 _truncated_partial_outcome 的 docstring。
                    is_normal_end = bool(terminated) and not bool(truncated)
                    # 保存环境最后状态的reward
                    for i, (do_sample, agent) in enumerate(zip(self.do_samples, self.agents)):
                        if not is_eval and do_sample:
                            agent_obs = self._agent_observation(observation, i)
                            base_reward = agent_obs["reward"]["reward_sum"]
                            terminal_bonus = 0.0
                            if is_normal_end:
                                outcome = self._detect_outcome(agent_obs)
                                terminal_bonus = GameConfig.TERMINAL_WIN_REWARD * outcome
                            elif bool(truncated):
                                partial = self._truncated_partial_outcome(agent_obs)
                                terminal_bonus = GameConfig.TERMINAL_TRUNCATED_PARTIAL * partial
                            reward_sum_list[i] += terminal_bonus
                            # v13：把 terminal_bonus 累计到分项监控，让 monitor 能看到
                            # TERMINAL_WIN/TRUNCATED_PARTIAL 是否真的触发 + 量级是否符合预期
                            reward_item_sum_list[i]["terminal"] += float(terminal_bonus)
                            frame_collector.save_last_frame(
                                agent_id=i,
                                reward=base_reward,
                                terminal_bonus=terminal_bonus,
                            )

                    # ── 课程晋级胜率统计（每局都跑，零节流）──
                    # 只在仍处于 common_ai 阶段且非 eval 局时记录胜负，避免 selfplay
                    # 阶段的胜率污染窗口；满足窗口胜率阈值后即刻晋级。
                    episode_metrics = self._collect_episode_metrics(
                        self._agent_observation(observation, monitor_report_idx),
                        agent=self.agents[monitor_report_idx],
                        frame_no=frame_no,
                        truncated=truncated,
                    )
                    effective_opponent_agent = usr_conf.get("episode", {}).get(
                        "opponent_agent",
                        self.env_conf_manager.get_opponent_agent(),
                    )
                    opponent_label = effective_opponent_agent
                    if is_eval:
                        opponent_label = usr_conf.get("episode", {}).get(
                            "eval_opponent_type",
                            effective_opponent_agent,
                        )
                    if not is_eval and not self._curriculum_promoted and effective_opponent_agent == "common_ai":
                        self._curriculum_win_history.append(float(episode_metrics["win_rate"]))
                        self._maybe_promote_curriculum_by_win_rate()

                    # v14：累计 per-skill 胜率统计。只统计训练侧 agent 选的技能。
                    # win_rate ∈ {0, 0.5, 1.0}（0.5 = 超时 / 平）。同时累两个口径：
                    #   wins += (win_rate >= 1.0)            ── 严格"破水晶"才算赢
                    #   outcome_sum += win_rate              ── 把超时 0.5 也计入
                    # 上报阶段折算成 real_win_rate / avg_outcome 两个指标。
                    if not is_eval:
                        skill_id = getattr(self.agents[monitor_report_idx], "selected_skill_id", None)
                        if skill_id is not None:
                            outcome = float(episode_metrics["win_rate"])
                            self._skill_recent_outcomes[int(skill_id)].append(outcome)

                    # v18：全量收集所有组合（包含 eval），底层数据要尽可能全。
                    # 拆分目的：诊断震荡来源（sp vs cai vs eval 谁在震）。
                    lineup_label = self._lineup_label(lineup, monitor_side)
                    if lineup_label is not None:
                        outcome_l = float(episode_metrics["win_rate"])

                        # 1. 细分组合：按对手类型打 tag
                        if is_eval:
                            opp_tag = "eval"
                        elif effective_opponent_agent == "common_ai":
                            opp_tag = "cai"
                        elif self._episode_is_anchor:
                            opp_tag = "anchor"
                        else:
                            opp_tag = "sp"

                        split_key = f"{lineup_label}_{opp_tag}"
                        self._lineup_opponent_recent_outcomes[split_key].append(outcome_l)

                        # 2. 混合训练（兼容旧面板）：仅统计非 eval 局
                        if not is_eval:
                            self._lineup_recent_outcomes[lineup_label].append(outcome_l)

                    now = time.time()
                    if now - self.last_report_monitor_time >= 60:
                        monitor_data = {
                            "episode_cnt": self.episode_cnt,
                            "reward": round(reward_sum_list[monitor_report_idx], 4),
                        }
                        for reward_key, reward_value in reward_item_sum_list[monitor_report_idx].items():
                            monitor_data[f"reward_{reward_key}"] = round(reward_value, 4)

                        monitor_data.update(
                            {
                                "win_rate": round(episode_metrics["win_rate"], 4),
                                "true_win_rate": round(episode_metrics["true_win_rate"], 4),
                                "timeout_rate": round(episode_metrics["timeout_rate"], 4),
                                "truncated_frame": int(episode_metrics["truncated_frame"]),
                                "self_tower_hp": round(episode_metrics["self_tower_hp"], 1),
                                "enemy_tower_hp": round(episode_metrics["enemy_tower_hp"], 1),
                                "frame": int(episode_metrics["frame"]),
                                "kill": int(episode_metrics["kill"]),
                                "death": int(episode_metrics["death"]),
                                "money_per_frame": round(episode_metrics["money_per_frame"], 4),
                                "hurt_to_hero": round(episode_metrics["hurt_to_hero"], 4),
                                "hurt_by_hero": round(episode_metrics["hurt_by_hero"], 4),
                            }
                        )
                        mask_fail_counts = get_and_reset_sub_action_mask_fail_closed_counts()
                        if mask_fail_counts:
                            monitor_data["sub_action_mask_fail_closed"] = int(sum(mask_fail_counts.values()))
                            for reason, count in mask_fail_counts.items():
                                monitor_data[f"sub_action_mask_fail_{reason}"] = int(count)

                        # v14：上报 per-skill 滑窗（最近 20 局）指标。
                        for sid, dq in self._skill_recent_outcomes.items():
                            if len(dq) == 0:
                                continue
                            n = len(dq)
                            wins = sum(1 for o in dq if o >= 1.0)
                            monitor_data[f"skill_{sid}_win_rate"] = round(wins / n, 4)
                            monitor_data[f"skill_{sid}_avg_outcome"] = round(sum(dq) / n, 4)
                            monitor_data[f"skill_{sid}_games"] = int(n)

                        # v15：上报 per-lineup 滑窗（最近 20 局）指标。
                        for lab, dq in self._lineup_recent_outcomes.items():
                            if len(dq) == 0:
                                continue
                            recent_n = len(dq)
                            recent_wins = sum(1 for o in dq if o >= 1.0)
                            recent_real_wr = recent_wins / recent_n
                            recent_avg_outcome = sum(dq) / recent_n
                            monitor_data[f"lineup_{lab}_win_rate"] = round(recent_real_wr, 4)
                            monitor_data[f"lineup_{lab}_avg_outcome"] = round(recent_avg_outcome, 4)
                            monitor_data[f"lineup_{lab}_games"] = int(recent_n)

                        # v18：全量打点 - 细分组合的 win_rate 和 avg_outcome
                        for lab, dq in self._lineup_opponent_recent_outcomes.items():
                            if len(dq) == 0:
                                continue
                            recent_n = len(dq)
                            recent_wins = sum(1 for o in dq if o >= 1.0)
                            monitor_data[f"lineup_{lab}_win_rate"] = round(recent_wins / recent_n, 4)
                            monitor_data[f"lineup_{lab}_avg_outcome"] = round(sum(dq) / recent_n, 4)

                        # v18：全量打点 - 按英雄汇总 (D=狄仁杰, L=鲁班)
                        for hero_char, prefixes in (("D", ("DL", "DD")), ("L", ("LL", "LD"))):
                            for opp_tag in ("cai", "sp", "anchor", "eval"):
                                all_outcomes = []
                                for p in prefixes:
                                    dq = self._lineup_opponent_recent_outcomes.get(f"{p}_{opp_tag}")
                                    if dq:
                                        all_outcomes.extend(dq)
                                if all_outcomes:
                                    total_wins = sum(1 for o in all_outcomes if o >= 1.0)
                                    monitor_data[f"hero_{hero_char}_{opp_tag}_win_rate"] = round(total_wins / len(all_outcomes), 4)
                                    monitor_data[f"hero_{hero_char}_{opp_tag}_avg_outcome"] = round(sum(all_outcomes) / len(all_outcomes), 4)

                        if self.monitor:
                            self.monitor.put_data(
                                {
                                    os.getpid(): monitor_data,
                                    "model_id": str(opponent_label),
                                }
                            )
                        self.last_report_monitor_time = now

                    # 进行样本处理，准备训练
                    if len(frame_collector) > 0 and not is_eval:
                        list_agents_samples = sample_process(frame_collector)
                        lens = [len(x) for x in list_agents_samples]
                        self._log_info(
                            f"[diy_sample] episode={self.episode_cnt} train_samples_per_agent={lens} "
                            f"total={sum(lens)} (learner train_batch_size in configure_app.toml must be met "
                            f"before train_global_step increases)"
                        )
                        yield list_agents_samples
                    break

    def _maybe_promote_curriculum_by_win_rate(self):
        """胜率达到阈值后晋级 selfplay。窗口未填满前不触发，避免早期方差。"""
        if self._curriculum_promoted:
            return
        if len(self._curriculum_win_history) < GameConfig.CURRICULUM_WIN_RATE_WINDOW:
            return
        avg = sum(self._curriculum_win_history) / len(self._curriculum_win_history)
        if avg >= GameConfig.CURRICULUM_WIN_RATE_THRESHOLD:
            self._promote_curriculum(reason=f"win_rate={avg:.2f}")

    def _promote_curriculum(self, reason):
        if self._curriculum_promoted:
            return
        self._curriculum_promoted = True
        self._curriculum_promoted_episode = self.episode_cnt
        self._log_info(
            f"[curriculum] promoted to selfplay at episode={self.episode_cnt}, reason={reason}"
        )

    def _load_anchor_model(self, agent):
        """加载固定 anchor 模型（= preload 模型）到 agent。

        anchor 就是 preload 那个 ckpt。平台启动时会把 preload_model_dir 展开成
        实际绝对路径并放到 agent_diy/ckpt/ 下，所以 anchor 直接读同一个位置。
        路径：{preload_model_dir}/model.ckpt-{preload_model_id}.pkl
        平台会自动处理 {agent_name} 变量替换和路径映射。
        成功返回 True，失败返回 False（调用方 fallback 到 selfplay）。
        """
        anchor_dir = getattr(self, "_anchor_model_dir", None)
        anchor_id = getattr(self, "_anchor_model_id", None)
        if anchor_dir is None:
            # 首次调用：从 configure_app.toml 读 preload 配置（anchor = preload）
            anchor_dir, anchor_id = self._read_preload_config()
            self._anchor_model_dir = anchor_dir
            self._anchor_model_id = anchor_id

        if not anchor_dir or not anchor_id:
            self._log_warning("[anchor] preload model path not configured, skip")
            return False
        try:
            loaded = agent.load_model(path=anchor_dir, id=anchor_id)
            if loaded is False:
                self._log_warning(f"[anchor] load_model(path={anchor_dir}, id={anchor_id}) returned False")
                return False
            # 首次成功加载用 warning 级别，确保日志里醒目可见
            if not getattr(self, "_anchor_loaded_once", False):
                self._anchor_loaded_once = True
                self._log_warning(f"[anchor] ✓ FIRST LOAD SUCCESS: {anchor_dir}/model.ckpt-{anchor_id}.pkl")
            else:
                self._log_info(f"[anchor] loaded anchor model from {anchor_dir}/model.ckpt-{anchor_id}.pkl")
            return True
        except Exception as e:
            self._log_warning(f"[anchor] failed to load anchor model: {e}")
            return False

    @staticmethod
    def _read_preload_config():
        """从 configure_app.toml 读取 preload_model_dir / preload_model_id。

        平台部署时 {agent_name} 会被替换成实际目录名（如 agent_diy）。
        这里做同样的替换，保证本地和平台行为一致。
        """
        import os
        toml_path = "conf/configure_app.toml"
        anchor_dir = ""
        anchor_id = ""
        try:
            import tomllib
            with open(toml_path, "rb") as f:
                conf = tomllib.load(f)
            app = conf.get("app", {})
            anchor_dir = str(app.get("preload_model_dir", ""))
            anchor_id = str(app.get("preload_model_id", ""))
            # 替换 {agent_name} 变量
            agent_name = os.environ.get("AGENT_NAME", "agent_diy")
            anchor_dir = anchor_dir.replace("{agent_name}", agent_name)
        except Exception:
            pass
        # 环境变量覆盖（平台部署时可能注入实际路径）
        anchor_dir = os.environ.get("PRELOAD_MODEL_DIR", anchor_dir) or anchor_dir
        anchor_id = os.environ.get("PRELOAD_MODEL_ID", anchor_id) or anchor_id
        return anchor_dir, anchor_id

    def _record_reward(self, reward, reward_sum_list, reward_item_sum_list, agent_idx):
        """累计每集奖励到 reward_item_sum_list，供 monitor 出图。

        旧实现只迭代 REWARD_WEIGHT_DICT（5 个 dense 项），漏掉了 sparse 项
        kill / death / last_hit / step_penalty —— 导致 monitor 上 reward_kill 等
        面板永远显示 0。修复：迭代 reward dict 全部分量（除 reward_sum 总和外）。
        """
        reward_sum_list[agent_idx] += float(reward.get("reward_sum", 0.0))
        for key, val in reward.items():
            if key == "reward_sum":
                continue
            bucket = reward_item_sum_list[agent_idx]
            if key not in bucket:
                bucket[key] = 0.0
            bucket[key] += float(val)

    @staticmethod
    def _observer_camp(player_obs):
        """观测里阵营字段：协议文档为 player_camp，部分封装/本地环境与 Agent.reset 一致使用 camp。"""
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

    def _env_action_count(self, observation):
        slots = self._numeric_observation_slots(observation)
        if slots:
            return max(max(slots) + 1, self.agent_num)
        return max(len(observation), self.agent_num)

    @staticmethod
    def _action_from_result(result):
        if isinstance(result, tuple) and result:
            return result[0]
        return result

    @staticmethod
    def _lineup_label(lineup, monitor_side):
        """把语义序 lineup 翻译成 'LL'/'LD'/'DL'/'DD' 标签。

        ⚠️ workflow 重构后 lineup 已经是 (我方, 对方) 语义序，monitor_side
        参数仅作兼容保留不再使用。L=112(鲁班), D=133(狄仁杰)；非这两个英雄
        返回 None（未来扩英雄时不污染面板）。
        """
        try:
            my_id = int(lineup[0])
            enemy_id = int(lineup[1])
        except (TypeError, ValueError, IndexError):
            return None
        char_map = {112: "L", 133: "D"}
        my = char_map.get(my_id)
        enemy = char_map.get(enemy_id)
        if my is None or enemy is None:
            return None
        return f"{my}{enemy}"

    @staticmethod
    def _collect_episode_metrics(player_obs, agent=None, frame_no=0, truncated=False):
        """从最终帧提取文档定义的 env 指标。

        返回字段：
          - self_tower_hp / enemy_tower_hp：monitor_side 视角终局塔血
          - win_rate：胜=1，败=0，超时或未能判断=0.5（兼容历史口径）
          - true_win_rate：严格破塔胜率，只有摧毁敌塔/明确 win 才为 1
          - timeout_rate / truncated_frame：超时诊断，避免把 0.5 当成“半赢”
          - kill / death：己方英雄击杀/死亡
          - money_per_frame：己方累计经济 / 总帧数
          - hurt_to_hero / hurt_by_hero：对/受英雄伤害总量 / 总帧数
        """
        my_camp = EpisodeRunner._observer_camp(player_obs)
        frame_state = player_obs.get("frame_state", {}) or {}
        cached_units = EpisodeRunner._cached_units(agent)

        player_id = player_obs.get("player_id")
        main_hero, enemy_hero = None, None
        for hero in frame_state.get("hero_states", []) or []:
            if player_id is not None and hero.get("runtime_id") == player_id:
                main_hero = hero
                if my_camp is None:
                    my_camp = hero.get("camp")
            elif _same_camp(hero.get("camp"), my_camp):
                main_hero = hero
            else:
                enemy_hero = hero

        main_tower_hp, enemy_tower_hp = None, None
        for npc in frame_state.get("npc_states", []) or []:
            if not _is_tower_subtype(npc.get("sub_type", -1)):
                continue
            hp = float(npc.get("hp", 0))
            if _same_camp(npc.get("camp"), my_camp):
                main_tower_hp = hp
            else:
                enemy_tower_hp = hp

        main_tower = cached_units.get("main_tower")
        enemy_tower = cached_units.get("enemy_tower")
        if main_tower_hp is None and main_tower:
            main_tower_hp = float(main_tower.get("hp", 0))
        if enemy_tower_hp is None and enemy_tower:
            enemy_tower_hp = float(enemy_tower.get("hp", 0))
        if main_hero is None:
            main_hero = cached_units.get("main_hero")
        if enemy_hero is None:
            enemy_hero = cached_units.get("enemy_hero")

        win_flag = player_obs.get("win", None)
        if enemy_tower_hp is not None and enemy_tower_hp <= 0:
            outcome = 1.0
        elif main_tower_hp is not None and main_tower_hp <= 0:
            outcome = 0.0
        elif truncated:
            outcome = 0.5
        else:
            outcome = 1.0 if win_flag == 1 else (0.0 if win_flag == 0 else 0.5)

        # 若终局帧只给出胜负但缺失被摧毁塔对象，按胜负条件补 0，避免缓存旧塔血。
        if not truncated and outcome == 1.0:
            enemy_tower_hp = 0.0
        elif not truncated and outcome == 0.0:
            main_tower_hp = 0.0
        if main_tower_hp is None:
            main_tower_hp = 0.0
        if enemy_tower_hp is None:
            enemy_tower_hp = 0.0

        def _get(unit, key):
            if not unit:
                return 0.0
            try:
                return float(unit.get(key, 0))
            except (TypeError, ValueError):
                return 0.0

        total_frame = int(frame_no or frame_state.get("frame_no", 0) or 0)
        frame_denominator = float(total_frame) if total_frame > 0 else 1.0
        money_cnt = _get(main_hero, "money_cnt") or _get(main_hero, "money")
        hurt_to_hero_total = _get(main_hero, "total_hurt_to_hero")
        hurt_by_hero_total = _get(main_hero, "total_be_hurt_by_hero")

        return {
            "win_rate": outcome,
            "true_win_rate": 1.0 if outcome >= 1.0 and not truncated else 0.0,
            "timeout_rate": 1.0 if truncated else 0.0,
            "truncated_frame": total_frame if truncated else 0,
            "self_tower_hp": main_tower_hp,
            "enemy_tower_hp": enemy_tower_hp,
            "frame": total_frame,
            "kill": _get(main_hero, "kill_cnt"),
            "death": _get(main_hero, "dead_cnt"),
            "money_per_frame": money_cnt / frame_denominator,
            "hurt_to_hero": hurt_to_hero_total / frame_denominator,
            "hurt_by_hero": hurt_by_hero_total / frame_denominator,
        }

    @staticmethod
    def _cached_units(agent):
        if not agent:
            return {}
        cached_units = {}
        reward_manager = getattr(agent, "reward_manager", None)
        unit_cache = getattr(reward_manager, "_unit_cache", None)
        if isinstance(unit_cache, dict) and unit_cache:
            cached_units.update(unit_cache)

        feature_processes = getattr(agent, "feature_processes", None)
        if not feature_processes:
            return cached_units
        hero_process = getattr(feature_processes, "hero_process", None)
        organ_process = getattr(feature_processes, "organ_process", None)
        fallback_units = {
            "main_hero": getattr(hero_process, "main_hero_info", None),
            "enemy_hero": getattr(hero_process, "enemy_hero_info", None),
            "main_tower": getattr(organ_process, "main_tower", None),
            "enemy_tower": getattr(organ_process, "enemy_tower", None),
        }
        for key, unit in fallback_units.items():
            if key not in cached_units and unit:
                cached_units[key] = unit
        return cached_units

    @staticmethod
    def _extract_tower_hps(player_obs):
        """返回 (main_tower_hp, enemy_tower_hp)，没找到的返回 None。"""
        my_camp = EpisodeRunner._observer_camp(player_obs)
        frame_state = player_obs.get("frame_state", {}) or {}
        main_tower_hp, enemy_tower_hp = None, None
        for npc in frame_state.get("npc_states", []) or []:
            if not _is_tower_subtype(npc.get("sub_type", -1)):
                continue
            hp = float(npc.get("hp", 0))
            if _same_camp(npc.get("camp"), my_camp):
                main_tower_hp = hp
            else:
                enemy_tower_hp = hp
        return main_tower_hp, enemy_tower_hp

    @staticmethod
    def _detect_outcome(player_obs):
        """从最终帧推断胜负：摧毁对方塔=+1，己方塔被摧毁=-1，其他=0。

        优先用塔 hp（与比赛胜利条件直接对应），fallback 到 observation["win"]。
        """
        main_tower_hp, enemy_tower_hp = EpisodeRunner._extract_tower_hps(player_obs)

        if enemy_tower_hp is not None and enemy_tower_hp <= 0:
            return 1.0
        if main_tower_hp is not None and main_tower_hp <= 0:
            return -1.0

        win_flag = player_obs.get("win", None)
        if win_flag == 1:
            return 1.0
        if win_flag == 0:
            return -1.0
        return 0.0

    @staticmethod
    def _truncated_partial_outcome(player_obs):
        """超时局 partial 信号：只惩罚优势未终结，不奖励劣势拖住。

        partial = (enemy_tower_hp - main_tower_hp) / TOWER_FULL_HP，clip 到 [-1, 1]。
        最终再裁到 [-1, 0]。

        语义：
          - 己方塔血优势（敌塔残、我塔满）：partial ≈ -1 → terminal_bonus = -PARTIAL
            → "明明优势却没破水晶" 被罚，强力导向 "该推就推"。
          - 双方对等：partial ≈ 0，超时不奖不罚。
          - 己方塔血劣势（敌塔满、我塔残）：partial 会被裁为 0
            → 不奖励"打不过但拖到超时"。

        真破水晶 +3.5 是唯一正终局；超时最多为 0。
        """
        main_tower_hp, enemy_tower_hp = EpisodeRunner._extract_tower_hps(player_obs)
        if main_tower_hp is None and enemy_tower_hp is None:
            return 0.0
        main_hp = float(main_tower_hp) if main_tower_hp is not None else 0.0
        enemy_hp = float(enemy_tower_hp) if enemy_tower_hp is not None else 0.0
        full = max(GameConfig.TOWER_FULL_HP, 1.0)
        diff = (enemy_hp - main_hp) / full
        if diff < -1.0:
            return -1.0
        if diff > 0.0:
            return 0.0
        return diff

    def reset_agents(self, observation):
        opponent_agent = self.env_conf_manager.get_opponent_agent()
        monitor_side = self.env_conf_manager.get_monitor_side()
        self._configure_agent_env_slots(observation, monitor_side)
        train_slot_idx = self._local_agent_idx_for_slot(monitor_side)
        self.last_train_agent_idx = train_slot_idx
        is_train_test = os.environ.get("is_train_test", "False").lower() == "true"

        # do_predicts 指定哪些智能体要进行模型预测
        # do_samples 指定哪些智能体要进行训练采样
        n = len(self.agents)
        self.do_predicts = [True] * n
        self.do_samples = [True] * n

        # 根据对局配置加载模型
        for i, agent in enumerate(self.agents):
            # 训练中最新模型所在阵营上报监控
            if i == train_slot_idx:
                # monitor_side 使用最新模型
                self._load_model_checked(agent, "latest", f"agent[{i}] train_slot")
            else:
                if opponent_agent == "common_ai":
                    # 如果对手是 common_ai 则不需要加载模型, 也不需要进行预测
                    self.do_predicts[i] = False
                    self.do_samples[i] = False
                elif opponent_agent == "selfplay":
                    # ── anchor / selfplay 分流 ──
                    if self._episode_is_anchor:
                        # anchor 局：加载固定预训练模型作为对手
                        anchor_loaded = self._load_anchor_model(agent)
                        if not anchor_loaded:
                            # anchor 加载失败，fallback 到 selfplay random
                            self._episode_is_anchor = False
                            try:
                                self._load_model_checked(agent, "random", f"agent[{i}] anchor_fallback_random")
                            except Exception as e:
                                self._log_warning(f"anchor fallback random failed: {e}")
                                self._load_model_checked(agent, "latest", f"agent[{i}] anchor_fallback_latest")
                    elif is_train_test:
                        self._load_model_checked(agent, "latest", f"agent[{i}] selfplay_train_test")
                    else:
                        try:
                            self._load_model_checked(agent, "random", f"agent[{i}] selfplay_random")
                        except Exception as e:
                            self._log_warning(f"load random self-play model failed, fallback to latest: {e}")
                            self._load_model_checked(agent, "latest", f"agent[{i}] selfplay_fallback_latest")
                    # selfplay / anchor 对手不是当前最新训练侧，其轨迹不进入训练样本。
                    self.do_samples[i] = False
                else:
                    # eval 对手是自定义 model_id。如果 model_pool 里没有，
                    # fallback 到 common_ai（不崩溃，保证训练继续）。
                    try:
                        eval_candidate_model = get_valid_model_pool(self.logger)
                        if int(opponent_agent) not in eval_candidate_model:
                            self._log_warning(
                                f"eval opponent model_id {opponent_agent} not in model_pool, "
                                f"fallback to common_ai for this episode"
                            )
                            # fallback: 当作 common_ai 处理
                            self.do_predicts[i] = False
                            self.do_samples[i] = False
                        else:
                            if is_train_test:
                                self._log_info(f"Run train_test, cannot get opponent agent, so replace with latest model")
                                self._load_model_checked(agent, "latest", f"agent[{i}] custom_train_test_latest")
                            else:
                                loaded = agent.load_opponent_agent(id=opponent_agent)
                                if loaded is False:
                                    self._log_warning(
                                        f"agent[{i}] custom opponent id={opponent_agent} was not loaded by local stub"
                                    )
                            self.do_samples[i] = False
                    except Exception as e:
                        self._log_warning(f"eval opponent load failed: {e}, fallback to common_ai")
                        self.do_predicts[i] = False
                        self.do_samples[i] = False
            # 重置agent
            agent.reset(self._agent_observation(observation, i))

        # ── common_ai 局：样本进 buffer（行为兜底 + 推塔示范）──
        # common_ai 局虽然 reward/value 分布与 selfplay 有差异，但它提供了
        # "推塔能赢"的行为示范。5% 的比例下污染可控，且是 anchor 之外的第二道防线。
