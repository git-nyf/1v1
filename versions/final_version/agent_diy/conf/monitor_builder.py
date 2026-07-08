#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""自定义监控面板。

设计原则：
1. **显式定义环境指标**——v61.1.4 平台默认 env 面板存在占位符/标签问题，
   日志里能看到 workflow 已 put `win_rate/self_tower_hp/...`，但前端面板可能空。
   因此这里和 PPO 一样用纯指标名 + `by (model_id)` 注册环境面板。
   此外保留：
     - PPO 诊断（explained_var / kl / clip_frac / ratio / return / adv / value）
     - 基础计数（episode_cnt / train_step / learn_step）
     - 算法损失（total_loss / value_loss / policy_loss / entropy_loss / grad / lr / beta）
     - 回报诊断（按 reward 分项展开，配合 reward_basis 设计）
2. 所有 panel **必须有数据来源**：expr 必须对应 algorithm.py / workflow 真实
   put_data 出来的字段；空面板 = bug。
3. **PromQL expr 用 avg(metric{})**：空 label selector 防止报错。

参考：
  Schulman PPO §A: approx_kl / clip_frac / explained_var
  Engstrom et al. ICLR 2020 "37 Implementation Details": grad_norm / ratio /
    advantages stats / value head stats
  绝悟 §3.3: 监控每类 reward 的累计回报（reward_diagnostics 即此设计）
"""


from kaiwudrl.common.monitor.monitor_config_builder import MonitorConfigBuilder


def build_monitor():
    """
    # 该函数用于创建自定义指标的监控面板配置。
    """
    monitor = MonitorConfigBuilder()

    config_dict = (
        monitor.title("智能决策1v1")
        .add_group(
            group_name="PPO诊断",
            group_name_en="ppo_diagnostics",
        )
        .add_panel(
            name="解释方差",
            name_en="explained_var",
            type="line",
        )
        .add_metric(
            metrics_name="explained_var",
            expr="avg(explained_var{})",
        )
        .end_panel()
        .add_panel(
            name="近似KL",
            name_en="approx_kl",
            type="line",
        )
        .add_metric(
            metrics_name="approx_kl",
            expr="avg(approx_kl{})",
        )
        .end_panel()
        .add_panel(
            name="裁剪比例",
            name_en="clip_frac",
            type="line",
        )
        .add_metric(
            metrics_name="clip_frac",
            expr="avg(clip_frac{})",
        )
        .end_panel()
        .add_panel(
            name="策略熵",
            name_en="policy_entropy",
            type="line",
        )
        .add_metric(
            metrics_name="policy_entropy",
            expr="avg(policy_entropy{})",
        )
        .end_panel()
        .add_panel(
            name="概率比均值",
            name_en="ratio_mean",
            type="line",
        )
        .add_metric(
            metrics_name="ratio_mean",
            expr="avg(ratio_mean{})",
        )
        .end_panel()
        .add_panel(
            name="概率比最大",
            name_en="ratio_max",
            type="line",
        )
        .add_metric(
            metrics_name="ratio_max",
            expr="max(ratio_max{})",
        )
        .end_panel()
        .add_panel(
            name="回报均值",
            name_en="return_mean",
            type="line",
        )
        .add_metric(
            metrics_name="return_mean",
            expr="avg(return_mean{})",
        )
        .end_panel()
        .add_panel(
            name="回报标准差",
            name_en="return_std",
            type="line",
        )
        .add_metric(
            metrics_name="return_std",
            expr="avg(return_std{})",
        )
        .end_panel()
        .add_panel(
            name="优势均值",
            name_en="adv_mean",
            type="line",
        )
        .add_metric(
            metrics_name="adv_mean",
            expr="avg(adv_mean{})",
        )
        .end_panel()
        .add_panel(
            name="优势标准差",
            name_en="adv_std",
            type="line",
        )
        .add_metric(
            metrics_name="adv_std",
            expr="avg(adv_std{})",
        )
        .end_panel()
        .add_panel(
            name="价值预测均值",
            name_en="value_mean",
            type="line",
        )
        .add_metric(
            metrics_name="value_mean",
            expr="avg(value_mean{})",
        )
        .end_panel()
        .add_panel(
            name="价值预测标准差",
            name_en="value_std",
            type="line",
        )
        .add_metric(
            metrics_name="value_std",
            expr="avg(value_std{})",
        )
        .end_panel()
        .add_panel(
            name="训练帧占比",
            name_en="train_frame_frac",
            type="line",
        )
        .add_metric(
            metrics_name="train_frame_frac",
            expr="avg(train_frame_frac{})",
        )
        .end_panel()
        .end_group()
        # ── 环境指标组（按对手类型显式拆线，避免 legend 同名）──
        # 历史问题：之前每个 panel 用 `by (model_id)`，PromQL 拆出多条同名序列；
        # 平台前端 tooltip 不展示 label，两条都叫同一个 metric，看着像"两条同样的线"。
        # 修复策略：同一个 panel 里塞两条不同 metrics_name 的 expr，分别按
        # model_id="selfplay" / model_id="common_ai" 硬过滤，legend 天然不同名。
        # workflow 上报路径（train_workflow.py / _collect_episode_metrics）不变；
        # 训练默认 opponent_agent=selfplay，评估默认 eval_opponent_type=common_ai，
        # 课程热身期前若干局会临时强制 common_ai —— 这两条 label 覆盖现有所有场景。
        .add_group(
            group_name="环境指标",
            group_name_en="env",
        )
        .add_panel(name="胜率", name_en="win_rate", type="line")
        .add_metric(metrics_name="win_rate_selfplay",  expr='avg(win_rate{model_id="selfplay"})')
        .add_metric(metrics_name="win_rate_common_ai", expr='avg(win_rate{model_id="common_ai"})')
        .end_panel()
        .add_panel(name="真实破塔胜率", name_en="true_win_rate", type="line")
        .add_metric(metrics_name="true_win_rate_selfplay",  expr='avg(true_win_rate{model_id="selfplay"})')
        .add_metric(metrics_name="true_win_rate_common_ai", expr='avg(true_win_rate{model_id="common_ai"})')
        .end_panel()
        .add_panel(name="超时率", name_en="timeout_rate", type="line")
        .add_metric(metrics_name="timeout_rate_selfplay",  expr='avg(timeout_rate{model_id="selfplay"})')
        .add_metric(metrics_name="timeout_rate_common_ai", expr='avg(timeout_rate{model_id="common_ai"})')
        .end_panel()
        .add_panel(name="超时帧数", name_en="truncated_frame", type="line")
        .add_metric(metrics_name="truncated_frame_selfplay",  expr='avg(truncated_frame{model_id="selfplay"})')
        .add_metric(metrics_name="truncated_frame_common_ai", expr='avg(truncated_frame{model_id="common_ai"})')
        .end_panel()
        .add_panel(name="己方塔血", name_en="self_tower_hp", type="line")
        .add_metric(metrics_name="self_tower_hp_selfplay",  expr='avg(self_tower_hp{model_id="selfplay"})')
        .add_metric(metrics_name="self_tower_hp_common_ai", expr='avg(self_tower_hp{model_id="common_ai"})')
        .end_panel()
        .add_panel(name="敌方塔血", name_en="enemy_tower_hp", type="line")
        .add_metric(metrics_name="enemy_tower_hp_selfplay",  expr='avg(enemy_tower_hp{model_id="selfplay"})')
        .add_metric(metrics_name="enemy_tower_hp_common_ai", expr='avg(enemy_tower_hp{model_id="common_ai"})')
        .end_panel()
        .add_panel(name="单局帧数", name_en="frame", type="line")
        .add_metric(metrics_name="frame_selfplay",  expr='avg(frame{model_id="selfplay"})')
        .add_metric(metrics_name="frame_common_ai", expr='avg(frame{model_id="common_ai"})')
        .end_panel()
        .add_panel(name="击杀", name_en="kill", type="line")
        .add_metric(metrics_name="kill_selfplay",  expr='avg(kill{model_id="selfplay"})')
        .add_metric(metrics_name="kill_common_ai", expr='avg(kill{model_id="common_ai"})')
        .end_panel()
        .add_panel(name="死亡", name_en="death", type="line")
        .add_metric(metrics_name="death_selfplay",  expr='avg(death{model_id="selfplay"})')
        .add_metric(metrics_name="death_common_ai", expr='avg(death{model_id="common_ai"})')
        .end_panel()
        .add_panel(name="每帧经济", name_en="money_per_frame", type="line")
        .add_metric(metrics_name="money_per_frame_selfplay",  expr='avg(money_per_frame{model_id="selfplay"})')
        .add_metric(metrics_name="money_per_frame_common_ai", expr='avg(money_per_frame{model_id="common_ai"})')
        .end_panel()
        .add_panel(name="每帧造伤", name_en="hurt_to_hero", type="line")
        .add_metric(metrics_name="hurt_to_hero_selfplay",  expr='avg(hurt_to_hero{model_id="selfplay"})')
        .add_metric(metrics_name="hurt_to_hero_common_ai", expr='avg(hurt_to_hero{model_id="common_ai"})')
        .end_panel()
        .add_panel(name="每帧承伤", name_en="hurt_by_hero", type="line")
        .add_metric(metrics_name="hurt_by_hero_selfplay",  expr='avg(hurt_by_hero{model_id="selfplay"})')
        .add_metric(metrics_name="hurt_by_hero_common_ai", expr='avg(hurt_by_hero{model_id="common_ai"})')
        .end_panel()
        .end_group()
        .add_group(
            group_name="算法指标",
            group_name_en="algorithm",
        )
        .add_panel(
            name="对局数",
            name_en="episode_cnt",
            type="line",
        )
        .add_metric(
            metrics_name="episode_cnt",
            expr="max(episode_cnt{})",
        )
        .end_panel()
        .add_panel(
            name="训练步数",
            name_en="train_step",
            type="line",
        )
        .add_metric(
            metrics_name="train_step",
            expr="max(train_step{})",
        )
        .end_panel()
        .add_panel(
            name="学习批次数",
            name_en="learn_step",
            type="line",
        )
        .add_metric(
            metrics_name="learn_step",
            expr="max(learn_step{})",
        )
        .end_panel()
        .add_panel(
            name="累积回报",
            name_en="reward",
            type="line",
        )
        .add_metric(
            metrics_name="reward",
            expr="avg(reward{})",
        )
        .end_panel()
        .add_panel(
            name="总损失",
            name_en="total_loss",
            type="line",
        )
        .add_metric(
            metrics_name="total_loss",
            expr="avg(total_loss{})",
        )
        .end_panel()
        .add_panel(
            name="价值损失",
            name_en="value_loss",
            type="line",
        )
        .add_metric(
            metrics_name="value_loss",
            expr="avg(value_loss{})",
        )
        .end_panel()
        .add_panel(
            name="策略损失",
            name_en="policy_loss",
            type="line",
        )
        .add_metric(
            metrics_name="policy_loss",
            expr="avg(policy_loss{})",
        )
        .end_panel()
        .add_panel(
            name="熵损失",
            name_en="entropy_loss",
            type="line",
        )
        .add_metric(
            metrics_name="entropy_loss",
            expr="avg(entropy_loss{})",
        )
        .end_panel()
        .add_panel(
            name="梯度范数",
            name_en="grad_norm",
            type="line",
        )
        .add_metric(
            metrics_name="grad_norm",
            expr="avg(grad_norm{})",
        )
        .end_panel()
        .add_panel(
            name="学习率",
            name_en="lr",
            type="line",
        )
        .add_metric(
            metrics_name="lr",
            expr="avg(lr{})",
        )
        .end_panel()
        .add_panel(
            name="熵系数",
            name_en="beta",
            type="line",
        )
        .add_metric(
            metrics_name="beta",
            expr="avg(beta{})",
        )
        .end_panel()
        .add_panel(
            name="sub_action_mask异常兜底",
            name_en="sub_action_mask_fail_closed",
            type="line",
        )
        .add_metric(
            metrics_name="sub_action_mask_fail_closed",
            expr="sum(sub_action_mask_fail_closed{})",
        )
        .end_panel()
        .end_group()
        .add_group(
            group_name="回报诊断",
            group_name_en="reward_diagnostics",
        )
        .add_panel(
            name="塔血势能",
            name_en="reward_tower",
            type="line",
        )
        .add_metric(
            metrics_name="reward_tower",
            expr="avg(reward_tower{})",
        )
        .end_panel()
        .add_panel(
            name="英雄血量势能",
            name_en="reward_hero_hp",
            type="line",
        )
        .add_metric(
            metrics_name="reward_hero_hp",
            expr="avg(reward_hero_hp{})",
        )
        .end_panel()
        .add_panel(
            name="经济势能",
            name_en="reward_money",
            type="line",
        )
        .add_metric(
            metrics_name="reward_money",
            expr="avg(reward_money{})",
        )
        .end_panel()
        .add_panel(
            name="蓝量势能",
            name_en="reward_ep_rate",
            type="line",
        )
        .add_metric(
            metrics_name="reward_ep_rate",
            expr="avg(reward_ep_rate{})",
        )
        .end_panel()
        .add_panel(
            name="经验势能",
            name_en="reward_exp",
            type="line",
        )
        .add_metric(
            metrics_name="reward_exp",
            expr="avg(reward_exp{})",
        )
        .end_panel()
        .add_panel(
            name="击杀奖励",
            name_en="reward_kill",
            type="line",
        )
        .add_metric(
            metrics_name="reward_kill",
            expr="avg(reward_kill{})",
        )
        .end_panel()
        .add_panel(
            name="敌方死亡奖励",
            name_en="reward_enemy_death",
            type="line",
        )
        .add_metric(
            metrics_name="reward_enemy_death",
            expr="avg(reward_enemy_death{})",
        )
        .end_panel()
        .add_panel(
            name="死亡惩罚",
            name_en="reward_death",
            type="line",
        )
        .add_metric(
            metrics_name="reward_death",
            expr="avg(reward_death{})",
        )
        .end_panel()
        .add_panel(
            name="补刀奖励",
            name_en="reward_last_hit",
            type="line",
        )
        .add_metric(
            metrics_name="reward_last_hit",
            expr="avg(reward_last_hit{})",
        )
        .end_panel()
        .add_panel(
            name="lane进度raw",
            name_en="reward_lane_progress",
            type="line",
        )
        .add_metric(
            metrics_name="reward_lane_progress",
            expr="avg(reward_lane_progress{})",
        )
        .end_panel()
        .add_panel(
            name="塔血里程碑",
            name_en="reward_tower_milestone",
            type="line",
        )
        .add_metric(
            metrics_name="reward_tower_milestone",
            expr="avg(reward_tower_milestone{})",
        )
        .end_panel()
        .add_panel(
            name="终局胜负奖励",
            name_en="reward_terminal",
            type="line",
        )
        .add_metric(
            metrics_name="reward_terminal",
            expr="avg(reward_terminal{})",
        )
        .end_panel()
        .add_panel(
            name="后期时间压力",
            name_en="reward_time_pressure",
            type="line",
        )
        .add_metric(
            metrics_name="reward_time_pressure",
            expr="avg(reward_time_pressure{})",
        )
        .end_panel()
        .end_group()
        # v14：召唤师技能 A/B 测试统计。均匀采样全部 10 个技能（每个 10%），
        # 按累计胜率 + 选择次数判断哪个最优。训练 5-10h 后即可读出收敛趋势：
        # 胜率高 + 样本充足 = 推荐固定技能（包括看打野系 80104 / 近战系 80103
        # 这类"非主流"技能是否真的不适合 ADC 1v1）。
        .add_group(
            group_name="召唤师技能AB",
            group_name_en="summoner_skill_ab",
        )
        .add_panel(
            name="闪现胜率",
            name_en="skill_80115_win_rate",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80115_win_rate",
            expr="avg(skill_80115_win_rate{})",
        )
        .end_panel()
        .add_panel(
            name="终结胜率",
            name_en="skill_80108_win_rate",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80108_win_rate",
            expr="avg(skill_80108_win_rate{})",
        )
        .end_panel()
        .add_panel(
            name="净化胜率",
            name_en="skill_80107_win_rate",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80107_win_rate",
            expr="avg(skill_80107_win_rate{})",
        )
        .end_panel()
        .add_panel(
            name="治疗胜率",
            name_en="skill_80102_win_rate",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80102_win_rate",
            expr="avg(skill_80102_win_rate{})",
        )
        .end_panel()
        .add_panel(
            name="弱化胜率",
            name_en="skill_80121_win_rate",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80121_win_rate",
            expr="avg(skill_80121_win_rate{})",
        )
        .end_panel()
        .add_panel(
            name="疾跑胜率",
            name_en="skill_80109_win_rate",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80109_win_rate",
            expr="avg(skill_80109_win_rate{})",
        )
        .end_panel()
        .add_panel(
            name="狂暴胜率",
            name_en="skill_80110_win_rate",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80110_win_rate",
            expr="avg(skill_80110_win_rate{})",
        )
        .end_panel()
        .add_panel(
            name="干扰胜率",
            name_en="skill_80105_win_rate",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80105_win_rate",
            expr="avg(skill_80105_win_rate{})",
        )
        .end_panel()
        .add_panel(
            name="晕眩胜率",
            name_en="skill_80103_win_rate",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80103_win_rate",
            expr="avg(skill_80103_win_rate{})",
        )
        .end_panel()
        .add_panel(
            name="惩击胜率",
            name_en="skill_80104_win_rate",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80104_win_rate",
            expr="avg(skill_80104_win_rate{})",
        )
        .end_panel()
        .add_panel(
            name="闪现选择次数",
            name_en="skill_80115_games",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80115_games",
            expr="avg(skill_80115_games{})",
        )
        .end_panel()
        .add_panel(
            name="终结选择次数",
            name_en="skill_80108_games",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80108_games",
            expr="avg(skill_80108_games{})",
        )
        .end_panel()
        .add_panel(
            name="净化选择次数",
            name_en="skill_80107_games",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80107_games",
            expr="avg(skill_80107_games{})",
        )
        .end_panel()
        .add_panel(
            name="治疗选择次数",
            name_en="skill_80102_games",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80102_games",
            expr="avg(skill_80102_games{})",
        )
        .end_panel()
        .add_panel(
            name="弱化选择次数",
            name_en="skill_80121_games",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80121_games",
            expr="avg(skill_80121_games{})",
        )
        .end_panel()
        .add_panel(
            name="疾跑选择次数",
            name_en="skill_80109_games",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80109_games",
            expr="avg(skill_80109_games{})",
        )
        .end_panel()
        .add_panel(
            name="狂暴选择次数",
            name_en="skill_80110_games",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80110_games",
            expr="avg(skill_80110_games{})",
        )
        .end_panel()
        .add_panel(
            name="干扰选择次数",
            name_en="skill_80105_games",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80105_games",
            expr="avg(skill_80105_games{})",
        )
        .end_panel()
        .add_panel(
            name="晕眩选择次数",
            name_en="skill_80103_games",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80103_games",
            expr="avg(skill_80103_games{})",
        )
        .end_panel()
        .add_panel(
            name="惩击选择次数",
            name_en="skill_80104_games",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80104_games",
            expr="avg(skill_80104_games{})",
        )
        .end_panel()
        # ── avg_outcome：含超时 0.5 的平均 outcome（自博弈对称下应≈0.5）──
        # 与 skill_X_win_rate（严格破水晶率）互补：当 actor 学到"划水到截断"时，
        # win_rate 全为 0，但 avg_outcome 仍反映出塔血优势在哪一侧。
        .add_panel(
            name="闪现平均outcome",
            name_en="skill_80115_avg_outcome",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80115_avg_outcome",
            expr="avg(skill_80115_avg_outcome{})",
        )
        .end_panel()
        .add_panel(
            name="终结平均outcome",
            name_en="skill_80108_avg_outcome",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80108_avg_outcome",
            expr="avg(skill_80108_avg_outcome{})",
        )
        .end_panel()
        .add_panel(
            name="净化平均outcome",
            name_en="skill_80107_avg_outcome",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80107_avg_outcome",
            expr="avg(skill_80107_avg_outcome{})",
        )
        .end_panel()
        .add_panel(
            name="治疗平均outcome",
            name_en="skill_80102_avg_outcome",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80102_avg_outcome",
            expr="avg(skill_80102_avg_outcome{})",
        )
        .end_panel()
        .add_panel(
            name="弱化平均outcome",
            name_en="skill_80121_avg_outcome",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80121_avg_outcome",
            expr="avg(skill_80121_avg_outcome{})",
        )
        .end_panel()
        .add_panel(
            name="疾跑平均outcome",
            name_en="skill_80109_avg_outcome",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80109_avg_outcome",
            expr="avg(skill_80109_avg_outcome{})",
        )
        .end_panel()
        .add_panel(
            name="狂暴平均outcome",
            name_en="skill_80110_avg_outcome",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80110_avg_outcome",
            expr="avg(skill_80110_avg_outcome{})",
        )
        .end_panel()
        .add_panel(
            name="干扰平均outcome",
            name_en="skill_80105_avg_outcome",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80105_avg_outcome",
            expr="avg(skill_80105_avg_outcome{})",
        )
        .end_panel()
        .add_panel(
            name="晕眩平均outcome",
            name_en="skill_80103_avg_outcome",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80103_avg_outcome",
            expr="avg(skill_80103_avg_outcome{})",
        )
        .end_panel()
        .add_panel(
            name="惩击平均outcome",
            name_en="skill_80104_avg_outcome",
            type="line",
        )
        .add_metric(
            metrics_name="skill_80104_avg_outcome",
            expr="avg(skill_80104_avg_outcome{})",
        )
        .end_panel()
        .end_group()
        # ── 阵容拆分胜率（v18 精简合并）──
        # 配合 train_workflow.py 加权采样（目前 LL:LD:DL:DD = 2:1:5:2）。
        # 标签从监控视角看：L=鲁班(112), D=狄仁杰(133)，第一位是我方第二位是对方。
        #   LL = 我鲁班 vs 对面鲁班    （鲁班镜像，自博弈对称下 avg_outcome ≈ 0.5）
        #   LD = 我鲁班 vs 对面狄仁杰  （鲁班视角：对线狄仁杰，看鲁班是否能压制）
        #   DL = 我狄仁杰 vs 对面鲁班  （狄仁杰视角：被鲁班压制的程度，关注重点）
        #   DD = 我狄仁杰 vs 对面狄仁杰（狄仁杰镜像）
        # 训练混合 avg_outcome 不计 eval；eval 胜率单独成图。读图重点：DL 的
        # avg_outcome 是不是从远低于 0.5 慢慢爬上来——这是"狄仁杰被鲁班吊打"
        # 问题改善的核心信号。
        # v18 新增：每张胜率图里补充 hero_X_*_win_rate，便于对比不同对手基线。
        .add_group(
            group_name="阵容拆分胜率",
            group_name_en="lineup_winrate",
        )
        .add_panel(name="狄仁杰 vs Selfplay胜率", name_en="direnjie_sp_wr", type="line")
        .add_metric(metrics_name="lineup_DL_sp_win_rate", expr="avg(lineup_DL_sp_win_rate{})")
        .add_metric(metrics_name="lineup_DD_sp_win_rate", expr="avg(lineup_DD_sp_win_rate{})")
        .add_metric(metrics_name="hero_D_sp_win_rate",    expr="avg(hero_D_sp_win_rate{})")
        .end_panel()
        .add_panel(name="狄仁杰 vs CommonAI胜率", name_en="direnjie_cai_wr", type="line")
        .add_metric(metrics_name="lineup_DL_cai_win_rate", expr="avg(lineup_DL_cai_win_rate{})")
        .add_metric(metrics_name="lineup_DD_cai_win_rate", expr="avg(lineup_DD_cai_win_rate{})")
        .add_metric(metrics_name="hero_D_cai_win_rate",    expr="avg(hero_D_cai_win_rate{})")
        .end_panel()
        .add_panel(name="鲁班 vs Selfplay胜率", name_en="luban_sp_wr", type="line")
        .add_metric(metrics_name="lineup_LD_sp_win_rate", expr="avg(lineup_LD_sp_win_rate{})")
        .add_metric(metrics_name="lineup_LL_sp_win_rate", expr="avg(lineup_LL_sp_win_rate{})")
        .add_metric(metrics_name="hero_L_sp_win_rate",    expr="avg(hero_L_sp_win_rate{})")
        .end_panel()
        .add_panel(name="鲁班 vs CommonAI胜率", name_en="luban_cai_wr", type="line")
        .add_metric(metrics_name="lineup_LD_cai_win_rate", expr="avg(lineup_LD_cai_win_rate{})")
        .add_metric(metrics_name="lineup_LL_cai_win_rate", expr="avg(lineup_LL_cai_win_rate{})")
        .add_metric(metrics_name="hero_L_cai_win_rate",    expr="avg(hero_L_cai_win_rate{})")
        .end_panel()
        .add_panel(name="狄仁杰 vs Anchor胜率", name_en="direnjie_anchor_wr", type="line")
        .add_metric(metrics_name="lineup_DL_anchor_win_rate", expr="avg(lineup_DL_anchor_win_rate{})")
        .add_metric(metrics_name="lineup_DD_anchor_win_rate", expr="avg(lineup_DD_anchor_win_rate{})")
        .add_metric(metrics_name="hero_D_anchor_win_rate",    expr="avg(hero_D_anchor_win_rate{})")
        .end_panel()
        .add_panel(name="鲁班 vs Anchor胜率", name_en="luban_anchor_wr", type="line")
        .add_metric(metrics_name="lineup_LD_anchor_win_rate", expr="avg(lineup_LD_anchor_win_rate{})")
        .add_metric(metrics_name="lineup_LL_anchor_win_rate", expr="avg(lineup_LL_anchor_win_rate{})")
        .add_metric(metrics_name="hero_L_anchor_win_rate",    expr="avg(hero_L_anchor_win_rate{})")
        .end_panel()
        .add_panel(name="狄仁杰 vs Eval胜率", name_en="direnjie_eval_wr", type="line")
        .add_metric(metrics_name="lineup_DL_eval_win_rate", expr="avg(lineup_DL_eval_win_rate{})")
        .add_metric(metrics_name="lineup_DD_eval_win_rate", expr="avg(lineup_DD_eval_win_rate{})")
        .add_metric(metrics_name="hero_D_eval_win_rate",    expr="avg(hero_D_eval_win_rate{})")
        .end_panel()
        .add_panel(name="鲁班 vs Eval胜率", name_en="luban_eval_wr", type="line")
        .add_metric(metrics_name="lineup_LD_eval_win_rate", expr="avg(lineup_LD_eval_win_rate{})")
        .add_metric(metrics_name="lineup_LL_eval_win_rate", expr="avg(lineup_LL_eval_win_rate{})")
        .add_metric(metrics_name="hero_L_eval_win_rate",    expr="avg(hero_L_eval_win_rate{})")
        .end_panel()
        .add_panel(name="狄仁杰平均outcome", name_en="direnjie_outcome", type="line")
        .add_metric(metrics_name="lineup_DL_avg_outcome", expr="avg(lineup_DL_avg_outcome{})")
        .add_metric(metrics_name="lineup_DD_avg_outcome", expr="avg(lineup_DD_avg_outcome{})")
        .end_panel()
        .add_panel(name="鲁班平均outcome", name_en="luban_outcome", type="line")
        .add_metric(metrics_name="lineup_LD_avg_outcome", expr="avg(lineup_LD_avg_outcome{})")
        .add_metric(metrics_name="lineup_LL_avg_outcome", expr="avg(lineup_LL_avg_outcome{})")
        .end_panel()
        .end_group()
        # 注意：平台 yaml 仍可能自动生成"自动 env"组（不带 model_id 拆分），同样的
        # 指标名会再画一份混合曲线 —— 那一份不能在代码侧关掉。读图请以本「环境指标」
        # 组为准；本组每个 panel 已显式拆成 selfplay / common_ai / eval 不同名 expr。
        .build()
    )
    return config_dict
