#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""PPO 自定义监控面板配置（v62 重写，对齐 2026 文档 env 指标推送协议）。

设计要点：
1. **只定义平台默认 monitor.yaml 未注册的指标 + 修复默认 env 面板缺陷**。
   平台默认 yaml（kaiwudrl/conf/kaiwudrl/monitor.yaml）注册 basic
   （train_global_step / predict_succ_cnt / episode_cnt 等）+ hardware
   （cpu_usage / ram_usage）两组，**env 不在其中**。
   2026 文档 L268-282 明确：env 指标要由用户 push 才会出现在面板，且需要带
   `model_id` label 区分 selfplay / common_ai / {model_id} 三类对手。

2. **回避平台默认 yaml 的 `{model_id}` 占位符 bug**。
   平台默认 env 面板模板 `metrics_name="win_rate_{model_id}"` 在前端渲染时
   **不会**替换 `{model_id}` 字面字符串（见 v61.1.4 训练日志页 env 面板的
   字面 `money_per_frame_{model_id}` 截图）。本文件改用：
       metrics_name = "win_rate"            # 纯指标名，不含占位符
       expr         = 'avg(win_rate{}) by (model_id)'   # 按 label 拆面板
   平台前端会自动用 `{model_id="common_ai"}` 这种 label 给曲线命名，正确显示。

3. **必须配合 train_workflow.py 的终局 put_data 才有数据**。
   put_data 调用形如：
       monitor.put_data({
           os.getpid(): {"win_rate": 1.0, "self_tower_hp": 5000.0, ...},
           "model_id": "selfplay" or "common_ai" or "{model_id_str}",
       })
   `"model_id"` 作为顶层 key 会被 SDK 当 label 注入。

4. 算法指标分组与 algorithm.py 内部 put_data 字段完全对齐：
   `total_loss / value_loss / policy_loss / entropy_loss`。
   workflow 终局帧另外 put 的 `reward / diy_1~5`，全部纳入面板。

参考：
  2026最新文档.md L268-282 / L1582-1591（env 指标 push 协议）
  agent_diy/conf/monitor_builder.py v18 修复（同款方案，PPO 沿用）
"""


from kaiwudrl.common.monitor.monitor_config_builder import MonitorConfigBuilder


def build_monitor():
    """创建 PPO 自定义指标的监控面板配置。"""
    monitor = MonitorConfigBuilder()

    config_dict = (
        monitor.title("智能决策1v1 PPO")
        # ── 算法指标组（PPO algorithm.py + train_workflow.py 推送的字段）──
        .add_group(
            group_name="算法指标",
            group_name_en="algorithm",
        )
        .add_panel(name="累积回报", name_en="reward", type="line")
        .add_metric(metrics_name="reward", expr="avg(reward{})")
        .end_panel()
        .add_panel(name="总损失", name_en="total_loss", type="line")
        .add_metric(metrics_name="total_loss", expr="avg(total_loss{})")
        .end_panel()
        .add_panel(name="价值损失", name_en="value_loss", type="line")
        .add_metric(metrics_name="value_loss", expr="avg(value_loss{})")
        .end_panel()
        .add_panel(name="策略损失", name_en="policy_loss", type="line")
        .add_metric(metrics_name="policy_loss", expr="avg(policy_loss{})")
        .end_panel()
        .add_panel(name="熵损失", name_en="entropy_loss", type="line")
        .add_metric(metrics_name="entropy_loss", expr="avg(entropy_loss{})")
        .end_panel()
        # diy_1~5：train_workflow 终局 put 的回报分解
        #   diy_1 = reward_sum
        #   diy_2 = hp_point_weight
        #   diy_3 = money_weight
        #   diy_4 = tower_hp_point_weight
        #   diy_5 = eval 局 hp_point_weight
        .add_panel(name="DIY1_reward_sum", name_en="diy_1", type="line")
        .add_metric(metrics_name="diy_1", expr="avg(diy_1{})")
        .end_panel()
        .add_panel(name="DIY2_hp_point", name_en="diy_2", type="line")
        .add_metric(metrics_name="diy_2", expr="avg(diy_2{})")
        .end_panel()
        .add_panel(name="DIY3_money", name_en="diy_3", type="line")
        .add_metric(metrics_name="diy_3", expr="avg(diy_3{})")
        .end_panel()
        .add_panel(name="DIY4_tower_hp", name_en="diy_4", type="line")
        .add_metric(metrics_name="diy_4", expr="avg(diy_4{})")
        .end_panel()
        .add_panel(name="DIY5_eval_hp", name_en="diy_5", type="line")
        .add_metric(metrics_name="diy_5", expr="avg(diy_5{})")
        .end_panel()
        .add_panel(name="actor预测累计", name_en="actor_predict_succ_cnt", type="line")
        .add_metric(metrics_name="actor_predict_succ_cnt", expr="max(actor_predict_succ_cnt{})")
        .end_panel()
        .add_panel(name="actor模型加载", name_en="actor_load_last_model_succ_cnt", type="line")
        .add_metric(metrics_name="actor_load_last_model_succ_cnt", expr="max(actor_load_last_model_succ_cnt{})")
        .end_panel()
        .end_group()
        # ── env 环境指标组（核心修复）──
        # workflow 终局帧 put_data 时带 model_id label，这里用 `by (model_id)`
        # 让平台前端自动按 selfplay / common_ai / {custom_model_id} 拆成多条曲线。
        # **metrics_name 用纯名（无 {model_id} 占位符）**，规避平台默认 yaml
        # 模板的字面字符串显示 bug。
        # 单位字段对应 EpisodeRunner._collect_episode_metrics 返回值：
        #   win_rate ∈ {0, 0.5, 1.0}
        #   self_tower_hp / enemy_tower_hp：原始血量（0-12000）
        #   frame：单局总帧数
        #   kill / death：单局击杀 / 死亡计数
        #   money_per_frame：累计金钱 ÷ 总帧数
        #   hurt_to_hero / hurt_by_hero：累计伤害 ÷ 总帧数
        .add_group(
            group_name="环境指标",
            group_name_en="env",
        )
        .add_panel(name="胜率", name_en="win_rate", type="line")
        .add_metric(metrics_name="win_rate", expr="avg(win_rate{}) by (model_id)")
        .end_panel()
        .add_panel(name="己方塔血", name_en="self_tower_hp", type="line")
        .add_metric(metrics_name="self_tower_hp", expr="avg(self_tower_hp{}) by (model_id)")
        .end_panel()
        .add_panel(name="敌方塔血", name_en="enemy_tower_hp", type="line")
        .add_metric(metrics_name="enemy_tower_hp", expr="avg(enemy_tower_hp{}) by (model_id)")
        .end_panel()
        .add_panel(name="单局帧数", name_en="frame", type="line")
        .add_metric(metrics_name="frame", expr="avg(frame{}) by (model_id)")
        .end_panel()
        .add_panel(name="击杀", name_en="kill", type="line")
        .add_metric(metrics_name="kill", expr="avg(kill{}) by (model_id)")
        .end_panel()
        .add_panel(name="死亡", name_en="death", type="line")
        .add_metric(metrics_name="death", expr="avg(death{}) by (model_id)")
        .end_panel()
        .add_panel(name="每帧经济", name_en="money_per_frame", type="line")
        .add_metric(metrics_name="money_per_frame", expr="avg(money_per_frame{}) by (model_id)")
        .end_panel()
        .add_panel(name="每帧造伤", name_en="hurt_to_hero", type="line")
        .add_metric(metrics_name="hurt_to_hero", expr="avg(hurt_to_hero{}) by (model_id)")
        .end_panel()
        .add_panel(name="每帧承伤", name_en="hurt_by_hero", type="line")
        .add_metric(metrics_name="hurt_by_hero", expr="avg(hurt_by_hero{}) by (model_id)")
        .end_panel()
        .end_group()
        .build()
    )
    return config_dict
