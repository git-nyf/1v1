#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


import math
import torch
import numpy as np
import os
import time
from agent_diy.conf.conf import Config


# 仅用于训练诊断，不参与 loss / optimizer。
# 当前模型的策略头在 label_mlp + target attention，价值头在 value_mlp，其余归为 backbone。
_POLICY_HEAD_PREFIXES = (
    "label_mlp.",
    "target_query_mlp.",
    "target_slot_encoder.",
)
_VALUE_HEAD_PREFIXES = ("value_mlp.",)


def _classify_param(name):
    if any(name.startswith(prefix) for prefix in _POLICY_HEAD_PREFIXES):
        return "policy"
    if any(name.startswith(prefix) for prefix in _VALUE_HEAD_PREFIXES):
        return "value"
    return "backbone"


class Algorithm:
    def __init__(self, model, optimizer, scheduler, device=None, logger=None, monitor=None):
        self.device = device
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.parameters = [p for param_group in self.optimizer.param_groups for p in param_group["params"]]
        # train_step 保持为 optimizer update 计数，和 LR scheduler/参数更新一一对应。
        self.train_step = 0
        # learn_step 是 learner 消费一批 rollout/LSTM 样本的次数，避免 inner_epochs 改变
        # entropy beta 的环境样本时间尺度。
        self.learn_step = 0

        self.logger = logger
        self.monitor = monitor

        self.cut_points = [value[0] for value in Config.data_shapes]
        self.data_split_shape = Config.DATA_SPLIT_SHAPE
        self.seri_vec_split_shape = Config.SERI_VEC_SPLIT_SHAPE
        self.lstm_unit_size = Config.LSTM_UNIT_SIZE

        self.last_report_monitor_time = 0
        self.inner_epochs = max(1, int(getattr(Config, "PPO_INNER_EPOCHS", 1)))
        self.minibatch_num = max(1, int(getattr(Config, "PPO_MINIBATCH_NUM", 1)))
        self._named_param_groups = {
            "policy": [],
            "value": [],
            "backbone": [],
        }
        for name, parameter in self.model.named_parameters():
            if parameter.requires_grad:
                self._named_param_groups[_classify_param(name)].append((name, parameter))

    def learn(self, list_sample_data):
        """
        list_sample_data: list[SampleData | np.ndarray | torch.Tensor]
        旧版工作流传 SampleData(sample=...)；这里同时兼容 npdata 和裸数组，方便本地验证。
        """
        if not list_sample_data:
            return {}

        _input_datas = torch.stack(
            [torch.as_tensor(self._sample_array(sample), dtype=torch.float32) for sample in list_sample_data]
        ).to(
            self.device
        )
        results = {}
        now = time.time()
        should_report = now - self.last_report_monitor_time >= 60
        param_snapshot = self._snapshot_param_groups() if should_report else None

        full_data_list = list(_input_datas.split(self.cut_points, dim=1))
        for i, data in enumerate(full_data_list):
            data = data.reshape(-1)
            full_data_list[i] = data.float()

        self.model.set_train_mode()
        batch_size = _input_datas.shape[0]
        minibatch_num = max(1, min(self.minibatch_num, batch_size))
        self.learn_step += 1
        beta_decay_unit = getattr(Config, "BETA_DECAY_UNIT", "learn_step")
        if beta_decay_unit != "optimizer_step":
            self._update_beta()
        agg = {
            "total_loss": [],
            "value_loss": [],
            "policy_loss": [],
            "entropy_loss": [],
            "grad_norm": [],
        }
        diagnostics_agg = {}

        for _epoch_idx in range(self.inner_epochs):
            for mb_idx_list in self._make_minibatch_indices(batch_size, minibatch_num):
                data_list = self._slice_batch(full_data_list, mb_idx_list, batch_size)
                format_inputs = self._format_inputs(data_list)

                self.optimizer.zero_grad()
                rst_list = self.model(format_inputs)
                total_loss, info_list = self.model.compute_loss(data_list, rst_list)
                total_loss.backward()

                # 梯度剪裁
                if Config.USE_GRAD_CLIP:
                    grad_norm = torch.nn.utils.clip_grad_norm_(self.parameters, Config.GRAD_CLIP_RANGE)
                else:
                    grad_norm = self._calc_grad_norm()

                self.optimizer.step()
                self.train_step += 1

                # LR scheduler 按 optimizer step 计数；BETA 默认按 learn_step 计数，
                # 防止 K/minibatch 改动无意加速探索退火。
                if self.scheduler is not None:
                    self.scheduler.step()
                if beta_decay_unit == "optimizer_step":
                    self._update_beta()

                _, loss_items, diagnostics = info_list
                value_loss, policy_loss, entropy_loss = [item.item() for item in loss_items]
                agg["total_loss"].append(float(total_loss.item()))
                agg["value_loss"].append(float(value_loss))
                agg["policy_loss"].append(float(policy_loss))
                agg["entropy_loss"].append(float(entropy_loss))
                agg["grad_norm"].append(self._as_float(grad_norm))
                for key, value in diagnostics.items():
                    diagnostics_agg.setdefault(key, []).append(float(value))

        diagnostics = self._round_diagnostics({
            key: float(np.mean(values)) for key, values in diagnostics_agg.items() if values
        })

        if should_report:
            param_change = self._param_change_from_snapshot(param_snapshot)
            results["total_loss"] = round(float(np.mean(agg["total_loss"])), 4)
            results["value_loss"] = round(float(np.mean(agg["value_loss"])), 4)
            results["policy_loss"] = round(float(np.mean(agg["policy_loss"])), 4)
            results["entropy_loss"] = round(float(np.mean(agg["entropy_loss"])), 4)
            results["grad_norm"] = round(float(np.mean(agg["grad_norm"])), 4)
            results["lr"] = round(float(self.optimizer.param_groups[0]["lr"]), 7)
            results["beta"] = round(float(self.model.var_beta), 5)
            results["train_step"] = self.train_step
            results["learn_step"] = self.learn_step
            results["ppo_inner_epochs"] = self.inner_epochs
            results["ppo_minibatch_num"] = minibatch_num
            results["ppo_use_joint_ratio"] = int(bool(getattr(Config, "PPO_USE_JOINT_RATIO", False)))
            results["policy_param_change_l2"] = round(param_change["policy"], 6)
            results["value_param_change_l2"] = round(param_change["value"], 6)
            results["backbone_param_change_l2"] = round(param_change["backbone"], 6)
            results.update(diagnostics)
            if self.logger:
                self.logger.info(
                    "[train] "
                    f"step:{self.train_step} learn:{self.learn_step} total:{results['total_loss']} "
                    f"p:{results['policy_loss']} v:{results['value_loss']} "
                    f"ent_loss:{results['entropy_loss']} ent:{results['policy_entropy']} "
                    f"ev:{results['explained_var']} kl:{results['approx_kl']} "
                    f"clip:{results['clip_frac']} grad:{results['grad_norm']} "
                    f"K:{results['ppo_inner_epochs']} mb:{results['ppo_minibatch_num']} "
                    f"p_delta:{results['policy_param_change_l2']} "
                    f"v_delta:{results['value_param_change_l2']} "
                    f"ret_mean:{results['return_mean']} ret_std:{results['return_std']} "
                    f"val_mean:{results['value_mean']} val_std:{results['value_std']} "
                    f"ratio_mean:{results['ratio_mean']} ratio_max:{results['ratio_max']}"
                )
            if self.monitor:
                self.monitor.put_data({os.getpid(): results})
            self.last_report_monitor_time = now

        return results

    def _format_inputs(self, data_list):
        seri_vec = data_list[0].reshape(-1, self.data_split_shape[0])
        feature, _legal_action = seri_vec.split(
            [
                int(np.prod(self.seri_vec_split_shape[0])),
                int(np.prod(self.seri_vec_split_shape[1])),
            ],
            dim=1,
        )
        init_lstm_cell = data_list[-2]
        init_lstm_hidden = data_list[-1]

        feature_vec = feature.reshape(-1, self.seri_vec_split_shape[0][0])
        lstm_hidden_state = init_lstm_hidden.reshape(-1, self.lstm_unit_size)
        lstm_cell_state = init_lstm_cell.reshape(-1, self.lstm_unit_size)
        return [feature_vec, lstm_hidden_state, lstm_cell_state]

    def _update_beta(self):
        # ── 熵系数 BETA 衰减（v2 默认 cosine，可切回 linear）──
        # v1 教训：entropy 衰减过快 + 与其它奖励设计问题叠加时，agent 易过早收敛到消极策略。
        # v2 默认 cosine：`decay_factor = 0.5*(1 − cos(π·progress))`（progress ∈ [0,1]），前段接近
        # BETA_START、末段逼近 BETA_END；配合 `BETA_DECAY_STEPS=75k`，高熵阶段可持续约 5×10^4 step 量级，
        # 再逐步 commit。
        decay_unit = getattr(Config, "BETA_DECAY_UNIT", "learn_step")
        decay_step = self.train_step if decay_unit == "optimizer_step" else self.learn_step
        beta_progress = min(1.0, decay_step / max(1, Config.BETA_DECAY_STEPS))
        schedule = getattr(Config, "BETA_SCHEDULE", "linear")
        if schedule == "cosine":
            # progress=0 ⇒ decay_factor=0（β=BETA_START）；progress=1 ⇒ decay_factor=1（β=BETA_END）
            decay_factor = 0.5 * (1.0 - math.cos(math.pi * beta_progress))
        else:
            decay_factor = beta_progress
        self.model.var_beta = Config.BETA_START + (Config.BETA_END - Config.BETA_START) * decay_factor

    def _make_minibatch_indices(self, batch_size, minibatch_num):
        if minibatch_num <= 1:
            return [None]
        device = self.device if self.device is not None else "cpu"
        perm = torch.randperm(batch_size, device=device).tolist()
        return [perm[i::minibatch_num] for i in range(minibatch_num)]

    def _slice_batch(self, full_data_list, mb_idx_list, batch_size):
        if mb_idx_list is None:
            return full_data_list

        idx_tensor = torch.as_tensor(mb_idx_list, dtype=torch.long, device=full_data_list[0].device)
        sliced = []
        for tensor, total in zip(full_data_list, self.cut_points):
            reshaped = tensor.reshape(batch_size, total)
            sliced.append(reshaped.index_select(0, idx_tensor).reshape(-1))
        return sliced

    @staticmethod
    def _sample_array(sample):
        if hasattr(sample, "sample"):
            return sample.sample
        if hasattr(sample, "npdata"):
            return sample.npdata
        return sample

    @staticmethod
    def _as_float(value):
        if hasattr(value, "detach"):
            return float(value.detach().cpu().item())
        return float(value)

    def _snapshot_param_groups(self):
        return {
            group: [(name, parameter.detach().clone()) for name, parameter in params]
            for group, params in self._named_param_groups.items()
        }

    def _param_change_from_snapshot(self, snapshot):
        result = {}
        with torch.no_grad():
            for group, snap_pairs in snapshot.items():
                total_sq = torch.zeros((), device=self.device)
                current_params = dict(self._named_param_groups[group])
                for name, snap_param in snap_pairs:
                    current = current_params.get(name)
                    if current is None:
                        continue
                    diff = current.detach() - snap_param
                    total_sq = total_sq + diff.pow(2).sum()
                result[group] = float(torch.sqrt(total_sq).item())
        return result

    def _calc_grad_norm(self):
        total = torch.tensor(0.0, device=self.device)
        for parameter in self.parameters:
            if parameter.grad is None:
                continue
            total += parameter.grad.detach().data.norm(2).pow(2)
        return torch.sqrt(total)

    def _round_diagnostics(self, diagnostics):
        return {
            "explained_var": round(diagnostics.get("explained_var", 0.0), 4),
            "approx_kl": round(diagnostics.get("approx_kl", 0.0), 6),
            "clip_frac": round(diagnostics.get("clip_frac", 0.0), 4),
            "ratio_mean": round(diagnostics.get("ratio_mean", 1.0), 5),
            "ratio_max": round(diagnostics.get("ratio_max", 0.0), 4),
            "policy_entropy": round(diagnostics.get("policy_entropy", 0.0), 4),
            "return_mean": round(diagnostics.get("return_mean", 0.0), 5),
            "return_std": round(diagnostics.get("return_std", 0.0), 5),
            "adv_mean": round(diagnostics.get("adv_mean", 0.0), 5),
            "adv_std": round(diagnostics.get("adv_std", 0.0), 5),
            "value_mean": round(diagnostics.get("value_mean", 0.0), 5),
            "value_std": round(diagnostics.get("value_std", 0.0), 5),
            "train_frame_frac": round(diagnostics.get("train_frame_frac", 0.0), 4),
        }
