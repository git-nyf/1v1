#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""

from agent_diy.feature.feature_process.hero_process import (
    HeroProcess,
    MAX_ATTACK_RANGE,
    MAX_BOUNTY,
    MAX_COORD,
    MAX_DISTANCE,
    MAX_SPEED,
    _dist,
    _hp_rate,
    _location,
    _norm_positive,
    _norm_signed,
)
from agent_diy.feature.feature_process.organ_process import (
    LANE_UNIT_SLOT_COUNT,
    OrganProcess,
)


# v16 变更：移除 reward_basis EMA 平滑。
# 原设计用 EMA (α=0.1, ~7帧半衰期) 缓冲 KILL/DEATH 帧的势能跳变，
# 但这让 critic 看到"延迟版状态"而非真实状态，降低 V(s) 预测精度。
# 死亡/复活帧的 reward spike 已由 skip_dense 机制处理（dense Δφ=0），
# 无需在 feature 侧额外平滑。绝悟/OpenAI Five 也不对 critic 输入做 EMA。
HISTORY_FEATURE_DIM = 6
TARGET_SLOT_COUNT = 9
TARGET_UNIT_FEAT_DIM = 20
TARGET_UNIT_FEATURE_DIM_TOTAL = TARGET_SLOT_COUNT * TARGET_UNIT_FEAT_DIM


def _target_unit_vector(unit, *, hero, hero_pos, transform, kind, slot_idx, enemy_hero_rid):
    """Target head attention 的 per-slot key 特征；unit=None 时保留 type/slot 信息。"""
    slot_idx_norm = float(slot_idx) / float(TARGET_SLOT_COUNT - 1)
    is_hero = 1.0 if kind == "hero" else 0.0
    is_soldier = 1.0 if kind == "soldier" else 0.0
    is_tower = 1.0 if kind == "tower" else 0.0

    if not unit:
        return [
            0.0, 0.0, 0.0, 0.0, 0.0,
            0.0,
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.0,
            0.0,
            is_hero, is_soldier, is_tower,
            slot_idx_norm,
        ]

    unit_pos = _location(unit)
    rel_x = unit_pos[0] - hero_pos[0]
    rel_z = unit_pos[1] - hero_pos[1]
    if transform:
        rel_x = -rel_x
        rel_z = -rel_z

    raw_dist = _dist(hero_pos, unit_pos)
    my_atk_range = float(hero.get("attack_range", 0)) if hero else 0.0
    in_my_range = 1.0 if (my_atk_range > 0 and raw_dist <= my_atk_range) else 0.0

    main_atk = float(hero.get("phy_atk", 0)) if hero else 0.0
    unit_hp = float(unit.get("hp", 0))
    unit_def = float(unit.get("phy_def", 0))
    damage_estimate = max(0.0, main_atk - unit_def)
    can_last_hit = 1.0 if (damage_estimate > 0.0 and damage_estimate >= unit_hp) else 0.0

    atk_tgt = int(unit.get("attack_target", 0))
    my_rid = int(hero.get("runtime_id", 0)) if hero else 0
    attacking_me = 1.0 if (atk_tgt > 0 and atk_tgt == my_rid) else 0.0
    attacking_enemy_hero = 1.0 if (
        atk_tgt > 0 and enemy_hero_rid and atk_tgt == int(enemy_hero_rid)
    ) else 0.0

    return [
        1.0,
        _hp_rate(unit),
        _norm_signed(rel_x, MAX_COORD),
        _norm_signed(rel_z, MAX_COORD),
        _norm_positive(raw_dist, MAX_DISTANCE),
        in_my_range,
        _norm_positive(float(unit.get("phy_atk", 0)), 1200.0),
        _norm_positive(float(unit.get("phy_def", 0)), 1500.0),
        _norm_positive(float(unit.get("mgc_atk", 0)), 1000.0),
        _norm_positive(float(unit.get("mgc_def", 0)), 1500.0),
        _norm_positive(float(unit.get("attack_range", 0)), MAX_ATTACK_RANGE),
        _norm_positive(float(unit.get("mov_spd", 0)), MAX_SPEED),
        _norm_positive(float(unit.get("kill_income", 0)), MAX_BOUNTY),
        attacking_me,
        attacking_enemy_hero,
        can_last_hit,
        is_hero, is_soldier, is_tower,
        slot_idx_norm,
    ]


class FeatureProcess:
    def __init__(self, camp):
        self.camp = camp
        self.hero_process = HeroProcess(camp)
        self.organ_process = OrganProcess(camp)

    def reset(self, camp):
        self.camp = camp
        self.hero_process = HeroProcess(camp)
        self.organ_process = OrganProcess(camp)

    def process_organ_feature(self, frame_state):
        return self.organ_process.process_vec_organ(frame_state)

    def process_hero_feature(self, frame_state):
        return self.hero_process.process_vec_hero(frame_state)

    def process_feature(self, observation):
        frame_state = observation["frame_state"]

        main_camp_hero_vector_feature = self.process_hero_feature(frame_state)
        organ_feature = self.process_organ_feature(frame_state)
        reward_basis_feature = self.process_reward_basis_feature()
        game_phase_feature = self.process_game_phase(frame_state)
        target_unit_feature = self.process_target_unit_features()

        feature = (
            main_camp_hero_vector_feature
            + organ_feature
            + reward_basis_feature
            + game_phase_feature
            + target_unit_feature
        )
        from agent_diy.conf.conf import DimConfig

        expected_len = DimConfig.DIM_OF_FEATURE[0] - HISTORY_FEATURE_DIM
        assert len(feature) == expected_len, f"base feature length mismatch: {len(feature)}/{expected_len}"

        return feature

    def process_target_unit_features(self):
        """9 个 target slot 的 per-unit key 特征，供模型 target head 做 attention。"""
        hero = self.hero_process.main_hero_info
        enemy_hero = self.hero_process.enemy_hero_info
        enemy_tower = self.organ_process.enemy_tower
        enemy_lane_units = self.organ_process.enemy_lane_units or []

        if not hero:
            return [0.0] * TARGET_UNIT_FEATURE_DIM_TOTAL

        hero_pos = _location(hero)
        transform = self.organ_process.transform_camp2_to_camp1
        enemy_hero_rid = int(enemy_hero.get("runtime_id", 0)) if enemy_hero else 0

        nearest_enemy_soldiers = sorted(
            enemy_lane_units, key=lambda u: _dist(hero_pos, _location(u))
        )[:LANE_UNIT_SLOT_COUNT]

        slots = [(None, "none"), (enemy_hero, "hero"), (hero, "hero")]
        for i in range(LANE_UNIT_SLOT_COUNT):
            unit = nearest_enemy_soldiers[i] if i < len(nearest_enemy_soldiers) else None
            slots.append((unit, "soldier"))
        slots.append((enemy_tower, "tower"))
        slots.append((None, "monster"))

        feature = []
        for slot_idx, (unit, kind) in enumerate(slots):
            feature.extend(_target_unit_vector(
                unit,
                hero=hero,
                hero_pos=hero_pos,
                transform=transform,
                kind=kind,
                slot_idx=slot_idx,
                enemy_hero_rid=enemy_hero_rid,
            ))

        assert len(feature) == TARGET_UNIT_FEATURE_DIM_TOTAL, (
            f"target unit feature length mismatch: {len(feature)}/{TARGET_UNIT_FEATURE_DIM_TOTAL}"
        )
        return feature

    def process_game_phase(self, frame_state):
        """游戏阶段特征：帧号归一化。

        连续标量，不增加方差；帮助值网络区分前中后期的价值权重。
        20000帧超时 → 归一化到 [0,1]。
        """
        frame_no = float(frame_state.get("frame_no", 0))
        return [min(1.0, frame_no / 20000.0)]

    def process_reward_basis_feature(self):
        from agent_diy.feature.reward_process import (
            REWARD_POTENTIAL_KEYS,
            calc_potential_from_units,
        )
        from agent_diy.conf.conf import GameConfig

        potential = calc_potential_from_units(
            self.hero_process.main_hero_info,
            self.hero_process.enemy_hero_info,
            self.organ_process.main_tower,
            self.organ_process.enemy_tower,
            self.organ_process.main_lane_units,
            self.organ_process.enemy_lane_units,
        )
        # v16：去掉 EMA，直接用 raw 势能值。
        # Critic 应看到真实当前状态，skip_dense 已处理 death/revive 帧 reward spike。
        # lane_progress 对齐 reward 计算：actual reward 在 LANE_RAW_PROGRESS_CAP 处饱和，
        # basis 也 cap 到同一阈值，否则 critic 在 φ>0.85 区间看到变化但收不到 reward。
        raw = [potential.get(key, 0.0) for key in REWARD_POTENTIAL_KEYS]
        # 找到 lane_progress 在 REWARD_POTENTIAL_KEYS 中的索引并 cap
        try:
            lane_idx = REWARD_POTENTIAL_KEYS.index("lane_progress")
            raw[lane_idx] = min(raw[lane_idx], GameConfig.LANE_RAW_PROGRESS_CAP)
        except ValueError:
            pass
        return raw


__all__ = [
    "FeatureProcess",
    "TARGET_SLOT_COUNT",
    "TARGET_UNIT_FEAT_DIM",
    "TARGET_UNIT_FEATURE_DIM_TOTAL",
]
