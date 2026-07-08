#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Shared dense potentials used by reward shaping and global observations.
"""

import math


UNSEEN_PADDING = 100000


def clip(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def safe_div(a, b, default=0.0):
    return default if not b else a / b


def smoothstep(edge0, edge1, x):
    if edge0 == edge1:
        return float(x >= edge1)
    t = clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def get_value(unit, key, default=None):
    if unit is None:
        return default
    if isinstance(unit, dict):
        return unit.get(key, default)
    if key == "runtime_id":
        return getattr(unit, "id", default)
    if key == "max_hp":
        return getattr(unit, "hp_max", default)
    return getattr(unit, key, default)


def position(unit):
    if unit is None:
        return None
    if isinstance(unit, dict):
        location = unit.get("location") or {}
        x = location.get("x", UNSEEN_PADDING)
        z = location.get("z", UNSEEN_PADDING)
    else:
        pos = getattr(unit, "position", None)
        if not pos or len(pos) < 2:
            return None
        x, z = pos[0], pos[1]
    if x == UNSEEN_PADDING or z == UNSEEN_PADDING:
        return None
    return float(x), float(z)


def distance(unit_a, unit_b):
    pos_a, pos_b = position(unit_a), position(unit_b)
    if pos_a is None or pos_b is None:
        return None
    return math.dist(pos_a, pos_b)


def hp_rate(unit):
    hp = float(get_value(unit, "hp", 0) or 0)
    hp_max = max(float(get_value(unit, "max_hp", 1) or 1), 1.0)
    return clip(hp / hp_max)


def is_destroyed(unit):
    if unit is None:
        return False
    return float(get_value(unit, "hp", 0) or 0) <= 0


def enemy_tower_damage(enemy_tower):
    if enemy_tower is None:
        return 0.0
    return 1.0 - hp_rate(enemy_tower)


def survival_margin(hero):
    hp = hp_rate(hero)
    return 1.0 - math.pow(1.0 - hp, 2.0)


def lane_progress(hero, main_tower, enemy_tower):
    hero_pos = position(hero)
    main_tower_pos = position(main_tower)
    enemy_tower_pos = position(enemy_tower)
    if hero_pos is None or main_tower_pos is None or enemy_tower_pos is None:
        return 0.0
    lane_x = enemy_tower_pos[0] - main_tower_pos[0]
    lane_z = enemy_tower_pos[1] - main_tower_pos[1]
    lane_len_sq = lane_x * lane_x + lane_z * lane_z
    if lane_len_sq <= 1e-6:
        return 0.0
    hero_x = hero_pos[0] - main_tower_pos[0]
    hero_z = hero_pos[1] - main_tower_pos[1]
    progress = (hero_x * lane_x + hero_z * lane_z) / lane_len_sq
    # Keep movement shaping out of deep tower range; tower damage is the real objective.
    return clip(progress, 0.0, 0.92) / 0.92


def safe_siege(hero, enemy_hero, main_tower, enemy_tower, main_soldiers):
    if hero is None or main_tower is None or enemy_tower is None:
        return 0.0
    if is_destroyed(enemy_tower):
        return 1.0

    progress = lane_progress(hero, main_tower, enemy_tower)
    hp_gate = smoothstep(0.35, 0.80, hp_rate(hero))

    hero_enemy_dist = distance(hero, enemy_hero)
    if enemy_hero is None or hp_rate(enemy_hero) <= 0:
        enemy_pressure_gate = 1.0
    elif hero_enemy_dist is None:
        enemy_pressure_gate = 0.5
    else:
        enemy_range = float(get_value(enemy_hero, "attack_range", 2500) or 2500)
        enemy_pressure_gate = clip(hero_enemy_dist / max(enemy_range + 1800.0, 3500.0))

    tower_attack_target = get_value(enemy_tower, "attack_target", 0) or 0
    hero_id = get_value(hero, "runtime_id", get_value(hero, "id", 0)) or 0
    tower_target_gate = 0.2 if tower_attack_target == hero_id else 1.0

    cover_score = 0.0
    enemy_tower_range = float(get_value(enemy_tower, "attack_range", 6500) or 6500)
    for soldier in main_soldiers or []:
        soldier_id = get_value(soldier, "runtime_id", get_value(soldier, "id", 0)) or 0
        if tower_attack_target == soldier_id:
            cover_score = 1.0
            break
        soldier_dist = distance(soldier, enemy_tower)
        if soldier_dist is not None:
            cover_score = max(cover_score, 1.0 - clip((soldier_dist - enemy_tower_range) / 4000.0))
    minion_cover_gate = 0.35 + 0.65 * cover_score

    return clip(progress * hp_gate * enemy_pressure_gate * tower_target_gate * minion_cover_gate)
