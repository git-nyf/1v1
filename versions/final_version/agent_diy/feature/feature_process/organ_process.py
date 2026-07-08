#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""王者 1v1 防御塔与兵线特征。

对齐「文档.md」NPC：塔 / 水晶 / 兵线槽编码"NPC 实例上真正会变的战斗字段"——
- 塔 17 维：hp / atk / def / atk_spd / range / sight / income / abilities / 几何
  （故意不喂 mov_spd / forward / behav_mode / skill_slot0：塔不动不转向不开技能）
- 水晶 11 维：hp / atk / def / range / income / forward / 几何
- 兵线槽 24 维：hp / atk / def / move / atk_spd / range / sight / income / forward /
  abilities / behav_mode / buff_compact / hurt_hero_sum / can_last_hit /
  targeting_priority + 几何
- Bullet 6 维：相对几何 + 阵营 + 槽类型 + "源是不是敌方英雄"
- Cake 5 维：相对几何 + 半径 + 场上数量

故意 **不** 接入：吸血 / 穿透 / 冷却缩减 / 暴击 / 韧性 / 回复（hero+装备特有，
NPC 上恒为 0）、NPC.camp_visible（1v1 小兵塔水晶不被战争迷雾遮蔽）、
NPC.hit_target_info（与 attack_target 重复且其中 skill_id 为分类 id）、
Bullet runtime_id / source_actor / skill_id、Cake.configId（都是分类 id 当
float 标量喂没有语义）。
"""

from agent_diy.feature.feature_process.hero_process import (
    MAX_ATTACK_RANGE,
    MAX_ATK_SPD,
    MAX_BOUNTY,
    MAX_COORD,
    MAX_DISTANCE,
    MAX_FORWARD,
    MAX_SIGHT,
    MAX_SPEED,
    _camp_id,
    _clip01,
    _clip11,
    _dist,
    _ep_rate,
    _hp_rate,
    _location,
    _mirror_if_needed,
    _norm_pos,
    _norm_positive,
    _norm_signed,
    _same_camp,
)
# 防御塔识别（int / str sub_type 双兼容）作为 SSOT 定义在 reward_process，
# 这里 re-export 一次：feature 端 import 路径不变、外部 (workflow) 也走这条。
from agent_diy.feature.reward_process import (
    LANE_SOLDIER_CONFIG_IDS,
    RIVER_SPIRIT_CONFIG_ID,
    TOWER_SUB_TYPE,
    _is_soldier_subtype,
    _is_tower_subtype,
)


MAX_LANE_UNITS = 8.0
# 1v1 标准兵线小兵 config_id（真实环境 debug）。
TOWER_CONFIG_IDS = {1111, 1112}
CRYSTAL_CONFIG_IDS = {1113, 1114}
CAKE_LOCATIONS_BY_CAMP = {
    "PLAYERCAMP_1": {
        "main": (-15220.0, -15120.0),
        "enemy": (15340.0, 15100.0),
    },
    "PLAYERCAMP_2": {
        "main": (15340.0, 15100.0),
        "enemy": (-15220.0, -15120.0),
    },
}

# ── 战场向量维度（每实体 schema 见对应 _xxx_features 实现注释）──
# 塔不动不转向不开技能：mov_spd/forward.x/z/behav_mode/skill_slot0_usable+cd
# 6 维全是结构性零，已剔除（23 → 17）。
TOWER_FEATURE_DIM = 17
CRYSTAL_FEATURE_DIM = 11
LANE_UNIT_FEATURE_DIM = 24
LANE_UNIT_SLOT_COUNT = 4
MAX_BULLETS_ORGAN = 2
# Bullet：rel_x/rel_z/dist/is_enemy_camp/slot_type_norm/source_is_enemy_hero
BULLET_FEATURE_EACH_DIM = 6
# Cake：rel_x/rel_z/dist/radius/n_total（1 维 cake 数量摘要）= 5
CAKE_FEATURE_DIM = 5

ORGAN_FEATURE_DIM = (
    TOWER_FEATURE_DIM * 2
    + 7  # strategic
    + 3  # tower_target
    + 12  # lane aggregate
    + LANE_UNIT_FEATURE_DIM * LANE_UNIT_SLOT_COUNT * 2
    + BULLET_FEATURE_EACH_DIM * MAX_BULLETS_ORGAN
    + CAKE_FEATURE_DIM
    + 3  # frame dead events
    + CRYSTAL_FEATURE_DIM * 2
    + 9  # global
)

__all__ = [
    "TOWER_SUB_TYPE",
    "_is_tower_subtype",
    "MAX_LANE_UNITS",
    "LANE_SOLDIER_CONFIG_IDS",
    "RIVER_SPIRIT_CONFIG_ID",
    "TOWER_CONFIG_IDS",
    "CRYSTAL_CONFIG_IDS",
    "ORGAN_FEATURE_DIM",
    "TOWER_FEATURE_DIM",
    "CRYSTAL_FEATURE_DIM",
    "LANE_UNIT_FEATURE_DIM",
    "OrganProcess",
]


def _abilities_cc_flag(unit):
    """协议 abilities：首位 False 表示不可普攻等‘硬控类’状态（与 hero_process._buff_features 一致）。"""
    abilities = unit.get("abilities", []) if unit else []
    if abilities and len(abilities) > 0 and not abilities[0]:
        return 1.0
    return 0.0


def _npc_buff_compact(unit):
    """NPC.buff_state 紧凑摘要：buff 个数 + 印记最大层数。"""
    buff_state = unit.get("buff_state", {}) or {}
    skills = buff_state.get("buff_skills", []) or []
    marks = buff_state.get("buff_marks", []) or []
    cnt = _norm_positive(len(skills), 10.0)
    layer_max = 0.0
    for m in marks:
        layer_max = max(layer_max, float(m.get("layer", 0)))
    layer_norm = _norm_positive(layer_max, 5.0)
    return cnt, layer_norm


def _hurt_hero_sum_norm(unit):
    """NPC.hurt_hero_info：本帧（协议累积字段）对英雄伤害总和，归一化。"""
    infos = unit.get("hurt_hero_info", []) or []
    total = sum(float(h.get("hurt", 0)) for h in infos)
    return _norm_positive(total, 5000.0)


def _is_soldier(npc):
    """是否为兵线小兵（近战 / 远程 / 炮车）。"""
    if npc is None:
        return False
    if float(npc.get("max_hp", 0)) <= 0:
        return False
    config_id = int(npc.get("config_id", 0))
    if config_id == RIVER_SPIRIT_CONFIG_ID:
        return False
    if config_id in LANE_SOLDIER_CONFIG_IDS:
        return True
    sub_type = npc.get("sub_type", -1)
    if _is_tower_subtype(sub_type):
        return False
    return config_id <= 0 and _is_soldier_subtype(sub_type)


class OrganProcess:
    def __init__(self, camp):
        self.main_camp = camp
        self.transform_camp2_to_camp1 = _camp_id(camp) == 2
        self.main_hero_info = None
        self.main_tower = None
        self.enemy_tower = None
        self.main_lane_units = []
        self.enemy_lane_units = []

    def process_vec_organ(self, frame_state):
        self._generate_info(frame_state)
        hero = self.main_hero_info
        if not hero:
            return [0.0] * ORGAN_FEATURE_DIM

        hero_pos = _location(hero)
        feature = []
        feature.extend(self._tower_features(self.main_tower, hero_pos))
        feature.extend(self._tower_features(self.enemy_tower, hero_pos))
        feature.extend(self._strategic_features(hero_pos, hero))
        feature.extend(self._tower_target_features(hero))
        feature.extend(self._lane_features(hero_pos))
        feature.extend(self._enemy_target_unit_features(hero_pos, hero))
        feature.extend(self._bullet_features(hero_pos))
        feature.extend(self._cake_features(hero_pos))
        feature.extend(self._frame_event_features())
        feature.extend(self._friendly_target_unit_features(hero_pos, hero))
        feature.extend(self._crystal_features(hero_pos))
        feature.extend(self._global_info_features())

        assert len(feature) == ORGAN_FEATURE_DIM, (
            f"organ feature length mismatch: {len(feature)} != {ORGAN_FEATURE_DIM}"
        )
        return feature

    def _generate_info(self, frame_state):
        self.main_hero_info = None
        self.main_tower = None
        self.enemy_tower = None
        self.main_crystal = None
        self.enemy_crystal = None
        self.main_lane_units = []
        self.enemy_lane_units = []
        self._frame_state = frame_state
        self._all_npcs = frame_state.get("npc_states", []) or []
        self._main_runtime_id = None

        self._enemy_hero_runtime_id = 0
        for hero in frame_state.get("hero_states", []):
            if _same_camp(hero.get("camp"), self.main_camp):
                self.main_hero_info = hero
                self._main_runtime_id = hero.get("runtime_id")
            else:
                self._enemy_hero_runtime_id = int(hero.get("runtime_id", 0))

        for npc in frame_state.get("npc_states", []):
            sub = npc.get("sub_type", -1)
            config_id = int(npc.get("config_id", 0))
            if _is_tower_subtype(sub) or config_id in TOWER_CONFIG_IDS:
                if _same_camp(npc.get("camp"), self.main_camp):
                    self.main_tower = npc
                else:
                    self.enemy_tower = npc
            elif self._is_crystal(npc):
                if _same_camp(npc.get("camp"), self.main_camp):
                    self.main_crystal = npc
                else:
                    self.enemy_crystal = npc
            elif _is_soldier(npc):
                # 严格过滤：仅真实兵线 config_id 才进 lane_units。
                # 河蟹 / 野怪 / 神符等不再污染兵线统计与 target slot。
                if _same_camp(npc.get("camp"), self.main_camp):
                    self.main_lane_units.append(npc)
                else:
                    self.enemy_lane_units.append(npc)

    def _tower_features(self, tower, hero_pos):
        """单塔 17 维：塔实例真正会变化的字段。

        故意不喂的"结构性零":
        - mov_spd（塔不动恒 0）
        - forward.x / forward.z（塔不转向，固定 base 值）
        - behav_mode（塔行为模式恒为防御）
        - skill_state[0].usable / cooldown_progress（塔无技能槽）
        共 6 维，删除以省网络容量并减少噪声。
        """
        if not tower:
            return [0.0] * TOWER_FEATURE_DIM

        tower_pos = _location(tower)
        tower_x = _mirror_if_needed(tower_pos[0], self.transform_camp2_to_camp1)
        tower_z = _mirror_if_needed(tower_pos[1], self.transform_camp2_to_camp1)
        rel_x = tower_pos[0] - hero_pos[0]
        rel_z = tower_pos[1] - hero_pos[1]
        if self.transform_camp2_to_camp1:
            rel_x = -rel_x
            rel_z = -rel_z

        return [
            1.0 if tower.get("hp", 0) > 0 else 0.0,
            _hp_rate(tower),
            _norm_pos(tower_x),
            _norm_pos(tower_z),
            _norm_signed(rel_x, MAX_COORD),
            _norm_signed(rel_z, MAX_COORD),
            _norm_positive(_dist(hero_pos, tower_pos), MAX_DISTANCE),
            _norm_positive(float(tower.get("phy_atk", 0)), 2000.0),
            _norm_positive(float(tower.get("phy_def", 0)), 1500.0),
            _norm_positive(float(tower.get("mgc_atk", 0)), 1000.0),
            _norm_positive(float(tower.get("mgc_def", 0)), 1500.0),
            _norm_positive(float(tower.get("atk_spd", 0)), MAX_ATK_SPD),
            _ep_rate(tower),
            _norm_positive(float(tower.get("attack_range", 0)), MAX_ATTACK_RANGE),
            _norm_positive(float(tower.get("sight_area", 0)), MAX_SIGHT),
            _norm_positive(float(tower.get("kill_income", 0)), MAX_BOUNTY),
            _abilities_cc_flag(tower),
        ]

    def _strategic_features(self, hero_pos, hero):
        if not self.main_tower or not self.enemy_tower:
            return [0.0] * 7

        main_tower_pos = _location(self.main_tower)
        enemy_tower_pos = _location(self.enemy_tower)
        lane_len = max(_dist(main_tower_pos, enemy_tower_pos), 1.0)
        enemy_dist = _dist(hero_pos, enemy_tower_pos)
        main_dist = _dist(hero_pos, main_tower_pos)
        progress = _clip01(1.0 - enemy_dist / lane_len)
        own_progress = _clip01(main_dist / lane_len)
        enemy_range = float(self.enemy_tower.get("attack_range", 0))
        # 工程化 0/1 指标：当前是否身处敌方塔仇恨范围内。
        # 越塔送命的边界感不再让网络靠浮点距离硬学。
        under_enemy_tower = 1.0 if (enemy_range > 0 and enemy_dist <= enemy_range) else 0.0

        return [
            progress,
            own_progress,
            _norm_positive(main_dist, MAX_DISTANCE),
            _norm_positive(enemy_dist, MAX_DISTANCE),
            _clip01(1.0 - enemy_dist / max(enemy_range, 1.0)) if enemy_range > 0 else 0.0,
            _clip11(_hp_rate(self.main_tower) - _hp_rate(self.enemy_tower)),
            under_enemy_tower,
        ]

    def _lane_features(self, hero_pos):
        main_count = len(self.main_lane_units)
        enemy_count = len(self.enemy_lane_units)
        main_hp = self._mean_hp(self.main_lane_units)
        enemy_hp = self._mean_hp(self.enemy_lane_units)
        main_nearest = self._nearest_unit(self.main_lane_units, hero_pos)
        enemy_nearest = self._nearest_unit(self.enemy_lane_units, hero_pos)
        enemy_rel_x, enemy_rel_z = self._relative_xy(enemy_nearest, hero_pos)

        return [
            _norm_positive(main_count, MAX_LANE_UNITS),
            _norm_positive(enemy_count, MAX_LANE_UNITS),
            main_hp,
            enemy_hp,
            _norm_positive(self._nearest_dist(main_nearest, hero_pos), MAX_DISTANCE),
            _norm_positive(self._nearest_dist(enemy_nearest, hero_pos), MAX_DISTANCE),
            _clip11((main_count - enemy_count) / MAX_LANE_UNITS),
            _clip11(main_hp - enemy_hp),
            enemy_rel_x,
            enemy_rel_z,
            _norm_positive(self._lane_total_hp(self.main_lane_units), 8.0),
            _norm_positive(self._lane_total_hp(self.enemy_lane_units), 8.0),
        ]

    def _mean_hp(self, units):
        if not units:
            return 0.0
        return sum(_hp_rate(unit) for unit in units) / len(units)

    def _lane_total_hp(self, units):
        return sum(_hp_rate(unit) for unit in units)

    def _nearest_unit(self, units, hero_pos):
        if not units:
            return None
        return min(units, key=lambda unit: _dist(hero_pos, _location(unit)))

    def _nearest_dist(self, unit, hero_pos):
        if not unit:
            return MAX_DISTANCE
        return _dist(hero_pos, _location(unit))

    def _relative_xy(self, unit, hero_pos):
        if not unit:
            return 0.0, 0.0
        unit_pos = _location(unit)
        rel_x = unit_pos[0] - hero_pos[0]
        rel_z = unit_pos[1] - hero_pos[1]
        if self.transform_camp2_to_camp1:
            rel_x = -rel_x
            rel_z = -rel_z
        return _norm_signed(rel_x, MAX_COORD), _norm_signed(rel_z, MAX_COORD)

    def _lane_unit_vector(self, unit, hero_pos, hero, *, foe_slot):
        """单兵线单位 24 维；敌我槽位 schema 一致。foe_slot=True 时 targeting=兵是否在打‘我’。"""
        main_atk = float(hero.get("phy_atk", 0)) if hero else 0.0
        rel_x, rel_z = self._relative_xy(unit, hero_pos)
        unit_hp = float(unit.get("hp", 0))
        unit_def = float(unit.get("phy_def", 0))
        damage_estimate = max(0.0, main_atk - unit_def)
        can_last_hit = 1.0 if damage_estimate >= unit_hp else 0.0
        atk_tgt = int(unit.get("attack_target", 0))
        main_rid = int(self._main_runtime_id or 0)
        enemy_rid = int(self._enemy_hero_runtime_id or 0)
        if foe_slot:
            targeting_pri = 1.0 if (atk_tgt > 0 and atk_tgt == main_rid) else 0.0
        else:
            targeting_pri = 1.0 if (atk_tgt > 0 and atk_tgt == enemy_rid) else 0.0
        fwd = unit.get("forward", {}) or {}
        bcnt, bmark = _npc_buff_compact(unit)
        hurt_sum = _hurt_hero_sum_norm(unit)
        return [
            _hp_rate(unit),
            _norm_positive(_dist(hero_pos, _location(unit)), MAX_DISTANCE),
            rel_x,
            rel_z,
            _norm_positive(float(unit.get("phy_atk", 0)), 500.0),
            _norm_positive(float(unit.get("phy_def", 0)), 500.0),
            _norm_positive(float(unit.get("mgc_atk", 0)), 500.0),
            _norm_positive(float(unit.get("mgc_def", 0)), 500.0),
            _norm_positive(float(unit.get("mov_spd", 0)), MAX_SPEED),
            _norm_positive(float(unit.get("atk_spd", 0)), MAX_ATK_SPD),
            _ep_rate(unit),
            self._soldier_type_norm(unit),
            _norm_signed(float(fwd.get("x", 0)), MAX_FORWARD),
            _norm_signed(float(fwd.get("z", 0)), MAX_FORWARD),
            _norm_positive(float(unit.get("attack_range", 0)), MAX_ATTACK_RANGE),
            _norm_positive(float(unit.get("sight_area", 0)), MAX_SIGHT),
            _norm_positive(float(unit.get("kill_income", 0)), MAX_BOUNTY),
            _abilities_cc_flag(unit),
            _norm_positive(float(unit.get("behav_mode", 0)), 10.0),
            can_last_hit,
            targeting_pri,
            bcnt,
            bmark,
            hurt_sum,
        ]

    def _enemy_target_unit_features(self, hero_pos, hero):
        # 对齐动作空间里的 4 个 soldier target slot。
        # 文档协议（"action 空间 / Soldier"）明确：4 个 soldier slot = "最近的四个小兵"。
        # 因此 obs 排序必须严格按"距离升序"——slot_i 在 obs 里和在 action.target
        # 里指向同一个兵，否则 critic / policy 学到的"slot_i 该不该攻击"和实际
        # 能攻击到的目标错位，是隐蔽但极伤的 bug（去年是按 runtime_id 排，今年改
        # 了规则，按距离排才正确）。
        def _sort_key(unit):
            return _dist(hero_pos, _location(unit))

        target_units = sorted(self.enemy_lane_units, key=_sort_key)[:LANE_UNIT_SLOT_COUNT]
        feature = []
        for unit in target_units:
            feature.extend(self._lane_unit_vector(unit, hero_pos, hero, foe_slot=True))
        pad = LANE_UNIT_FEATURE_DIM * LANE_UNIT_SLOT_COUNT
        while len(feature) < pad:
            feature.extend([0.0] * LANE_UNIT_FEATURE_DIM)
        return feature[:pad]

    def _tower_target_features(self, hero):
        """敌方塔的仇恨指针 0/1（共 3 维）。

        - target_is_me：敌塔正在攻击我（最危险，立刻撤）
        - target_is_my_minion：敌塔正在攻击我方小兵（仇恨已被吸引，可压塔/a 塔）
        - has_target：敌塔正在攻击任何目标（用于辅助判断"塔暂时空闲"）

        来源：enemy_tower.attack_target （runtime_id）。
        若敌塔挂掉或字段缺失，三维全 0。
        """
        if not self.enemy_tower or not hero:
            return [0.0, 0.0, 0.0]
        target_id = int(self.enemy_tower.get("attack_target", 0))
        if target_id <= 0:
            return [0.0, 0.0, 0.0]
        target_is_me = 1.0 if target_id == int(self._main_runtime_id or 0) else 0.0
        target_is_my_minion = 0.0
        for unit in self.main_lane_units:
            if int(unit.get("runtime_id", 0)) == target_id:
                target_is_my_minion = 1.0
                break
        return [target_is_me, target_is_my_minion, 1.0]

    def _bullet_features(self, hero_pos, max_bullets=MAX_BULLETS_ORGAN):
        """每颗子弹 6 维：rel_x / rel_z / dist / is_enemy_camp / slot_type_norm /
        source_is_enemy_hero（"是不是敌方英雄打出的子弹"，比 source_actor id 强很多）。
        runtime_id / source_actor / skill_id 当标量归一化无语义，故弃用。
        """
        bullets = self._frame_state.get("bullets", []) or []
        if not bullets:
            return [0.0] * (max_bullets * BULLET_FEATURE_EACH_DIM)

        enemy_hero_rid = int(self._enemy_hero_runtime_id or 0)

        def _bullet_dist(b):
            loc = b.get("location", {}) or {}
            return _dist(hero_pos, (float(loc.get("x", 100000)), float(loc.get("z", 100000))))

        sorted_bullets = sorted(bullets, key=_bullet_dist)[:max_bullets]
        feature = []
        for b in sorted_bullets:
            loc = b.get("location", {}) or {}
            bx = float(loc.get("x", 100000))
            bz = float(loc.get("z", 100000))
            rel_x = bx - hero_pos[0]
            rel_z = bz - hero_pos[1]
            if self.transform_camp2_to_camp1:
                rel_x = -rel_x
                rel_z = -rel_z
            is_enemy = 0.0 if _same_camp(b.get("camp"), self.main_camp) else 1.0
            slot_type_norm = _norm_positive(float(b.get("slot_type", 0)), 4.0)
            src = int(b.get("source_actor", 0))
            source_is_enemy_hero = 1.0 if (enemy_hero_rid > 0 and src == enemy_hero_rid) else 0.0
            feature.extend([
                _norm_signed(rel_x, MAX_COORD),
                _norm_signed(rel_z, MAX_COORD),
                _norm_positive(_dist(hero_pos, (bx, bz)), MAX_DISTANCE),
                is_enemy,
                slot_type_norm,
                source_is_enemy_hero,
            ])
        pad = max_bullets * BULLET_FEATURE_EACH_DIM
        while len(feature) < pad:
            feature.extend([0.0] * BULLET_FEATURE_EACH_DIM)
        return feature[:pad]

    def _frame_event_features(self):
        """本帧死亡事件（共 3 维 0/1）：

        - enemy_hero_died：本帧敌方英雄被击杀（单位时间稀疏但极强信号）
        - main_hero_died：本帧己方英雄阵亡
        - enemy_tower_died：本帧敌方塔被推（=胜利信号）

        协议字段：frame_action.dead_action[*].death.{runtime_id, sub_type, camp}。
        """
        dead_actions = (
            self._frame_state.get("frame_action", {}) or {}
        ).get("dead_action", []) or []
        enemy_hero_died = 0.0
        main_hero_died = 0.0
        enemy_tower_died = 0.0
        try:
            main_rid = int(self.main_hero_info.get("runtime_id", 0)) if self.main_hero_info else 0
        except (TypeError, ValueError):
            main_rid = 0
        enemy_rid = int(self._enemy_hero_runtime_id or 0)

        for da in dead_actions:
            death = da.get("death", {}) or {}
            sub_raw = death.get("sub_type", -1)
            camp = death.get("camp")
            same = _same_camp(camp, self.main_camp)
            if _is_tower_subtype(sub_raw):
                if not same:
                    enemy_tower_died = 1.0
                continue

            try:
                rid = int(death.get("runtime_id", 0))
            except (TypeError, ValueError):
                rid = 0
            if rid <= 0:
                continue
            if main_rid > 0 and rid == main_rid:
                main_hero_died = 1.0
            elif enemy_rid > 0 and rid == enemy_rid:
                enemy_hero_died = 1.0
        return [enemy_hero_died, main_hero_died, enemy_tower_died]

    def _lane_pressure_features(self):
        """兵线压力（共 1 维 ∈ [-1,1]）：(my_minions - enemy_minions) / 8。

        告诉 AI"线在我这边还是对面"，决定该上去压塔还是该退守自家塔下。
        """
        my_count = len(self.main_lane_units)
        enemy_count = len(self.enemy_lane_units)
        return [_norm_signed(float(my_count - enemy_count), 8.0)]

    def _cake_features(self, hero_pos):
        """最近功能物件 5 维：rel_x / rel_z / dist / radius / 场上 cake 数量摘要。
        configId 是分类 id 当标量归一化无意义，弃用；如要利用 cake 类型应做 one-hot。
        """
        cakes = self._frame_state.get("cakes", []) or []
        if not cakes:
            return self._static_cake_spawn_features(hero_pos)

        def _cake_dist(c):
            collider = c.get("collider", {}) or {}
            loc = collider.get("location", {}) or {}
            return _dist(hero_pos, (float(loc.get("x", 100000)), float(loc.get("z", 100000))))

        nearest = min(cakes, key=_cake_dist)
        collider = nearest.get("collider", {}) or {}
        loc = collider.get("location", {}) or {}
        cx = float(loc.get("x", 100000))
        cz = float(loc.get("z", 100000))
        rel_x = cx - hero_pos[0]
        rel_z = cz - hero_pos[1]
        if self.transform_camp2_to_camp1:
            rel_x = -rel_x
            rel_z = -rel_z
        radius = float(collider.get("radius", 0))
        return [
            _norm_signed(rel_x, MAX_COORD),
            _norm_signed(rel_z, MAX_COORD),
            _norm_positive(_dist(hero_pos, (cx, cz)), MAX_DISTANCE),
            _norm_positive(radius, 5000.0),
            _norm_positive(float(len(cakes)), 5.0),
        ]

    def _static_cake_spawn_features(self, hero_pos):
        """cakes 缺失时保留固定血包点几何；count=0 明确告诉网络当前无可见 cake。"""
        camp_key = f"PLAYERCAMP_{_camp_id(self.main_camp)}"
        locs = CAKE_LOCATIONS_BY_CAMP.get(camp_key)
        if not locs:
            return [0.0] * CAKE_FEATURE_DIM
        candidates = [locs["main"], locs["enemy"]]
        cx, cz = min(candidates, key=lambda p: _dist(hero_pos, p))
        rel_x = cx - hero_pos[0]
        rel_z = cz - hero_pos[1]
        if self.transform_camp2_to_camp1:
            rel_x = -rel_x
            rel_z = -rel_z
        return [
            _norm_signed(rel_x, MAX_COORD),
            _norm_signed(rel_z, MAX_COORD),
            _norm_positive(_dist(hero_pos, (cx, cz)), MAX_DISTANCE),
            0.0,
            0.0,
        ]

    def _friendly_target_unit_features(self, hero_pos, hero):
        """己方 4 个最近小兵：与敌方槽位同维 schema（24×4）。"""

        def _sort_key(unit):
            return _dist(hero_pos, _location(unit))

        target_units = sorted(self.main_lane_units, key=_sort_key)[:LANE_UNIT_SLOT_COUNT]
        feature = []
        for unit in target_units:
            feature.extend(self._lane_unit_vector(unit, hero_pos, hero, foe_slot=False))
        pad = LANE_UNIT_FEATURE_DIM * LANE_UNIT_SLOT_COUNT
        while len(feature) < pad:
            feature.extend([0.0] * LANE_UNIT_FEATURE_DIM)
        return feature[:pad]

    def _soldier_type_norm(self, unit):
        """小兵类型归一化：近战=0.33, 远程=0.67, 炮车=1.0。"""
        cid = int(unit.get("config_id", 0))
        if cid in (6801, 6804):
            return 0.33
        if cid in (6800, 6803):
            return 0.67
        if cid in (6802, 6805):
            return 1.0
        return 0.5

    def _is_crystal(self, npc):
        """水晶建筑判定（sub_type = ACTOR_SUB_CRYSTAL）。"""
        if npc is None:
            return False
        sub_type = npc.get("sub_type", -1)
        if isinstance(sub_type, str):
            return sub_type == "ACTOR_SUB_CRYSTAL"
        try:
            if int(npc.get("config_id", 0)) in CRYSTAL_CONFIG_IDS:
                return True
        except (TypeError, ValueError):
            pass
        try:
            return int(sub_type) == 24
        except (TypeError, ValueError):
            return False

    def _crystal_features(self, hero_pos):
        """两座水晶各 11 维：存活/血线/相对几何/射程/攻防含金/朝向。"""

        return self._single_crystal_features(self.main_crystal, hero_pos) + self._single_crystal_features(
            self.enemy_crystal, hero_pos
        )

    def _single_crystal_features(self, crystal, hero_pos):
        if not crystal:
            return [0.0] * CRYSTAL_FEATURE_DIM
        cpos = _location(crystal)
        rel_x = cpos[0] - hero_pos[0]
        rel_z = cpos[1] - hero_pos[1]
        if self.transform_camp2_to_camp1:
            rel_x = -rel_x
            rel_z = -rel_z
        fwd = crystal.get("forward", {}) or {}
        return [
            1.0 if crystal.get("hp", 0) > 0 else 0.0,
            _hp_rate(crystal),
            _norm_signed(rel_x, MAX_COORD),
            _norm_signed(rel_z, MAX_COORD),
            _norm_positive(_dist(hero_pos, cpos), MAX_DISTANCE),
            _norm_positive(float(crystal.get("attack_range", 0)), MAX_ATTACK_RANGE),
            _norm_positive(float(crystal.get("phy_atk", 0)), 2000.0),
            _norm_positive(float(crystal.get("phy_def", 0)), 1500.0),
            _norm_positive(float(crystal.get("kill_income", 0)), MAX_BOUNTY),
            _norm_signed(float(fwd.get("x", 0)), MAX_FORWARD),
            _norm_signed(float(fwd.get("z", 0)), MAX_FORWARD),
        ]

    def _global_info_features(self):
        """全局统计特征（共 9 维）。

        保留：gold_diff / exp_diff / level_diff / kill_diff /
        dead_diff / total_hurt_diff / hurt_to_hero_diff / main_be_hurt / money_raw_diff。
        兵线数量、塔血差、frame_no 已在 lane/strategic/meta 中存在，不重复喂。
        """
        main = self.main_hero_info
        if not main:
            return [0.0] * 9
        enemy = None
        for hero in self._frame_state.get("hero_states", []):
            if not _same_camp(hero.get("camp"), self.main_camp):
                enemy = hero
                break

        main_gold = float(main.get("money_cnt", main.get("money", 0)))
        enemy_gold = float(enemy.get("money_cnt", enemy.get("money", 0))) if enemy else 0.0
        main_level = float(main.get("level", 1))
        enemy_level = float(enemy.get("level", 1)) if enemy else 1.0
        main_kill = float(main.get("kill_cnt", 0))
        enemy_kill = float(enemy.get("kill_cnt", 0)) if enemy else 0.0

        from agent_diy.feature.reward_process import _cumulative_exp, MAX_EXP
        main_exp = _cumulative_exp(main)
        enemy_exp = _cumulative_exp(enemy) if enemy else 0.0

        main_dead = float(main.get("dead_cnt", 0))
        enemy_dead = float(enemy.get("dead_cnt", 0)) if enemy else 0.0
        main_total_hurt = float(main.get("total_hurt", 0))
        enemy_total_hurt = float(enemy.get("total_hurt", 0)) if enemy else 0.0
        main_hurt_to_hero = float(main.get("total_hurt_to_hero", 0))
        enemy_hurt_to_hero = float(enemy.get("total_hurt_to_hero", 0)) if enemy else 0.0
        main_be_hurt = float(main.get("total_be_hurt_by_hero", 0))
        main_money_raw = float(main.get("money", 0))
        enemy_money_raw = float(enemy.get("money", 0)) if enemy else 0.0

        return [
            _clip11((main_gold - enemy_gold) / 5000.0),
            _clip11((main_exp - enemy_exp) / max(MAX_EXP * 0.3, 1.0)),
            _clip11((main_level - enemy_level) / 5.0),
            _clip11((main_kill - enemy_kill) / 5.0),
            _clip11((main_dead - enemy_dead) / 5.0),
            _clip11((main_total_hurt - enemy_total_hurt) / 30000.0),
            _clip11((main_hurt_to_hero - enemy_hurt_to_hero) / 20000.0),
            _norm_positive(main_be_hurt, 50000.0),
            _clip11((main_money_raw - enemy_money_raw) / 5000.0),
        ]
