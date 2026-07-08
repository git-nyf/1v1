#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""王者 1v1 英雄标量特征处理。"""

import math

# SSOT 在 reward_process，feature 端走 import 避免重复定义：
#   - _cumulative_exp / MAX_EXP：feature 端的 exp 字段统一用「累计经验 / MAX_EXP」
#     与 reward 端严格对齐，避免升级帧 exp 字段清零造成的特征跳变。
#   - _is_tower_subtype：sub_type 字符串 (ACTOR_SUB_TOWER) / 整型 (21) 双兼容。
#   - _camp_id / _same_camp：camp 字段 PLAYERCAMP_1/2 / "1"/"2" / int 1/2 全兼容。
from agent_diy.feature.reward_process import (
    _cumulative_exp,
    _is_tower_subtype,
    _camp_id,
    _same_camp,
    MAX_EXP,
)


# 距离/坐标归一化常量。
# 用户纠正（2026-05-13）：hok_semi 也是 1v1（README line 89「1v1_model_official」），
# 它的特征结构是离散化视野/全局位置（RELATIVE_DISTANCE_MAX_SIZE=24600 视野相对
# 距离上限，WHOLE_DISTANCE_MAX_SIZE=90000 全局坐标范围）。agent_diy 用连续归一化
# 代替离散化，沿用 60000/90000 是 agent_diy 模板原值，与 hok_semi 实测的全局
# 90000 一致；不要拍脑袋按"5v5/1v1 地图大小"猜测调整。如未来实测发现归一化后
# 特征区间过窄，再按真实帧分布数据调整。
MAX_COORD = 60000.0
MAX_DISTANCE = 90000.0
MAX_MONEY = 20000.0
MAX_LEVEL = 15.0
MAX_KDA = 10.0
MAX_HURT = 80000.0
# 整局总输出（含小兵/塔/英雄），1v1 远程典型 ~30万。
MAX_TOTAL_HURT = 300000.0
# 实测：鲁班 mov_spd=4200，狄仁杰被动满层 mov_spd=4716。
# 后期加速装备/buff 可能更高，取 6000 留余量。
MAX_SPEED = 6000.0
# 攻击速度同样实测 4200，取 5000 留余量。
MAX_ATK_SPD = 5000.0
# 装备/属性归一化常量。实测协议是百分制 × 100（即真实百分比 × 10000，
# 例如 phy_vamp=2600 表示 26%）。后期 1v1 极限装备 vamp ~50%、暴击率 ~100%、
# 暴击效果 ~250%（含暴伤装备）。
MAX_VAMP = 10000.0        # 吸血率（int，× 100），后期满吸血 ~5000
MAX_CD_REDUCE = 5000.0    # 冷却缩减（int，× 100），后期 ~4000
MAX_CRIT_RATE = 10000.0   # 暴击率（int，× 100），满暴击 = 10000
MAX_CRIT_EFFE = 30000.0   # 暴击效果（int，× 100），含暴伤装备
MAX_ARMOR_HURT = 500.0    # 物/法穿透
MAX_CTRL_REDUCE = 200.0   # 韧性
MAX_RECOVER = 300.0       # 每秒回血/回蓝（int），实测 lv5 hp_recover=49 ep_recover=21；
                          # 后期满装备 ~200，取 300 留余量
MAX_REVIVE = 30000.0      # 复活倒计时（毫秒），王者最长 ~30s
MAX_FORWARD = 1000.0      # 朝向单位向量分量（VInt3 单位）
MAX_SIGHT = 12000.0       # 视野范围（射手默认 ~6500，加视野装上限 ~10k）
# 实测鲁班 attack_range=10000（不是注释里的 6500）。1v1 后期可能更大，取 12000。
MAX_ATTACK_RANGE = 12000.0
MAX_BOUNTY = 800.0        # kill_income 含金值（被击杀给对面的金钱），1v1 后期典型 ~500
MAX_FRAME_HURT = 3000.0   # 单帧承伤上限（射手大招同帧最高 ~2000）

# process_vec_hero 输出长度 SSOT（改布局记得同步下方 assert 与本常量）。
# 当前版本删除：分类 id 当标量、尺度错配 startTime、空槽白占维、1v1 结构性零。
# base 70（main 34 + enemy 36） + skills 36+36+1 + buff_summary 3+3 + equip_cnt 1
# + frame_event 6 + attack_target 4 + misc 4 + hero_id 2+2 + buff_full 12+12
# + marks 4+4 + equip_cnt2 1 + equip_cost 1+1 + behav 1+1 + hit_target 3
# + enemy_can_see_me 1 = 209
HERO_FEATURE_DIM = 209

# 今年支持的英雄列表（与 train_env_conf.toml 一致）：
#   112 = 鲁班七号（远程射手，被动 5 普攻强化）
#   133 = 狄仁杰（远程射手，被动迅捷叠层）
# one-hot 显式喂英雄身份，让单一模型同时面对两种英雄时不必从属性 / cd / buff
# 间接猜身份；这两个英雄技能机制差异极大，hero_id 是关键的"任务条件"特征。
HERO_ID_LIST = [112, 133]

# 语义化 buff 分组。只复用现有 buff_full 12 维，不增加特征维度，保证当前结构 ckpt 可加载。
HEAL_BUFF_IDS = {90015, 10000, 10010, 10014}
FOUNTAIN_HEAL_BUFF_IDS = {90015}
SPEED_BUFF_IDS = {11001}
SLOW_BUFF_IDS = {11002}
CLEANSE_BUFF_IDS = {11010}
LUBAN_BUFF_IDS = {
    112000, 112001, 112010, 112015, 112020, 112025, 112030, 112035,
    112040, 112041, 112042, 112043, 112044, 112045, 112046, 112047,
    112048, 112100, 112190, 112191, 112192, 112200, 112201, 112210,
    112300, 112301, 112320, 112890, 112910, 112990, 112991,
}
LUBAN_ENHANCED_BUFF_IDS = {
    112040, 112041, 112042, 112043, 112044, 112045, 112046, 112047, 112048,
}
DIRENJIE_BUFF_IDS = {
    133000, 133001, 133010, 133011, 133020, 133090, 133100,
    133200, 133250, 133260, 133300, 133310, 133950, 133951,
    912260, 912262, 912263,
}


def _safe_div(a, b, default=0.0):
    return default if not b else a / b


def _clip01(value):
    return max(0.0, min(1.0, float(value)))


def _clip11(value):
    return max(-1.0, min(1.0, float(value)))


def _norm_pos(value):
    return _clip01((float(value) + MAX_COORD) / (2.0 * MAX_COORD))


def _norm_signed(value, scale):
    if value is None:
        return 0.0
    return _clip11(float(value) / scale)


def _norm_positive(value, scale):
    if value is None:
        return 0.0
    return _clip01(float(value) / scale)


def _hp_rate(unit):
    return _clip01(_safe_div(float(unit.get("hp", 0)), float(unit.get("max_hp", 0))))


def _ep_rate(hero):
    return _clip01(_safe_div(float(hero.get("ep", 0)), float(hero.get("max_ep", 0))))


def _location(unit):
    loc = unit.get("location", {})
    return float(loc.get("x", 100000)), float(loc.get("z", 100000))


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _mirror_if_needed(value, transform):
    return -value if transform and value != 100000 else value


class HeroProcess:
    def __init__(self, camp):
        self.main_camp = camp
        self.transform_camp2_to_camp1 = _camp_id(camp) == 2
        self.main_hero_info = None
        self.enemy_hero_info = None
        # 缓存敌人最近一次的有效位置，在战争迷雾下保持特征连续，
        # 由 enemy_visible 维度告诉网络"当前是缓存值"。
        self._last_enemy_pos = None

    def process_vec_hero(self, frame_state):
        self._generate_hero_info(frame_state)
        main = self.main_hero_info
        enemy = self.enemy_hero_info

        if not main:
            return [0.0] * HERO_FEATURE_DIM

        main_pos = _location(main)
        raw_enemy_pos = _location(enemy) if enemy else (100000.0, 100000.0)
        enemy_pos_visible = enemy is not None and raw_enemy_pos[0] != 100000 and raw_enemy_pos[1] != 100000
        if enemy_pos_visible:
            self._last_enemy_pos = raw_enemy_pos
            enemy_pos = raw_enemy_pos
        else:
            enemy_pos = self._last_enemy_pos if self._last_enemy_pos is not None else raw_enemy_pos
        enemy_visible = 1.0 if enemy_pos_visible else 0.0
        # 是否拥有可用的敌人位置（真实可见 或 缓存）；都没有时位置维度才被填 0。
        enemy_pos_usable = enemy_pos_visible or self._last_enemy_pos is not None

        main_x = _mirror_if_needed(main_pos[0], self.transform_camp2_to_camp1)
        main_z = _mirror_if_needed(main_pos[1], self.transform_camp2_to_camp1)
        rel_enemy_x = 0.0
        rel_enemy_z = 0.0
        enemy_dist = 1.0
        # 工程化 0/1 指标：敌方英雄是否在我的普攻范围内。
        # 不让网络从"距离 + 普攻范围"两个浮点里学减法/比较，直接喂答案。
        enemy_in_attack_range = 0.0
        if enemy_pos_usable:
            rel_enemy_x_raw = enemy_pos[0] - main_pos[0]
            rel_enemy_z_raw = enemy_pos[1] - main_pos[1]
            if self.transform_camp2_to_camp1:
                rel_enemy_x_raw = -rel_enemy_x_raw
                rel_enemy_z_raw = -rel_enemy_z_raw
            rel_enemy_x = _norm_signed(rel_enemy_x_raw, MAX_COORD)
            rel_enemy_z = _norm_signed(rel_enemy_z_raw, MAX_COORD)
            raw_dist = _dist(main_pos, enemy_pos)
            enemy_dist = _norm_positive(raw_dist, MAX_DISTANCE)
            main_atk_range = float(main.get("attack_range", 0)) if main else 0.0
            if main_atk_range > 0 and raw_dist <= main_atk_range:
                enemy_in_attack_range = 1.0

        # 朝向：协议给的 VInt3 在 -1000~+1000 区间，需要做镜像反转保持地图对称性。
        main_fwd = main.get("forward", {}) or {}
        main_fwd_x = _norm_signed(_mirror_if_needed(float(main_fwd.get("x", 0)), self.transform_camp2_to_camp1), MAX_FORWARD)
        main_fwd_z = _norm_signed(_mirror_if_needed(float(main_fwd.get("z", 0)), self.transform_camp2_to_camp1), MAX_FORWARD)
        enemy_fwd = (enemy.get("forward", {}) or {}) if enemy else {}
        enemy_fwd_x = _norm_signed(_mirror_if_needed(float(enemy_fwd.get("x", 0)), self.transform_camp2_to_camp1), MAX_FORWARD) if enemy else 0.0
        enemy_fwd_z = _norm_signed(_mirror_if_needed(float(enemy_fwd.get("z", 0)), self.transform_camp2_to_camp1), MAX_FORWARD) if enemy else 0.0

        feature = [
            # ── 己方英雄·血蓝/经济（8 维；删 hp_alive 与 hp_rate>0 等价；
            # money 与 money_cnt 在协议里是同一字段的 fallback，删一份）──
            _hp_rate(main),
            _ep_rate(main),
            _norm_positive(main.get("level", 1), MAX_LEVEL),
            _norm_positive(_cumulative_exp(main), MAX_EXP),
            _norm_positive(main.get("money_cnt", main.get("money", 0)), MAX_MONEY),
            _norm_positive(main.get("kill_cnt", 0), MAX_KDA),
            _norm_positive(main.get("dead_cnt", 0), MAX_KDA),
            _norm_positive(main.get("revive_time", 0), MAX_REVIVE),
            # ── 己方英雄·攻防属性（13维）──
            _norm_positive(main.get("phy_atk", 0), 1200.0),
            _norm_positive(main.get("mgc_atk", 0), 1000.0),
            _norm_positive(main.get("phy_def", 0), 1500.0),
            _norm_positive(main.get("mgc_def", 0), 1500.0),
            _norm_positive(main.get("mov_spd", 0), MAX_SPEED),
            _norm_positive(main.get("atk_spd", 0), MAX_ATK_SPD),
            _norm_positive(main.get("phy_vamp", 0), MAX_VAMP),
            _norm_positive(main.get("mgc_vamp", 0), MAX_VAMP),
            _norm_positive(main.get("phy_armor_hurt", 0), MAX_ARMOR_HURT),
            _norm_positive(main.get("mgc_armor_hurt", 0), MAX_ARMOR_HURT),
            _norm_positive(main.get("cd_reduce", 0), MAX_CD_REDUCE),
            _norm_positive(main.get("crit_rate", 0), MAX_CRIT_RATE),
            _norm_positive(main.get("crit_effe", 0), MAX_CRIT_EFFE),
            # ── 己方英雄·回复/抗性/视野（5维）──
            _norm_positive(main.get("hp_recover", 0), MAX_RECOVER),
            _norm_positive(main.get("ep_recover", 0), MAX_RECOVER),
            _norm_positive(main.get("ctrl_reduce", 0), MAX_CTRL_REDUCE),
            _norm_positive(main.get("sight_area", 0), MAX_SIGHT),
            _norm_positive(main.get("attack_range", 0), MAX_ATTACK_RANGE),
            # ── 己方英雄·伤害累计（3维）──
            _norm_positive(main.get("total_hurt_to_hero", 0), MAX_HURT),
            _norm_positive(main.get("total_be_hurt_by_hero", 0), MAX_HURT),
            _norm_positive(main.get("total_hurt", 0), MAX_TOTAL_HURT),
            # ── 己方英雄·位置/朝向/草丛（5维）──
            _norm_pos(main_x),
            _norm_pos(main_z),
            main_fwd_x,
            main_fwd_z,
            1.0 if main.get("is_in_grass", False) else 0.0,
            # ── 敌方英雄·可见性 + 身份/血蓝/经济（9 维）──
            enemy_visible,
            _hp_rate(enemy) if enemy else 0.0,
            _ep_rate(enemy) if enemy else 0.0,
            _norm_positive(enemy.get("level", 1), MAX_LEVEL) if enemy else 0.0,
            _norm_positive(_cumulative_exp(enemy), MAX_EXP) if enemy else 0.0,
            _norm_positive(enemy.get("money_cnt", enemy.get("money", 0)), MAX_MONEY) if enemy else 0.0,
            _norm_positive(enemy.get("kill_cnt", 0), MAX_KDA) if enemy else 0.0,
            _norm_positive(enemy.get("dead_cnt", 0), MAX_KDA) if enemy else 0.0,
            _norm_positive(enemy.get("revive_time", 0), MAX_REVIVE) if enemy else 0.0,
            # ── 敌方英雄·攻防属性（13维，雾隐时为 0）──
            _norm_positive(enemy.get("phy_atk", 0), 1200.0) if enemy else 0.0,
            _norm_positive(enemy.get("mgc_atk", 0), 1000.0) if enemy else 0.0,
            _norm_positive(enemy.get("phy_def", 0), 1500.0) if enemy else 0.0,
            _norm_positive(enemy.get("mgc_def", 0), 1500.0) if enemy else 0.0,
            _norm_positive(enemy.get("mov_spd", 0), MAX_SPEED) if enemy else 0.0,
            _norm_positive(enemy.get("atk_spd", 0), MAX_ATK_SPD) if enemy else 0.0,
            _norm_positive(enemy.get("phy_vamp", 0), MAX_VAMP) if enemy else 0.0,
            _norm_positive(enemy.get("mgc_vamp", 0), MAX_VAMP) if enemy else 0.0,
            _norm_positive(enemy.get("phy_armor_hurt", 0), MAX_ARMOR_HURT) if enemy else 0.0,
            _norm_positive(enemy.get("mgc_armor_hurt", 0), MAX_ARMOR_HURT) if enemy else 0.0,
            _norm_positive(enemy.get("cd_reduce", 0), MAX_CD_REDUCE) if enemy else 0.0,
            _norm_positive(enemy.get("crit_rate", 0), MAX_CRIT_RATE) if enemy else 0.0,
            _norm_positive(enemy.get("crit_effe", 0), MAX_CRIT_EFFE) if enemy else 0.0,
            # ── 敌方英雄·回复/抗性/视野（5维）──
            _norm_positive(enemy.get("hp_recover", 0), MAX_RECOVER) if enemy else 0.0,
            _norm_positive(enemy.get("ep_recover", 0), MAX_RECOVER) if enemy else 0.0,
            _norm_positive(enemy.get("ctrl_reduce", 0), MAX_CTRL_REDUCE) if enemy else 0.0,
            _norm_positive(enemy.get("sight_area", 0), MAX_SIGHT) if enemy else 0.0,
            _norm_positive(enemy.get("attack_range", 0), MAX_ATTACK_RANGE) if enemy else 0.0,
            # ── 敌方英雄·伤害累计（2维）──
            _norm_positive(enemy.get("total_hurt_to_hero", 0), MAX_HURT) if enemy else 0.0,
            _norm_positive(enemy.get("total_hurt", 0), MAX_TOTAL_HURT) if enemy else 0.0,
            # ── 敌方英雄·相对位置/朝向/草丛（6维）──
            rel_enemy_x,
            rel_enemy_z,
            enemy_dist,
            enemy_fwd_x,
            enemy_fwd_z,
            1.0 if (enemy and enemy.get("is_in_grass", False)) else 0.0,
            # ── 工程化 0/1 指标 ──
            enemy_in_attack_range,
        ]

        # ── 对称技能编码（己方6槽×6 + 敌方6槽×6 + combo=1 = 73 维）──
        # 每槽：level / usable / cd_progress / usedTimes / hitHeroTimes / succUsedInFrame。
        # 鲁班/狄仁杰只有 4-5 个有效技能槽（被动 + 1234 + 召唤师），protobuf 兜底到 6
        # 已经有 1-2 个槽是空的；slots=10 时后 4 槽永远全 0，纯白占维。
        # 故意 **不** 喂 configId / slot_type 标量：这两个字段是分类 id，归一化标量无语义。
        feature.extend(self._full_skill_encoding(main, slots=6))
        feature.extend(self._full_skill_encoding(enemy, slots=6))
        feature.append(self._combo_active(main))
        # ── Buff 状态（己方3维 + 敌方3维 = 6维）──
        feature.extend(self._buff_features(main))
        feature.extend(self._buff_features(enemy) if enemy else [0.0, 0.0, 0.0])
        # ── 装备状态（己方1维）──
        feature.append(self._equip_count(main))
        # ── 本帧事件：6 维（技能使用 / 三类承伤来源 / 总承伤 / take_hurt sourceType 摘要）──
        # 协议直给的"刚刚发生"信号方差大但稀疏，转成 0/1 喂给 critic 帮它对齐瞬时奖励。
        feature.extend(self._frame_event_features(main))
        # ── attack_target 仇恨（4维 0/1）──
        feature.extend(self._attack_target_features(main, enemy))
        # ── 被动就绪 / 装备主动就绪 / 双方含金值（4 维；assist_cnt 在 1v1 恒 0 已删）──
        feature.extend(self._misc_meta_features(main, enemy))
        # ── 英雄身份 one-hot（己方 2 维 + 敌方 2 维 = 4 维）──
        # 鲁班 / 狄仁杰技能机制完全不同，显式喂身份比让模型从属性反推稳得多。
        feature.extend(self._hero_id_one_hot(main))
        feature.extend(self._hero_id_one_hot(enemy))
        # ── Buff 详情（己方12维 + 敌方12维）──
        # 不增加维度以保持 ckpt shape 兼容；把旧的 configId 标量槽重编码为语义 0/1/层数。
        feature.extend(self._full_buff_encoding(main, slots=4))
        feature.extend(self._full_buff_encoding(enemy, slots=4))
        # ── Buff Marks（己方2×2 + 敌方2×2；configId/layer，origin_actorId 是 runtime id 当标量无语义→弃用）──
        # 狄仁杰被动 mark 通常 1-2 层，slots=5 后 3 位常恒 0。
        feature.extend(self._buff_marks_encoding(main, slots=2))
        feature.extend(self._buff_marks_encoding(enemy, slots=2))
        # ── 敌方装备数量（1维）──
        feature.append(self._equip_count(enemy))
        # ── 装备总价值（己方 + 敌方 = 2维）──
        feature.append(self._equip_total_cost(main))
        feature.append(self._equip_total_cost(enemy))
        # ── 行为状态 behav_mode（己方 + 敌方 = 2维）──
        feature.append(_norm_positive(float(main.get("behav_mode", 0)), 10.0))
        feature.append(_norm_positive(float(enemy.get("behav_mode", 0)), 10.0) if enemy else 0.0)
        # （装备 configId 槽位编码已弃用：6 件装备 id 当 float 标量喂网络
        # 没有稳定语义，与 _equip_total_cost / _equip_count 信息高度重合，纯噪声维。）
        # ── hit_target_info：连续命中 / 命中敌方英雄 / 条数（3维）──
        # 协议字段里 skill_id 是分类 id 当标量无语义；slot_type 与本帧 succUsedInFrame 重复，故都不喂。
        feature.extend(self._hit_target_features(main, enemy))
        # ── 敌方是否能看到我（camp_visible，1维）──
        feature.append(self._enemy_can_see_me(main))
        assert len(feature) == HERO_FEATURE_DIM, (
            f"hero feature length mismatch: {len(feature)} != {HERO_FEATURE_DIM}"
        )
        return feature

    def _hero_id_one_hot(self, hero):
        """英雄 config_id one-hot（112 鲁班 / 133 狄仁杰）。雾隐 / None 时全 0。"""
        if not hero:
            return [0.0] * len(HERO_ID_LIST)
        cid = int(hero.get("config_id", 0))
        return [1.0 if cid == h else 0.0 for h in HERO_ID_LIST]

    def _generate_hero_info(self, frame_state):
        self.main_hero_info = None
        self.enemy_hero_info = None
        self.main_runtime_id = 0
        self.enemy_runtime_id = 0
        # 缓存 frame_state 用于读取小兵 runtime_id（attack_target 仇恨判定）。
        self._frame_state = frame_state
        for hero in frame_state.get("hero_states", []):
            if _same_camp(hero.get("camp"), self.main_camp):
                self.main_hero_info = hero
                self.main_runtime_id = int(hero.get("runtime_id", 0))
            else:
                self.enemy_hero_info = hero
                self.enemy_runtime_id = int(hero.get("runtime_id", 0))

    def _combo_active(self, hero):
        """多段技能激活窗口：任意一槽 comboEffectTime > 0 即视为连招就绪。

        对应鲁班五次普攻后扫射、狄仁杰一技能 / 二技能多段、装备主动连击等。
        直接以 0/1 喂给 policy head，省去网络从槽位状态自学"现在该接二段"。
        """
        if not hero:
            return 0.0
        slot_states = hero.get("skill_state", {}).get("slot_states", []) or []
        for slot in slot_states:
            if float(slot.get("comboEffectTime", 0)) > 0:
                return 1.0
            if int(slot.get("nextConfigID", 0)) > 0:
                return 1.0
        return 0.0

    def _full_buff_encoding(self, hero, slots=10):
        """Buff 语义摘要，长度保持 slots*3 不变以兼容 ckpt。

        旧实现把 configId 当连续标量喂给网络，数值大小没有策略语义；这里在同样 12 维
        空间内改成稳定语义位，让网络更容易学：
          heal / fountain / speed / slow / cleanse / luban_any / luban_enhanced /
          direnjie_any / buff_count / max_times / mark_layer / known_ratio。
        """
        if not hero:
            return [0.0] * (slots * 3)
        buff_state = hero.get("buff_state", {}) or {}
        buff_skills = buff_state.get("buff_skills", []) or []
        marks = buff_state.get("buff_marks", []) or []
        buff_ids = set()
        max_times = 0.0
        for bs in buff_skills:
            try:
                bid = int(bs.get("configId", 0))
            except (TypeError, ValueError):
                bid = 0
            if bid > 0:
                buff_ids.add(bid)
            max_times = max(max_times, float(bs.get("times", 0)))

        mark_ids = set()
        mark_layer_max = 0.0
        for mark in marks:
            try:
                mid = int(mark.get("configId", 0))
            except (TypeError, ValueError):
                mid = 0
            if mid > 0:
                mark_ids.add(mid)
            mark_layer_max = max(mark_layer_max, float(mark.get("layer", 0)))

        known_ids = (
            HEAL_BUFF_IDS
            | SPEED_BUFF_IDS
            | SLOW_BUFF_IDS
            | CLEANSE_BUFF_IDS
            | LUBAN_BUFF_IDS
            | DIRENJIE_BUFF_IDS
        )
        known_count = len((buff_ids | mark_ids) & known_ids)
        total_count = max(1, len(buff_ids) + len(mark_ids))
        values = [
            1.0 if buff_ids & HEAL_BUFF_IDS else 0.0,
            1.0 if buff_ids & FOUNTAIN_HEAL_BUFF_IDS else 0.0,
            1.0 if buff_ids & SPEED_BUFF_IDS else 0.0,
            1.0 if buff_ids & SLOW_BUFF_IDS else 0.0,
            1.0 if buff_ids & CLEANSE_BUFF_IDS else 0.0,
            1.0 if (buff_ids | mark_ids) & LUBAN_BUFF_IDS else 0.0,
            1.0 if (buff_ids | mark_ids) & LUBAN_ENHANCED_BUFF_IDS else 0.0,
            1.0 if (buff_ids | mark_ids) & DIRENJIE_BUFF_IDS else 0.0,
            _norm_positive(len(buff_skills), 10.0),
            _norm_positive(max_times, 50.0),
            _norm_positive(mark_layer_max, 5.0),
            _clip01(known_count / total_count),
        ]
        return values[: slots * 3]

    def _buff_marks_encoding(self, hero, slots=5):
        """Buff 印记：每位 2 维（configId, layer）。

        origin_actorId 是 runtime id（每局每生物随机变），当 float 标量喂没有任何稳定语义 → 弃用。
        """
        if not hero:
            return [0.0] * (slots * 2)
        marks = hero.get("buff_state", {}).get("buff_marks", []) or []
        values = []
        for i in range(slots):
            if i < len(marks):
                values.extend([
                    _norm_positive(float(marks[i].get("configId", 0)), 100000.0),
                    _norm_positive(float(marks[i].get("layer", 0)), 5.0),
                ])
            else:
                values.extend([0.0, 0.0])
        return values[: slots * 2]

    def _full_skill_encoding(self, hero, slots=6):
        """对称技能编码：每槽 6 维（level, usable, cd_progress, usedTimes, hitHeroTimes,
        succUsedInFrame）。

        configId / slot_type 是分类 id，归一化标量喂入无语义；
        若日后想用，应做 embedding，而不是把 id 当浮点数。
        """
        if not hero:
            return [0.0] * (slots * 6)
        slot_states = hero.get("skill_state", {}).get("slot_states", []) or []
        values = []
        for i in range(slots):
            if i < len(slot_states):
                slot = slot_states[i]
                cd = float(slot.get("cooldown", 0))
                cd_max = float(slot.get("cooldown_max", 0))
                values.extend([
                    _norm_positive(float(slot.get("level", 0)), 3.0),
                    1.0 if slot.get("usable", False) else 0.0,
                    _clip01(1.0 - _safe_div(cd, cd_max)),
                    _norm_positive(float(slot.get("usedTimes", 0)), 50.0),
                    _norm_positive(float(slot.get("hitHeroTimes", 0)), 20.0),
                    1.0 if int(slot.get("succUsedInFrame", 0)) > 0 else 0.0,
                ])
            else:
                values.extend([0.0] * 6)
        return values[: slots * 6]

    def _equip_count(self, hero):
        """已购买装备数量（归一化到 [0,1]，满装 6 件）。"""
        equips = hero.get("equip_state", {}).get("equips", []) if hero else []
        count = sum(1 for eq in equips if eq.get("configId", 0) > 0)
        return _norm_positive(count, 6.0)

    def _hit_target_features(self, main, enemy):
        """hit_target_info 摘要（3 维）：max_conti / hitting_enemy_hero / hit_count。

        skill_id 是分类 id 当 float 无语义，slot_type 与 _frame_event_features 的
        succUsedInFrame 重复，故都不喂。
        """
        if not main:
            return [0.0, 0.0, 0.0]
        hits = main.get("hit_target_info", []) or []
        max_conti = 0.0
        hitting_enemy = 0.0
        enemy_rid = self.enemy_runtime_id
        for h in hits:
            conti = float(h.get("conti_hit_count", 0))
            if conti > max_conti:
                max_conti = conti
            if enemy_rid > 0 and int(h.get("hit_target", 0)) == enemy_rid:
                hitting_enemy = 1.0
        return [
            _norm_positive(max_conti, 10.0),
            hitting_enemy,
            _norm_positive(len(hits), 4.0),
        ]

    def _enemy_can_see_me(self, main):
        """敌方是否能看到我（基于 camp_visible 字段）。

        camp_visible = [蓝方可见, 红方可见]。
        如果我是蓝方，敌方可见 = camp_visible[1]。
        知道"对面能不能看到我"影响偷袭/撤退决策。
        """
        if not main:
            return 0.0
        camp_vis = main.get("camp_visible", []) or []
        if len(camp_vis) < 2:
            return 0.0
        enemy_index = 1 if not self.transform_camp2_to_camp1 else 0
        return 1.0 if camp_vis[enemy_index] else 0.0

    def _equip_total_cost(self, hero):
        """装备总花费归一化（反映装备强度）。

        sum(buyPrice × amount) / MAX_EQUIP_COST ∈ [0,1]。
        1v1 满装大约 15000-18000 金，MAX 设 20000。
        让 AI 知道"我/对面的装备值多少钱"→ 判断战力差距。
        """
        if not hero:
            return 0.0
        equips = hero.get("equip_state", {}).get("equips", []) if hero else []
        total = 0.0
        for eq in equips:
            if eq.get("configId", 0) > 0:
                total += float(eq.get("buyPrice", 0)) * max(1, float(eq.get("amount", 1)))
        return _norm_positive(total, 20000.0)

    def _buff_features(self, hero):
        """提取 buff 摘要特征（共 3 维）：
        - buff_count：活跃 buff 数量（归一化）
        - has_cc：是否处于控制中
        - mark_layer_max：印记最大层数（归一化到 5 层；狄仁杰/鲁班被动叠层）
        """
        buff_state = hero.get("buff_state", {}) if hero else {}
        buff_skills = buff_state.get("buff_skills", []) or []
        buff_count = _norm_positive(len(buff_skills), 10.0)
        has_cc = 0.0
        abilities = hero.get("abilities", []) if hero else []
        if abilities and len(abilities) > 0 and not abilities[0]:
            has_cc = 1.0

        # 印记层数：狄仁杰被动靠 buff_marks.layer 叠层，决定攻速 / 移速 / 输出。
        # 取 layer 最大值，归一化到 5（被动满层）。
        buff_marks = buff_state.get("buff_marks", []) or []
        mark_layer_max = 0.0
        for m in buff_marks:
            layer = float(m.get("layer", 0))
            if layer > mark_layer_max:
                mark_layer_max = layer
        mark_layer_norm = _norm_positive(mark_layer_max, 5.0)
        return [buff_count, has_cc, mark_layer_norm]

    def _frame_event_features(self, main):
        """本帧瞬时事件（6 维）：
        skill_used / hurt_from_tower / hurt_from_hero / hurt_from_minion /
        hurt_total_norm / take_hurt_source_type_max（攻击源类别最大值，归一化）。

        skillSlot 与"己方技能 succUsedInFrame"重复；sourceID 是 runtime id 当 float 无语义 → 弃用。
        """
        if not main:
            return [0.0] * 6

        skill_used = 0.0
        for slot in main.get("skill_state", {}).get("slot_states", []) or []:
            if int(slot.get("succUsedInFrame", 0)) > 0:
                skill_used = 1.0
                break

        atker_kind_map = {}
        for hero in self._frame_state.get("hero_states", []) or []:
            atker_kind_map[int(hero.get("runtime_id", 0))] = "hero"
        for npc in self._frame_state.get("npc_states", []) or []:
            if _is_tower_subtype(npc.get("sub_type", -1)):
                atker_kind_map[int(npc.get("runtime_id", 0))] = "tower"
            else:
                atker_kind_map[int(npc.get("runtime_id", 0))] = "minion"

        hurt_from_tower = 0.0
        hurt_from_hero = 0.0
        hurt_from_minion = 0.0
        hurt_total = 0.0
        max_src_type = 0.0
        for h in main.get("take_hurt_infos", []) or []:
            atker = int(h.get("atker", 0))
            hv = float(h.get("hurtValue", 0))
            hurt_total += hv
            kind = atker_kind_map.get(atker, "")
            if kind == "tower":
                hurt_from_tower = 1.0
            elif kind == "hero":
                hurt_from_hero = 1.0
            elif kind == "minion":
                hurt_from_minion = 1.0
            if hv > 0:
                max_src_type = max(max_src_type, float(h.get("sourceType", 0)))
        return [
            skill_used,
            hurt_from_tower,
            hurt_from_hero,
            hurt_from_minion,
            _norm_positive(hurt_total, MAX_FRAME_HURT),
            _norm_positive(max_src_type, 30.0),
        ]

    def _attack_target_features(self, main, enemy):
        """attack_target 仇恨指针（共 4 维 0/1）。

        - main_targeting_enemy_hero：我正瞄准敌方英雄
        - main_targeting_enemy_minion：我正瞄准敌方小兵（"我在补刀 / 推线"）
        - enemy_targeting_main_hero：对面正在锁我（雾隐时为 0）
        - enemy_targeting_my_minion：对面正在打我方小兵（即我方处于"上去贴脸"窗口）

        协议字段：hero.attack_target = runtime_id。
        """
        result = [0.0, 0.0, 0.0, 0.0]
        if not main:
            return result

        # 收集双方阵营的小兵 runtime_id
        my_minion_ids = set()
        enemy_minion_ids = set()
        for npc in self._frame_state.get("npc_states", []) or []:
            if _is_tower_subtype(npc.get("sub_type", -1)) or float(npc.get("max_hp", 0)) <= 0:
                continue
            rid = int(npc.get("runtime_id", 0))
            if _same_camp(npc.get("camp"), self.main_camp):
                my_minion_ids.add(rid)
            else:
                enemy_minion_ids.add(rid)

        main_target = int(main.get("attack_target", 0))
        if main_target > 0:
            if main_target == self.enemy_runtime_id:
                result[0] = 1.0
            elif main_target in enemy_minion_ids:
                result[1] = 1.0

        if enemy:
            enemy_target = int(enemy.get("attack_target", 0))
            if enemy_target > 0:
                if enemy_target == self.main_runtime_id:
                    result[2] = 1.0
                elif enemy_target in my_minion_ids:
                    result[3] = 1.0
        return result

    def _misc_meta_features(self, main, enemy):
        """杂项 meta（共 4 维）：

        - main_passive_ready：被动技能 cooldown==0
        - main_active_equip_ready：任一装备主动技能 cooldown==0（如鞋子主动）
        - main_kill_income / enemy_kill_income：含金值（被击杀给对面的金钱）

        （删除 main_assist_cnt / enemy_assist_cnt：1v1 没有助攻概念，恒为 0。）
        """
        passive_ready = 0.0
        passives = main.get("passive_skill", []) if main else []
        if passives:
            for ps in passives:
                if float(ps.get("cooldown", 0)) <= 0:
                    passive_ready = 1.0
                    break
        else:
            # 协议未给则默认就绪（被动一般无 cd）
            passive_ready = 1.0

        active_equip_ready = 0.0
        equips = main.get("equip_state", {}).get("equips", []) if main else []
        for eq in equips:
            actives = eq.get("active_skill", []) or []
            for act in actives:
                if int(act.get("active_skillid", 0)) > 0 and float(act.get("cooldown", 0)) <= 0:
                    active_equip_ready = 1.0
                    break
            if active_equip_ready > 0:
                break

        return [
            passive_ready,
            active_equip_ready,
            _norm_positive(main.get("kill_income", 0) if main else 0, MAX_BOUNTY),
            _norm_positive(enemy.get("kill_income", 0) if enemy else 0, MAX_BOUNTY),
        ]
