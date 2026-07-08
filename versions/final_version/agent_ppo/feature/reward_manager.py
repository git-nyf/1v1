#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
2026 年协议奖励设计（frame_state 扁平字段）
"""

import math
from agent_ppo.conf.conf import GameConfig
from agent_ppo.feature import potential


def _camp_id(camp):
    return int(camp)


def _same_camp(a, b):
    return _camp_id(a) == _camp_id(b)


def _is_tower_subtype(sub_type):
    return sub_type == "ACTOR_SUB_TOWER" or sub_type == 21


def _is_soldier_subtype(sub_type):
    return sub_type == "ACTOR_SUB_SOLDIER" or sub_type == 13


def _frame_no(frame_data):
    return int(frame_data.get("frame_no", 0) or 0)


def _clip(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def _smoothstep(edge0, edge1, x):
    if edge0 == edge1:
        return float(x >= edge1)
    t = _clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _hp_rate(unit):
    if unit is None:
        return 0.0
    return _clip(float(unit.get("hp", 0)) / max(float(unit.get("max_hp", 1) or 1), 1.0))


def _position(unit):
    if unit is None:
        return None
    location = unit.get("location") or {}
    x = location.get("x", 100000)
    z = location.get("z", 100000)
    if x == 100000 or z == 100000:
        return None
    return float(x), float(z)


def _distance(unit_a, unit_b):
    pos_a, pos_b = _position(unit_a), _position(unit_b)
    if pos_a is None or pos_b is None:
        return None
    return math.dist(pos_a, pos_b)

# Used to record various reward information
# 用于记录各个奖励信息
class RewardStruct:
    def __init__(self, m_weight=0.0):
        self.cur_frame_value = 0.0
        self.last_frame_value = 0.0
        self.value = 0.0
        self.weight = m_weight
        self.min_value = -1
        self.is_first_arrive_center = True


# Used to initialize various reward information
# 用于初始化各个奖励信息
def init_calc_frame_map():
    calc_frame_map = {}
    for key, weight in GameConfig.REWARD_WEIGHT_DICT.items():
        calc_frame_map[key] = RewardStruct(weight)
    return calc_frame_map


class GameRewardManager:
    def __init__(self, main_hero_runtime_id):
        self.main_hero_player_id = main_hero_runtime_id
        self.main_hero_camp = -1
        self.main_hero_hp = -1
        self.main_hero_organ_hp = -1
        self.m_reward_value = {}
        self.m_last_frame_no = -1
        self.m_cur_calc_frame_map = init_calc_frame_map()
        self.m_main_calc_frame_map = init_calc_frame_map()
        self.m_enemy_calc_frame_map = init_calc_frame_map()
        self.m_init_calc_frame_map = {}
        self.time_scale_arg = GameConfig.TIME_SCALE_ARG
        self.m_main_hero_config_id = -1
        self.m_each_level_max_exp = {}
        self.init_max_exp_of_each_hero()
        self.m_max_exp_sum = sum(self.m_each_level_max_exp.values())

    # Used to initialize the maximum experience value for each agent level
    # 用于初始化智能体各个等级的最大经验值
    def init_max_exp_of_each_hero(self):
        self.m_each_level_max_exp.clear()
        self.m_each_level_max_exp[1] = 160
        self.m_each_level_max_exp[2] = 298
        self.m_each_level_max_exp[3] = 446
        self.m_each_level_max_exp[4] = 524
        self.m_each_level_max_exp[5] = 613
        self.m_each_level_max_exp[6] = 713
        self.m_each_level_max_exp[7] = 825
        self.m_each_level_max_exp[8] = 950
        self.m_each_level_max_exp[9] = 1088
        self.m_each_level_max_exp[10] = 1240
        self.m_each_level_max_exp[11] = 1406
        self.m_each_level_max_exp[12] = 1585
        self.m_each_level_max_exp[13] = 1778
        self.m_each_level_max_exp[14] = 1984

    def result(self, frame_data):
        self.frame_data_process(frame_data)
        self.get_reward(frame_data, self.m_reward_value)
        return self.m_reward_value

    # Calculate the value of each reward item in each frame
    # 计算每帧的每个奖励子项的信息
    def set_cur_calc_frame_vec(self, cul_calc_frame_map, frame_data, camp):

        # Get both agents
        # 获取双方智能体
        main_hero, enemy_hero = None, None
        hero_list = frame_data["hero_states"]
        for hero in hero_list:
            hero_camp = hero["camp"]
            if _same_camp(hero_camp, camp):
                main_hero = hero
            else:
                enemy_hero = hero
        if main_hero is None:
            for reward_struct in cul_calc_frame_map.values():
                reward_struct.last_frame_value = reward_struct.cur_frame_value
            return
        main_hero_hp = main_hero.get("hp", 0)
        main_hero_max_hp = main_hero.get("max_hp", 1) or 1
        main_hero_ep = main_hero.get("ep", 0)
        main_hero_max_ep = main_hero.get("max_ep", 0)

        # Get both defense towers
        # 获取双方防御塔
        main_tower, main_spring, enemy_tower, enemy_spring = None, None, None, None
        main_soldiers, enemy_soldiers = [], []
        npc_list = frame_data["npc_states"]
        for organ in npc_list:
            organ_camp = organ["camp"]
            organ_subtype = organ["sub_type"]
            if _same_camp(organ_camp, camp):
                if _is_tower_subtype(organ_subtype):
                    main_tower = organ
                elif _is_soldier_subtype(organ_subtype):
                    main_soldiers.append(organ)
                elif organ_subtype == "ACTOR_SUB_CRYSTAL" or organ_subtype == 24:
                    main_spring = organ
            else:
                if _is_tower_subtype(organ_subtype):
                    enemy_tower = organ
                elif _is_soldier_subtype(organ_subtype):
                    enemy_soldiers.append(organ)
                elif organ_subtype == "ACTOR_SUB_CRYSTAL" or organ_subtype == 24:
                    enemy_spring = organ

        for reward_name, reward_struct in cul_calc_frame_map.items():
            reward_struct.last_frame_value = reward_struct.cur_frame_value
            # Money
            # 金钱
            if reward_name == "money":
                reward_struct.cur_frame_value = _clip(
                    float(main_hero.get("money_cnt", main_hero.get("money", 0))) / 10000.0
                )
            # Health points
            # 生命值
            elif reward_name == "hp_point":
                reward_struct.cur_frame_value = self.calculate_survival_margin(main_hero)
            # Energy points
            # 法力值
            elif reward_name == "ep_rate":
                if main_hero_max_ep == 0 or main_hero_hp <= 0:
                    reward_struct.cur_frame_value = 0
                else:
                    reward_struct.cur_frame_value = main_hero_ep / float(main_hero_max_ep)
            # Kills
            # 击杀
            elif reward_name == "kill":
                reward_struct.cur_frame_value = main_hero.get("kill_cnt", 0)
            # Deaths
            # 死亡
            elif reward_name == "death":
                reward_struct.cur_frame_value = main_hero.get("dead_cnt", 0)
            # Tower health points
            # 塔血量
            elif reward_name == "tower_hp_point":
                if enemy_tower is None:
                    reward_struct.cur_frame_value = reward_struct.last_frame_value
                else:
                    reward_struct.cur_frame_value = self.calculate_enemy_tower_damage(enemy_tower)
            elif reward_name == "tower_destroy":
                if enemy_tower is None:
                    reward_struct.cur_frame_value = reward_struct.last_frame_value
                else:
                    reward_struct.cur_frame_value = float(self.is_tower_destroyed(enemy_tower))
            # Last hit
            # 补刀
            elif reward_name == "last_hit":
                reward_struct.cur_frame_value = 0.0
                frame_action = frame_data.get("frame_action", {}) or {}
                if "dead_action" in frame_action:
                    dead_actions = frame_action["dead_action"]
                    for dead_action in dead_actions:
                        if (
                            dead_action["killer"]["runtime_id"] == main_hero["runtime_id"]
                            and _is_soldier_subtype(dead_action["death"]["sub_type"])
                        ):
                            reward_struct.cur_frame_value += 1.0
                        elif (
                            enemy_hero is not None
                            and dead_action["killer"]["runtime_id"] == enemy_hero["runtime_id"]
                            and _is_soldier_subtype(dead_action["death"]["sub_type"])
                        ):
                            reward_struct.cur_frame_value -= 1.0
            # Experience points
            # 经验值
            elif reward_name == "exp":
                reward_struct.cur_frame_value = _clip(
                    self.calculate_exp_sum(main_hero) / max(float(self.m_max_exp_sum), 1.0)
                )
            # Forward
            # 前进
            elif reward_name == "forward":
                if main_tower is not None and enemy_tower is not None:
                    reward_struct.cur_frame_value = self.calculate_forward(main_hero, main_tower, enemy_tower)
                else:
                    reward_struct.cur_frame_value = reward_struct.last_frame_value
            elif reward_name == "safe_siege":
                if main_tower is not None and enemy_tower is not None:
                    reward_struct.cur_frame_value = self.calculate_safe_siege(
                        main_hero, enemy_hero, main_tower, enemy_tower, main_soldiers
                    )
                else:
                    reward_struct.cur_frame_value = reward_struct.last_frame_value

    # Calculate the total amount of experience gained using agent level and current experience value
    # 用智能体等级和当前经验值，计算获得经验值的总量
    def calculate_exp_sum(self, this_hero_info):
        exp_sum = 0.0
        for i in range(1, this_hero_info["level"]):
            exp_sum += self.m_each_level_max_exp[i]
        exp_sum += this_hero_info["exp"]
        return exp_sum

    def calculate_enemy_tower_damage(self, enemy_tower):
        return potential.enemy_tower_damage(enemy_tower)

    def is_tower_destroyed(self, tower):
        return potential.is_destroyed(tower)

    def calculate_survival_margin(self, hero):
        return potential.survival_margin(hero)

    # Calculate the forward reward based on the distance between the agent and both defensive towers
    # 用智能体到双方防御塔的距离，计算前进奖励
    def calculate_forward(self, main_hero, main_tower, enemy_tower):
        return potential.lane_progress(main_hero, main_tower, enemy_tower)

    def calculate_safe_siege(self, main_hero, enemy_hero, main_tower, enemy_tower, main_soldiers):
        return potential.safe_siege(main_hero, enemy_hero, main_tower, enemy_tower, main_soldiers)

    # Calculate the reward item information for both sides using frame data
    # 用帧数据来计算两边的奖励子项信息
    def frame_data_process(self, frame_data):
        main_camp, enemy_camp = -1, -1

        for hero in frame_data["hero_states"]:
            if hero["runtime_id"] == self.main_hero_player_id:
                main_camp = hero["camp"]
                self.main_hero_camp = main_camp
            else:
                enemy_camp = hero["camp"]
        self.set_cur_calc_frame_vec(self.m_main_calc_frame_map, frame_data, main_camp)
        self.set_cur_calc_frame_vec(self.m_enemy_calc_frame_map, frame_data, enemy_camp)

    # Use the values obtained in each frame to calculate the corresponding reward value
    # 用每一帧得到的奖励子项信息来计算对应的奖励值
    def get_reward(self, frame_data, reward_dict):
        reward_dict.clear()
        frame_no = _frame_no(frame_data)
        is_first_frame = self.m_last_frame_no < 0
        reward_sum, weight_sum = 0.0, 0.0
        for reward_name, reward_struct in self.m_cur_calc_frame_map.items():
            if is_first_frame:
                reward_struct.cur_frame_value = 0.0
                reward_struct.last_frame_value = 0.0
                reward_struct.value = 0.0
            elif reward_name == "ep_rate":
                reward_struct.cur_frame_value = self.m_main_calc_frame_map[reward_name].cur_frame_value
                reward_struct.last_frame_value = self.m_main_calc_frame_map[reward_name].last_frame_value
                if reward_struct.last_frame_value > 0:
                    reward_struct.value = reward_struct.cur_frame_value - reward_struct.last_frame_value
                else:
                    reward_struct.value = 0
            elif reward_name == "death":
                reward_struct.cur_frame_value = self.m_main_calc_frame_map[reward_name].cur_frame_value
                reward_struct.last_frame_value = self.m_main_calc_frame_map[reward_name].last_frame_value
                reward_struct.value = reward_struct.cur_frame_value - reward_struct.last_frame_value
            elif reward_name == "kill":
                reward_struct.cur_frame_value = self.m_main_calc_frame_map[reward_name].cur_frame_value
                reward_struct.last_frame_value = self.m_main_calc_frame_map[reward_name].last_frame_value
                reward_struct.value = reward_struct.cur_frame_value - reward_struct.last_frame_value
            elif reward_name == "exp":
                main_hero = None
                for hero in frame_data["hero_states"]:
                    if hero["runtime_id"] == self.main_hero_player_id:
                        main_hero = hero
                if main_hero and main_hero["level"] >= 15:
                    reward_struct.value = 0
                else:
                    reward_struct.cur_frame_value = (
                        self.m_main_calc_frame_map[reward_name].cur_frame_value
                        - self.m_enemy_calc_frame_map[reward_name].cur_frame_value
                    )
                    reward_struct.last_frame_value = (
                        self.m_main_calc_frame_map[reward_name].last_frame_value
                        - self.m_enemy_calc_frame_map[reward_name].last_frame_value
                    )
                    reward_struct.value = reward_struct.cur_frame_value - reward_struct.last_frame_value
            elif reward_name == "forward":
                reward_struct.cur_frame_value = (
                    self.m_main_calc_frame_map[reward_name].cur_frame_value
                    - self.m_enemy_calc_frame_map[reward_name].cur_frame_value
                )
                reward_struct.last_frame_value = (
                    self.m_main_calc_frame_map[reward_name].last_frame_value
                    - self.m_enemy_calc_frame_map[reward_name].last_frame_value
                )
                reward_struct.value = reward_struct.cur_frame_value - reward_struct.last_frame_value
            elif reward_name == "last_hit":
                reward_struct.value = self.m_main_calc_frame_map[reward_name].cur_frame_value
            else:
                reward_struct.cur_frame_value = (
                    self.m_main_calc_frame_map[reward_name].cur_frame_value
                    - self.m_enemy_calc_frame_map[reward_name].cur_frame_value
                )
                reward_struct.last_frame_value = (
                    self.m_main_calc_frame_map[reward_name].last_frame_value
                    - self.m_enemy_calc_frame_map[reward_name].last_frame_value
                )
                reward_struct.value = reward_struct.cur_frame_value - reward_struct.last_frame_value

            reward_struct.value = _clip(
                reward_struct.value,
                -GameConfig.REWARD_ITEM_CLIP,
                GameConfig.REWARD_ITEM_CLIP,
            )

            weight_sum += reward_struct.weight

            time_scale = 1.0
            
            if self.time_scale_arg > 0:
                if reward_name not in GameConfig.REWARD_WITHOUT_TIME_SCALE:
                    time_scale = math.pow(0.6, 1.0 * frame_no / self.time_scale_arg)

            reward_dict[reward_name+"_origin"] = reward_struct.value
            reward_dict[reward_name+"_weight"] = reward_struct.value * reward_struct.weight * time_scale
            reward_sum += reward_dict[reward_name+"_weight"]
            
        reward_dict["reward_sum"] = _clip(
            reward_sum,
            -GameConfig.REWARD_SUM_CLIP,
            GameConfig.REWARD_SUM_CLIP,
        )
        self.m_last_frame_no = frame_no
