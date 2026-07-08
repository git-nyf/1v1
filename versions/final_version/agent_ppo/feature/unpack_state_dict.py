"""Unpack 2026 flat frame_state dictionaries into typed helper objects.

Only protocol-level structure is encoded here. Hero-specific buff/mark ids,
soldier config ids, and neutral-object ids must be confirmed from real 2026
frames before being treated as stable features.
"""
from typing import List
import json
import numpy as np
from agent_ppo.conf.conf import Config

inverse_position = False    # 是否翻转

class Info:
    UNSEEN_PADDING = 100000    # 对无法看到位置的填充值 (与默认填充值保持一致)
    """将环境返回信息进行解包(将key转化为属性)
    Args:
        state_dict: [dict] 环境返回的某一方信息state_dicts[0/1]
        reverse_camp1: [bool] 是否将红色方阵营获得的所有位置及朝向进行反转

    由于bullet可能是由当前不在视野中的单位发出的, 但是之前见过,
    因此需要记录下当前全部的id类型, 使用id2type进行记忆
    """
    def __init__(self, state_dict=None, reverse_camp1=True):
        # 将能够发子弹的id与类别进行对应
        # 类别包含hero, organ, soldier, crab (用于子弹从属, 攻击目标判定)
        self.id2type = {}
        self.state_dict = state_dict
        self.reverse_camp1 = reverse_camp1
        if state_dict is not None:
            self.update(state_dict)
    
    def reset(self):
        self.id2type = {}
    
    def update(self, state_dict: dict):
        s = self.state_dict = state_dict
        self.player_id = s['player_id']    # 玩家编号(用于确定使用的英雄)
        self.frame_state = frame = s['frame_state']    # 帧内状态信息
        self.player_camp = cvt_camp_to_index(_observer_camp(s, self.player_id))    # 0/1 蓝方/红方

        ### 将红色方阵营所有位置及方向进行反转 ###
        global inverse_position
        inverse_position = (self.player_camp == 1 and self.reverse_camp1)

        self.game_id = s.get('env_id', s.get('game_id', frame.get('env_id', 0)))    # 游戏编号(每局编号不同)
        self.legal_action = s['legal_action']    # 2026 flat 合法动作: 12+16*4+9
        if len(self.legal_action):
            cum_label_sizes = np.cumsum(Config.LABEL_SIZE_LIST[:-1])
            self.legal_actions = np.split(self.legal_action, cum_label_sizes)  # [(12,), (16,)*4, (9,)]
        else:  # 如果是eval状态时, legal_action可能是[], 即无法操控, train_workflow不会进行预测
            self.legal_actions = []
        self.sub_action_mask = s['sub_action_mask']    # 第一维动作对整个动作的mask shape=(12, 6)
        self.n_frame = frame['frame_no']    # 帧数
        self.map_state: bool = frame.get('map_state', False)

        ### 解包英雄信息HeroState ###
        hero_states = frame['hero_states']
        self.hero_our = HeroInfo(hero_states, self.player_camp)
        self.hero_enemy = HeroInfo(hero_states, 1-self.player_camp)
        for hero in [self.hero_our, self.hero_enemy]:
            self.id2type[hero.info.id] = 'hero'

        ### 以下处理npc信息 ###
        npc_states = frame['npc_states']
        ### 解包防御塔信息 ###
        self.organ_our = OrganInfo(npc_states, self.player_camp)
        self.organ_enemy = OrganInfo(npc_states, 1-self.player_camp)
        for organ in [self.organ_our, self.organ_enemy]:
            self.id2type[organ.sub_tower.id] = 'organ'
            self.id2type[organ.crystal.id] = 'organ'
            self.id2type[organ.spring.id] = 'organ'
        ### 解包小兵信息 ###
        self.soldiers_our = SoldierInfo(npc_states, self.player_camp)
        self.soldiers_enemy = SoldierInfo(npc_states, 1-self.player_camp)
        for soldiers in [self.soldiers_our, self.soldiers_enemy]:
            for l in [soldiers.close, soldiers.remote, soldiers.car]:
                for s in l: self.id2type[s.id] = 'soldier'
        ### 河蟹信息 ###
        self.river_crab = None
        for s in npc_states:
            if s['config_id'] == 6827:    # 河蟹id
                self.river_crab = ActorInfo(s)
                self.id2type[self.river_crab.id] = 'river_crab'
        ### 血包信息 ###
        cakes = frame.get('cakes')    # 血包可能没有出现
        self.cake_our, self.cake_enemy = None, None
        if cakes is not None:
            self.cake_our = CakeInfo(cakes, self.player_camp)
            self.cake_enemy = CakeInfo(cakes, 1-self.player_camp)
            if self.cake_our.position is None: self.cake_our = None    # 可能没有对应塔后的血包
            if self.cake_enemy.position is None: self.cake_enemy = None
        ### 子弹信息 ###
        bullets = frame.get('bullets')    # 子弹可能没有出现
        self.bullets_our = BulletsInfo(bullets, self.player_camp, self.id2type)
        self.bullets_enemy = BulletsInfo(bullets, 1-self.player_camp, self.id2type)
        # TODO: frame_action 死亡事件 (补河蟹, 补兵, 杀死英雄)
        self.deads = DeadsInfo((frame.get('frame_action') or {}).get('dead_action', []))    # 死亡事件

class HeroInfo:
    """将state_dicts[0/1]['frame_state']['hero_states']列表取出对应阵营的HeroState"""
    def __init__(self, hero_states, camp):
        self.hero_state = None
        for s in hero_states:
            if cvt_camp_to_index(s.get('camp')) == camp:
                self.hero_state = s
        if self.hero_state is None:
            self.hero_state = default_hero_state(camp)
        s = self.hero_state
        self.player_id: int = s['player_id']    # 玩家编号(控制该英雄的玩家)
        self.info = ActorInfo(s)    # 角色
        self.skill = SkillInfo(s['skill_state'])    # 技能
        self.equip_state = s.get('equip_state', {})    # 装备(未解包)
        self.level = s.get('level', 1)    # 英雄等级
        self.exp = s.get('exp', 0)    # 当前经验值(累计经验值需要加上之前等级的)
        self.money = s.get('money', 0)    # 当前金币(不是总金币)
        self.money_total = s.get('money_cnt', s.get('money', 0))    # 总金币
        self.revive_time = s.get('revive_time', 0)    # 复活时间
        self.kda = [s.get('kill_cnt', 0), s.get('dead_cnt', 0), s.get('assist_cnt', 0)]
        self.hurt_total = s.get('total_hurt', 0)    # 总输出
        self.hurt_hero_total = s.get('total_hurt_to_hero', 0)    # 对英雄总输出
        self.be_hurt_total = s.get('total_be_hurt_by_hero', 0)    # 承受英雄总伤害
        self.flag_in_grass = s.get('is_in_grass', False)    # 是否在草丛中
        self.flag_buy_equip = s.get('can_buy_equip', False)    # 是否可以买装备
        self.passive_skill = s.get('passive_skill')


def default_hero_state(camp):
    return {
        'player_id': 0,
        'config_id': 0,
        'runtime_id': 0,
        'actor_type': 'ACTOR_TYPE_HERO',
        'sub_type': 0,
        'camp': camp + 1 if camp in (0, 1) else camp,
        'behav_mode': 0,
        'location': {'x': Info.UNSEEN_PADDING, 'y': 0, 'z': Info.UNSEEN_PADDING},
        'forward': {'x': 0, 'y': 0, 'z': 0},
        'hp': 0,
        'max_hp': 1,
        'ep': 0,
        'max_ep': 0,
        'skill_state': {},
        'equip_state': {},
        'buff_state': {},
        'level': 1,
        'exp': 0,
        'money': 0,
        'money_cnt': 0,
        'kill_cnt': 0,
        'dead_cnt': 0,
        'assist_cnt': 0,
        'total_hurt': 0,
        'total_hurt_to_hero': 0,
        'total_be_hurt_by_hero': 0,
        'is_in_grass': False,
    }

class ActorInfo:
    """处理 2026 扁平 Actor 信息。"""
    def __init__(self, unit_state):
        s = self.unit_state = unit_state
        self.config_id: int = s.get('config_id', 0)    # 如果是英雄, 则是英雄编号
        self.id: int = s.get('runtime_id', 0)    # 唯一id
        self.type: List[str] = [s.get('actor_type'), s.get('sub_type')]
        self.camp = 0 if not s else cvt_camp_to_index(s.get('camp'))
        self.behave: str = s.get('behav_mode', 0)    # 当前执行的行为
        self.position = cvt_position(s.get('location', {}))    # 位置
        self.forward = cvt_position(s.get('forward', {}))    # 朝向
        self.hp = s.get('hp', 0)    # 当前生命值
        self.hp_max = s.get('max_hp', 1) or 1    # 最大生命值
        ### 数值信息提取(只提取部分重要信息) ###
        self.values = s
        self.ep = s.get('ep', 0)    # 当前法力值
        self.ep_max = s.get('max_ep', 0)    # 当前法力值
        self.hp_recover = s.get('hp_recover', 0)    # 生命恢复量
        self.ep_recover = s.get('ep_recover', 0)    # 法术恢复量
        self.attack_range = s.get('attack_range', 0)    # 攻击范围
        self.attack_target = s.get('attack_target', 0)    # 攻击目标编号 (0为没有目标)
        self.kill_bonus = s.get('kill_income', 0)    # 被击杀奖励
        # 只能从蓝方阵营才能看到双方英雄的HitTargetInfo信息
        self.hit_target_infos = [HitTargetInfo(x) for x in s.get('hit_target_info', [])]
        self.sight_range = s.get('sight_area', 0)    # 视野范围
        # buff configId: 133001(从头开始就有), 90015(可能是泉水回血)
        self.buff_state = s.get('buff_state', {})    # buff状态信息(TODO: 具体内容未知)
        self.buff = BuffInfo(self.buff_state)    # buff信息

class SkillInfo:
    """处理skill_state信息"""
    def __init__(self, skill_state):
        self.skill_state = skill_state or {}
        slots = list(self.skill_state.get('slot_states', []))
        while len(slots) < 7:
            slots.append({})
        self.noraml_attack = SlotInfo(slots[0])    # 普攻
        self.first = SlotInfo(slots[1])     # 一技能
        self.second = SlotInfo(slots[2])    # 二技能
        self.thrid = SlotInfo(slots[3])     # 三技能
        self.recover = SlotInfo(slots[4])    # 回复
        self.summoner = SlotInfo(slots[5])    # 召唤师技能槽，2026 为 10 选 1
        self.back = SlotInfo(slots[6])    # 回城

class SlotInfo:
    """slot_states列表中的每个元素, 每一个可用按钮"""
    def __init__(self, slot_state):
        s = self.slot_state = slot_state
        self.config_id = s.get('configId', s.get('config_id', 0))
        self.slot_type = s.get('slot_type')    # 技能名称 "SLOT_SKILL_x" (0~6)
        self.level = s.get('level', 0)    # 技能等级 (如果是技能)
        self.usable = s.get('usable', False)    # 是否可用
        self.cd = s.get('cooldown', 0)    # 冷却 (单位: ms)
        self.cd_max = s.get('cooldown_max', 1) or 1    # 最大冷却时间 (单位: ms)
        self.count = s.get('usedTimes', s.get('used_times', 0))    # 使用次数
        self.hit_hero_count = s.get('hitHeroTimes', s.get('hit_hero_times', 0))    # 打中对方英雄次数
        self.flag_used = s.get('succUsedInFrame', s.get('succ_used_in_frame', 0))    # 当前帧成功使用

class OrganInfo:
    """npc_states中找到对应阵营的防御塔信息"""
    def __init__(self, npc_states, camp):
        self.sub_tower = ActorInfo({})
        self.crystal = ActorInfo({})
        self.spring = ActorInfo({})
        for s in npc_states:
            if not is_organ_type(s.get('actor_type'), s.get('sub_type')): continue
            if cvt_camp_to_index(s.get('camp')) != camp: continue
            sub_type = s['sub_type']
            if is_tower_subtype(sub_type):
                self.sub_tower = ActorInfo(s)
            elif sub_type == 'ACTOR_SUB_CRYSTAL' or sub_type == 24:
                self.crystal = ActorInfo(s)
            elif sub_type == 'ACTOR_SUB_TOWER_SPRING' or sub_type == 22:
                self.spring = ActorInfo(s)
            
class SoldierInfo:
    """npc_states中找到对应阵营的小兵信息"""
    def __init__(self, npc_states, camp):
        self.close: List[ActorInfo] = []    # 近战小兵
        self.remote: List[ActorInfo] = []    # 远程小兵
        self.car: List[ActorInfo] = []    # 炮车
        self.merge: List[ActorInfo] = []    # 全部信息
        for s in npc_states:
            if not is_soldier(s): continue
            if cvt_camp_to_index(s.get('camp')) != camp: continue
            if s['config_id'] in [6801, 6804]:    # 蓝方/红方近战编号
                self.close.append(ActorInfo(s))
            elif s['config_id'] in [6800, 6803]:    # 蓝方/红方远程编号
                self.remote.append(ActorInfo(s))
            elif s['config_id'] in [6802, 6805]:    # 蓝方/红方炮车编号 (TODO: 检验下是不是炮车)
                self.car.append(ActorInfo(s))
        for l in [self.close, self.remote, self.car]:
            self.merge.extend(l)

class CakeInfo:
    """cakes中找到对应阵营的血包信息"""
    def __init__(self, cakes, camp):
        self.position, self.camp = None, None
        for cake in cakes:
            position = cake['collider']['location']
            x = position.get('x', 0) if isinstance(position, dict) else position[0]
            camp_ = int(x > 0)
            if camp == camp_:
                self.position, self.camp = cvt_position(position), camp_

class BulletsInfo:
    """bullets中找到对应阵营的子弹信息"""
    def __init__(self, bullets, camp, id2type):
        self.id2type = id2type
        self.soldier: List[BulletInfo] = []    # 小兵子弹
        self.hero: List[BulletInfo] = []    # 英雄子弹
        self.organ: List[BulletInfo] = []    # 防御塔子弹
        self.merge = []    # 全部信息
        # TODO: 找到更多子弹信息, 英雄普攻子弹, 技能子弹, 防御塔子弹
        if bullets is None: return
        for bullet in bullets:
            if cvt_camp_to_index(bullet.get('camp')) != camp: continue
            source = bullet['source_actor']
            if source not in self.id2type:
                # logger.info(f"id={source} never seen it before ids={self.id2type.keys()}, skip it!")
                # raise Exception("[ERROR] Bullets key not found!")
                continue
#             assert source in self.id2type, f"[ERROR](Unpack state): \
# source_id: {source} not in {self.id2type=}, \n\n\
# state_dict=\n{json.dumps(state_dict, indent=2)}"
            type = self.id2type[source]
            info = BulletInfo(bullet, type)
            if type == 'soldier':
                self.soldier.append(info)
            if type == 'hero':
                self.hero.append(info)
            if type == 'organ':
                self.organ.append(info)
        for l in [self.soldier, self.hero, self.organ]:
            self.merge.extend(l)

class BulletInfo:
    """bullets中每个元素的信息"""
    def __init__(self, bullet, type):
        self.id = bullet['runtime_id']    # id编号
        self.source_id = bullet['source_actor']    # 发射子弹的对象id
        self.camp = cvt_camp_to_index(bullet['camp'])    # 0/1 蓝方/红方
        self.slot_type = bullet['slot_type']    # 由发射对象的哪个按钮产生的 SLOT_SKILL_VALID, SLOT_SKILL_0~6
        self.skill_id = bullet['skill_id']    # 所属技能 (无用, 一直是0)
        self.position = cvt_position(bullet['location'])
        self.type = type

class DeadsInfo:
    """frame_action中的dead_action列表进行分类解包 (List[DeadAction])"""
    def __init__(self, deads):
        self.soldier: List[DeadInfo] = []    # 士兵死亡
        self.organ: List[DeadInfo] = []    # 防御塔死亡
        self.hero: List[DeadInfo] = []    # 英雄死亡
        self.river_crab: List[DeadInfo] = []    # 河蟹死亡
        self.merge = []    # 全部信息
        for dead in deads:
            tmp = DeadInfo(dead)
            if is_soldier_subtype(tmp.death.type[1]):
                self.soldier.append(tmp)
            if is_organ_type(tmp.death.type[0], tmp.death.type[1]):
                self.organ.append(tmp)
            if is_hero_type(tmp.death.type[0]):
                self.hero.append(tmp)
            if tmp.death.config_id == 6827:
                self.river_crab.append(tmp)
        for l in [self.soldier, self.hero, self.organ, self.river_crab]:
            self.merge.extend(l)

class DeadInfo:
    """对dead_action中每个元素进行解包 (DeadAction)"""
    def __init__(self, dead):
        self.death = ActionActorInfo(dead['death'])    # 死亡者
        self.killer = ActionActorInfo(dead['killer'])    # 击杀者
        # TODO: 助攻 assist_set: 本任务可以忽略

class ActionActorInfo:
    """对dead_action进行解包 (ActionActorInfo)"""
    def __init__(self, info):
        self.config_id = info.get('config_id', 0)
        self.id = info.get('runtime_id', 0)
        self.type: List[str] = [info.get('actor_type'), info.get('sub_type')]
        self.camp = cvt_camp_to_index(info.get('camp'))

class BuffInfo:
    """对 unit_state 中的 buff_state 进行解包 (BuffState)"""
    def __init__(self, buff_state):
        self.skills: List[BuffSkillInfo] = []    # buff组
        self.skill_ids: List[int] = []  # buff_config_id组
        self.marks: List[BuffMarkInfo] = []    # 印记组
        self.marks_ids: List[int] = []  # mark_id组
        self.marks_layers: List[int] = []  # mark_layer组
        for s in buff_state.get('buff_skills', []):
            self.skills.append(BuffSkillInfo(s))
            self.skill_ids.append(self.skills[-1].id)
        for s in buff_state.get('buff_marks', []):
            self.marks.append(BuffMarkInfo(s))
            self.marks_ids.append(self.marks[-1].id)
            self.marks_layers.append(self.marks[-1].layer)

class BuffSkillInfo:
    """对buff_state中的buff_skills进行解包 (BuffSkillState)"""
    def __init__(self, buff_skill):
        s = buff_skill
        self.id = s.get('configId', s.get('config_id', 0))    # 配置id
        self.start_time: str = s.get('startTime', s.get('start_time', 0))    # 开始时间 (C中的uint64)
        self.times = s.get('times', 0)    # 生效次数 (好像没什么意义)
        self.buff_skill_id = self.id

class BuffMarkInfo:
    """对buff_state中的buff_marks进行解包 (BuffMarkState)"""
    def __init__(self, buff_mark):
        s = buff_mark
        self.actor_id = s.get('origin_actorId', s.get('origin_actor_id', 0))    # 施放者id
        self.id = s.get('configId', s.get('config_id', 0))    # 配置id
        self.layer = s.get('layer', 0)    # 层数
        self.buff_mark_id = self.id

class HitTargetInfo:
    """对hit_target_info中每个元素解包"""
    def __init__(self, info):
        self.hit_target = info['hit_target']    # 命中目标的id
        self.skill_id = info['skill_id']    # 技能ID
        self.slot_type = info['slot_type']    # 槽编号 (SLOT_SKILL_[0,1,2,3] 判断是0,1,2,3分别表示普攻, 1,2,3技能)

def cvt_position(d: dict):
    """处理location信息中的x, z坐标, 并处理无法看见的填充值"""
    flag = -1 if inverse_position else 1
    fn = lambda x: Info.UNSEEN_PADDING if x == 100000 else flag * x
    return [fn(d.get(i, 100000)) for i in ['x', 'z']]


def _observer_camp(state_dict, player_id):
    camp = state_dict.get('player_camp', state_dict.get('camp'))
    if camp is not None:
        return camp
    frame_state = state_dict.get('frame_state', {}) or {}
    for hero in frame_state.get('hero_states', []) or []:
        if hero.get('runtime_id') == player_id:
            return hero.get('camp')
    return 0


def cvt_camp_to_index(camp):
    """将 2026 协议 int camp 字段统一为 0/1 内部索引。"""
    camp = int(camp)
    if camp in (1, 2):
        return camp - 1
    if camp in (0, -1):
        return camp
    return camp - 1


def is_tower_subtype(sub_type):
    return sub_type == 'ACTOR_SUB_TOWER' or sub_type == 21


def is_soldier_subtype(sub_type):
    return sub_type == 'ACTOR_SUB_SOLDIER' or sub_type == 13


def is_organ_type(actor_type, sub_type=None):
    if actor_type in ('ACTOR_ORGAN', 'ACTOR_TYPE_ORGAN', 2):
        return True
    return sub_type in ('ACTOR_SUB_TOWER', 'ACTOR_SUB_CRYSTAL', 'ACTOR_SUB_TOWER_SPRING', 21, 22, 24)


def is_hero_type(actor_type):
    return actor_type in ('ACTOR_HERO', 'ACTOR_TYPE_HERO', 0)


def is_soldier(unit):
    sub_type = unit.get('sub_type')
    if is_soldier_subtype(sub_type):
        return True
    config_id = unit.get('config_id')
    return isinstance(config_id, int) and 6800 <= config_id <= 6810

from agent_ppo.utils import show_iter
SHOW_SKIP_KEYS = ['state_dict', 'legal_action', 'reward',
'frame_state', 'unit_state', 'hero_state', 'skill_state',
'slot_state', 'equip_state', 'buff_state',
'values', 'logger']
def info2dict(info: Info, skip_keys=True, keys=SHOW_SKIP_KEYS, depth=0, show=False):
    """将Info中的信息进行简化, 跳过不重要信息, 并可转为str输出出来
    Args:
        info: 待显示的Info
        skip_keys: 是否跳过SHOW_SKIP_KEYS中的key
        depth: 当前递归深度
        show: 是否直接print输出结果
    Returns: (递归第一层)
        d: Info化简后的字典
        s: 可用于打印的str
    """
    d = info
    if hasattr(info, '__dict__'):    # 如果是class
        d = {}
        for key, value in info.__dict__.items():
            if skip_keys and key in keys: continue
            if hasattr(value, '__dict__') or isinstance(value, list):
                d[key] = info2dict(value, skip_keys, keys, depth+1)
            else:
                d[key] = value
    if isinstance(info, list):    # 如果是list
        d = []
        for i in info:
            d.append(info2dict(i, skip_keys, keys, depth+1))
    if depth > 0: return d
    s = show_iter(d)
    if show: print(s)
    return d, s
