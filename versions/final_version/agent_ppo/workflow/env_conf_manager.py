"""PPO 专属 EnvConfManager。

差异：
1. 本文件自带 2026 train_env_conf 校验，避免平台 tools 目录仍保留旧英雄/旧 eval 规则。
2. 支持 eval_opponent_type 在 eval_opponent_types 列表中随机轮换（PPO 独有需求）。
3. 接收 summoner_skill_ids 参数：env.reset() 之前按 2026 协议注入双方召唤师技能 ID。

注意事项：
- agent_ppo 是平台同步的"用户算法目录"，本文件改动会被同步到远程
- tools/ 目录的行为不可控（参见 #156171 经验），所以这里不依赖 tools/env_conf_manager 的最新方法
- V61.1.4 环境 enable_select_skill=true 时还要求 lineups[camp][0]["select_skill"]。
"""
import random
import toml

VALID_HERO_IDS = (112, 133)
VALID_OPPONENT_TYPES = ("selfplay", "common_ai")


def read_usr_conf_2026(config_path):
    usr_conf = toml.load(config_path)
    _validate_monitor_conf(usr_conf.get("monitor", {}))
    _validate_episode_conf(usr_conf.get("episode", {}))
    _validate_lineups_conf(usr_conf.get("lineups", {}))
    return usr_conf


def _validate_monitor_conf(monitor_conf):
    monitor_side = monitor_conf.get("monitor_side")
    if type(monitor_side) != int or monitor_side not in (0, 1):
        raise ValueError(f"monitor.monitor_side must be 0 or 1, got {monitor_side}")
    if not isinstance(monitor_conf.get("auto_switch_monitor_side"), bool):
        raise ValueError("monitor.auto_switch_monitor_side must be a boolean")


def _validate_episode_conf(episode_conf):
    opponent_agent = episode_conf.get("opponent_agent")
    if not isinstance(opponent_agent, str) or (opponent_agent not in VALID_OPPONENT_TYPES and not opponent_agent.strip()):
        raise ValueError(f"episode.opponent_agent must be one of {VALID_OPPONENT_TYPES} or a model id")
    eval_interval = episode_conf.get("eval_interval")
    if type(eval_interval) != int or eval_interval < 1:
        raise ValueError(f"episode.eval_interval must be an integer >= 1, got {eval_interval}")
    eval_opponent_type = episode_conf.get("eval_opponent_type")
    if (
        not isinstance(eval_opponent_type, str)
        or (eval_opponent_type not in VALID_OPPONENT_TYPES and not eval_opponent_type.strip())
    ):
        raise ValueError(f"episode.eval_opponent_type must be one of {VALID_OPPONENT_TYPES} or a model id")


def _validate_lineups_conf(lineups_conf):
    for camp_key in ("blue_camp", "red_camp"):
        camp = lineups_conf.get(camp_key)
        if not isinstance(camp, list) or not camp:
            raise ValueError(f"lineups.{camp_key} must be a non-empty list")
        hero_id = camp[0].get("hero_id") if isinstance(camp[0], dict) else None
        if type(hero_id) != int or hero_id not in VALID_HERO_IDS:
            raise ValueError(f"lineups.{camp_key}[0].hero_id must be one of {list(VALID_HERO_IDS)}, got {hero_id}")


class EnvConfManager:
    def __init__(self, config_path, logger):
        self.config_path = config_path
        self.logger = logger
        self.usr_conf = None
        self.episode_cnt = 0
        self.eval_interval = 0
        self.random_eval_start = 0
        self.default_opponent_agent = None
        self.auto_switch_monitor_side = False
        self.monitor_side = 0
        self.initial_monitor_side = 0
        self.initialize()

    def initialize(self):
        self.usr_conf = read_usr_conf_2026(self.config_path)
        if self.usr_conf is None:
            raise ValueError("usr_conf is None, please check the configuration file")

        # 评估间隔与默认对手类型：去掉旧版本的 +1 偏移（文档明确"单位:局"，配 10 就该
        # 每 10 局评估一次；+1 会让监控解读混乱，无收益）。
        self.eval_interval = self.usr_conf["episode"]["eval_interval"]
        self.default_opponent_agent = self.usr_conf["episode"]["opponent_agent"]

        self.auto_switch_monitor_side = self.usr_conf["monitor"]["auto_switch_monitor_side"]
        self.monitor_side = self.usr_conf["monitor"]["monitor_side"]
        self.initial_monitor_side = self.monitor_side

        self.random_eval_start = random.randint(0, self.eval_interval)

    def get_current_config(self):
        return self.usr_conf

    def get_monitor_side(self):
        return self.monitor_side

    def get_opponent_agent(self):
        return self.usr_conf["episode"]["opponent_agent"]

    def get_eval_opponent_type(self):
        """获取评估对手类型（默认 common_ai）。

        eval 局走 self.usr_conf["episode"]["eval_opponent_type"]，
        非 eval 局回退到训练对手；workflow 推 env 指标时按这个返回值打 model_id label，
        平台面板就能区分 selfplay / common_ai / {model_id} 三类。
        """
        return self.usr_conf["episode"].get(
            "eval_opponent_type",
            self.usr_conf["episode"]["opponent_agent"],
        )

    def update_config(self, lineup=None, summoner_skill_ids=None):
        # 更新对局阵容
        if lineup:
            if len(lineup) == 2 and all(type(hero_id) == int for hero_id in lineup[:2]):
                self.usr_conf["lineups"]["blue_camp"][0]["hero_id"] = lineup[0]
                self.usr_conf["lineups"]["red_camp"][0]["hero_id"] = lineup[1]
            else:
                raise ValueError("Invalid lineup format, expected list of 2 integers")

        # 注入双方召唤师技能 ID（2026 新增，env.reset() 之前必须做）
        # summoner_skill_ids: [blue_skill_id, red_skill_id]
        if summoner_skill_ids is not None:
            self.inject_summoner_skill_ids(summoner_skill_ids)

        # 自动换边：第一局使用 TOML 初始 monitor_side，后续按 episode_cnt 轮换。
        if self.auto_switch_monitor_side:
            self.monitor_side = self.initial_monitor_side if self.episode_cnt % 2 == 0 else 1 - self.initial_monitor_side
        self.usr_conf["monitor"]["monitor_side"] = self.monitor_side

        # 评估判定；2026 配置校验要求 eval_interval >= 1。
        is_eval = (self.episode_cnt + self.random_eval_start) % self.eval_interval == 0

        # 评估对手类型轮换（PPO 独有：从 eval_opponent_types 列表里随机挑一个）
        if is_eval:
            eval_types = self.usr_conf["episode"].get("eval_opponent_types")
            if eval_types and len(eval_types) > 0:
                self.usr_conf["episode"]["eval_opponent_type"] = random.choice(eval_types)
        opponent_agent = self.default_opponent_agent if not is_eval else self.usr_conf["episode"]["eval_opponent_type"]
        self.usr_conf["episode"]["opponent_agent"] = opponent_agent

        self.episode_cnt += 1

        return self.get_current_config(), is_eval, self.get_monitor_side()

    def inject_summoner_skill_ids(self, summoner_skill_ids):
        if not (len(summoner_skill_ids) == 2 and all(type(s) == int for s in summoner_skill_ids)):
            raise ValueError("Invalid summoner_skill_ids format, expected list of 2 integers")
        for camp_idx, camp_key in enumerate(("blue_camp", "red_camp")):
            skill_id = int(summoner_skill_ids[camp_idx])
            self.usr_conf.setdefault(camp_key, {})
            self.usr_conf[camp_key]["summoner_skill_id"] = skill_id
            self.usr_conf[camp_key]["select_skill"] = skill_id

            # The live V61.1.4 reset validator checks select_skill inside lineups.
            camp_lineup = self.usr_conf["lineups"][camp_key]
            camp_lineup[0]["summoner_skill_id"] = skill_id
            camp_lineup[0]["select_skill"] = skill_id
