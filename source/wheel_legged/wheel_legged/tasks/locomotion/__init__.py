"""Регистрация задач в gymnasium.

После `import wheel_legged.tasks` можно делать gym.make("WheelLegged-Flat-v0", cfg=...).
train.py/play.py находят по ID задачи:
  * env_cfg_entry_point     -> класс конфига среды
  * rsl_rl_cfg_entry_point  -> класс конфига PPO
"""

import gymnasium as gym

from . import agents

gym.register(
    id="WheelLegged-Flat-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:WheelLeggedFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:WheelLeggedFlatPPORunnerCfg",
    },
)

gym.register(
    id="WheelLegged-Flat-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:WheelLeggedFlatEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:WheelLeggedFlatPPORunnerCfg",
    },
)

# ---- неровная местность (ступеньки, уклоны, кочки) ----
gym.register(
    id="WheelLegged-Rough-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:WheelLeggedRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:WheelLeggedRoughPPORunnerCfg",
    },
)

gym.register(
    id="WheelLegged-Rough-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:WheelLeggedRoughEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:WheelLeggedRoughPPORunnerCfg",
    },
)
