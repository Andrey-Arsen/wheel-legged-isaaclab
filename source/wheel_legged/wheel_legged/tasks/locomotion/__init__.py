"""Task registration in gymnasium: links a task name (--task ...) to its configs.

This code runs on `import wheel_legged.tasks` (that line is in train.py and play.py).
After that, a script finds two classes by the task name:
    env_cfg_entry_point     environment config (robot, observations, rewards, ...)
    rsl_rl_cfg_entry_point  PPO config (network sizes, number of iterations, ...)

entry_point is the environment class from Isaac Lab. No custom environment class is needed:
ManagerBasedRLEnv builds the environment from the config.

Tasks:
    WheelLegged-Flat-v0        training on flat ground, 4096 robots
    WheelLegged-Flat-Play-v0   playback: 16 robots, no noise and no pushes
    WheelLegged-Rough-v0       training on rough terrain
    WheelLegged-Rough-Play-v0  playback on rough terrain, 50 robots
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

# ---- rough terrain (stairs, slopes, bumps) ----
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
