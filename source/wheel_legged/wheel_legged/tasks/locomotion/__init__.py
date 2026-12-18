"""Регистрация задач в gymnasium: связывает имя задачи (--task ...) с конфигами.

Код выполняется при `import wheel_legged.tasks` (эта строка есть в train.py и play.py).
После этого скрипт по имени задачи находит два класса:
    env_cfg_entry_point     конфиг среды (робот, наблюдения, награды, ...)
    rsl_rl_cfg_entry_point  конфиг PPO (размер сетей, число итераций, ...)

entry_point - класс среды из Isaac Lab. Свой класс среды писать не нужно: ManagerBasedRLEnv
сам собирает среду по конфигу.

Задачи:
    WheelLegged-Flat-v0        обучение на ровном полу, 4096 роботов
    WheelLegged-Flat-Play-v0   просмотр: 16 роботов, без шума и толчков
    WheelLegged-Rough-v0       обучение на неровной местности
    WheelLegged-Rough-Play-v0  просмотр на неровной местности, 50 роботов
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
