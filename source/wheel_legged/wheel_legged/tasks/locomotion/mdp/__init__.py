"""MDP = "кирпичики" среды: функции наблюдений, наград, терминаций, событий.

Импортируем ВСЁ стандартное из Isaac Lab (mdp.base_lin_vel, mdp.track_lin_vel_xy_exp, ...)
и добавляем свои функции из rewards.py.
"""

from isaaclab.envs.mdp import *  # noqa: F401, F403

from .rewards import *  # noqa: F401, F403
