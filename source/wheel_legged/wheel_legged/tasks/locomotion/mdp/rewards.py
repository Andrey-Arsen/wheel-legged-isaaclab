"""Свои функции наград, которых нет в Isaac Lab.

Как устроена любая функция награды в Isaac Lab:
  * первый аргумент - среда env, остальные приходят из params={...} в RewardsCfg;
  * возвращает тензор формы (num_envs,): одно число на каждого робота;
  * знак ("хорошо" или "плохо") задаётся весом weight в RewardsCfg, а не здесь.
    Поэтому функции-штрафы возвращают положительное число, а weight у них отрицательный.

Все вычисления идут сразу для всех 4096 роботов на GPU, без циклов по роботам.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def leg_symmetry_l2(
    env: ManagerBasedRLEnv,
    left_cfg: SceneEntityCfg,
    right_cfg: SceneEntityCfg,
    mirrored: bool = True,
) -> torch.Tensor:
    """Штраф за то, что левая и правая нога стоят по-разному.

    Оси суставов левой и правой ноги направлены в разные стороны (-X и +X), поэтому
    одинаковая поза - это q_left = -q_right, то есть q_left + q_right = 0.
    Без этого штрафа PPO часто находит кривую стойку (одна нога согнута сильнее другой).
    В симуляции она работает, но на реальном роботе так стоять плохо.

    Возвращает сумму квадратов (q_left + q_right) по бедру и колену.
    """
    asset: Articulation = env.scene[left_cfg.name]
    q_l = asset.data.joint_pos[:, left_cfg.joint_ids]  # (num_envs, 2): левое бедро, левое колено
    q_r = asset.data.joint_pos[:, right_cfg.joint_ids]  # (num_envs, 2): правое бедро, правое колено
    diff = q_l + q_r if mirrored else q_l - q_r
    return torch.sum(torch.square(diff), dim=1)


def stand_still_lin_vel_l2(
    env: ManagerBasedRLEnv, command_name: str, command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Штраф за движение, когда команда почти нулевая.

    Колёсный робот может держать баланс, медленно откатываясь вперёд-назад. Награда за
    отслеживание скорости при нулевой команде это почти не наказывает, поэтому добавлен
    отдельный штраф: квадрат горизонтальной скорости, но только у роботов с командой "стоять".
    """
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)  # (num_envs, 3): vx, vy, wz
    is_still = (torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])) < command_threshold
    return torch.sum(torch.square(asset.data.root_lin_vel_b[:, :2]), dim=1) * is_still


def base_height_l2_safe(
    env: ManagerBasedRLEnv,
    target_height: float,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Штраф за неправильную высоту корпуса над землёй. Используется на неровной местности.

    Высота земли под роботом = среднее по точкам, куда попали лучи датчика высоты.
    То же делает стандартная mdp.base_height_l2, но у неё есть проблема: луч, который ни во что
    не попал (робот у края карты или над ямой), возвращает z = inf. Среднее становится inf,
    награда становится NaN, и обучение PPO падает с ошибкой
    "normal expects all elements of std >= 0.0". Здесь учитываются только конечные значения,
    а если не попал ни один луч, земля считается на уровне z = 0.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    hits_z = env.scene[sensor_cfg.name].data.ray_hits_w[..., 2]  # (num_envs, число лучей)
    valid = torch.isfinite(hits_z)
    n_valid = valid.sum(dim=1)
    ground = torch.where(valid, hits_z, torch.zeros_like(hits_z)).sum(dim=1) / n_valid.clamp(min=1)
    err = asset.data.root_pos_w[:, 2] - (target_height + ground)
    # Штраф ограничен единицей: робот, упавший в яму, не должен давать огромное число, которое ломает обучение.
    return torch.square(err).clamp(max=1.0)
