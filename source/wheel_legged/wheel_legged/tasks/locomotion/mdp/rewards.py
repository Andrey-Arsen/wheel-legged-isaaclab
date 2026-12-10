"""Свои функции наград для колёсно-ногого робота.

Любая функция награды: принимает env (+ параметры из params={...}) и возвращает тензор формы (num_envs,).
Знак "хорошо/плохо" задаётся весом (weight) в RewardsCfg, а не здесь.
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
    """Штраф за несимметричные ноги.

    У этого робота оси левой и правой ноги зеркальные (-X и +X), поэтому симметричная поза —
    это q_left = -q_right, т.е. (q_left + q_right) == 0. Без этого штрафа PPO часто находит
    "кривую" стойку (одна нога согнута сильнее), которая плохо переносится на реального робота.
    """
    asset: Articulation = env.scene[left_cfg.name]
    q_l = asset.data.joint_pos[:, left_cfg.joint_ids]
    q_r = asset.data.joint_pos[:, right_cfg.joint_ids]
    diff = q_l + q_r if mirrored else q_l - q_r
    return torch.sum(torch.square(diff), dim=1)


def stand_still_lin_vel_l2(
    env: ManagerBasedRLEnv, command_name: str, command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Штраф за "уплывание", когда команда скорости ~0 (робот должен стоять на месте, а не катиться)."""
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    is_still = (torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])) < command_threshold
    return torch.sum(torch.square(asset.data.root_lin_vel_b[:, :2]), dim=1) * is_still


def base_height_l2_safe(
    env: ManagerBasedRLEnv,
    target_height: float,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Как mdp.base_height_l2, но устойчиво к лучам сканера, которые ни во что не попали.

    Промахнувшийся луч (робот у края карты, над ямой) возвращает z = inf. Стандартная функция
    усредняет все лучи -> награда inf -> NaN в PPO -> обучение падает
    ("normal expects all elements of std >= 0.0"). Здесь усредняем только конечные попадания;
    если не попал ни один луч, считаем землю на уровне z = 0.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    hits_z = env.scene[sensor_cfg.name].data.ray_hits_w[..., 2]
    valid = torch.isfinite(hits_z)
    n_valid = valid.sum(dim=1)
    ground = torch.where(valid, hits_z, torch.zeros_like(hits_z)).sum(dim=1) / n_valid.clamp(min=1)
    err = asset.data.root_pos_w[:, 2] - (target_height + ground)
    return torch.square(err).clamp(max=1.0)  # ограничиваем штраф: робот упал в яму != катастрофа для PPO
