"""Custom reward functions that Isaac Lab does not have.

How any reward function in Isaac Lab works:
  * the first argument is the environment env, the rest come from params={...} in RewardsCfg;
  * it returns a tensor of shape (num_envs,): one number per robot;
  * the sign ("good" or "bad") is set by the weight in RewardsCfg, not here.
    So penalty functions return a positive number and have a negative weight.

All computations run for all 4096 robots at once on the GPU, without loops over robots.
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
    """Penalty for the left and right legs being in different poses.

    The joint axes of the left and right legs point in opposite directions (-X and +X), so
    the same pose means q_left = -q_right, i.e. q_left + q_right = 0.
    Without this penalty PPO often finds a crooked stance (one leg bent more than the other).
    It works in simulation, but it is a bad way to stand on the real robot.

    Returns the sum of squares of (q_left + q_right) over the hip and knee.
    """
    asset: Articulation = env.scene[left_cfg.name]
    q_l = asset.data.joint_pos[:, left_cfg.joint_ids]  # (num_envs, 2): left hip, left knee
    q_r = asset.data.joint_pos[:, right_cfg.joint_ids]  # (num_envs, 2): right hip, right knee
    diff = q_l + q_r if mirrored else q_l - q_r
    return torch.sum(torch.square(diff), dim=1)


def stand_still_lin_vel_l2(
    env: ManagerBasedRLEnv, command_name: str, command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalty for moving when the command is almost zero.

    A wheeled robot can keep its balance by slowly rolling back and forth. The velocity tracking
    reward barely punishes this with a zero command, so there is a separate penalty:
    the squared horizontal velocity, but only for robots with a "stand still" command.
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
    """Penalty for a wrong body height above the ground. Used on rough terrain.

    Ground height under the robot = mean over the points hit by the height sensor rays.
    The standard mdp.base_height_l2 does the same, but has a problem: a ray that hits nothing
    (robot at the map edge or above a hole) returns z = inf. The mean becomes inf,
    the reward becomes NaN, and PPO training crashes with
    "normal expects all elements of std >= 0.0". Here only finite values are used,
    and if no ray hit anything, the ground is taken to be at z = 0.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    hits_z = env.scene[sensor_cfg.name].data.ray_hits_w[..., 2]  # (num_envs, number of rays)
    valid = torch.isfinite(hits_z)
    n_valid = valid.sum(dim=1)
    ground = torch.where(valid, hits_z, torch.zeros_like(hits_z)).sum(dim=1) / n_valid.clamp(min=1)
    err = asset.data.root_pos_w[:, 2] - (target_height + ground)
    # The penalty is capped at one: a robot that fell into a hole must not produce a huge number that breaks training.
    return torch.square(err).clamp(max=1.0)
