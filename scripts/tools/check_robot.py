"""Быстрая проверка робота БЕЗ обучения: загружается ли URDF, какие суставы/звенья, масса, высота.

Запуск:
    python scripts/tools/check_robot.py               # с окном (посмотреть глазами)
    python scripts/tools/check_robot.py --headless    # только текстовый отчёт
    python scripts/tools/check_robot.py --hang        # робот ВИСИТ в воздухе в позе стойки:
                                                      # проверить, что поза правильная (колесо под
                                                      # бедром, колени в нужную сторону, вперёд = красная ось X)

Действия = 0  ->  ноги держат позу стойки, колёса стоят. Робот — перевёрнутый маятник,
поэтому без обученной политики он через ~1 с упадёт. Это НОРМАЛЬНО: проверяем загрузку и геометрию.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=150, help="шагов политики (50 Гц)")
parser.add_argument("--hang", action="store_true", help="закрепить корпус в воздухе (проверка позы стойки)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import wheel_legged.tasks  # noqa: E402, F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

cfg = parse_env_cfg("WheelLegged-Flat-Play-v0", device="cuda:0", num_envs=1)
cfg.events.reset_base = None
cfg.events.reset_robot_joints = None
cfg.terminations.base_contact = None
cfg.terminations.bad_orientation = None
if args.hang:
    cfg.scene.robot.spawn.fix_base = True
    cfg.scene.robot.init_state.pos = (0.0, 0.0, 1.0)
    args.steps = max(args.steps, 100000)  # висит, пока не закроешь окно
env = gym.make("WheelLegged-Flat-Play-v0", cfg=cfg)
env.reset()
robot = env.unwrapped.scene["robot"]

print("\n================ ROBOT ================")
print("joints :", robot.joint_names)
print("bodies :", robot.body_names)
print("default joint pos:", [round(v, 3) for v in robot.data.default_joint_pos[0].tolist()])
lim = robot.data.joint_pos_limits[0]
for n, (lo, hi) in zip(robot.joint_names, lim.tolist()):
    print(f"  limit {n:18s} [{lo:+.2f}, {hi:+.2f}]")
masses = robot.root_physx_view.get_masses()[0]
for n, m in zip(robot.body_names, masses.tolist()):
    print(f"  mass  {n:12s} {m:6.2f} kg")
print(f"TOTAL MASS: {masses.sum().item():.2f} kg")
print("action dim:", env.unwrapped.action_manager.total_action_dim)
print("obs dims  :", {k: v for k, v in env.unwrapped.observation_manager.group_obs_dim.items()})

act = torch.zeros(1, env.unwrapped.action_manager.total_action_dim, device=env.unwrapped.device)
for i in range(args.steps):
    env.step(act)
    if i % 10 == 0:
        z = robot.data.root_pos_w[0, 2].item()
        g = robot.data.projected_gravity_b[0].tolist()
        tau = robot.data.applied_torque[0].tolist()
        print(f"t={i * 0.02:5.2f}s  base z={z:.3f}  grav_b={[round(x, 2) for x in g]}  tau={[round(x) for x in tau]}")
    if not app.is_running():
        break
env.close()
app.close()
