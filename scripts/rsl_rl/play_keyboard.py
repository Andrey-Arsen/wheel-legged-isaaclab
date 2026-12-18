"""Drive ONE trained robot with the keyboard.

Run (from the repository root):
    python scripts/rsl_rl/play_keyboard.py                                   # latest Flat model, flat ground
    python scripts/rsl_rl/play_keyboard.py --load_run 2026-12-10_18-51-32    # a specific run
    python scripts/rsl_rl/play_keyboard.py --task WheelLegged-Rough-Play-v0  # on rough terrain
    python scripts/rsl_rl/play_keyboard.py --task WheelLegged-Rough-Play-v0 \\
        --checkpoint logs/rsl_rl/wheel_legged_flat/<folder>/model_2999.pt   # any model + any world

Keys: press them IN THE ISAAC SIM WINDOW, not in the terminal! (click on the simulator view first;
if "wwww" appears in the terminal, the focus is wrong):
    W / ↑       forward              S / ↓     backward
    A / ←       turn left            D / →     turn right
    + / -       max speed up / down
    SPACE       stop (command = 0)
    R           reset the robot (if it fell)
    C           camera: follow the robot / free

How it works: the neural network is trained to follow a velocity command (vx, wz). During training the command
is random; here we replace it at every step with the one you set with the keys.

The script was written for this project (Isaac Lab has nothing like it). Structure:
    KeyboardCommand  subscribes to the Isaac Sim window keyboard events (carb.input) and turns
                     the pressed keys into a smoothly changing command (vx, wz)
    demo_target      a fixed motion program for --demo and for runs without a window
    main             one environment (num_envs=1), model loading, loop:
                     command from the keys -> command_manager -> policy(obs) -> env.step
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Keyboard teleop for a trained wheel-legged policy.")
parser.add_argument("--task", type=str, default="WheelLegged-Flat-Play-v0")
parser.add_argument("--max_speed", type=float, default=1.0, help="m/s (trained on the range ±1.0)")
parser.add_argument("--max_turn", type=float, default=1.5, help="rad/s (trained on the range ±1.5)")
parser.add_argument("--demo", action="store_true", help="no keyboard: an automatic motion program (test)")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
import wheel_legged.tasks  # noqa: E402, F401
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import get_checkpoint_path, load_cfg_from_registry, parse_env_cfg  # noqa: E402


class KeyboardCommand:
    """Hold a key -> target velocity; release it -> 0. The command changes smoothly (no jerks)."""

    def __init__(self, max_speed, max_turn):
        self.max_speed, self.max_turn = max_speed, max_turn
        self.pressed = set()
        self.cmd = [0.0, 0.0]  # current (smoothed) vx, wz
        self.reset_requested = False
        self.toggle_camera = False
        self.available = False
        try:
            import carb
            import omni.appwindow

            self._carb = carb
            app_window = omni.appwindow.get_default_app_window()
            keyboard = app_window.get_keyboard() if app_window is not None else None
            if keyboard is not None:
                self._input = carb.input.acquire_input_interface()
                self._sub = self._input.subscribe_to_keyboard_events(keyboard, self._on_event)
                self.available = True
        except Exception as e:  # headless / no window
            print(f"[WARN] keyboard not available: {e}")

    def _on_event(self, event, *args, **kwargs):
        t = self._carb.input.KeyboardEventType
        # besides KEY_PRESS/KEY_RELEASE there are also CHAR events (their input is just a string): skip them
        if event.type not in (t.KEY_PRESS, t.KEY_RELEASE):
            return True
        name = getattr(event.input, "name", str(event.input))
        if event.type == t.KEY_PRESS:
            self.pressed.add(name)
            if name == "SPACE":
                self.cmd = [0.0, 0.0]
            elif name == "R":
                self.reset_requested = True
            elif name == "C":
                self.toggle_camera = True
            elif name in ("EQUAL", "NUMPAD_ADD"):
                self.max_speed = min(self.max_speed + 0.1, 3.0)
                print(f"[KEY] max speed: {self.max_speed:.1f} m/s")
            elif name in ("MINUS", "NUMPAD_SUBTRACT"):
                self.max_speed = max(self.max_speed - 0.1, 0.1)
                print(f"[KEY] max speed: {self.max_speed:.1f} m/s")
        elif event.type == t.KEY_RELEASE:
            self.pressed.discard(name)
        return True

    def target(self):
        p = self.pressed
        vx = (("W" in p or "UP" in p) - ("S" in p or "DOWN" in p)) * self.max_speed
        wz = (("A" in p or "LEFT" in p) - ("D" in p or "RIGHT" in p)) * self.max_turn
        return vx, wz

    def update(self, dt, target=None):
        tvx, twz = target if target is not None else self.target()
        # acceleration limit: 2 m/s² and 4 rad/s²
        dvx = max(-2.0 * dt, min(2.0 * dt, tvx - self.cmd[0]))
        dwz = max(-4.0 * dt, min(4.0 * dt, twz - self.cmd[1]))
        self.cmd = [self.cmd[0] + dvx, self.cmd[1] + dwz]
        return self.cmd


def demo_target(t):
    """Test program without a keyboard: stand, forward, turn, backward, stand."""
    for t_end, cmd in [(2, (0, 0)), (6, (0.8, 0)), (9, (0.5, 1.0)), (12, (-0.5, 0)), (1e9, (0, 0))]:
        if t < t_end:
            return cmd


def main():
    task = args_cli.task
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=1)
    agent_cfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)

    # --- one robot, we set the command ourselves
    cmd_cfg = env_cfg.commands.base_velocity
    cmd_cfg.resampling_time_range = (1.0e9, 1.0e9)  # never change the command randomly
    cmd_cfg.rel_standing_envs = 0.0
    cmd_cfg.heading_command = False  # otherwise Isaac recomputes the turn from the "heading" and overwrites the keys
    cmd_cfg.debug_vis = True
    env_cfg.episode_length_s = 1.0e6  # no reset by time (only after a fall)
    # the camera follows the robot
    env_cfg.viewer.origin_type = "asset_root"
    env_cfg.viewer.asset_name = "robot"
    env_cfg.viewer.env_index = 0
    env_cfg.viewer.eye = (-2.5, -1.5, 1.3)
    env_cfg.viewer.lookat = (0.0, 0.0, 0.3)

    # --- which model to load (as in play.py)
    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    if args_cli.checkpoint and os.path.isfile(args_cli.checkpoint):
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    print(f"[INFO] Model: {resume_path}")

    env = gym.make(task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    try:
        runner.load(resume_path)
    except RuntimeError:
        from partial_load import load_compatible

        load_compatible(runner, resume_path, device=agent_cfg.device)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    base_env = env.unwrapped
    cmd_term = base_env.command_manager.get_term("base_velocity")
    robot = base_env.scene["robot"]
    dt = base_env.step_dt
    scanner = base_env.scene.sensors.get("height_scanner")  # exists only in Rough

    def height_above_ground():
        z = robot.data.root_pos_w[0, 2]
        if scanner is not None:  # on rough terrain: relative to the ground under the robot
            z = z - scanner.data.ray_hits_w[0, :, 2].mean()
        return z.item()

    kb = KeyboardCommand(args_cli.max_speed, args_cli.max_turn)
    use_demo = args_cli.demo or not kb.available
    if use_demo:
        print("[INFO] --demo mode: automatic motion program.")
    else:
        print(__doc__.split("Keys")[1].split("How it works")[0])

    follow = True
    obs = env.get_observations()
    step = 0
    with torch.inference_mode():
        while simulation_app.is_running():
            t = step * dt
            vx, wz = kb.update(dt, demo_target(t) if use_demo else None)
            # The key line of the script: replace the command the network sees (vx, vy, wz in the body frame).
            cmd_term.vel_command_b[:, 0] = vx
            cmd_term.vel_command_b[:, 1] = 0.0
            cmd_term.vel_command_b[:, 2] = wz

            if kb.reset_requested:
                kb.reset_requested = False
                env.reset()
                obs = env.get_observations()
                kb.cmd = [0.0, 0.0]
                print("[KEY] robot reset")
                continue
            if kb.toggle_camera:
                kb.toggle_camera = False
                follow = not follow
                if base_env.viewport_camera_controller is not None:
                    if follow:
                        base_env.viewport_camera_controller.update_view_to_asset_root("robot")
                    else:
                        base_env.viewport_camera_controller.update_view_to_world()
                print(f"[KEY] camera: {'following the robot' if follow else 'free'}")

            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            if dones.any():
                print("[INFO] robot fell -> reset")

            if step % 25 == 0:  # every 0.5 s
                v = robot.data.root_lin_vel_b[0]
                w = robot.data.root_ang_vel_b[0]
                print(
                    f"command vx={vx:+.2f} m/s wz={wz:+.2f} rad/s | actual vx={v[0].item():+.2f} wz={w[2].item():+.2f}"
                    f" | height above ground={height_above_ground():.2f} m"
                    f" | keys={sorted(kb.pressed) if kb.pressed else '-'}"
                )
            step += 1
            if use_demo and args_cli.headless and t > 14.0:
                break

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
