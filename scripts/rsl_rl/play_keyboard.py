"""Управление ОДНИМ обученным роботом с клавиатуры.

Запуск (из корня репозитория):
    python scripts/rsl_rl/play_keyboard.py                                   # последняя Flat-модель, ровный пол
    python scripts/rsl_rl/play_keyboard.py --load_run 2026-12-10_18-51-32    # конкретный запуск
    python scripts/rsl_rl/play_keyboard.py --task WheelLegged-Rough-Play-v0  # по неровной местности
    python scripts/rsl_rl/play_keyboard.py --task WheelLegged-Rough-Play-v0 \\
        --checkpoint logs/rsl_rl/wheel_legged_flat/<папка>/model_2999.pt   # любая модель + любой мир

Клавиши — нажимать В ОКНЕ ISAAC SIM, не в терминале! (кликни мышкой по картинке симулятора;
если буквы "wwww" появляются в терминале — фокус не там):
    W / ↑       вперёд               S / ↓     назад
    A / ←       поворот влево        D / →     поворот вправо
    + / -       макс. скорость больше / меньше
    ПРОБЕЛ      стоп (команда = 0)
    R           сбросить робота (если упал)
    C           камера: следовать за роботом / свободная

Как это работает: нейросеть обучена выполнять команду скорости (vx, wz). При обучении команда
случайная, а здесь мы каждый шаг подменяем её на ту, что задаёшь клавишами.

Скрипт написан для этого проекта (в Isaac Lab такого нет). Устройство:
    KeyboardCommand  подписывается на события клавиатуры окна Isaac Sim (carb.input) и превращает
                     нажатые клавиши в плавно меняющуюся команду (vx, wz)
    demo_target      фиксированная программа движения для --demo и для запуска без окна
    main             одна среда (num_envs=1), загрузка модели, цикл:
                     команда с клавиш -> command_manager -> policy(obs) -> env.step
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Keyboard teleop for a trained wheel-legged policy.")
parser.add_argument("--task", type=str, default="WheelLegged-Flat-Play-v0")
parser.add_argument("--max_speed", type=float, default=1.0, help="м/с (обучено на диапазоне ±1.0)")
parser.add_argument("--max_turn", type=float, default=1.5, help="рад/с (обучено на диапазоне ±1.5)")
parser.add_argument("--demo", action="store_true", help="без клавиатуры: автоматическая программа движения (тест)")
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
    """Держишь клавишу -> целевая скорость; отпустил -> 0. Команда меняется плавно (без рывков)."""

    def __init__(self, max_speed, max_turn):
        self.max_speed, self.max_turn = max_speed, max_turn
        self.pressed = set()
        self.cmd = [0.0, 0.0]  # текущая (сглаженная) vx, wz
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
        except Exception as e:  # headless / нет окна
            print(f"[WARN] клавиатура недоступна: {e}")

    def _on_event(self, event, *args, **kwargs):
        t = self._carb.input.KeyboardEventType
        # кроме KEY_PRESS/KEY_RELEASE приходят ещё CHAR-события (там input — просто строка): их пропускаем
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
                print(f"[KEY] макс. скорость: {self.max_speed:.1f} м/с")
            elif name in ("MINUS", "NUMPAD_SUBTRACT"):
                self.max_speed = max(self.max_speed - 0.1, 0.1)
                print(f"[KEY] макс. скорость: {self.max_speed:.1f} м/с")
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
        # ограничение ускорения: 2 м/с² и 4 рад/с²
        dvx = max(-2.0 * dt, min(2.0 * dt, tvx - self.cmd[0]))
        dwz = max(-4.0 * dt, min(4.0 * dt, twz - self.cmd[1]))
        self.cmd = [self.cmd[0] + dvx, self.cmd[1] + dwz]
        return self.cmd


def demo_target(t):
    """Программа для теста без клавиатуры: стоять, вперёд, поворот, назад, стоять."""
    for t_end, cmd in [(2, (0, 0)), (6, (0.8, 0)), (9, (0.5, 1.0)), (12, (-0.5, 0)), (1e9, (0, 0))]:
        if t < t_end:
            return cmd


def main():
    task = args_cli.task
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=1)
    agent_cfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)

    # --- один робот, команду задаём сами
    cmd_cfg = env_cfg.commands.base_velocity
    cmd_cfg.resampling_time_range = (1.0e9, 1.0e9)  # никогда не менять команду случайно
    cmd_cfg.rel_standing_envs = 0.0
    cmd_cfg.heading_command = False  # иначе Isaac сам пересчитывает поворот из "направления" и затирает клавиши
    cmd_cfg.debug_vis = True
    env_cfg.episode_length_s = 1.0e6  # не сбрасывать по времени (только если упал)
    # камера следует за роботом
    env_cfg.viewer.origin_type = "asset_root"
    env_cfg.viewer.asset_name = "robot"
    env_cfg.viewer.env_index = 0
    env_cfg.viewer.eye = (-2.5, -1.5, 1.3)
    env_cfg.viewer.lookat = (0.0, 0.0, 0.3)

    # --- какую модель грузить (как в play.py)
    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    if args_cli.checkpoint and os.path.isfile(args_cli.checkpoint):
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    print(f"[INFO] Модель: {resume_path}")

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
    scanner = base_env.scene.sensors.get("height_scanner")  # есть только в Rough

    def height_above_ground():
        z = robot.data.root_pos_w[0, 2]
        if scanner is not None:  # на неровной местности: относительно земли под роботом
            z = z - scanner.data.ray_hits_w[0, :, 2].mean()
        return z.item()

    kb = KeyboardCommand(args_cli.max_speed, args_cli.max_turn)
    use_demo = args_cli.demo or not kb.available
    if use_demo:
        print("[INFO] Режим --demo: автоматическая программа движения.")
    else:
        print(__doc__.split("Клавиши")[1].split("Как это работает")[0])

    follow = True
    obs = env.get_observations()
    step = 0
    with torch.inference_mode():
        while simulation_app.is_running():
            t = step * dt
            vx, wz = kb.update(dt, demo_target(t) if use_demo else None)
            # Главная строка скрипта: подменяем команду, которую видит сеть (vx, vy, wz в системе корпуса).
            cmd_term.vel_command_b[:, 0] = vx
            cmd_term.vel_command_b[:, 1] = 0.0
            cmd_term.vel_command_b[:, 2] = wz

            if kb.reset_requested:
                kb.reset_requested = False
                env.reset()
                obs = env.get_observations()
                kb.cmd = [0.0, 0.0]
                print("[KEY] сброс робота")
                continue
            if kb.toggle_camera:
                kb.toggle_camera = False
                follow = not follow
                if base_env.viewport_camera_controller is not None:
                    if follow:
                        base_env.viewport_camera_controller.update_view_to_asset_root("robot")
                    else:
                        base_env.viewport_camera_controller.update_view_to_world()
                print(f"[KEY] камера: {'за роботом' if follow else 'свободная'}")

            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            if dones.any():
                print("[INFO] робот упал -> сброс")

            if step % 25 == 0:  # раз в 0.5 с
                v = robot.data.root_lin_vel_b[0]
                w = robot.data.root_ang_vel_b[0]
                print(
                    f"команда vx={vx:+.2f} м/с wz={wz:+.2f} рад/с | факт vx={v[0].item():+.2f} wz={w[2].item():+.2f}"
                    f" | высота над землёй={height_above_ground():.2f} м"
                    f" | клавиши={sorted(kb.pressed) if kb.pressed else '-'}"
                )
            step += 1
            if use_demo and args_cli.headless and t > 14.0:
                break

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
