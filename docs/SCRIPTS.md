# All scripts: what they do and how to run them

Before any script, in a new terminal:
```bash
source ~/env_isaaclab/bin/activate      # environment with Isaac Sim + Isaac Lab
cd ~/wheel-legged-isaaclab              # repository root: all paths below are relative to it
```

The usual workflow:

```
inspect_urdf.py ──► make_isaac_urdf.py ──► check_robot.py ──► train.py (Flat) ──► play.py / play_keyboard.py
  (inspect)          (URDF for Isaac)      (does it load?)          │
                                                                    └──► train.py (Rough, --init_from) ──► play...
```

| Script | Needs Isaac? | Purpose |
|---|---|---|
| [`scripts/tools/inspect_urdf.py`](#inspect_urdfpy) | no | see what is inside a URDF: joints, axes, masses, wheel radius |
| [`scripts/tools/make_isaac_urdf.py`](#make_isaac_urdfpy) | no | turn a CAD URDF into a URDF for Isaac (+ real masses) |
| [`scripts/tools/check_robot.py`](#check_robotpy) | yes | load the robot, check joints, masses, pose |
| [`scripts/list_envs.py`](#list_envspy) | yes | list of `WheelLegged-*` tasks |
| [`scripts/rsl_rl/train.py`](#trainpy) | yes | training |
| [`scripts/rsl_rl/play.py`](#playpy) | yes | watch a trained model + export for the real robot |
| [`scripts/rsl_rl/play_keyboard.py`](#play_keyboardpy) | yes | one robot, keyboard control |
| `scripts/rsl_rl/partial_load.py` | — | helper module: transfer a model between tasks (used by train/play) |
| `scripts/rsl_rl/cli_args.py` | — | helper module: common rsl_rl arguments (copied from Isaac Lab) |

---

## inspect_urdf.py

**What it does.** Reads any URDF/xacro and prints:
* all links with masses and mesh bounding boxes;
* all joints: type, parent → child, **axis** (+X, −Y, ...), position, limits;
* which joints look like wheels, their **radius** and **centre**, and the driving direction (whether `FORWARD_YAW` is needed);
* a warning if the mass looks too large (CAD treated the parts as solid steel).

```bash
python3 scripts/tools/inspect_urdf.py robot_description/wheel_legged_description/urdf/wheel_legged.xacro
python3 scripts/tools/inspect_urdf.py path/to/my_robot.urdf --meshes path/to/meshes
```

**When you need it.** When plugging in your own robot: all numbers for `make_isaac_urdf.py` come from here.

---

## make_isaac_urdf.py

**What it does.** Turns a "raw" CAD URDF into a URDF that works well with Isaac Lab:

| CAD URDF problem | What the script does | Setting at the top of the file |
|---|---|---|
| `continuous` joints without limits | makes hip and knee `revolute` with limits | `JOINT_MAP` |
| unclear names (`Revolute 1`) | renames | `JOINT_MAP`, `LINK_MAP` |
| the robot does not face +X | adds a rotated root link `base` | `FORWARD_YAW` |
| the wheel mesh rolls unevenly | replaces the wheel collision with a sphere | `WHEEL_RADIUS`, `WHEEL_CENTER` |
| **wrong masses** | sets real masses and rescales inertia | `REAL_MASS` |
| `package://` paths | makes relative paths, copies the meshes | — |

```bash
python3 scripts/tools/make_isaac_urdf.py                       # default: robot_description/... -> source/.../assets/urdf/
python3 scripts/tools/make_isaac_urdf.py --input my.urdf --meshes my_meshes/
```

**Result:** `source/wheel_legged/wheel_legged/assets/urdf/wheel_legged.urdf` (+ meshes next to it).
Isaac Lab notices the change on the next launch and rebuilds the USD.

### How to set the robot mass

Open `scripts/tools/make_isaac_urdf.py` and find `REAL_MASS`:
```python
REAL_MASS = {
    "base_link": 8.0,     # body: frame + battery + electronics
    "left_up_1": 1.2,     # thigh
    "right_up_1": 1.2,
    "left_low_1": 0.6,    # shank
    "right_low_1": 0.6,
    "left_wheel_1": 1.5,  # wheel + motor
    "right_wheel_1": 1.5,
}
```
* the key is the link name **as in the source URDF** (see `inspect_urdf.py`);
* the value is the mass in kg. Count a motor as part of the link it is **mounted on**
  (hip motor inside the body → `base_link`, knee motor on the thigh → thigh);
* `None` keeps the CAD mass (if the CAD materials are correct);
* inertia is rescaled proportionally, the centre of mass is taken from CAD.

After a change: `python3 scripts/tools/make_isaac_urdf.py`, then `check_robot.py` (it prints `TOTAL MASS`).
A model trained with the old mass is best retrained. If the mass changed by 10–20%, continuing training
with `--resume` is enough.

If the exact masses are unknown, that is acceptable: training randomizes the body mass
(`add_base_mass` in `flat_env_cfg.py`, −1…+2 kg). If unsure, widen this range.

---

## check_robot.py

**What it does.** Loads one robot into Isaac Sim without training and prints:
joint and link names (in the order the network sees them), standing pose, limits,
**the mass of every link and the total mass**, observation and action sizes; then every 0.2 s the body height,
tilt and joint torques.

```bash
python scripts/tools/check_robot.py               # with a window
python scripts/tools/check_robot.py --headless    # text only
python scripts/tools/check_robot.py --hang        # body fixed in the air, legs in the standing pose
```

* Without `--hang` the robot **falls in about 1 s** without a network. That is expected: it is an inverted pendulum.
  We check loading, masses, and that the legs hold the weight (torques do not hit the limit).
* `--hang` is the main **standing pose** check for a new robot: the wheel must be under the hip,
  both knees must point the same way, and the robot's "forward" must match the red X axis.

---

## list_envs.py

```bash
python scripts/list_envs.py
```
Prints the registered tasks:

| Task | Purpose |
|---|---|
| `WheelLegged-Flat-v0` | training on flat ground (4096 robots) |
| `WheelLegged-Flat-Play-v0` | playback: 16 robots, no noise and no pushes |
| `WheelLegged-Rough-v0` | training on rough terrain + curriculum |
| `WheelLegged-Rough-Play-v0` | playback on rough terrain: 50 robots, all difficulty levels |

---

## train.py

**What it does.** PPO training (rsl_rl). Saves `model_XXX.pt` every 100 iterations.

```bash
python scripts/rsl_rl/train.py --task WheelLegged-Flat-v0 --headless
```

| Argument | Meaning |
|---|---|
| `--task` | which task (see `list_envs.py`) |
| `--headless` | no window: many times faster. Without it you see the robots in Isaac Sim |
| `--num_envs N` | how many robots train in parallel (4096 by default; use 256 with a window) |
| `--max_iterations N` | number of iterations (Flat 3000 by default, Rough 6000) |
| `--resume --load_run <folder>` | **continue** training from a folder (same task) |
| `--checkpoint model_XXX.pt` | which model to continue from (the latest by default) |
| `--init_from <path to .pt>` | start from a model of **another** task (Flat → Rough); transfers matching weights |
| `--run_name name` | add a name to the run folder |
| `--seed N` | random seed |
| `--video` | record videos during training (in `logs/.../videos`) |

**Where it is saved:** `logs/rsl_rl/<experiment>/<date-time>[_run_name]/`
(`wheel_legged_flat` or `wheel_legged_rough`). Every run creates a new folder, old ones are not overwritten.

**Stop** with `Ctrl+C`: everything saved before that (`model_*.pt`) remains.

**Curves** in a second terminal: `tensorboard --logdir logs/rsl_rl`, then http://localhost:6006.

| Curve | Good when |
|---|---|
| `Train/mean_episode_length` | → 1000 (the robot does not fall for 20 s) |
| `Train/mean_reward` | grows |
| `Episode_Reward/track_lin_vel_xy_exp` | grows towards 2.0 (drives at the requested speed) |
| `Episode_Termination/base_contact` | → 0 (does not fall on its body) |
| `Curriculum/terrain_levels` (Rough) | grows towards 9 (masters hard terrain) |

---

## play.py

**What it does.** Loads a trained model, shows the robots in a window and **exports** the policy
for the real robot: `exported/policy.pt` (TorchScript) and `exported/policy.onnx` in the model folder.

```bash
python scripts/rsl_rl/play.py --task WheelLegged-Flat-Play-v0                          # latest model
python scripts/rsl_rl/play.py --task WheelLegged-Flat-Play-v0 --checkpoint logs/rsl_rl/wheel_legged_flat/2026-12-10_18-51-32/model_1500.pt
python scripts/rsl_rl/play.py --task WheelLegged-Rough-Play-v0 --checkpoint logs/rsl_rl/wheel_legged_flat/<folder>/model_2999.pt
```
* By default the model is searched in this task's experiment (`wheel_legged_flat` for Flat-Play, etc.).
* `--load_run <folder>` — the latest model from that run folder.
* `--checkpoint <path to .pt>` — a specific file; in `play.py` always the full path. Any model works in any world (for example, a Flat model on rough terrain).
* `--num_envs N` — how many robots to show. `--video --video_length 300` — record a video into `videos/`.
* `--video_name name` — video file name (otherwise it is `rl-video-step-0.mp4` every time and the old one is overwritten).
* `--follow` — the camera follows robot 0, close-up (for a nice video).

---

## play_keyboard.py

**What it does.** One robot, the camera follows it, you set the velocity with the keyboard.

```bash
python scripts/rsl_rl/play_keyboard.py
python scripts/rsl_rl/play_keyboard.py --task WheelLegged-Rough-Play-v0
python scripts/rsl_rl/play_keyboard.py --load_run <folder> --max_speed 0.8
```

Press the keys **in the Isaac Sim window**: click on the viewport first. If letters appear in the terminal, the focus is wrong.

| Key | Action |
|---|---|
| W / ↑ , S / ↓ | forward / backward |
| A / ← , D / → | turn left / right |
| + / − | maximum speed ±0.1 m/s |
| SPACE | stop |
| R | reset the robot |
| C | camera follows the robot / free camera |

| Argument | Meaning |
|---|---|
| `--max_speed` | maximum speed, m/s (trained up to 1.0) |
| `--max_turn` | maximum turn rate, rad/s (trained up to 1.5) |
| `--demo` | no keyboard: a fixed program (stand → forward → turn → backward) |

**How it works.** The network is trained to follow a velocity command (vx, ωz). During training the command is random;
here the keyboard replaces it on every step. Every 0.5 s the terminal shows the command, the actual velocity,
the height above the ground and the pressed keys.

---

## Files changed most often

| I want to... | File | What to change |
|---|---|---|
| change masses | `scripts/tools/make_isaac_urdf.py` | `REAL_MASS` |
| change motors | `source/.../robots/wheel_legged_robot.py` | `LEG_*`, `WHEEL_*` |
| change the stance / height | `source/.../robots/wheel_legged_robot.py` | `STAND_LEG_LEN`, `THIGH_LEN`, `SHANK_LEN` |
| change rewards | `source/.../tasks/locomotion/flat_env_cfg.py` | `RewardsCfg` (the `weight=` values) |
| command speeds | `flat_env_cfg.py` | `CommandsCfg.ranges` |
| terrain | `source/.../tasks/locomotion/rough_env_cfg.py` | `WHEEL_LEGGED_TERRAINS_CFG` |
| give the robot "vision" | `rough_env_cfg.py` | `POLICY_SEES_TERRAIN = True` |
