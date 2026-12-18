# wheel-legged-isaaclab

Reinforcement learning for a two-legged wheeled robot (wheel-legged, like Ascento or Diablo) in
**NVIDIA Isaac Lab**: balancing, driving on a velocity command (vx, ωz), rough terrain (slopes, bumps,
stairs) and keyboard control of the trained robot.

* Isaac Sim **5.1** + Isaac Lab **2.3.2**, Python 3.11
* PPO from **rsl_rl** (ETH Zurich)
* Isaac Lab manager-based environment, structure of the official external-project template

| Training on flat ground (4096 robots) | Rough terrain: slopes, bumps, stairs |
|---|---|
| ![flat](media/flat_training.gif) | ![rough](media/rough_terrain.gif) |

Full-quality videos: [`media/flat_training.mp4`](media/flat_training.mp4), [`media/rough_terrain.mp4`](media/rough_terrain.mp4).

## Documentation

| File | Contents |
|---|---|
| [docs/Wheel_Legged_Guide.pdf](docs/Wheel_Legged_Guide.pdf) | full guide in PDF: how the project works, building the robot in Fusion 360, installation, training, results, troubleshooting |
| [docs/SETUP.md](docs/SETUP.md) | installing Isaac Sim and Isaac Lab from scratch, training, playback, export, common errors, other Isaac Sim versions |
| [docs/SCRIPTS.md](docs/SCRIPTS.md) | every script: what it does, arguments, examples; how to set the robot mass |
| [docs/YOUR_ROBOT.md](docs/YOUR_ROBOT.md) | how to plug in your own two-legged wheeled robot |
| [docs/create_custom_robot.md](docs/create_custom_robot.md) | building the robot from scratch in Fusion 360: model, joints, URDF, Isaac Lab |
| this README | repository layout, commands, how the environment and training work |

---

## Repository layout

```
wheel-legged-isaaclab/
├── robot_description/
│   └── wheel_legged_description/        # ROS package of the robot (Fusion 360 export): the SOURCE
│       ├── urdf/wheel_legged.xacro      #   links, joints, masses
│       ├── meshes/*.stl                 #   3D models of the links
│       └── launch/                      #   rviz / gazebo / controllers (ROS1)
│
├── source/wheel_legged/                 # Python package for Isaac Lab (pip install -e)
│   └── wheel_legged/
│       ├── assets/urdf/wheel_legged.urdf   # GENERATED from robot_description, do not edit by hand
│       ├── robots/wheel_legged_robot.py    #   robot: motors (PD), standing pose, limits
│       └── tasks/locomotion/
│           ├── __init__.py                 #   registration of the WheelLegged-* tasks
│           ├── flat_env_cfg.py             #   environment: scene, actions, observations, rewards...
│           ├── rough_env_cfg.py            #   rough terrain + curriculum
│           ├── mdp/rewards.py              #   custom reward functions
│           └── agents/rsl_rl_ppo_cfg.py    #   PPO hyperparameters
│
├── docs/                                # guides (see the table above)
│   └── images/custom_robot/             #   Fusion 360 screenshots and diagrams
├── media/                               # videos and images for the README
├── scripts/
│   ├── rsl_rl/
│   │   ├── train.py           # training
│   │   ├── play.py            # playback + export to policy.pt / policy.onnx
│   │   ├── play_keyboard.py   # one robot, keyboard control
│   │   ├── partial_load.py    # transfer a model between tasks (Flat -> Rough)
│   │   └── cli_args.py
│   ├── tools/
│   │   ├── inspect_urdf.py    # inspect any URDF: joints, axes, masses, wheel radius
│   │   ├── make_isaac_urdf.py # robot_description -> URDF for Isaac (+ real masses)
│   │   └── check_robot.py     # load the robot, check masses and pose (--hang)
│   └── list_envs.py           # list of tasks
│
├── logs/      (created by training, not in git)  # models, curves, exported policies
└── outputs/   (created by training, not in git)  # Hydra service logs
```

### What appears after training

```
logs/rsl_rl/<experiment>/<date-time>/        experiment: wheel_legged_flat / wheel_legged_rough
├── model_0.pt, model_100.pt, ...            network weights, saved every 100 iterations
├── params/env.yaml, agent.yaml              full snapshot of this run's settings
├── events.out.tfevents...                   tensorboard data
└── exported/policy.pt, policy.onnx          appears after play.py -> for the real robot
```

---

## Installation

Step by step, with checks after every step and notes for other versions: [docs/SETUP.md](docs/SETUP.md).
Short version (Ubuntu 22.04, NVIDIA RTX, driver 580+, about 40 GB of free disk space):

```bash
# 1. environment, Isaac Sim 5.1, PyTorch
uv venv --python 3.11 --seed ~/env_isaaclab        # or: conda create -n env_isaaclab python=3.11
source ~/env_isaaclab/bin/activate
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128

# 2. Isaac Lab 2.3.2
git clone --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git ~/IsaacLab
cd ~/IsaacLab && ./isaaclab.sh --install rsl_rl

# 3. this project
git clone https://github.com/Andrey-Arsen/wheel-legged-isaaclab.git ~/wheel-legged-isaaclab
cd ~/wheel-legged-isaaclab
pip install -e source/wheel_legged
python scripts/list_envs.py            # the WheelLegged-* tasks must appear
```

---

## Commands

In every new terminal:
```bash
source ~/env_isaaclab/bin/activate
cd ~/wheel-legged-isaaclab
```

| Task | Command |
|---|---|
| inspect the URDF (no Isaac needed) | `python3 scripts/tools/inspect_urdf.py robot_description/wheel_legged_description/urdf/wheel_legged.xacro` |
| check the robot | `python scripts/tools/check_robot.py` (`--hang` hangs it in the air to check the pose) |
| train on flat ground (fast, no window) | `python scripts/rsl_rl/train.py --task WheelLegged-Flat-v0 --headless` |
| train and watch in Isaac Sim | `python scripts/rsl_rl/train.py --task WheelLegged-Flat-v0 --num_envs 256` |
| training curves | `tensorboard --logdir logs/rsl_rl` → http://localhost:6006 |
| watch the trained robot | `python scripts/rsl_rl/play.py --task WheelLegged-Flat-Play-v0` |
| keyboard control | `python scripts/rsl_rl/play_keyboard.py` |
| continue training | `python scripts/rsl_rl/train.py --task WheelLegged-Flat-v0 --headless --resume --load_run <folder>` |
| Flat model → continue on rough terrain | `python scripts/rsl_rl/train.py --task WheelLegged-Rough-v0 --headless --init_from logs/rsl_rl/wheel_legged_flat/<folder>/model_XXX.pt` |
| rough terrain | `python scripts/rsl_rl/play.py --task WheelLegged-Rough-Play-v0` |

Useful options:
* `--load_run <folder>` — which run to use (the newest by default); its latest model is loaded;
* `--checkpoint <path to .pt>` in `play.py` / `play_keyboard.py` — a specific file, any model in any world;
* `--max_iterations N` — how many iterations to train.

### Keyboard (`play_keyboard.py`)

Press the keys **in the Isaac Sim window** (click on the viewport first), not in the terminal.

| Key | Action |
|---|---|
| W / ↑ , S / ↓ | forward / backward |
| A / ← , D / → | turn left / right |
| + / − | higher / lower maximum speed |
| SPACE | stop |
| R | reset the robot |
| C | camera follows the robot / free camera |

---

## How it works

```
┌──────────────────────────────────────────────────────────────────────┐
│ this project  (robot + task + rewards)                               │
├──────────────────────────────────────────────────────────────────────┤
│ rsl_rl       — PPO algorithm (neural networks, training)             │
├──────────────────────────────────────────────────────────────────────┤
│ Isaac Lab    — RL framework: "managers" for rewards, observations,   │
│                commands, randomization; 4096 robot copies on the GPU │
├──────────────────────────────────────────────────────────────────────┤
│ Isaac Sim    — simulator (PhysX physics on the GPU, rendering, USD)  │
└──────────────────────────────────────────────────────────────────────┘
```

What happens on `train.py --task WheelLegged-Flat-v0`:
```
train.py
  └─ import wheel_legged.tasks        -> gym.register("WheelLegged-Flat-v0", ...)
  └─ finds by the task ID:
       env_cfg_entry_point     -> flat_env_cfg.WheelLeggedFlatEnvCfg
       rsl_rl_cfg_entry_point  -> rsl_rl_ppo_cfg.WheelLeggedFlatPPORunnerCfg
  └─ ManagerBasedRLEnv(cfg)    -> Isaac Sim spawns 4096 robots (robots/wheel_legged_robot.py)
  └─ OnPolicyRunner (rsl_rl)   -> loop: 24 steps × 4096 envs -> PPO update -> repeat
```

### Environment (`flat_env_cfg.py`)

| Block | Contents |
|---|---|
| **Actions** (6) | legs: `angle = stand + 0.5·a` (PD motor); wheels: `velocity = 10·a` rad/s |
| **Observations / policy** (25) | gyro, gravity vector (tilt), command, leg angles, joint velocities, previous action; with noise |
| **Observations / critic** | the same without noise + linear velocity + height (+ height map on rough terrain) |
| **Commands** | every 10 s a random target: vx ∈ [−1, 1] m/s, ωz ∈ [−1.5, 1.5] rad/s; 10% of envs stand still |
| **Rewards** | + velocity tracking; − body tilt, height ≠ 0.458 m, asymmetric legs, jerks, torques, falling |
| **Terminations** | body touches the ground, tilt > 57°, 20 s |
| **Events** | friction 0.5–1.2, body mass −1…+2 kg, centre-of-mass offset, pushes every 8–12 s |

Physics at 200 Hz, policy at 50 Hz.

### Rough terrain (`rough_env_cfg.py`)

10 difficulty levels × 20 patches of 8×8 m:

| Patch | Share | Easy → hard |
|---|---|---|
| flat | 10% | — |
| slope up / down | 15% + 15% | 0° → 19° |
| bumps | 15% | 1 → 6 cm |
| waves | 10% | 0 → 12 cm |
| stones / boxes | 10% | 1 → 8 cm |
| stairs up / down | 12.5% + 12.5% | step 2 → 12 cm |

**Curriculum:** a robot that drives more than half of its patch moves to a harder level; one that drives too little
moves to an easier one (`Curriculum/terrain_levels` in tensorboard, maximum 9).

**On rough terrain the command is a heading, not a turn rate.** The robot turns towards a random direction
and drives straight. With a random turn rate the robot drives in circles, never gets 4 m away from the start,
and the curriculum gets stuck at level zero. That is what happened in the first version (`terrain_levels` 2.5 → 0.55).

**`POLICY_SEES_TERRAIN`** (top of the file): `False` — the robot is "blind" (IMU and encoders only); such a policy is
easier to transfer to real hardware. `True` — the robot sees a 1.6×1.0 m height map; stairs work better, but the real
robot needs a depth camera or a lidar. With `True`, `--init_from` from a Flat model does not work
(different network input), so Rough has to be trained from scratch.

### Is training working? (tensorboard)

* `Train/mean_episode_length` → 1000 (= 20 s): the robot stopped falling (usually within ~70 iterations);
* `Train/mean_reward` grows;
* `Episode_Reward/track_lin_vel_xy_exp` grows: the robot follows the command;
* RTX 5080, 4096 envs: Flat ≈ 0.35–0.45 s/iteration (3000 iterations ≈ 20–25 min), Rough ≈ 0.6 s (6000 ≈ 1 h).

### What to tune

| Problem | Where |
|---|---|
| falls immediately | `check_robot.py`; `WHEEL_EFFORT_LIMIT`; weaker `push_robot` |
| stands but does not drive | ↑ `track_lin_vel_xy_exp` |
| body tilts | ↑ `flat_orientation_l2` (absolute value) |
| legs differ | ↑ `leg_symmetry`, `leg_deviation` |
| jerky motion | ↑ `action_rate_l2`, `leg_acc_l2` |

---

## Robot: from CAD to Isaac (`scripts/tools/make_isaac_urdf.py`)

The source is `robot_description/wheel_legged_description/urdf/wheel_legged.xacro` (Fusion 360 export).
The script turns it into a URDF for Isaac:

1. Adds limits to the hip and knee: in CAD all joints were `continuous`.
2. Adds a root link `base` rotated by −90°: in CAD the robot faces +Y, Isaac Lab treats +X as forward.
3. Replaces the wheel collision with a sphere R = 78 mm so the wheel rolls smoothly.
4. Sets the **real masses** (`REAL_MASS`) and rescales inertia: CAD treated the parts as solid steel, which gave 96 kg.
5. Removes the `package://` paths and copies the meshes into the package.

After changing the CAD, the URDF or the masses, regenerate: `python3 scripts/tools/make_isaac_urdf.py`.

Step by step, with Fusion 360 screenshots: [docs/create_custom_robot.md](docs/create_custom_robot.md).
All robot settings are in the "ROBOT SETTINGS" block at the top of the file (details: [docs/YOUR_ROBOT.md](docs/YOUR_ROBOT.md)).

**Joints** (named `Revolute N` in the original CAD export):

| Joint | CAD | Axis | Standing pose (rad) |
|---|---|---|---|
| left_hip_joint | Revolute 1 | −X | −0.848 |
| left_knee_joint | Revolute 5 | −X | +1.696 |
| left_wheel_joint | Revolute 6 | −X | — |
| right_hip_joint | Revolute 7 | +X | +0.848 |
| right_knee_joint | Revolute 8 | +X | −1.696 |
| right_wheel_joint | Revolute 9 | +X | — |

The left and right leg axes are mirrored, so the same pose means opposite signs (`left = −right`).
At zero angles the leg is folded and lies horizontally. Standing pose: wheel under the hip, leg length 0.45 m,
knees pointing backwards, body at 0.458 m.

### Estimated parameters: check on the real robot

* **Masses** — 14.6 kg (body 8, thigh 1.2, shank 0.6, wheel with motor 1.5). This is an estimate, not a measurement.
  How to change it: [docs/SCRIPTS.md → "How to set the robot mass"](docs/SCRIPTS.md#how-to-set-the-robot-mass).
* **Motors** (`robots/wheel_legged_robot.py`): legs 24 Nm / 30 rad/s (Unitree GO-M8010 / CubeMars AK70-10 class),
  wheels 10 Nm / 40 rad/s. If the simulated motors are stronger than the real ones, the policy will not work on hardware.
* **Knee direction** (backwards) was chosen arbitrarily. If the real knees point forward, flip the signs of
  `HIP_STAND/KNEE_STAND` and the limits in `make_isaac_urdf.py`.

---

## Path to the real robot

1. Train, then `play.py` → `exported/policy.pt` (TorchScript) / `policy.onnx`.
2. On the robot, run a 50 Hz loop `obs → policy → action` with **the same order and scale** of observations as in
   `ObservationsCfg.PolicyCfg` (see `params/env.yaml`). Legs: `target = default + 0.5·a` into the motor PD; wheels: `ω = 10·a`.
3. Before hardware, check the policy in another simulator (sim2sim: MuJoCo / Gazebo).

## Acknowledgements

* [jaykorea/Isaac-RL-Two-wheel-Legged-Bot](https://github.com/jaykorea/Isaac-RL-Two-wheel-Legged-Bot) (Flamingo):
  the idea of velocity control for the wheels and position control for the legs.
* [gholibqasobov/IsaacLegs](https://github.com/gholibqasobov/IsaacLegs): project structure and the ROS 2 deployment path.
* [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [rsl_rl](https://github.com/leggedrobotics/rsl_rl).
