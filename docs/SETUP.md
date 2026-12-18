# Setup and training from scratch

This guide goes from a clean computer to a trained model `model_N.pt` and a `policy.onnx` file.
Commands are for Ubuntu. Differences for Windows are listed at the end of section 2.

The project was tested on:

| | |
|---|---|
| OS | Ubuntu 22.04.5 |
| GPU | RTX 5080 16 GB, driver 580.196.07 |
| Isaac Sim | 5.1.0 (pip package) |
| Isaac Lab | 2.3.2 |
| Python | 3.11 |
| PyTorch | 2.7.0 + CUDA 12.8 |
| rsl-rl-lib | 3.1.2 (installed together with Isaac Lab) |

## Contents

0. [Requirements](#0-requirements)
1. [Which versions to install](#1-which-versions-to-install)
2. [Installing Isaac Sim and Isaac Lab](#2-installing-isaac-sim-and-isaac-lab)
3. [Installing the project](#3-installing-the-project)
4. [Training on flat ground](#4-training-on-flat-ground)
5. [Is training working?](#5-is-training-working)
6. [Watching the model and exporting it](#6-watching-the-model-and-exporting-it)
7. [Training on rough terrain](#7-training-on-rough-terrain)
8. [Where the files are after training](#8-where-the-files-are-after-training)
9. [Common errors](#9-common-errors)
10. [Isaac Sim 6 and Isaac Lab 3](#10-isaac-sim-6-and-isaac-lab-3)

---

## 0. Requirements

| | Minimum | Notes |
|---|---|---|
| GPU | NVIDIA RTX, 8 GB of memory or more | AMD, Intel and Mac will not work: physics runs on CUDA. With 8 GB, train with `--num_envs 1024` |
| NVIDIA driver | 580 or newer | NVIDIA recommends 580.65.06+ on Linux and 580.88+ on Windows |
| OS | Ubuntu 22.04 / 24.04 or Windows 11 | Ubuntu 20.04 does not work with the pip install (GLIBC 2.35+ required) |
| RAM | 32 GB | works with 16 GB, but slowly |
| Disk | 40 GB free | the environment with Isaac Sim takes about 21 GB, plus shader cache and logs |

Check:

```bash
nvidia-smi              # the GPU is listed and Driver Version >= 580
ldd --version | head -1 # GLIBC 2.35 or newer
df -h ~                 # enough free space
```

## 1. Which versions to install

Isaac Sim and Isaac Lab are released in pairs, and the project is written against the Isaac Lab 2.3 API.
Install **Isaac Lab 2.3.2**. It works with Isaac Sim 4.5, 5.0 and 5.1:

| Isaac Sim | Isaac Lab | Python | This project |
|---|---|---|---|
| 5.1 | 2.3.2 | 3.11 | tested, recommended |
| 5.0 | 2.3.2 | 3.11 | officially supported pair, not tested with this project |
| 4.5 | 2.3.2 | 3.10 | same |
| 4.5 / 5.0 | 2.0 – 2.2 | | will not run: they ship rsl-rl-lib 2.x, the scripts need 3.x |
| 6.x | 3.0 | 3.12 | will not run without porting the code, see [section 10](#10-isaac-sim-6-and-isaac-lab-3) |

Source: the *Isaac Sim Compatibility* table in the Isaac Lab repository README.

### If you already have another version

You do not need to remove anything. Isaac Sim 5.1 from pip is installed inside its own Python virtual environment
and does not touch other installations (an Isaac Sim 6 archive in another folder, another conda environment, etc.).
Create a new environment as in section 2 and clone Isaac Lab 2.3.2 into a new folder.

What is installed in the active environment:

```bash
pip show isaacsim isaaclab rsl-rl-lib torch | grep -E "^(Name|Version)"
```

If you already have a clone of another Isaac Lab version, switch it or clone next to it:

```bash
cd ~/IsaacLab && git fetch --tags && git checkout v2.3.2                               # switch
git clone --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git ~/IsaacLab_2_3     # or clone next to it
```

After `git checkout`, run `./isaaclab.sh --install rsl_rl` again in a Python 3.11 environment.

## 2. Installing Isaac Sim and Isaac Lab

Isaac Sim is installed with pip as a regular Python package; there is nothing to download from the NVIDIA website.
All commands run in a normal terminal.

### 2.1. System packages and Python environment

```bash
sudo apt update && sudo apt install -y git cmake build-essential

# uv environment manager (conda also works, see below)
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc

# environment with Python 3.11 (Isaac Sim 5.x needs exactly 3.11)
uv venv --python 3.11 --seed ~/env_isaaclab
source ~/env_isaaclab/bin/activate
python --version        # Python 3.11.x
```

With conda instead of uv:

```bash
conda create -n env_isaaclab python=3.11 -y
conda activate env_isaaclab
```

Activate the environment in every new terminal: `source ~/env_isaaclab/bin/activate`
(or `conda activate env_isaaclab`). Almost every `No module named ...` error means the environment is not active.

### 2.2. Isaac Sim and PyTorch

```bash
pip install --upgrade pip
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
```

About 15 GB are downloaded; this takes 10–40 minutes depending on the connection.

For Isaac Sim 4.5 or 5.0, change the version in the first command (`==4.5.0` or `==5.0.0`).
Isaac Sim 4.5 needs a Python 3.10 environment.

### 2.3. First launch of Isaac Sim

```bash
isaacsim
```

On the first launch:

1. The terminal asks about the license: `Do you accept the EULA? (Yes/No):` — answer `Yes`.
2. Isaac Sim downloads extensions and compiles shaders. This takes 5–10 minutes; the window may stay grey
   or unresponsive for a long time. Do not close it.
3. The Isaac Sim window opens with an empty scene. The installation works. Close the window.

Later launches take 30–90 seconds.

### 2.4. Isaac Lab 2.3.2

```bash
git clone --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git ~/IsaacLab
cd ~/IsaacLab
./isaaclab.sh --install rsl_rl      # installs the isaaclab* packages and the rsl_rl library
```

Check: a window with an empty black scene should open; close it with Ctrl+C in the terminal.

```bash
python scripts/tutorials/00_sim/create_empty.py
```

Optional check of training with an Isaac Lab example (2–3 minutes):

```bash
python scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Cartpole-v0 --headless --max_iterations 50
```

If `--install` failed:

| Message | What to do |
|---|---|
| `No module named 'pkg_resources'` while building `flatdict` | `pip install "setuptools<81" && pip install --no-build-isolation flatdict==4.0.1`, then repeat `--install` |
| after installation `python -c "import torch; print(torch.__version__)"` is not `2.7.0+cu128` | repeat the PyTorch command from step 2.2 |

### Windows 11

Same order, different commands. The project was not tested on Windows.

* Enable long path support (Long Paths) in Windows, otherwise pip may fail to unpack Isaac Sim.
* Environment: `conda create -n env_isaaclab python=3.11` and `conda activate env_isaaclab`.
* Isaac Lab: `isaaclab.bat --install rsl_rl` instead of `./isaaclab.sh --install rsl_rl`.
* Backslashes in paths: `python scripts\rsl_rl\train.py ...`.

## 3. Installing the project

```bash
git clone https://github.com/Andrey-Arsen/wheel-legged-isaaclab.git ~/wheel-legged-isaaclab
cd ~/wheel-legged-isaaclab
pip install -e source/wheel_legged
```

`pip install -e` installs the `wheel_legged` package in editable mode: code changes take effect immediately,
no reinstall needed.

Run every command below **from the repository root** (`~/wheel-legged-isaaclab`).
The scripts save and look for models in `logs/` relative to the terminal's current folder.

Check that the tasks are registered:

```bash
python scripts/list_envs.py
```

A table with 4 tasks should be printed: `WheelLegged-Flat-v0`, `WheelLegged-Flat-Play-v0`,
`WheelLegged-Rough-v0`, `WheelLegged-Rough-Play-v0`.

Check the robot without training:

```bash
python scripts/tools/check_robot.py --headless
```

The report should show 6 joints (`left/right_hip_joint`, `knee_joint`, `wheel_joint`),
`TOTAL MASS: 14.60 kg`, `action dim: 6`, `obs dims: {'policy': (25,), 'critic': (29,)}`.
After that the robot falls within about a second. This is expected: there is no neural network yet,
and a two-legged wheeled robot cannot stand without control.

## 4. Training on flat ground

```bash
python scripts/rsl_rl/train.py --task WheelLegged-Flat-v0 --headless
```

`--headless` runs without a window, which is faster. To watch the robots during training,
remove `--headless` and reduce their number: `--num_envs 256`.

What happens after launch:

1. 30–90 s: Isaac Sim starts.
2. First launch only: the robot URDF is converted to USD (a few seconds).
3. 4096 copies of the robot are created, each in its own 2.5 × 2.5 m cell.
4. Iterations start. In each iteration every robot makes 24 steps (98,304 steps in total),
   then PPO updates the network. A statistics block is printed after every iteration.

Time on an RTX 5080: 0.35–0.45 s per iteration; the default 3000 iterations take 20–25 minutes.
The robots stop falling at around iteration 70. The model used for the videos in `media/`
was trained for 150 iterations (about a minute).

You can stop training at any time with Ctrl+C. Models saved before that remain.

Useful options:

| Option | What it does |
|---|---|
| `--num_envs 1024` | fewer robots: less GPU memory, slower training |
| `--max_iterations 500` | how many iterations to train |
| `--run_name test1` | add a name to the run folder |
| `--resume --load_run 2026-12-10_18-51-32` | continue training from the latest model of that run |
| `--seed 1` | another random seed |

## 5. Is training working?

### Terminal output

Example block of one iteration (start of training, shortened):

```
                         Learning iteration 2/3000
                       Computation: 225141 steps/s (collection: 0.377s, learning 0.060s)
             Mean action noise std: 0.98
                       Mean reward: -7.80
               Mean episode length: 36.80
Episode_Reward/track_lin_vel_xy_exp: 0.0207
     Episode_Reward/base_height_l2: -0.0193
               ...
Episode_Termination/bad_orientation: 0.9500
                    Iteration time: 0.44s
                               ETA: 00:21:57
```

| Line | Meaning | What to expect |
|---|---|---|
| `Mean reward` | average reward per episode | grows from negative to positive values |
| `Mean episode length` | average episode length in steps, maximum 1000 (20 s) | grows to 1000 when the robot stops falling |
| `Mean action noise std` | randomness of the actions | slowly decreases from 1.0 |
| `Episode_Reward/<name>` | contribution of each reward and penalty from `RewardsCfg` | `track_*` grow, penalties shrink in absolute value |
| `Episode_Termination/bad_orientation` | share of episodes that ended with a fall | drops to zero, `time_out` grows to 1 |
| `ETA` | time left | |

### Curves (tensorboard)

In a second terminal:

```bash
source ~/env_isaaclab/bin/activate
cd ~/wheel-legged-isaaclab
tensorboard --logdir logs/rsl_rl
```

Open http://localhost:6006 in a browser. The main curves: `Train/mean_reward`,
`Train/mean_episode_length`, `Episode_Reward/track_lin_vel_xy_exp`.

## 6. Watching the model and exporting it

```bash
python scripts/rsl_rl/play.py --task WheelLegged-Flat-Play-v0
```

The script takes the newest folder in `logs/rsl_rl/wheel_legged_flat/` and the model with the highest number in it.
A window opens with 16 robots driving on random commands. At the same time the model is saved to
`exported/policy.pt` and `exported/policy.onnx`.

A specific model:

```bash
python scripts/rsl_rl/play.py --task WheelLegged-Flat-Play-v0 --load_run 2026-12-10_18-51-32
python scripts/rsl_rl/play.py --task WheelLegged-Flat-Play-v0 \
    --checkpoint logs/rsl_rl/wheel_legged_flat/2026-12-10_18-51-32/model_149.pt
```

Video without a window (saved to `<model folder>/videos/play/`):

```bash
python scripts/rsl_rl/play.py --task WheelLegged-Flat-Play-v0 --headless --video --video_length 500 --follow
```

Driving one robot with the keyboard:

```bash
python scripts/rsl_rl/play_keyboard.py
```

Press the keys in the Isaac Sim window, not in the terminal: click on the viewport first.
W/S — forward/backward, A/D — turn, space — stop, R — reset, C — camera.

## 7. Training on rough terrain

It is better to start from a model trained on flat ground: it already knows how to balance.

```bash
python scripts/rsl_rl/train.py --task WheelLegged-Rough-v0 --headless \
    --init_from logs/rsl_rl/wheel_legged_flat/<folder>/model_<N>.pt
```

At the start the terminal shows `loaded: ['actor', ...]` and `skipped: ['critic', ...]`.
This is expected: on rough terrain the critic has a different input size (it sees the height map),
so it is trained again, while the actor is transferred as a whole.

The default is 6000 iterations, about 1 hour on an RTX 5080. The difficulty progress is shown by the
`Curriculum/terrain_levels` curve in tensorboard (levels 0 to 9).

Watching:

```bash
python scripts/rsl_rl/play.py --task WheelLegged-Rough-Play-v0
python scripts/rsl_rl/play_keyboard.py --task WheelLegged-Rough-Play-v0
```

## 8. Where the files are after training

```
logs/rsl_rl/wheel_legged_flat/2026-12-10_18-51-32/     one run (start date and time)
├── model_0.pt, model_100.pt, ...                      network weights, every 100 iterations and at the end
├── params/env.yaml, params/agent.yaml                 all environment and PPO settings of this run
├── events.out.tfevents.*                              tensorboard data
├── git/                                               repository state at launch time
└── exported/policy.pt, policy.onnx                    appear after play.py
```

The trained model is the `model_N.pt` file. To use it outside Isaac Lab (real robot, another simulator,
a browser) you need `exported/policy.onnx`: 25 inputs in the order of `ObservationsCfg.PolicyCfg`
in `flat_env_cfg.py`, 6 outputs (4 leg angles, 2 wheel velocities).

The `logs/`, `outputs/` and `videos/` folders are not committed to git (see `.gitignore`).

## 9. Common errors

| Error or symptom | Cause | What to do |
|---|---|---|
| `ModuleNotFoundError: No module named 'isaacsim'` or `'isaaclab'` | the environment is not active | `source ~/env_isaaclab/bin/activate` |
| `No module named 'wheel_legged'` or an empty table in `list_envs.py` | the project is not installed | `pip install -e source/wheel_legged` from the repository root |
| `gymnasium.error.NameNotFound: Environment WheelLegged-...` | typo in `--task` | task names: `python scripts/list_envs.py` |
| `Please install the correct version of RSL-RL` | Isaac Lab older than 2.3 | install Isaac Lab 2.3.2 (section 1) |
| the first launch hangs on a grey window | shaders are compiling | wait 5–10 minutes |
| `CUDA out of memory` | not enough GPU memory | `--num_envs 1024` or fewer |
| `play.py` cannot find a model: `No runs present in the directory` or `FileNotFoundError: .../logs/rsl_rl/...` | the terminal is not in the repository root, or nothing has been trained yet | `cd ~/wheel-legged-isaaclab`; check that `logs/rsl_rl/wheel_legged_flat/` exists |
| `play.py --checkpoint model_100.pt` cannot find the file | in `play.py`, `--checkpoint` is a file path | give the full path: `logs/rsl_rl/.../model_100.pt` |
| keys in `play_keyboard.py` do nothing, letters appear in the terminal | the terminal has focus | click on the Isaac Sim window |
| `normal expects all elements of std >= 0.0` during Rough training | NaN in the data | fixed in this version (`base_height_l2_safe`, the guard in `train.py`, `noise_std_type="log"`); if it appears after your changes, look for a reward that returns inf |
| `No space left on device` | the disk is full | Isaac Sim cache is in `~/.cache/ov`, logs in `~/.nvidia-omniverse/logs`, old runs in `logs/rsl_rl/` |
| `Exception: ... ProxyArray`, `No module named 'isaaclab_physx'` and similar | running on Isaac Lab 3 | use Isaac Lab 2.3.2 or see section 10 |

## 10. Isaac Sim 6 and Isaac Lab 3

Isaac Sim 6.x works only with Isaac Lab 3.0, whose API has changed, so this project's code will not run on it.
The simplest option is to install Isaac Sim 5.1 + Isaac Lab 2.3.2 next to it, as in section 2.
It is a separate environment and does not touch the Isaac Sim 6 installation.

For anyone who wants to port the project to Isaac Lab 3.0, the main differences from the official
*Migrating to 3.0* guide (Isaac Lab documentation):

| What | Isaac Lab 2.3 (this project) | Isaac Lab 3.0 |
|---|---|---|
| Python | 3.11 | 3.12 |
| Launching training | `python scripts/rsl_rl/train.py ...` | `uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task ...` |
| Robot and sensor data (`robot.data.joint_pos`, `ray_hits_w`) | `torch.Tensor` | `ProxyArray`, tensor via `.torch` — `mdp/rewards.py` and `play_keyboard.py` need changes |
| Motor limits | `effort_limit_sim`, `velocity_limit_sim` | `joint_effort_limit`, `joint_velocity_limit` (old names still work with a warning) |
| Quaternions | `(w, x, y, z)` | `(x, y, z, w)` (this project does not set quaternions explicitly) |
| Camera (`env_cfg.viewer`) | `ViewerCfg` | deprecated, see the guide |
| Video recording | `gym.wrappers.RecordVideo` | replaced |

In that case it is easier to take `train.py` and `play.py` from Isaac Lab 3.0 and re-apply the project changes
(they are marked `[project]` in the code).
