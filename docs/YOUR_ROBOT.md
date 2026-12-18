# How to train YOUR OWN two-legged wheeled robot

This works for a robot with **two legs of two links each (thigh + shank) and a wheel at the end of each leg**:
6 motors (2 hips, 2 knees, 2 wheels). The same layout as Ascento, Diablo, Flamingo and the robot in this repository.

Time: 30–60 minutes of setup + ~20 minutes of training on flat ground (RTX 4080/5080).

---

## Step 0. What you need

> No robot even in CAD yet? Start with [create_custom_robot.md](create_custom_robot.md): modelling in Fusion 360 from scratch.

* **The robot URDF with meshes** (STL/OBJ). It can be exported from:
  Fusion 360 → [fusion2urdf](https://github.com/syuntoku14/fusion2urdf),
  SolidWorks → [sw_urdf_exporter](http://wiki.ros.org/sw_urdf_exporter),
  Onshape → [onshape-to-robot](https://github.com/Rhoban/onshape-to-robot);
* **part masses** (weigh them, or take them from CAD with correct materials);
* **motor data**: peak torque (Nm) and maximum speed (rad/s).

---

## Step 1. Put the robot description into the repository

```
robot_description/
└── my_robot_description/
    ├── urdf/my_robot.urdf        (or .xacro)
    └── meshes/*.stl
```

## Step 2. Inspect the URDF

```bash
python3 scripts/tools/inspect_urdf.py robot_description/my_robot_description/urdf/my_robot.urdf
```

Write down from the output:

| What | Where in the output | Example (this robot) |
|---|---|---|
| names of the 6 joints | `=== JOINTS ===` | `left_hip_joint` … |
| axis of every joint | `axis +X / -X …` | left −X, right +X |
| link names | `=== LINKS ===` | `base_link`, `left_up_1` … |
| total mass | `TOTAL MASS` | 96 kg (⚠ wrong) |
| wheel radius, wheel centre | `=== LOOKS LIKE WHEELS ===` | 0.078 m, centre ±0.02 in X |
| which way the robot drives | `robot drives along …` | along Y |
| link lengths | difference of `position` between hip, knee and wheel | 0.30 and 0.30 m |
| hip axis height above the bottom of the body | hip `position` (Z) and body bounds (Z min) | 0.07 m |

## Step 3. Configure `scripts/tools/make_isaac_urdf.py`

Only the **ROBOT SETTINGS** block at the top of the file changes.

```python
DEFAULT_IN = ... "robot_description/my_robot_description/urdf/my_robot.urdf"

FORWARD_YAW = 0.0            # robot drives along +X -> 0;  along +Y -> -pi/2;  along -Y -> +pi/2;  along -X -> pi

JOINT_MAP = {                # name in URDF -> (name in Isaac, type, lower, upper limit [rad], effort, velocity)
    "j_hip_L":   ("left_hip_joint",    "revolute", -1.5, 1.5, 30, 30),
    "j_knee_L":  ("left_knee_joint",   "revolute",  0.0, 2.6, 30, 30),
    "j_wheel_L": ("left_wheel_joint",  "continuous", None, None, 10, 40),
    "j_hip_R":   ("right_hip_joint",   "revolute", -1.5, 1.5, 30, 30),
    "j_knee_R":  ("right_knee_joint",  "revolute", -2.6, 0.0, 30, 30),
    "j_wheel_R": ("right_wheel_joint", "continuous", None, None, 10, 40),
}
LINK_MAP = {                 # name in URDF -> name in Isaac
    "body":     "base_link",
    "thigh_L":  "left_thigh",   "shank_L": "left_shank",   "wheel_L": "left_wheel",
    "thigh_R":  "right_thigh",  "shank_R": "right_shank",  "wheel_R": "right_wheel",
}
REAL_MASS = {"body": 6.0, "thigh_L": 0.8, "thigh_R": 0.8, "shank_L": 0.4, "shank_R": 0.4,
             "wheel_L": 1.0, "wheel_R": 1.0}          # kg; None = keep the CAD value
WHEEL_RADIUS = 0.08
WHEEL_CENTER = {"wheel_L": (0, 0, 0), "wheel_R": (0, 0, 0)}   # wheel centre in the wheel link frame
```

**Keep the Isaac names as in the example**: `left_/right_` + `hip_joint / knee_joint / wheel_joint`
and links `*_thigh / *_shank / *_wheel`. Then the environment, rewards and scripts work without changes:
they find joints by the patterns `.*_hip_joint`, `.*_knee_joint`, `.*_wheel_joint`, and links by `.*_(thigh|shank)` and `base`.

**Joint limits**: leave a margin around the standing pose, but do not let the leg pass through the body.
If unsure, start with ±1.5 rad around the standing pose.

Run:
```bash
python3 scripts/tools/make_isaac_urdf.py
```

## Step 4. Set the mass

Everything about masses is in [“How to set the robot mass”](SCRIPTS.md#how-to-set-the-robot-mass).
If `inspect_urdf.py` shows more than 40 kg for a dog-sized robot, CAD treated the parts as solid:
you must set `REAL_MASS`.

A rough estimate if you cannot weigh the parts:
body = frame + battery (~1 kg per 200 Wh) + electronics + motors mounted in the body;
an aluminium/plastic leg link = 0.3–1.5 kg + the motor on it (0.3–0.6 kg each);
a wheel with a hub motor = 0.8–2 kg.

## Step 5. Configure the robot: `source/wheel_legged/wheel_legged/robots/wheel_legged_robot.py`

```python
# motors (from the datasheets!)
LEG_EFFORT_LIMIT   = 24.0   # Nm, peak torque of the hip/knee motor
LEG_VELOCITY_LIMIT = 30.0   # rad/s
LEG_STIFFNESS      = 80.0   # Kp. Rule of thumb: Kp ≈ 5 × (robot_mass × 9.81 / 2 × thigh_length)
LEG_DAMPING        = 2.0    # Kd ≈ Kp / 40
WHEEL_EFFORT_LIMIT = 10.0   # Nm
WHEEL_VELOCITY_LIMIT = 40.0 # rad/s
WHEEL_DAMPING      = 1.0    # wheel velocity controller gain

# geometry (from inspect_urdf.py)
THIGH_LEN = 0.30
SHANK_LEN = 0.30
WHEEL_RADIUS = 0.078
HIP_HEIGHT_IN_BASE = 0.07

# standing pose
STAND_LEG_LEN = 0.45        # hip -> wheel distance when standing (usually 70–80% of THIGH_LEN + SHANK_LEN)
```

The `HIP_STAND` / `KNEE_STAND` formula assumes **this robot's zero pose** (q=0: the leg is folded and lies
horizontally). If in your URDF q=0 means a straight leg pointing down (a common case), then for a backward knee:
```python
HIP_STAND  = -_a1              # thigh tilted back... the sign depends on the axis!
KNEE_STAND = _a1 + _a2
```
The signs depend on the axis directions, so **check visually**:

```bash
python scripts/tools/check_robot.py --hang
```

The robot hangs in the air in the standing pose. It should look like this:
* the wheel is **under** the hip (not in front of it, not behind it);
* both knees point **the same way**: the legs mirror each other;
* the robot's "forward" matches the **red X axis** (if not, change `FORWARD_YAW`).

If a leg bends the wrong way, flip the sign of `HIP_STAND` or `KNEE_STAND`. Remember that for the left leg
the signs in `init_state.joint_pos` are opposite when the axes are mirrored (−X / +X). If the axes are the same
(both +X), remove the minus signs for the left leg.

## Step 6. Check that the robot holds its weight

```bash
python scripts/tools/check_robot.py --headless
```
* `TOTAL MASS` — your mass;
* during the first 0.2 s the knee `tau` must **not** immediately hit `LEG_EFFORT_LIMIT`.
  If it does, the motors are too weak for this mass or `LEG_STIFFNESS` is too low;
* the robot falls after about 1 s: that is expected, there is no neural network yet.

## Step 7. Train

```bash
python scripts/rsl_rl/train.py --task WheelLegged-Flat-v0 --headless --max_iterations 300   # quick test
```
Watch `Mean episode length` in the output: if it reaches hundreds, close to 1000, within 100–300 iterations, the setup is right.
Then full training and rough terrain:

```bash
python scripts/rsl_rl/train.py --task WheelLegged-Flat-v0 --headless
python scripts/rsl_rl/train.py --task WheelLegged-Rough-v0 --headless --init_from logs/rsl_rl/wheel_legged_flat/<folder>/model_2999.pt
python scripts/rsl_rl/play_keyboard.py
```

## If it does not learn

| Symptom | Likely cause | What to do |
|---|---|---|
| `episode_length` around 20–50 and not growing | wrong standing pose, the robot falls immediately | `check_robot.py --hang` |
| legs "sink" | weak motors / low Kp | ↑ `LEG_STIFFNESS`, check `LEG_EFFORT_LIMIT` and the mass |
| the robot drives sideways or backwards when asked to go forward | wrong `FORWARD_YAW` | change it, regenerate the URDF |
| wheels slip | low wheel torque / low mass | ↑ `WHEEL_EFFORT_LIMIT`, check the masses |
| error `body_names ... not found` | links not named by the pattern | use the names `base`, `*_thigh`, `*_shank` or edit `flat_env_cfg.py` |
| error `joint_names ... not found` | joints not named by the pattern | `*_hip_joint`, `*_knee_joint`, `*_wheel_joint` |
