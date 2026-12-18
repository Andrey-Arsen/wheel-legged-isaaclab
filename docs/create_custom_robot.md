# How to build your own two-legged wheeled robot for Isaac Sim / Isaac Lab

Step by step from a **Fusion 360** model to a robot that loads and trains in **Isaac Lab**.
The example is the robot from this repository (`2_legged_wheel`): a body, two legs (thigh + shank) and a wheel on each leg,
6 joints.

> Based on the tutorial [gholibqasobov/isaac_gym_tutorial — create_custom_robot.md](https://github.com/gholibqasobov/isaac_gym_tutorial/blob/main/docs/create_custom_robot.md)
> (a 4-wheel cart there). Here the same is done for a **wheel-legged** robot and carried on to Isaac Lab.

![Finished robot in the standing pose](images/custom_robot/09_stand_iso.png)

## Contents

1. [What URDF is and what robot we build](#1-what-urdf-is-and-what-robot-we-build)
2. [Before you start](#2-before-you-start)
3. [Modelling rules for URDF](#3-modelling-rules-for-urdf)
4. [Modelling the robot in Fusion 360](#4-modelling-the-robot-in-fusion-360)
5. [Components](#5-components-from-bodies)
6. [Joints](#6-joints)
7. [Materials and masses](#7-materials-and-masses)
8. [Export to URDF (fusion2urdf)](#8-export-to-urdf-fusion2urdf)
9. [Cleaning the URDF for Isaac Lab](#9-cleaning-the-urdf-for-isaac-lab)
10. [Describing the robot in Isaac Lab (ArticulationCfg)](#10-describing-the-robot-in-isaac-lab-articulationcfg)
11. [Checking in Isaac Sim](#11-checking-in-isaac-sim)
12. [Common mistakes](#12-common-mistakes)

---

## 1. What URDF is and what robot we build

**URDF** (Unified Robot Description Format) is an XML file that describes a robot as a tree:
**links** (`link`: geometry, mass, inertia) connected by **joints** (`joint`: type, axis, limits).
Isaac Sim reads the URDF, converts it to USD and creates an *articulation*, the physical model of the robot.

Our robot is an inverted pendulum on wheels (like Ascento / Diablo):

| Link | What it is | Joint to parent | Type |
|---|---|---|---|
| `base_link` | body | — (root) | — |
| `left_thigh` / `right_thigh` | thigh | `*_hip_joint` | revolute (with limits) |
| `left_shank` / `right_shank` | shank | `*_knee_joint` | revolute (with limits) |
| `left_wheel` / `right_wheel` | wheel | `*_wheel_joint` | continuous (spins without limit) |

![Tree of links and joints](images/custom_robot/11_kinematic_tree.png)

The main difference from the cart in the original tutorial: **the legs are position-controlled** (a PD motor holds the angle),
and **the wheels are velocity-controlled**. Also, the robot cannot stand on its own: without a trained policy it falls. That is expected.

---

## 2. Before you start

* **Autodesk Fusion 360** (free licence for students/hobbyists).
* Basic sketching (Sketch) and extrusion (Extrude).
* For Isaac: Ubuntu 22.04, an NVIDIA GPU, Isaac Sim 5.1 + Isaac Lab 2.3.2 installed (see [SETUP.md](SETUP.md)).
* Python 3 (the `make_isaac_urdf.py` script does not need Isaac).

---

## 3. Modelling rules for URDF

The `fusion2urdf` exporter turns Fusion **components** into links and Fusion **joints** into URDF joints.
Therefore:

1. **Every moving part is a separate body**, later a separate component. We have 7: body, 2 thighs, 2 shanks, 2 wheels.
2. **The body must be named `base_link`**: the exporter finds the root by this name.
3. **No nested components** (a component inside a component): all 7 sit directly in the design root.
4. **Bodies become components** (`Create Components from Bodies`): URDF knows nothing about "bodies", only links.
5. **Joints go between components**, type `Revolute` (the wheel too; we make it `continuous` in the URDF).
   When creating a joint: **Component 1 = child** (the part that rotates), **Component 2 = parent**.
6. **A material** on every component: Fusion computes mass and inertia from it.
7. **The leg rotation axis is the common X axis** (in Fusion): the hip, knee and wheel axes are all parallel.
   The leg then moves in one plane, and the URDF joint gets the axis `±1 0 0`.
8. Model the leg in the **folded** pose (leg horizontal, wheel on the hip axis): joints are easier to place,
   and zero joint angles = this pose. The standing pose is set later in Isaac Lab.

---

## 4. Modelling the robot in Fusion 360

Units: **mm**, Z axis up. The robot faces **+Y** (we rotate it for Isaac later, see step 9).

### 4.1 Body

1. Sketch on the **XY** plane: a **160 × 260 mm** rectangle, centred (Center Rectangle).

   ![Body sketch 160×260](images/custom_robot/01_sketch_body.png)

2. **Extrude** (E) **140 mm** up as a **New Body**.
3. On a side face: Sketch a **Ø260 mm** circle and Extrude → **Cut** to round the front and rear walls
   (optional, purely cosmetic).

   ![Body and the Ø260 cut](images/custom_robot/02_body_extrude.png)

### 4.2 Hip axles (leg mounting points)

On each side face (X = ±80 mm): Sketch → a **Ø110 mm** circle where the hip axis will be
(in our case **70 mm** above the bottom of the body) → Extrude **25 mm** outwards, operation **Join**.

![Hip axles on the body](images/custom_robot/03_hip_axles.png)

> The centre of this circle is the future `hip_joint` axis. Remember its coordinates: X = ±105 mm, Z = 70 mm.

### 4.3 Thigh

1. On the end face of the hip axle: Sketch a Ø110 circle (around the hip axis) and a **Ø80** circle **300 mm**
   back (−Y): this is the knee axis. Connect them with tangent lines to get a "teardrop".

   ![Thigh sketch: Ø110 — 300 mm — Ø80](images/custom_robot/04_thigh_sketch.png)

2. Extrude **60 mm** (40 + 20) outwards as a **New Body** (not Join! the thigh is a separate part).
3. On the outer side of the knee: a small Ø80 × 10 mm boss (Join to the thigh), the knee axle.

   ![Left thigh](images/custom_robot/05_thigh.png)

### 4.4 Shank and wheel

1. On the knee end face: Sketch a Ø90 circle around the knee axis and another Ø90 **300 mm** forward
   (+Y), i.e. back onto the hip axis. Connect them with tangents → Extrude **30 mm** as a **New Body** (shank).
2. Wheel axle: Sketch Ø90 on the shank end face → Extrude **10 mm**, **Join**.
3. Wheel: Sketch a **Ø156 mm** circle (radius 78 mm) on the wheel axle → Extrude **40 mm** as a **New Body**.

   ![Wheel sketch Ø156, on the same axis as the hip](images/custom_robot/06_wheel_sketch.png)

In the folded pose the wheel ends up **on the same axis as the hip**. This is convenient: zero joint angles = "leg folded".

4. Repeat 4.3–4.4 for the second leg (mirrored: X → −X). You can copy the bodies (Copy/Paste + Move/Mirror).

   ![Right leg: thigh, shank, wheel](images/custom_robot/07_right_leg.png)

### 4.5 Bodies summary

You should have **7 bodies**. Rename them in Browser → Bodies:

| Body | New name |
|---|---|
| body | `base_link` |
| left / right thigh | `left_up`, `right_up` |
| left / right shank | `left_low`, `right_low` |
| left / right wheel | `left_wheel`, `right_wheel` |

> You can use Isaac-style names right away (`left_thigh`, `left_shank`); then step 9 does not need
> to rename the links. This repository keeps the CAD names, and the script renames them.

---

## 5. Components from bodies

In the Browser: right-click the **Bodies** folder → **Create Components from Bodies**.
You get 7 components: `base_link:1`, `left_up:1`, `left_low:1`, `left_wheel:1`, `right_up:1`, `right_low:1`, `right_wheel:1`.

The exporter strips `:1` and appends `_1`: `left_up:1` → link `left_up_1`, mesh `left_up_1.stl`.

Check that **no component is Grounded** (fixed) and that none is nested inside another.

---

## 6. Joints

**J** (Assemble → Joint). For each joint:

* **Component 1** — child: pick the centre of the axle circle on the part that rotates;
* **Component 2** — parent: the same centre on the part it is attached to;
* **Motion → Revolute**, axis along **X**.

| Fusion joint | Child (Comp 1) | Parent (Comp 2) | Name in URDF |
|---|---|---|---|
| Revolute 1 | `left_up` | `base_link` | `left_hip_joint` |
| Revolute 5 | `left_low` | `left_up` | `left_knee_joint` |
| Revolute 6 | `left_wheel` | `left_low` | `left_wheel_joint` |
| Revolute 7 | `right_up` | `base_link` | `right_hip_joint` |
| Revolute 8 | `right_low` | `right_up` | `right_knee_joint` |
| Revolute 9 | `right_wheel` | `right_low` | `right_wheel_joint` |

![All 6 joints (arrows are the rotation axes)](images/custom_robot/08_joints.png)

> Tip: rename the joints in Fusion (`Revolute 1` → `left_hip_joint`, etc.); the URDF then gets readable names right away.

**Check:** select a joint → *Drive Joints* and rotate it. With the hip at **−49°** and the knee at **+97°**
(left leg; the right leg uses the opposite signs), the robot takes the standing pose with the wheel exactly under the hip:

![Standing pose, side view](images/custom_robot/10_stand_side.png)

⚠ Note: the left leg's joint axis is **−X**, the right leg's is **+X** (mirrored). So the same leg pose means
**opposite angle signs** (`left = −right`). Do not save the model in the standing pose: return the joints to 0
before exporting.

---

## 7. Materials and masses

Right-click a component → **Physical Material** and drag a material onto it. Fusion computes mass, centre of mass and
inertia from it, and the exporter writes them into the URDF (`<inertial>`).

⚠ **The main trap:** the model is solid. With steel on everything you get **96 kg**
(body 47 kg, each thigh 10.7 kg…). The real robot weighs ~15 kg: the parts are hollow, with a battery and electronics inside.

Two options:
* choose a material/density so that every part has its real mass;
* (as in this repository) keep what you have and write the real masses into `REAL_MASS` in
  [`scripts/tools/make_isaac_urdf.py`](../scripts/tools/make_isaac_urdf.py): the script rescales mass and inertia.

The current values are estimates: body 8 kg, thigh 1.2 kg, shank 0.6 kg, wheel with motor 1.5 kg (14.6 kg in total).
**Weigh the real parts and put the numbers there.**

---

## 8. Export to URDF (fusion2urdf)

### Installing the add-in

1. Open <https://github.com/syuntoku14/fusion2urdf> → **Code → Download ZIP**, unpack it.
2. Copy the `URDF_Exporter` folder into the Fusion scripts folder.

   Windows (PowerShell):
   ```powershell
   cd <path to fusion2urdf>
   Copy-Item ".\URDF_Exporter\" -Destination "${env:APPDATA}\Autodesk\Autodesk Fusion 360\API\Scripts\" -Recurse
   ```
   macOS:
   ```bash
   cd <path to fusion2urdf>
   cp -r ./URDF_Exporter "$HOME/Library/Application Support/Autodesk/Autodesk Fusion 360/API/Scripts/"
   ```

### Export

1. Fusion → **Utilities → Add-Ins → Scripts and Add-Ins**.
2. Select **URDF_Exporter** → **Run** → choose the export folder.
3. Wait for the success message.

You get a ROS package `<name>_description`:

```
wheel_legged_description/
├── urdf/
│   ├── wheel_legged.xacro    # links + joints + inertia   ← the main file
│   ├── materials.xacro
│   ├── wheel_legged.trans    # transmissions (for ROS control)
│   └── wheel_legged.gazebo
├── meshes/*.stl              # one STL per link, in mm (scale 0.001)
└── launch/                   # display.launch (rviz), gazebo.launch
```

Put it into `robot_description/` of this repository (here: `robot_description/wheel_legged_description/`).

What the exporter did:
* every joint became `type="continuous"` (no limits);
* each joint's `<origin>` is the axis position relative to the parent (for example `left_hip_joint`: `-0.105 0 0.07`);
* mesh paths are `package://wheel_legged_description/meshes/...` (needs ROS).

> To view the model in ROS: `roslaunch wheel_legged_description display.launch` (rviz + joint sliders).

---

## 9. Cleaning the URDF for Isaac Lab

The raw xacro **works poorly** in Isaac. The script [`scripts/tools/make_isaac_urdf.py`](../scripts/tools/make_isaac_urdf.py)
turns it into a proper URDF (plain Python, no Isaac needed):

```bash
python3 scripts/tools/make_isaac_urdf.py
# -> source/wheel_legged/wheel_legged/assets/urdf/wheel_legged.urdf  (+ meshes in assets/meshes)
```

What it fixes and why:

| # | Problem in the export | What the script does |
|---|---|---|
| 1 | every joint is `continuous` | hip and knee → `revolute` with limits (`JOINT_MAP`), wheels stay `continuous` |
| 2 | in CAD "forward" = **+Y**, Isaac Lab treats "forward" = **+X** (`lin_vel_x`, rewards) | adds a root `base` rotated by **−90°** around Z; `base_link` is attached to it by a fixed joint |
| 3 | the wheel is a faceted mesh and rolls in "steps" | wheel collision → **sphere R = 78 mm** |
| 4 | masses of solid steel (96 kg) | sets `REAL_MASS` and rescales inertia proportionally |
| 5 | `package://` paths | relative `../meshes/...`, meshes are copied into the package |
| 6 | CAD names (`left_up_1`) | readable link names (`left_thigh`, `LINK_MAP`) |

![Axes: CAD vs Isaac](images/custom_robot/12_frames_cad_vs_isaac.png)

![Wheel collision: mesh vs sphere](images/custom_robot/14_wheel_collision.png)

**For your own robot, change in the script:**

```python
JOINT_MAP = {   # name_in_xacro: (name_in_Isaac, type, lower, upper, effort, velocity)
    "left_hip_joint":  ("left_hip_joint",  "revolute", -2.6, 0.3, 200.0, 20.0),
    ...
}
LINK_MAP  = {"left_up_1": "left_thigh", ...}
REAL_MASS = {"base_link": 8.0, "left_up_1": 1.2, ...}   # kg
WHEEL_RADIUS = 0.078                                     # m
WHEEL_CENTER = {"left_wheel_1": (-0.02, 0, 0), ...}      # wheel centre in the wheel link frame
```

Choose joint limits so that they include the standing pose and avoid self-collisions
(in Fusion, use *Drive Joints* to see at which angles the parts collide).

> Changed the CAD → export again → run `make_isaac_urdf.py` again. Do not edit the generated `wheel_legged.urdf` by hand.

---

## 10. Describing the robot in Isaac Lab (ArticulationCfg)

The file [`source/wheel_legged/wheel_legged/robots/wheel_legged_robot.py`](../source/wheel_legged/wheel_legged/robots/wheel_legged_robot.py)
is the only place where Isaac Lab learns about the robot. It has three parts:

### 10.1 Where to load from (`spawn`)

```python
spawn=sim_utils.UrdfFileCfg(
    asset_path=URDF_PATH,
    fix_base=False,               # the robot is free (not pinned to the world)
    merge_fixed_joints=True,      # base_link is merged into the root base
    activate_contact_sensors=True,# needed to detect a fall (body touched the ground)
    collider_type="convex_hull",
    self_collision=False,
    joint_drive=...PDGainsCfg(stiffness=0.0, damping=0.0),  # gains are set in actuators below
)
```

Isaac converts the URDF to USD and caches it.

### 10.2 Initial pose (`init_state`)

The standing pose is computed from the leg geometry (thigh 0.30 m, shank 0.30 m, wheel 0.45 m under the hip):

![Standing pose geometry](images/custom_robot/13_stand_pose_geometry.png)

All numbers are constants at the top of the file; change only them:

```python
THIGH_LEN = 0.30            # thigh: hip axis -> knee axis, m
SHANK_LEN = 0.30            # shank: knee axis -> wheel axis, m
WHEEL_RADIUS = 0.078        # m
HIP_HEIGHT_IN_BASE = 0.07   # hip axis above the bottom of the body, m
STAND_LEG_LEN = 0.45        # hip -> wheel when standing (wheel exactly under the hip), m

# everything else is computed (law of cosines):
HIP_STAND  = ...            # 0.848 rad
KNEE_STAND = ...            # -1.696 rad
STAND_HEIGHT = STAND_LEG_LEN - HIP_HEIGHT_IN_BASE + WHEEL_RADIUS   # 0.458 m

init_state=ArticulationCfg.InitialStateCfg(
    pos=(0.0, 0.0, STAND_HEIGHT + 0.02),          # +2 cm so the robot does not spawn inside the floor
    joint_pos={
        "right_hip_joint":  HIP_STAND,  "right_knee_joint":  KNEE_STAND,
        "left_hip_joint":  -HIP_STAND,  "left_knee_joint":  -KNEE_STAND,   # mirrored axes!
        ".*_wheel_joint": 0.0,
    },
)
```

### 10.3 Motors (`actuators`)

```python
LEG_EFFORT_LIMIT = 24.0      # Nm (peak)          legs: hold an ANGLE (PD)
LEG_VELOCITY_LIMIT = 30.0    # rad/s
LEG_STIFFNESS = 80.0         # Kp
LEG_DAMPING = 2.0            # Kd

WHEEL_EFFORT_LIMIT = 10.0    # Nm                 wheels: hold a VELOCITY
WHEEL_VELOCITY_LIMIT = 40.0  # rad/s
WHEEL_DAMPING = 1.0          # stiffness = 0 -> pure velocity controller
```

⚠ Take the torque and velocity limits **from your motors' datasheet**. If the simulated motors are stronger than the real ones,
the trained policy will not work on hardware.

### 10.4 The task

The robot is plugged into the environment in `tasks/locomotion/flat_env_cfg.py` (`scene.robot = WHEEL_LEGGED_CFG...`),
and the tasks are registered in `tasks/locomotion/__init__.py` (`WheelLegged-Flat-v0`, etc.).
For a new robot it is usually enough to change `robots/wheel_legged_robot.py`; joint names in the environment are given
as regular expressions (`.*_hip_joint`, `.*_wheel_joint`), so it is convenient to keep them.

---

## 11. Checking in Isaac Sim

```bash
source ~/env_isaaclab/bin/activate
cd ~/wheel-legged-isaaclab
pip install -e source/wheel_legged          # once
python scripts/tools/check_robot.py         # with a window
python scripts/tools/check_robot.py --headless   # text only
python scripts/tools/check_robot.py --hang       # robot hanging: check the leg angle signs
```

The script prints joints, links, limits, masses and the body height. You should see:

* 6 joints `*_hip_joint`, `*_knee_joint`, `*_wheel_joint` (Isaac chooses the order);
* `TOTAL MASS` ≈ the sum of `REAL_MASS` (currently 14.6 kg);
* `action dim: 6`;
* `base z` at the start ≈ 0.46–0.48 m.

What to check visually:
* the robot appears **above** the floor in the standing pose, the wheels touch the ground;
* the robot's "forward" points along the red **+X** axis;
* **after ~1 s the robot falls**: that is expected, it is an inverted pendulum and there is no policy yet;
* the mass is close to the real one (not 96 kg!).

If all of that holds, you can train:

```bash
python scripts/rsl_rl/train.py --task WheelLegged-Flat-v0 --headless
```

Next: [README](../README.md#commands), [SCRIPTS.md](SCRIPTS.md) (all scripts) and
[YOUR_ROBOT.md](YOUR_ROBOT.md) (a short checklist if you already have a URDF).

---

## 12. Common mistakes

| Symptom | Cause | What to do |
|---|---|---|
| the exporter crashes / skips parts | nested components or no `base_link` | all components in the root, body = `base_link` |
| a part is "stuck" to its neighbour | bodies merged during Extrude (Join instead of New Body) | every part is a New Body |
| a joint rotates the wrong part | Component 1 / 2 swapped | Comp 1 = child, Comp 2 = parent |
| the robot weighs ~96 kg, the motors cannot hold it | "steel" on solid parts | `REAL_MASS` in `make_isaac_urdf.py` |
| legs bend the wrong way | angle sign on the mirrored leg | `left = −right` for hip and knee |
| the robot drives sideways | root not rotated (CAD +Y ≠ Isaac +X) | root `base` with `rpy="0 0 -π/2"` (the script does it) |
| the wheel bounces while driving | mesh wheel collision | sphere R = wheel radius (the script does it) |
| the robot sinks / jumps at spawn | wrong `STAND_HEIGHT` or pose | recompute the height, `pos.z = STAND_HEIGHT + 0.02` |
| falls immediately even during training | weak motors / strong pushes | `check_robot.py`; ↑ `WHEEL_EFFORT_LIMIT`; weaker `push_robot` |

---

**Sources:** [isaac_gym_tutorial](https://github.com/gholibqasobov/isaac_gym_tutorial),
[fusion2urdf](https://github.com/syuntoku14/fusion2urdf), [Isaac Lab](https://github.com/isaac-sim/IsaacLab).
