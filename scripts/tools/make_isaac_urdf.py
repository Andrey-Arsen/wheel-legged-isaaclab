#!/usr/bin/env python3
"""Turns the ROS description robot_description/wheel_legged_description (Fusion 360 export) into a clean URDF for Isaac Lab.

What is fixed and WHY:
  1. Joint names are already readable (left_hip_joint...). In the original CAD export they were called
     "Revolute 1/5/6/7/8/9"; the mapping is in the README.
  2. Every joint was "continuous" (no limits). Hip and knee become "revolute" with limits,
     the wheels stay continuous.
  3. In CAD the robot faces +Y, while Isaac Lab treats "forward" as +X
     (velocity commands lin_vel_x, rewards, etc.). We add a root link "base"
     rotated by -90° around Z. base_link is attached to it with a fixed joint and merged into it on import.
  4. A wheel made of a 400-triangle mesh rolls "angularly". For the wheel collision we use a sphere
     of the same radius, which rolls perfectly smoothly (a standard trick for wheel-legged robots).
  5. package://... paths are replaced with relative ../meshes/... paths, so ROS is not needed.
  6. Masses are replaced with the real ones (REAL_MASS), inertia is rescaled.

Run (plain python, no Isaac needed):
  python3 scripts/tools/make_isaac_urdf.py
"""

import argparse
import math
import os
import shutil
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
DEFAULT_IN = os.path.join(ROOT, "robot_description", "wheel_legged_description", "urdf", "wheel_legged.xacro")
DEFAULT_OUT = os.path.join(ROOT, "source", "wheel_legged", "wheel_legged", "assets", "urdf", "wheel_legged.urdf")

# ╔══════════════════════════════════════════════════════════════════════════════════════════╗
# ║  ROBOT SETTINGS. For your own robot, change only this block                              ║
# ║  (all numbers come from:  python3 scripts/tools/inspect_urdf.py <your.urdf>)             ║
# ╚══════════════════════════════════════════════════════════════════════════════════════════╝

# Which way the robot faces in CAD. Isaac Lab treats forward = +X of the root.
#   robot drives along +X ->  0.0
#   robot drives along +Y -> -math.pi / 2   (our case: the wheels spin around X)
#   robot drives along -Y -> +math.pi / 2
#   robot drives along -X ->  math.pi
FORWARD_YAW = -math.pi / 2

# joint name in URDF -> (name in Isaac, type, lower limit, upper limit, effort [Nm], velocity [rad/s])
# effort/velocity do not matter here: the real motor limits are set in robots/wheel_legged_robot.py.
# NOTE: the left leg's joint axis is -X, the right leg's is +X (mirrored). So the same leg pose
# = opposite angle signs: left_hip = -right_hip, left_knee = -right_knee.
# Geometry: q=0 -> the leg is folded and lies horizontally, pointing back.
#   right_hip = +pi/2  -> the thigh points straight down
#   right_knee = 0     -> knee fully folded, right_knee = -pi -> leg straight
JOINT_MAP = {
    "left_hip_joint": ("left_hip_joint",   "revolute",  -2.6, 0.3, 200.0, 20.0),
    "left_knee_joint": ("left_knee_joint",  "revolute",   0.2, 2.9, 200.0, 20.0),
    "left_wheel_joint": ("left_wheel_joint", "continuous", None, None, 60.0, 40.0),
    "right_hip_joint": ("right_hip_joint",  "revolute",  -0.3, 2.6, 200.0, 20.0),
    "right_knee_joint": ("right_knee_joint", "revolute",  -2.9, -0.2, 200.0, 20.0),
    "right_wheel_joint": ("right_wheel_joint", "continuous", None, None, 60.0, 40.0),
}
# link name in URDF -> name in Isaac. The environment finds links by patterns: "base" (body, created here),
# ".*_thigh" / ".*_shank" (touching the ground = penalty), wheels via the joints ".*_wheel_joint".
# Links missing from this dictionary keep their names.
LINK_MAP = {
    "base_link": "base_link",
    "left_up_1": "left_thigh",
    "left_low_1": "left_shank",
    "left_wheel_1": "left_wheel",
    "right_up_1": "right_thigh",
    "right_low_1": "right_shank",
    "right_wheel_1": "right_wheel",
}
# ---- REAL masses (kg). CAD gave 96 kg because Fusion treated the parts as solid steel.
# An estimate for a robot of this size (~15 kg in total). Change it once you weigh the parts.
# Inertia is rescaled proportionally (same shape), the centre of mass is taken from CAD.
# None = keep the CAD mass.
REAL_MASS = {
    "base_link": 8.0,     # body: frame + battery + electronics (+ hip motors, if they sit in the body)
    "left_up_1": 1.2,     # thigh (+ knee motor, if it sits on the thigh)
    "right_up_1": 1.2,
    "left_low_1": 0.6,    # shank
    "right_low_1": 0.6,
    "left_wheel_1": 1.5,  # wheel + hub motor
    "right_wheel_1": 1.5,
}
WHEEL_RADIUS = 0.078  # from the wheel STL bounds (diameter 156 mm)
# wheel centre in the wheel link frame (the 40 mm wide wheel is offset outwards)
WHEEL_CENTER = {"left_wheel_1": (-0.02, 0.0, 0.0), "right_wheel_1": (0.02, 0.0, 0.0)}


# ═══════════════════════════════ end of settings ══════════════════════════════════════════════


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=DEFAULT_IN, help="source URDF/xacro")
    ap.add_argument("--output", default=DEFAULT_OUT, help="where to write the URDF for Isaac")
    ap.add_argument("--meshes", default=None, help="folder with the STL files (default <input>/../meshes)")
    args = ap.parse_args()
    mesh_src = args.meshes or os.path.join(os.path.dirname(os.path.abspath(args.input)), "..", "meshes")

    src = ET.parse(args.input).getroot()
    robot = ET.Element("robot", name="wheel_legged")

    # (3) new root "base" rotated by FORWARD_YAW so that +X(base) = the robot's "forward"
    children = {j.find("child").get("link") for j in src.findall("joint")}
    cad_root = [l.get("name") for l in src.findall("link") if l.get("name") not in children][0]
    ET.SubElement(robot, "link", name="base")
    j = ET.SubElement(robot, "joint", name="base_to_cad", type="fixed")
    ET.SubElement(j, "origin", xyz="0 0 0", rpy=f"0 0 {FORWARD_YAW:.6f}")
    ET.SubElement(j, "parent", link="base")
    ET.SubElement(j, "child", link=LINK_MAP.get(cad_root, cad_root))

    for link in src.findall("link"):
        old = link.get("name")
        new_link = ET.SubElement(robot, "link", name=LINK_MAP.get(old, old))
        inertial = link.find("inertial")
        if inertial is not None and REAL_MASS.get(old) is not None:
            m_el = inertial.find("mass")
            k = REAL_MASS[old] / float(m_el.get("value"))
            m_el.set("value", f"{REAL_MASS[old]:.4f}")
            inr = inertial.find("inertia")
            for a in ("ixx", "iyy", "izz", "ixy", "iyz", "ixz"):
                inr.set(a, f"{float(inr.get(a)) * k:.6g}")
        for child in link:
            if child.tag == "collision" and old in WHEEL_CENTER:
                # (4) a sphere instead of the mesh for the wheel
                col = ET.SubElement(new_link, "collision")
                ET.SubElement(col, "origin", xyz="%g %g %g" % WHEEL_CENTER[old], rpy="0 0 0")
                geo = ET.SubElement(col, "geometry")
                ET.SubElement(geo, "sphere", radius=str(WHEEL_RADIUS))
                continue
            # drop material (materials are defined in another xacro file)
            for m in child.findall("material"):
                child.remove(m)
            # (5) mesh paths
            for mesh in child.iter("mesh"):
                fname = os.path.basename(mesh.get("filename"))
                mesh.set("filename", f"../meshes/{fname}")
            new_link.append(child)

    for joint in src.findall("joint"):
        old = joint.get("name")
        if old not in JOINT_MAP:
            print(f"[WARN] joint {old!r} is not in JOINT_MAP -> copying it as is")
            el = ET.fromstring(ET.tostring(joint))
            for tag in ("parent", "child"):
                el.find(tag).set("link", LINK_MAP.get(el.find(tag).get("link"), el.find(tag).get("link")))
            robot.append(el)
            continue
        name, jtype, lo, hi, effort, vel = JOINT_MAP[old]
        nj = ET.SubElement(robot, "joint", name=name, type=jtype)
        for tag in ("origin", "parent", "child", "axis"):
            el = joint.find(tag)
            if tag in ("parent", "child"):
                el = ET.Element(tag, link=LINK_MAP.get(el.get("link"), el.get("link")))
            nj.append(el)
        lim = ET.SubElement(nj, "limit", effort=str(effort), velocity=str(vel))
        if jtype == "revolute":
            lim.set("lower", str(lo))
            lim.set("upper", str(hi))
        ET.SubElement(nj, "dynamics", damping="0.0", friction="0.0")

    # meshes: the only source is the meshes folder next to the source URDF; copy them into the package assets
    mesh_out = os.path.join(os.path.dirname(os.path.abspath(args.output)), "..", "meshes")
    os.makedirs(mesh_out, exist_ok=True)
    for f in os.listdir(mesh_src):
        if f.lower().endswith((".stl", ".obj", ".dae")):
            shutil.copy2(os.path.join(mesh_src, f), mesh_out)

    ET.indent(robot)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        src_rel = os.path.relpath(os.path.abspath(args.input), os.path.abspath(ROOT))
        f.write(f'<?xml version="1.0"?>\n<!-- GENERATED by scripts/tools/make_isaac_urdf.py from {src_rel}. Do not edit by hand. -->\n')
        f.write(ET.tostring(robot, encoding="unicode"))
        f.write("\n")
    print("written:", os.path.abspath(args.output))


if __name__ == "__main__":
    main()
