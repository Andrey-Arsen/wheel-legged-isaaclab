#!/usr/bin/env python3
"""Делает из ROS-описания robot_description/wheel_legged_description (экспорт Fusion 360) чистый URDF для Isaac Lab.

Что исправляется и ПОЧЕМУ:
  1. Имена суставов уже понятные (left_hip_joint...). В исходном CAD-экспорте они назывались
     "Revolute 1/5/6/7/8/9" — соответствие см. в README.
  2. Все суставы были "continuous" (без пределов). Для бедра и колена ставим "revolute" с пределами,
     колёса остаются continuous.
  3. В CAD робот смотрит вперёд по оси +Y, а Isaac Lab считает "вперёд" = +X
     (команды скорости lin_vel_x, награды и т.д.). Добавляем корневое звено "base",
     повёрнутое на -90° вокруг Z. base_link приклеен к нему fixed-суставом и при импорте сливается с ним.
  4. Колесо как меш из 400 треугольников катится "угловато". Для коллизии колеса ставим сферу
     того же радиуса — катится идеально гладко (стандартный трюк для колёсно-ногих роботов).
  5. Пути package://... заменяются на относительные ../meshes/..., чтобы не нужен был ROS.

Запуск (обычный python, Isaac не нужен):
  python3 scripts/tools/make_isaac_urdf.py
"""

import argparse
import math
import os
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
DEFAULT_IN = os.path.join(ROOT, "robot_description", "wheel_legged_description", "urdf", "wheel_legged.xacro")
DEFAULT_OUT = os.path.join(ROOT, "source", "wheel_legged", "wheel_legged", "assets", "urdf", "wheel_legged.urdf")
DEFAULT_MESHES = os.path.join(ROOT, "robot_description", "wheel_legged_description", "meshes")

# имя сустава -> (имя в Isaac, тип, нижний предел, верхний предел, effort [Нм], velocity [рад/с])
# ВНИМАНИЕ: у левой ноги ось сустава -X, у правой +X (зеркально). Поэтому одинаковая поза ног
# = противоположные знаки углов: left_hip = -right_hip, left_knee = -right_knee.
# Геометрия: q=0 -> нога сложена и лежит горизонтально назад.
#   right_hip = +pi/2  -> бедро смотрит вертикально вниз
#   right_knee = 0     -> колено полностью сложено, right_knee = -pi -> нога выпрямлена
JOINT_MAP = {
    "left_hip_joint": ("left_hip_joint",   "revolute",  -2.6, 0.3, 200.0, 20.0),
    "left_knee_joint": ("left_knee_joint",  "revolute",   0.2, 2.9, 200.0, 20.0),
    "left_wheel_joint": ("left_wheel_joint", "continuous", None, None, 60.0, 40.0),
    "right_hip_joint": ("right_hip_joint",  "revolute",  -0.3, 2.6, 200.0, 20.0),
    "right_knee_joint": ("right_knee_joint", "revolute",  -2.9, -0.2, 200.0, 20.0),
    "right_wheel_joint": ("right_wheel_joint", "continuous", None, None, 60.0, 40.0),
}
LINK_MAP = {
    "base_link": "base_link",
    "left_up_1": "left_thigh",
    "left_low_1": "left_shank",
    "left_wheel_1": "left_wheel",
    "right_up_1": "right_thigh",
    "right_low_1": "right_shank",
    "right_wheel_1": "right_wheel",
}
# ---- РЕАЛЬНЫЕ массы (кг). CAD дал 96 кг, потому что Fusion считал детали сплошной сталью.
# Оценка для робота такого размера (~15 кг всего). Поменяй, когда взвесишь детали.
# Инерция масштабируется пропорционально (форма та же), центр масс берётся из CAD.
# None = оставить массу из CAD.
REAL_MASS = {
    "base_link": 8.0,     # корпус: рама + аккумулятор + электроника (+ моторы бёдер, если они в корпусе)
    "left_up_1": 1.2,     # бедро (+ мотор колена, если он на бедре)
    "right_up_1": 1.2,
    "left_low_1": 0.6,    # голень
    "right_low_1": 0.6,
    "left_wheel_1": 1.5,  # колесо + мотор-колесо
    "right_wheel_1": 1.5,
}
WHEEL_RADIUS = 0.078  # из габаритов STL колеса (диаметр 156 мм)
# центр колеса в системе координат звена колеса (колесо толщиной 40 мм смещено наружу)
WHEEL_CENTER = {"left_wheel_1": (-0.02, 0.0, 0.0), "right_wheel_1": (0.02, 0.0, 0.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=DEFAULT_IN)
    ap.add_argument("--output", default=DEFAULT_OUT)
    args = ap.parse_args()

    src = ET.parse(args.input).getroot()
    robot = ET.Element("robot", name="wheel_legged")

    # (3) новый корень: base, повёрнутый так, что +X(base) = +Y(CAD)
    ET.SubElement(robot, "link", name="base")
    j = ET.SubElement(robot, "joint", name="base_to_cad", type="fixed")
    ET.SubElement(j, "origin", xyz="0 0 0", rpy=f"0 0 {-math.pi / 2:.6f}")
    ET.SubElement(j, "parent", link="base")
    ET.SubElement(j, "child", link="base_link")

    for link in src.findall("link"):
        old = link.get("name")
        new_link = ET.SubElement(robot, "link", name=LINK_MAP[old])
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
                # (4) сфера вместо меша для колеса
                col = ET.SubElement(new_link, "collision")
                ET.SubElement(col, "origin", xyz="%g %g %g" % WHEEL_CENTER[old], rpy="0 0 0")
                geo = ET.SubElement(col, "geometry")
                ET.SubElement(geo, "sphere", radius=str(WHEEL_RADIUS))
                continue
            # убрать material (материалы определены в другом xacro-файле)
            for m in child.findall("material"):
                child.remove(m)
            # (5) пути к мешам
            for mesh in child.iter("mesh"):
                fname = os.path.basename(mesh.get("filename"))
                mesh.set("filename", f"../meshes/{fname}")
            new_link.append(child)

    for joint in src.findall("joint"):
        old = joint.get("name")
        name, jtype, lo, hi, effort, vel = JOINT_MAP[old]
        nj = ET.SubElement(robot, "joint", name=name, type=jtype)
        for tag in ("origin", "parent", "child", "axis"):
            el = joint.find(tag)
            if tag in ("parent", "child"):
                el = ET.Element(tag, link=LINK_MAP[el.get("link")])
            nj.append(el)
        lim = ET.SubElement(nj, "limit", effort=str(effort), velocity=str(vel))
        if jtype == "revolute":
            lim.set("lower", str(lo))
            lim.set("upper", str(hi))
        ET.SubElement(nj, "dynamics", damping="0.0", friction="0.0")

    # меши: единственный источник — robot_description/.../meshes, копируем в assets пакета
    import shutil
    mesh_out = os.path.join(os.path.dirname(os.path.abspath(args.output)), "..", "meshes")
    os.makedirs(mesh_out, exist_ok=True)
    for f in os.listdir(DEFAULT_MESHES):
        if f.lower().endswith(".stl"):
            shutil.copy2(os.path.join(DEFAULT_MESHES, f), mesh_out)

    ET.indent(robot)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        f.write('<?xml version="1.0"?>\n<!-- СГЕНЕРИРОВАНО scripts/tools/make_isaac_urdf.py из robot_description/wheel_legged_description/urdf/wheel_legged.xacro. Не редактируй руками. -->\n')
        f.write(ET.tostring(robot, encoding="unicode"))
        f.write("\n")
    print("written:", os.path.abspath(args.output))


if __name__ == "__main__":
    main()
