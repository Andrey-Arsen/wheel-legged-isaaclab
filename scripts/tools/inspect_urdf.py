#!/usr/bin/env python3
"""Осмотр ЛЮБОГО URDF: звенья, суставы, оси, массы, габариты мешей, радиус колёс.

Нужен, когда подключаешь СВОЕГО робота: из вывода берутся все числа для make_isaac_urdf.py
и robots/wheel_legged_robot.py (имена суставов, оси, радиус колеса, куда смотрит "вперёд").

Запуск (Isaac не нужен, хватит обычного python3 + numpy):
    python3 scripts/tools/inspect_urdf.py robot_description/wheel_legged_description/urdf/wheel_legged.xacro
    python3 scripts/tools/inspect_urdf.py my_robot.urdf --meshes path/to/meshes

Всё считается в НУЛЕВОЙ позе (все углы суставов = 0) в системе координат корневого звена.
"""

import argparse
import os
import struct
import xml.etree.ElementTree as ET

import numpy as np


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def parse_origin(el):
    o = el.find("origin") if el is not None else None
    xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
    rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
    return xyz, rpy_to_R(*rpy)


def load_stl(path):
    b = open(path, "rb").read()
    if b[:5] == b"solid" and b"facet" in b[:400]:
        pts = [list(map(float, ln.split()[1:4])) for ln in b.decode(errors="ignore").splitlines()
               if ln.strip().startswith("vertex")]
        return np.array(pts)
    n = struct.unpack("<I", b[80:84])[0]
    a = np.frombuffer(b[84:84 + n * 50], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    return a["v"].reshape(-1, 3).astype(float)


def resolve_mesh(fname, urdf_dir, mesh_dir):
    base = os.path.basename(fname.replace("package://", ""))
    for cand in [mesh_dir and os.path.join(mesh_dir, base),
                 os.path.join(urdf_dir, fname) if not fname.startswith("package://") else None,
                 os.path.join(urdf_dir, "..", "meshes", base), os.path.join(urdf_dir, "meshes", base)]:
        if cand and os.path.isfile(cand):
            return cand
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("urdf")
    ap.add_argument("--meshes", default=None, help="папка с STL (если не находится автоматически)")
    args = ap.parse_args()
    urdf_dir = os.path.dirname(os.path.abspath(args.urdf))
    root = ET.parse(args.urdf).getroot()

    links = {l.get("name"): l for l in root.findall("link")}
    joints = root.findall("joint")
    children = {j.find("child").get("link") for j in joints}
    root_link = [n for n in links if n not in children][0]

    # прямая кинематика в нулевой позе
    T = {root_link: (np.zeros(3), np.eye(3))}
    jinfo = []
    pending = list(joints)
    while pending:
        for j in list(pending):
            p, c = j.find("parent").get("link"), j.find("child").get("link")
            if p in T:
                pp, pR = T[p]
                xyz, R = parse_origin(j)
                T[c] = (pp + pR @ xyz, pR @ R)
                ax = j.find("axis")
                axis = np.array([float(v) for v in (ax.get("xyz") if ax is not None else "1 0 0").split()])
                jinfo.append((j, T[c][0], pR @ R @ axis))
                pending.remove(j)

    print(f"\nКорневое звено: {root_link}\n")
    print("=== ЗВЕНЬЯ (нулевая поза, в системе корня) ===")
    total = 0.0
    bbox = {}
    for name, l in links.items():
        m_el = l.find("inertial/mass")
        m = float(m_el.get("value")) if m_el is not None else 0.0
        total += m
        info = ""
        mesh = l.find("visual/geometry/mesh") or l.find("collision/geometry/mesh")
        if mesh is not None:
            path = resolve_mesh(mesh.get("filename"), urdf_dir, args.meshes)
            if path:
                scale = np.array([float(v) for v in mesh.get("scale", "1 1 1").split()])
                vis = l.find("visual") if l.find("visual/geometry/mesh") is not None else l.find("collision")
                vxyz, vR = parse_origin(vis)
                lp, lR = T[name]
                pts = (lR @ (vR @ (load_stl(path) * scale).T + vxyz[:, None])).T + lp
                lo, hi = pts.min(0), pts.max(0)
                bbox[name] = (lo, hi)
                info = f"габариты X[{lo[0]:+.3f},{hi[0]:+.3f}] Y[{lo[1]:+.3f},{hi[1]:+.3f}] Z[{lo[2]:+.3f},{hi[2]:+.3f}]  размер {np.round(hi - lo, 3)}"
            else:
                info = f"(меш {mesh.get('filename')} не найден, укажи --meshes)"
        print(f"  {name:20s} масса {m:7.2f} кг  {info}")
    print(f"  ИТОГО МАССА: {total:.2f} кг")
    if total > 40:
        print("  ⚠ Подозрительно тяжело: CAD мог посчитать детали сплошными (сталь). Задай REAL_MASS.")

    print("\n=== СУСТАВЫ ===")
    for j, pos, axis in jinfo:
        lim = j.find("limit")
        lim_s = f"[{lim.get('lower')}, {lim.get('upper')}]" if lim is not None and lim.get("lower") else "нет пределов"
        ax_name = ["X", "Y", "Z"][int(np.argmax(np.abs(axis)))]
        sign = "+" if axis[np.argmax(np.abs(axis))] > 0 else "-"
        print(f"  {j.get('name'):22s} {j.get('type'):10s} {j.find('parent').get('link')} -> {j.find('child').get('link')}")
        print(f"  {'':22s} ось {sign}{ax_name} {np.round(axis, 3)}  позиция {np.round(pos, 3)}  пределы {lim_s}")

    print("\n=== ПОХОЖЕ НА КОЛЁСА (continuous + меш-цилиндр) ===")
    for j, pos, axis in jinfo:
        c = j.find("child").get("link")
        if j.get("type") == "continuous" and c in bbox:
            size = bbox[c][1] - bbox[c][0]
            k = int(np.argmax(np.abs(axis)))
            other = [size[i] for i in range(3) if i != k]
            if abs(other[0] - other[1]) < 0.15 * max(other) and size[k] < min(other):
                center = (bbox[c][0] + bbox[c][1]) / 2
                print(f"  {j.get('name')}: радиус ≈ {max(other) / 2:.4f} м, толщина {size[k]:.3f} м, "
                      f"центр в системе звена ≈ {np.round(T[c][1].T @ (center - T[c][0]), 3)}")
                fwd = ["X", "Y", "Z"][[i for i in range(3) if i != k and i != 2][0]] if k != 2 else "?"
                print(f"  {'':22s} колесо крутится вокруг {['X', 'Y', 'Z'][k]} -> робот едет вдоль {fwd}"
                      f"{'  (Isaac ждёт вперёд = +X: нужен FORWARD_YAW)' if fwd == 'Y' else ''}")
    print()


if __name__ == "__main__":
    main()
