"""Описание робота для Isaac Lab (ArticulationCfg).

Это ЕДИНСТВЕННОЕ место, где Isaac Lab узнаёт про твоего робота:
  * spawn      -> из какого файла его создать (здесь URDF, Isaac сам конвертирует его в USD и кэширует);
  * init_state -> в какой позе и на какой высоте он появляется;
  * actuators  -> какие моторы стоят в суставах (PD-регулятор, пределы момента и скорости).

!!! ПРОВЕРЬ ПОД СВОЕГО РЕАЛЬНОГО РОБОТА (значения сейчас — разумные заглушки):
  - LEG_EFFORT_LIMIT / WHEEL_EFFORT_LIMIT  -> пиковый момент моторов (Нм) из даташита;
  - LEG_VELOCITY_LIMIT / WHEEL_VELOCITY_LIMIT -> макс. скорость моторов (рад/с);
  - массы звеньев: CAD дал 96 кг (Fusion посчитал детали сплошной сталью). Сейчас стоит оценка
    ~15 кг (словарь REAL_MASS в scripts/tools/make_isaac_urdf.py). Взвесишь детали -> впиши туда и перезапусти.

Моторы подобраны под ~15 кг: статический момент в колене в стойке ~ (15*9.81/2)*0.2 м ~ 15 Нм.
  ноги  -> класс Unitree GO-M8010-6 / CubeMars AK70-10: пик ~24 Нм, ~30 рад/с;
  колёса -> мотор-колесо (hub motor) ~10 Нм, ~40 рад/с (3 м/с).
"""

import math
import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")
URDF_PATH = os.path.join(ASSETS_DIR, "urdf", "wheel_legged.urdf")

# ---------------- параметры моторов (ЗАГЛУШКИ, см. выше) ----------------
LEG_EFFORT_LIMIT = 24.0  # Нм (пик)
LEG_VELOCITY_LIMIT = 30.0  # рад/с
LEG_STIFFNESS = 80.0  # Нм/рад  (Kp позиционного регулятора)
LEG_DAMPING = 2.0  # Нм*с/рад (Kd)

WHEEL_EFFORT_LIMIT = 10.0  # Нм
WHEEL_VELOCITY_LIMIT = 40.0  # рад/с  (40 * 0.078 м = 3.1 м/с)
WHEEL_DAMPING = 1.0  # Нм*с/рад — колесо управляется по СКОРОСТИ: tau = Kd * (w_target - w)

# ---------------- геометрия ноги (из inspect_urdf.py) ----------------
THIGH_LEN = 0.30  # бедро: от оси бедра до оси колена, м
SHANK_LEN = 0.30  # голень: от оси колена до оси колеса, м
WHEEL_RADIUS = 0.078  # м
HIP_HEIGHT_IN_BASE = 0.07  # ось бедра выше начала координат корпуса (низ корпуса), м

# ---------------- поза стойки ----------------
STAND_LEG_LEN = 0.45  # желаемое расстояние бедро -> колесо в стойке (колесо ровно под бедром), м
# Треугольник бедро-колено-колесо (теорема косинусов):
#   a1 = угол бедра от вертикали, a2 = угол голени от вертикали
_a1 = math.acos((THIGH_LEN**2 + STAND_LEG_LEN**2 - SHANK_LEN**2) / (2 * THIGH_LEN * STAND_LEG_LEN))
_a2 = math.acos((SHANK_LEN**2 + STAND_LEG_LEN**2 - THIGH_LEN**2) / (2 * SHANK_LEN * STAND_LEG_LEN))
# Перевод в углы суставов зависит от НУЛЕВОЙ позы в CAD. У этого робота q=0 -> нога сложена
# и лежит горизонтально назад, ось правой ноги +X (у левой зеркально -X => знаки наоборот):
#   right_hip = 90° - a1  (бедро вниз-назад),  right_knee = -(180° - a1 - a2)  (колено назад)
# Для СВОЕГО робота проверь знаки глазами: python scripts/tools/check_robot.py --hang
HIP_STAND = math.pi / 2 - _a1  # 0.848 рад
KNEE_STAND = -(math.pi - _a1 - _a2)  # -1.696 рад
# высота корня (низ корпуса) над землёй в этой позе
STAND_HEIGHT = STAND_LEG_LEN - HIP_HEIGHT_IN_BASE + WHEEL_RADIUS  # 0.458 м

WHEEL_LEGGED_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=URDF_PATH,
        fix_base=False,
        merge_fixed_joints=True,  # base_link сольётся с корнем "base"
        make_instanceable=True,
        activate_contact_sensors=True,  # нужно для ContactSensor (касание корпусом земли = падение)
        collider_type="convex_hull",
        self_collision=False,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            # усиления задаются ниже в actuators, а не в USD
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, STAND_HEIGHT + 0.02),
        joint_pos={
            "right_hip_joint": HIP_STAND,
            "right_knee_joint": KNEE_STAND,
            "left_hip_joint": -HIP_STAND,
            "left_knee_joint": -KNEE_STAND,
            ".*_wheel_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_joint", ".*_knee_joint"],
            effort_limit_sim=LEG_EFFORT_LIMIT,
            velocity_limit_sim=LEG_VELOCITY_LIMIT,
            stiffness=LEG_STIFFNESS,
            damping=LEG_DAMPING,
        ),
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=[".*_wheel_joint"],
            effort_limit_sim=WHEEL_EFFORT_LIMIT,
            velocity_limit_sim=WHEEL_VELOCITY_LIMIT,
            stiffness=0.0,  # stiffness=0 -> чистый регулятор скорости
            damping=WHEEL_DAMPING,
        ),
    },
)
"""Двуногий колёсный робот (robot_description/wheel_legged_description)."""

LEG_JOINTS = [".*_hip_joint", ".*_knee_joint"]
WHEEL_JOINTS = [".*_wheel_joint"]
