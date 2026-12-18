"""Описание робота для Isaac Lab: из какого файла он создаётся, в какой позе появляется и какие у него моторы.

Это единственное место, где Isaac Lab узнаёт про физического робота. Среда (flat_env_cfg.py)
только ссылается на WHEEL_LEGGED_CFG.

ArticulationCfg состоит из трёх частей:
    spawn       из какого файла создать робота. Здесь это URDF: при первом запуске Isaac Lab
                конвертирует его в USD и кэширует, при изменении URDF конвертирует заново.
    init_state  где и в какой позе робот появляется после сброса эпизода.
    actuators   модель моторов: PD-регулятор и пределы момента и скорости.

Робот: корпус + две ноги. В каждой ноге 3 сустава:
    hip   (бедро)   мотор, управляется по углу
    knee  (колено)  мотор, управляется по углу
    wheel (колесо)  мотор-колесо, управляется по скорости

Параметры, которые нужно сверить с реальным роботом:
    LEG_* / WHEEL_* ниже       пиковый момент и максимальная скорость моторов (из даташита).
    массы звеньев              задаются в scripts/tools/make_isaac_urdf.py (словарь REAL_MASS).
                               Fusion 360 посчитал детали сплошной сталью и выдал 96 кг,
                               сейчас стоит оценка 14.6 кг.

Как подобраны моторы ног. В стойке на одну ногу приходится половина веса: 14.6 * 9.81 / 2 = 72 Н.
Плечо силы относительно колена около 0.2 м, значит статический момент около 15 Нм.
Берём мотор с пиком 24 Нм (класс Unitree GO-M8010-6 / CubeMars AK70-10), чтобы был запас на динамику.
"""

import math
import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

# source/wheel_legged/wheel_legged/assets/urdf/wheel_legged.urdf
# Файл генерируется скриптом scripts/tools/make_isaac_urdf.py, руками его не правят.
ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")
URDF_PATH = os.path.join(ASSETS_DIR, "urdf", "wheel_legged.urdf")

# ---------------- моторы ----------------
# Ноги: позиционный PD-регулятор, который PhysX считает на каждом шаге физики (200 Гц):
#     tau = Kp * (q_target - q) - Kd * dq,   затем |tau| обрезается до LEG_EFFORT_LIMIT
# q_target приходит от нейросети (см. ActionsCfg в flat_env_cfg.py).
LEG_EFFORT_LIMIT = 24.0  # Нм, пиковый момент
LEG_VELOCITY_LIMIT = 30.0  # рад/с
LEG_STIFFNESS = 80.0  # Kp, Нм/рад. Больше -> нога жёстче держит угол, но сильнее дрожит.
LEG_DAMPING = 2.0  # Kd, Нм*с/рад. Гасит колебания.

# Колёса: регулятор скорости. Жёсткость (Kp) равна нулю, поэтому остаётся только
#     tau = Kd * (w_target - w)
WHEEL_EFFORT_LIMIT = 10.0  # Нм
WHEEL_VELOCITY_LIMIT = 40.0  # рад/с. Линейная скорость: 40 * 0.078 м = 3.1 м/с.
WHEEL_DAMPING = 1.0  # Kd, Нм*с/рад

# ---------------- геометрия ноги ----------------
# Числа взяты из вывода scripts/tools/inspect_urdf.py.
THIGH_LEN = 0.30  # бедро: от оси бедра до оси колена, м
SHANK_LEN = 0.30  # голень: от оси колена до оси колеса, м
WHEEL_RADIUS = 0.078  # м
HIP_HEIGHT_IN_BASE = 0.07  # насколько ось бедра выше начала координат корпуса (низ корпуса), м

# ---------------- поза стойки ----------------
# Хотим, чтобы колесо стояло точно под осью бедра на расстоянии STAND_LEG_LEN.
# Бедро, голень и прямая "бедро-колесо" образуют треугольник со сторонами 0.30, 0.30, 0.45.
# Углы находим по теореме косинусов:
#     _a1 = угол бедра от вертикали, _a2 = угол голени от вертикали (оба 41.4 градуса).
STAND_LEG_LEN = 0.45  # м
_a1 = math.acos((THIGH_LEN**2 + STAND_LEG_LEN**2 - SHANK_LEN**2) / (2 * THIGH_LEN * STAND_LEG_LEN))
_a2 = math.acos((SHANK_LEN**2 + STAND_LEG_LEN**2 - THIGH_LEN**2) / (2 * SHANK_LEN * STAND_LEG_LEN))
# Перевод углов треугольника в углы суставов зависит от нулевой позы в CAD.
# У этого робота при q = 0 нога сложена и лежит горизонтально назад. Ось правой ноги +X,
# у левой -X (зеркально), поэтому у левой ноги те же углы берутся с обратным знаком.
#     right_hip  = 90° - a1             бедро опущено вниз-назад
#     right_knee = -(180° - a1 - a2)    колено согнуто назад
# Для другого робота знаки проверяют глазами: python scripts/tools/check_robot.py --hang
HIP_STAND = math.pi / 2 - _a1  # 0.848 рад
KNEE_STAND = -(math.pi - _a1 - _a2)  # -1.696 рад
# Высота корня (низ корпуса) над землёй в этой позе. Эту же высоту требует награда base_height_l2.
STAND_HEIGHT = STAND_LEG_LEN - HIP_HEIGHT_IN_BASE + WHEEL_RADIUS  # 0.458 м

WHEEL_LEGGED_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=URDF_PATH,
        fix_base=False,  # корпус свободен: робот должен сам держать баланс
        merge_fixed_joints=True,  # base_link приклеен к "base" fixed-суставом и сливается с ним в одно тело
        make_instanceable=True,  # 4096 копий используют одну геометрию в памяти
        activate_contact_sensors=True,  # без этого ContactSensor не увидит касание корпуса с землёй
        collider_type="convex_hull",  # коллизия звена = выпуклая оболочка меша (быстро и стабильно)
        self_collision=False,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            # Усиления в USD обнуляем: настоящие Kp/Kd задаются ниже в actuators.
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,  # если звенья "провалились" друг в друга, расталкивать не быстрее 1 м/с
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, STAND_HEIGHT + 0.02),  # на 2 см выше стойки, чтобы колёса не начали внутри пола
        joint_pos={
            "right_hip_joint": HIP_STAND,
            "right_knee_joint": KNEE_STAND,
            "left_hip_joint": -HIP_STAND,  # левая нога зеркальная -> обратный знак
            "left_knee_joint": -KNEE_STAND,
            ".*_wheel_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    # Мягкие пределы суставов = 95% от пределов в URDF. Их использует штраф joint_pos_limits.
    soft_joint_pos_limit_factor=0.95,
    actuators={
        # ImplicitActuator: PD считает сам PhysX внутри решателя. Это быстро и устойчиво при dt = 5 мс.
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
            stiffness=0.0,  # без жёсткости по углу -> чистый регулятор скорости
            damping=WHEEL_DAMPING,
        ),
    },
)
"""Двуногий колёсный робот (исходник: robot_description/wheel_legged_description)."""

# Регулярные выражения для выбора суставов. Используются в flat_env_cfg.py.
LEG_JOINTS = [".*_hip_joint", ".*_knee_joint"]
WHEEL_JOINTS = [".*_wheel_joint"]
