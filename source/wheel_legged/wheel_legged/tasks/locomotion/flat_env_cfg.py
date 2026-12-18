"""Среда обучения на ровном полу: держать баланс и ехать с заданной скоростью (vx, wz).

Это manager-based среда Isaac Lab. Метод step() здесь не пишется. Среда описывается набором
конфигов, а "менеджеры" Isaac Lab сами вызывают нужные функции на каждом шаге:

    Scene         что есть в мире: пол, робот, датчики, свет
    Commands      что роботу нужно делать: случайная целевая скорость
    Actions       как 6 чисел на выходе нейросети превращаются в команды моторам
    Observations  что нейросеть получает на вход
    Rewards       за что робот получает награду и штраф
    Terminations  когда эпизод заканчивается (упал или вышло время)
    Events        рандомизация: трение, масса, толчки
    Curriculum    постепенное усложнение (здесь пусто, используется в rough_env_cfg.py)

Один шаг среды (50 раз в секунду):
    obs -> нейросеть -> action -> 4 шага физики по 5 мс (decimation = 4) -> reward, done -> новый obs

Все функции вида mdp.xxx берутся из Isaac Lab (isaaclab.envs.mdp), кроме трёх своих
из mdp/rewards.py: leg_symmetry_l2, stand_still_lin_vel_l2, base_height_l2_safe.
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from wheel_legged.robots.wheel_legged_robot import LEG_JOINTS, STAND_HEIGHT, WHEEL_JOINTS, WHEEL_LEGGED_CFG

from . import mdp

# Группы суставов. SceneEntityCfg = "какой объект сцены и какие его суставы/звенья".
LEGS = SceneEntityCfg("robot", joint_names=LEG_JOINTS)  # 4 сустава: 2 бедра + 2 колена
WHEELS = SceneEntityCfg("robot", joint_names=WHEEL_JOINTS)  # 2 колеса


##
# Scene: что находится в мире. Всё, что внутри {ENV_REGEX_NS}, копируется num_envs раз
# (4096 роботов на одной видеокарте, каждый в своей клетке 2.5 x 2.5 м).
##
@configclass
class WheelLeggedSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",  # бесконечная плоскость; в rough_env_cfg.py заменяется на генератор местности
        collision_group=-1,  # пол сталкивается со всеми роботами
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",  # итоговое трение = трение пола * трение колеса
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
    )
    # {ENV_REGEX_NS} раскрывается в /World/envs/env_0, env_1, ...
    robot: ArticulationCfg = WHEEL_LEGGED_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    # Датчик контакта на всех звеньях. Нужен, чтобы понять, что корпус коснулся земли (= упал)
    # и что бедро или голень задевает землю (штраф undesired_contacts).
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    # Карта высот: на ровном полу не нужна, включается в rough_env_cfg.py.
    height_scanner: RayCasterCfg | None = None
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(intensity=750.0, color=(0.9, 0.9, 0.9)),
    )


##
# Commands: задание для робота. Раз в 10 с каждому роботу выбирается новая случайная скорость.
# Команда входит в наблюдения, поэтому сеть учится выполнять любую команду из диапазона.
# Во время просмотра (play_keyboard.py) эту команду задают клавишами.
##
@configclass
class CommandsCfg:
    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.1,  # 10% роботов получают нулевую команду и учатся стоять на месте
        rel_heading_envs=0.0,
        heading_command=False,  # команда - скорость поворота wz (в Rough меняется на направление)
        debug_vis=True,  # стрелки над роботом в окне Isaac Sim: зелёная - команда, синяя - факт
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0),  # м/с вперёд/назад
            lin_vel_y=(0.0, 0.0),  # вбок колёсный робот ехать не может
            ang_vel_z=(-1.5, 1.5),  # рад/с поворот
        ),
    )


##
# Actions: выход нейросети - 6 чисел (обычно в пределах -1..1). Порядок: 4 сустава ног, затем 2 колеса.
##
@configclass
class ActionsCfg:
    # Ноги: целевой угол = угол стойки + 0.5 * action. Дальше его держит PD-регулятор мотора.
    # use_default_offset=True означает, что action = 0 соответствует позе стойки.
    legs = mdp.JointPositionActionCfg(asset_name="robot", joint_names=LEG_JOINTS, scale=0.5, use_default_offset=True)
    # Колёса: целевая скорость = 10 * action рад/с (action = 1 -> 10 рад/с = 0.78 м/с).
    wheels = mdp.JointVelocityActionCfg(asset_name="robot", joint_names=WHEEL_JOINTS, scale=10.0)


##
# Observations: что видит нейросеть. Две группы:
#   policy  вход актора (сети, которая управляет роботом). Только то, что есть на реальном роботе.
#   critic  вход критика (сети, которая оценивает ситуацию). Нужен только при обучении,
#           поэтому ему можно дать данные, которых у реального робота нет.
# Слагаемые склеиваются в один вектор в порядке объявления.
##
@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Вход актора, 25 чисел. На реальном роботе их дают IMU и энкодеры моторов."""

        # Unoise добавляет равномерный шум, как у реальных датчиков. Сеть учится не верить им слепо.
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))  # 3: гироскоп
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))  # 3: наклон
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})  # 3
        # 4: углы ног относительно стойки. Угол колеса не даём: колесо крутится бесконечно, его угол ничего не значит.
        leg_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": LEGS}, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))  # 6: скорости всех суставов
        actions = ObsTerm(func=mdp.last_action)  # 6: что сеть выдала на прошлом шаге

        def __post_init__(self):
            self.enable_corruption = True  # включить шум
            self.concatenate_terms = True  # склеить в один вектор

    @configclass
    class CriticCfg(ObsGroup):
        """Вход критика, 29 чисел: всё то же без шума + линейная скорость и высота корпуса."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)  # 3: на реальном роботе напрямую не измеряется
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        leg_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": LEGS})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)
        base_height = ObsTerm(func=mdp.base_pos_z)  # 1

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


##
# Events: рандомизация. Каждый робот из 4096 получает немного другую физику, поэтому сеть
# не подстраивается под одну "идеальную" модель и лучше переносится на реального робота.
#   mode="startup"   один раз при запуске
#   mode="reset"     при каждом сбросе робота
#   mode="interval"  периодически во время эпизода
##
@configclass
class EventCfg:
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.5, 1.2),  # от скользкого пола до резины по асфальту
            "dynamic_friction_range": (0.4, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,  # 64 разных материала на всех роботов
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-1.0, 2.0),  # кг к массе корпуса: груз сверху или ошибка оценки массы
            "operation": "add",
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "com_range": {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (-0.02, 0.02)},  # м, сдвиг центра масс
        },
    )

    # При сбросе: случайное место в клетке, случайный курс и небольшая начальная скорость.
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-math.pi, math.pi)},
            "velocity_range": {
                "x": (-0.3, 0.3), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "roll": (-0.2, 0.2), "pitch": (-0.3, 0.3), "yaw": (-0.3, 0.3),
            },
        },
    )
    # Углы суставов при сбросе: поза стойки ± 0.1 рад.
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-0.1, 0.1), "velocity_range": (0.0, 0.0)},
    )

    # Толчки: раз в 8-12 с роботу резко меняют скорость корпуса, и он учится восстанавливать равновесие.
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(8.0, 12.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.3, 0.3)}},
    )


##
# Rewards: награда за один шаг = сумма по всем слагаемым (weight * func(...) * dt), где dt = 0.02 с.
# weight > 0 - поощрение, weight < 0 - штраф. Функции возвращают число >= 0 для каждого робота.
# В tensorboard каждое слагаемое видно отдельно: Episode_Reward/<имя>.
##
@configclass
class RewardsCfg:
    # ---- задача: ехать с заданной скоростью.
    # exp(-ошибка^2 / std^2): 1 при точном выполнении команды, около 0.37 при ошибке 0.5 м/с.
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=2.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.5}
    )

    # ---- баланс и поза
    # Наклон корпуса: квадрат горизонтальной части вектора гравитации в системе корпуса (0, когда корпус ровный).
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-5.0)
    # (высота корпуса - 0.458 м)^2. Без этого штрафа робот часто приседает: так легче балансировать.
    base_height_l2 = RewTerm(func=mdp.base_height_l2, weight=-30.0, params={"target_height": STAND_HEIGHT})
    # Левая и правая нога должны стоять одинаково (см. mdp/rewards.py).
    leg_symmetry = RewTerm(
        func=mdp.leg_symmetry_l2,
        weight=-1.0,
        params={
            "left_cfg": SceneEntityCfg("robot", joint_names=["left_hip_joint", "left_knee_joint"]),
            "right_cfg": SceneEntityCfg("robot", joint_names=["right_hip_joint", "right_knee_joint"]),
        },
    )
    # Сумма |угол - угол стойки| по ногам: слабо тянет ноги к позе стойки.
    leg_deviation = RewTerm(func=mdp.joint_deviation_l1, weight=-0.1, params={"asset_cfg": LEGS})
    # Когда команда нулевая, робот не должен откатываться (см. mdp/rewards.py).
    stand_still = RewTerm(
        func=mdp.stand_still_lin_vel_l2, weight=-1.0, params={"command_name": "base_velocity"}
    )

    # ---- плавность. Без этих штрафов движение получается дёрганым и плохо переносится на железо.
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)  # подпрыгивание корпуса
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)  # раскачивание по крену и тангажу
    leg_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-4, params={"asset_cfg": LEGS})  # энергия
    leg_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7, params={"asset_cfg": LEGS})  # рывки ног
    wheel_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-1.0e-7, params={"asset_cfg": WHEELS})  # рывки колёс
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)  # (action - прошлый action)^2
    leg_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-2.0, params={"asset_cfg": LEGS})  # упор в пределы

    # ---- безопасность
    # Бедро или голень касается земли с силой больше 1 Н.
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_(thigh|shank)"), "threshold": 1.0},
    )
    # Большой разовый штраф за падение (срабатывает на любой terminations, кроме time_out).
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)


##
# Terminations: когда эпизод заканчивается и робот сбрасывается в начальную позу.
##
@configclass
class TerminationsCfg:
    # Прошло episode_length_s = 20 с. time_out=True: это не провал, PPO учитывает это при оценке.
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # Корпус коснулся земли = упал.
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 1.0},
    )
    # Корпус наклонился больше чем на 1 рад (57°): дальше робот уже не поднимется.
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.0})


##
# Curriculum: постепенное усложнение. На ровном полу не нужно, в rough_env_cfg.py - уровни местности.
##
@configclass
class CurriculumCfg:
    pass


##
# Вся среда целиком. Этот класс указан в gym.register(...) в __init__.py как env_cfg_entry_point.
##
@configclass
class WheelLeggedFlatEnvCfg(ManagerBasedRLEnvCfg):
    scene: WheelLeggedSceneCfg = WheelLeggedSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 4  # 4 шага физики на одно действие сети -> сеть работает с частотой 50 Гц
        self.episode_length_s = 20.0  # 20 с = 1000 шагов сети
        self.sim.dt = 0.005  # шаг физики 5 мс (200 Гц)
        self.sim.render_interval = self.decimation  # картинку обновлять раз в шаг сети, а не каждый шаг физики
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15  # запас буфера контактов для 4096 роботов
        self.scene.contact_forces.update_period = self.sim.dt
        self.viewer.eye = (3.0, 3.0, 2.0)  # где стоит камера в окне Isaac Sim
        self.viewer.lookat = (0.0, 0.0, 0.4)


@configclass
class WheelLeggedFlatEnvCfg_PLAY(WheelLeggedFlatEnvCfg):
    """Версия для просмотра обученной модели: 16 роботов, без шума датчиков, толчков и рандомизации массы."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 2.5
        self.episode_length_s = 40.0
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.base_com = None
        self.events.add_base_mass = None
