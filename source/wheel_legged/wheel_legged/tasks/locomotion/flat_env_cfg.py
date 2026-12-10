"""Среда обучения: езда и баланс по ровному полу с командой скорости (vx, wz).

Это "Manager-Based" среда Isaac Lab. Вместо одного большого класса с методом step()
ты описываешь среду набором конфигов, а менеджеры Isaac Lab сами их исполняют:

    Scene        -> ЧТО есть в мире (пол, робот, датчики, свет)
    Commands     -> ЧТО робот должен делать (случайная целевая скорость)
    Actions      -> КАК нейросеть управляет моторами
    Observations -> ЧТО нейросеть видит
    Rewards      -> ЗА ЧТО хвалим / штрафуем
    Terminations -> КОГДА эпизод заканчивается (упал / время вышло)
    Events       -> рандомизация (трение, масса, толчки) — для переноса на реального робота

Цикл одного шага RL (50 Гц):
    obs -> policy(нейросеть) -> action -> 4 шага физики по 5 мс (decimation=4) -> reward, done -> obs ...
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

LEGS = SceneEntityCfg("robot", joint_names=LEG_JOINTS)
WHEELS = SceneEntityCfg("robot", joint_names=WHEEL_JOINTS)


##
# Scene — что находится в мире. Сцена клонируется num_envs раз (4096 роботов параллельно на GPU).
##
@configclass
class WheelLeggedSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
    )
    # {ENV_REGEX_NS} -> /World/envs/env_0, env_1, ...
    robot: ArticulationCfg = WHEEL_LEGGED_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    # датчик контакта на всех звеньях: нужен, чтобы понять "корпус коснулся земли = упал"
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    # карта высот: на ровном полу не нужна, включается в rough_env_cfg
    height_scanner: RayCasterCfg | None = None
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(intensity=750.0, color=(0.9, 0.9, 0.9)),
    )


##
# Commands — "задание" для робота. Каждые 10 с выбирается случайная скорость.
##
@configclass
class CommandsCfg:
    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.1,  # 10% роботов учатся просто стоять на месте
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=True,  # зелёная/синяя стрелки над роботом в GUI: цель / факт
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0),  # м/с вперёд/назад
            lin_vel_y=(0.0, 0.0),  # вбок колёсный робот ехать не может
            ang_vel_z=(-1.5, 1.5),  # рад/с поворот
        ),
    )


##
# Actions — выход нейросети (6 чисел) превращается в команды моторам.
##
@configclass
class ActionsCfg:
    # ноги: целевой угол = поза стойки + 0.5 * action  (дальше PD-регулятор мотора)
    legs = mdp.JointPositionActionCfg(asset_name="robot", joint_names=LEG_JOINTS, scale=0.5, use_default_offset=True)
    # колёса: целевая скорость = 10 рад/с * action
    wheels = mdp.JointVelocityActionCfg(asset_name="robot", joint_names=WHEEL_JOINTS, scale=10.0)


##
# Observations — что видит нейросеть.
##
@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Актор: только то, что можно измерить на реальном роботе (IMU + энкодеры)."""

        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))  # гироскоп
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))  # наклон
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        # углы ног относительно стойки (угол колеса бессмысленен — оно крутится бесконечно, его не даём)
        leg_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": LEGS}, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))  # скорости всех 6 суставов
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True  # добавлять шум (как у реальных датчиков)
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Критик (нужен только при обучении): видит всё без шума + привилегированные данные."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        leg_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": LEGS})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)
        base_height = ObsTerm(func=mdp.base_pos_z)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


##
# Events — рандомизация. startup: один раз при запуске; reset: при каждом сбросе; interval: периодически.
##
@configclass
class EventCfg:
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.5, 1.2),
            "dynamic_friction_range": (0.4, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-1.0, 2.0),  # кг (груз сверху / ошибка оценки массы)
            "operation": "add",
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "com_range": {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (-0.02, 0.02)},
        },
    )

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
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-0.1, 0.1), "velocity_range": (0.0, 0.0)},
    )

    # толчки: раз в 8-12 с роботу резко меняют скорость -> учится ловить равновесие
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(8.0, 12.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.3, 0.3)}},
    )


##
# Rewards — итоговая награда = сумма(weight * func(...)) * dt.  weight > 0: поощрение, < 0: штраф.
##
@configclass
class RewardsCfg:
    # -- задача: ехать с заданной скоростью
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=2.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    # -- баланс и поза
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-5.0)  # корпус горизонтально
    base_height_l2 = RewTerm(func=mdp.base_height_l2, weight=-30.0, params={"target_height": STAND_HEIGHT})
    leg_symmetry = RewTerm(
        func=mdp.leg_symmetry_l2,
        weight=-1.0,
        params={
            "left_cfg": SceneEntityCfg("robot", joint_names=["left_hip_joint", "left_knee_joint"]),
            "right_cfg": SceneEntityCfg("robot", joint_names=["right_hip_joint", "right_knee_joint"]),
        },
    )
    leg_deviation = RewTerm(func=mdp.joint_deviation_l1, weight=-0.1, params={"asset_cfg": LEGS})
    stand_still = RewTerm(
        func=mdp.stand_still_lin_vel_l2, weight=-1.0, params={"command_name": "base_velocity"}
    )
    # -- плавность (без этого движение дёрганое и плохо переносится на железо)
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    leg_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-4, params={"asset_cfg": LEGS})
    leg_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7, params={"asset_cfg": LEGS})
    wheel_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-1.0e-7, params={"asset_cfg": WHEELS})
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    leg_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-2.0, params={"asset_cfg": LEGS})
    # -- безопасность
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_(thigh|shank)"), "threshold": 1.0},
    )
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)


##
# Terminations — когда эпизод обрывается и робот сбрасывается.
##
@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)  # 20 с прошло (не "провал")
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 1.0},
    )
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.0})  # наклон > 57°


##
# Curriculum — постепенное усложнение. На ровном полу пусто, в rough_env_cfg — уровни местности.
##
@configclass
class CurriculumCfg:
    pass


##
# Всё вместе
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
        self.decimation = 4  # политика 50 Гц
        self.episode_length_s = 20.0
        self.sim.dt = 0.005  # физика 200 Гц
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.scene.contact_forces.update_period = self.sim.dt
        self.viewer.eye = (3.0, 3.0, 2.0)
        self.viewer.lookat = (0.0, 0.0, 0.4)


@configclass
class WheelLeggedFlatEnvCfg_PLAY(WheelLeggedFlatEnvCfg):
    """Для просмотра обученной политики: мало роботов, без шума и толчков."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 2.5
        self.episode_length_s = 40.0
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.base_com = None
        self.events.add_base_mass = None
