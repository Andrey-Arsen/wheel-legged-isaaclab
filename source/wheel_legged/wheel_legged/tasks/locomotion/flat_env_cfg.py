"""Training environment on flat ground: keep balance and drive at the commanded velocity (vx, wz).

This is an Isaac Lab manager-based environment. There is no step() method to write here. The environment is
described by a set of configs, and Isaac Lab "managers" call the right functions at every step:

    Scene         what is in the world: ground, robot, sensors, light
    Commands      what the robot must do: a random target velocity
    Actions       how the 6 numbers from the neural network become motor commands
    Observations  what the neural network gets as input
    Rewards       what the robot is rewarded and penalized for
    Terminations  when an episode ends (fell over or time ran out)
    Events        randomization: friction, mass, pushes
    Curriculum    gradually increasing difficulty (empty here, used in rough_env_cfg.py)

One environment step (50 times per second):
    obs -> neural network -> action -> 4 physics steps of 5 ms (decimation = 4) -> reward, done -> new obs

All mdp.xxx functions come from Isaac Lab (isaaclab.envs.mdp), except three of our own
from mdp/rewards.py: leg_symmetry_l2, stand_still_lin_vel_l2, base_height_l2_safe.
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

# Joint groups. SceneEntityCfg = "which scene object and which of its joints/links".
LEGS = SceneEntityCfg("robot", joint_names=LEG_JOINTS)  # 4 joints: 2 hips + 2 knees
WHEELS = SceneEntityCfg("robot", joint_names=WHEEL_JOINTS)  # 2 wheels


##
# Scene: what is in the world. Everything inside {ENV_REGEX_NS} is copied num_envs times
# (4096 robots on one GPU, each in its own 2.5 x 2.5 m cell).
##
@configclass
class WheelLeggedSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",  # infinite plane; rough_env_cfg.py replaces it with a terrain generator
        collision_group=-1,  # the ground collides with every robot
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",  # resulting friction = ground friction * wheel friction
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
    )
    # {ENV_REGEX_NS} expands to /World/envs/env_0, env_1, ...
    robot: ArticulationCfg = WHEEL_LEGGED_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    # Contact sensor on every link. Needed to detect that the body touched the ground (= fell)
    # and that a thigh or shank touches the ground (undesired_contacts penalty).
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    # Height map: not needed on flat ground, enabled in rough_env_cfg.py.
    height_scanner: RayCasterCfg | None = None
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(intensity=750.0, color=(0.9, 0.9, 0.9)),
    )


##
# Commands: the robot's task. Every 10 s each robot gets a new random velocity.
# The command is part of the observations, so the network learns to follow any command in the range.
# During playback (play_keyboard.py) this command comes from the keyboard.
##
@configclass
class CommandsCfg:
    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.1,  # 10% of robots get a zero command and learn to stand still
        rel_heading_envs=0.0,
        heading_command=False,  # the command is a turn rate wz (Rough switches to a heading)
        debug_vis=True,  # arrows above the robot in the Isaac Sim window: green = command, blue = actual
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0),  # m/s forward/backward
            lin_vel_y=(0.0, 0.0),  # a wheeled robot cannot drive sideways
            ang_vel_z=(-1.5, 1.5),  # rad/s turn
        ),
    )


##
# Actions: the network output, 6 numbers (usually within -1..1). Order: 4 leg joints, then 2 wheels.
##
@configclass
class ActionsCfg:
    # Legs: target angle = standing angle + 0.5 * action. The motor PD controller then holds it.
    # use_default_offset=True means that action = 0 corresponds to the standing pose.
    legs = mdp.JointPositionActionCfg(asset_name="robot", joint_names=LEG_JOINTS, scale=0.5, use_default_offset=True)
    # Wheels: target velocity = 10 * action rad/s (action = 1 -> 10 rad/s = 0.78 m/s).
    wheels = mdp.JointVelocityActionCfg(asset_name="robot", joint_names=WHEEL_JOINTS, scale=10.0)


##
# Observations: what the network sees. Two groups:
#   policy  input of the actor (the network that controls the robot). Only what the real robot has.
#   critic  input of the critic (the network that judges the situation). Needed only during training,
#           so it can get data the real robot does not have.
# The terms are concatenated into one vector in the order they are declared.
##
@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Actor input, 25 numbers. On the real robot they come from the IMU and the motor encoders."""

        # Unoise adds uniform noise, like real sensors have. The network learns not to trust them blindly.
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))  # 3: gyroscope
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))  # 3: tilt
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})  # 3
        # 4: leg angles relative to the standing pose. No wheel angle: the wheel spins endlessly, its angle means nothing.
        leg_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": LEGS}, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))  # 6: velocities of all joints
        actions = ObsTerm(func=mdp.last_action)  # 6: what the network output on the previous step

        def __post_init__(self):
            self.enable_corruption = True  # enable the noise
            self.concatenate_terms = True  # concatenate into one vector

    @configclass
    class CriticCfg(ObsGroup):
        """Critic input, 29 numbers: the same without noise + linear velocity and body height."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)  # 3: not measured directly on the real robot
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
# Events: randomization. Each of the 4096 robots gets slightly different physics, so the network
# does not adapt to a single "perfect" model and transfers better to the real robot.
#   mode="startup"   once at launch
#   mode="reset"     at every robot reset
#   mode="interval"  periodically during an episode
##
@configclass
class EventCfg:
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.5, 1.2),  # from a slippery floor to rubber on asphalt
            "dynamic_friction_range": (0.4, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,  # 64 different materials shared by all robots
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-1.0, 2.0),  # kg added to the body: a payload or an error in the mass estimate
            "operation": "add",
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "com_range": {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (-0.02, 0.02)},  # m, centre of mass offset
        },
    )

    # On reset: a random place in the cell, a random heading and a small initial velocity.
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
    # Joint angles on reset: standing pose ± 0.1 rad.
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-0.1, 0.1), "velocity_range": (0.0, 0.0)},
    )

    # Pushes: every 8-12 s the body velocity is changed abruptly, and the robot learns to recover its balance.
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(8.0, 12.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.3, 0.3)}},
    )


##
# Rewards: the reward for one step = sum over all terms of (weight * func(...) * dt), where dt = 0.02 s.
# weight > 0 is a reward, weight < 0 is a penalty. The functions return a number >= 0 for every robot.
# In tensorboard each term is shown separately: Episode_Reward/<name>.
##
@configclass
class RewardsCfg:
    # ---- the task: drive at the commanded velocity.
    # exp(-error^2 / std^2): 1 when the command is followed exactly, about 0.37 at an error of 0.5 m/s.
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=2.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.5}
    )

    # ---- balance and pose
    # Body tilt: squared horizontal part of the gravity vector in the body frame (0 when the body is level).
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-5.0)
    # (body height - 0.458 m)^2. Without this penalty the robot often crouches: balancing is easier that way.
    base_height_l2 = RewTerm(func=mdp.base_height_l2, weight=-30.0, params={"target_height": STAND_HEIGHT})
    # The left and right legs should be in the same pose (see mdp/rewards.py).
    leg_symmetry = RewTerm(
        func=mdp.leg_symmetry_l2,
        weight=-1.0,
        params={
            "left_cfg": SceneEntityCfg("robot", joint_names=["left_hip_joint", "left_knee_joint"]),
            "right_cfg": SceneEntityCfg("robot", joint_names=["right_hip_joint", "right_knee_joint"]),
        },
    )
    # Sum of |angle - standing angle| over the legs: gently pulls the legs towards the standing pose.
    leg_deviation = RewTerm(func=mdp.joint_deviation_l1, weight=-0.1, params={"asset_cfg": LEGS})
    # With a zero command the robot should not roll away (see mdp/rewards.py).
    stand_still = RewTerm(
        func=mdp.stand_still_lin_vel_l2, weight=-1.0, params={"command_name": "base_velocity"}
    )

    # ---- smoothness. Without these penalties the motion is jerky and transfers poorly to hardware.
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)  # body bouncing
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)  # rocking in roll and pitch
    leg_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-4, params={"asset_cfg": LEGS})  # energy
    leg_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7, params={"asset_cfg": LEGS})  # leg jerks
    wheel_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-1.0e-7, params={"asset_cfg": WHEELS})  # wheel jerks
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)  # (action - previous action)^2
    leg_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-2.0, params={"asset_cfg": LEGS})  # hitting the limits

    # ---- safety
    # A thigh or shank touches the ground with a force above 1 N.
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_(thigh|shank)"), "threshold": 1.0},
    )
    # A large one-time penalty for falling (triggered by any termination except time_out).
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)


##
# Terminations: when an episode ends and the robot is reset to the initial pose.
##
@configclass
class TerminationsCfg:
    # episode_length_s = 20 s has passed. time_out=True: this is not a failure, PPO takes that into account.
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # The body touched the ground = fell.
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 1.0},
    )
    # The body tilted by more than 1 rad (57°): the robot cannot get up from there.
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.0})


##
# Curriculum: gradually increasing difficulty. Not needed on flat ground; rough_env_cfg.py uses terrain levels.
##
@configclass
class CurriculumCfg:
    pass


##
# The whole environment. This class is given in gym.register(...) in __init__.py as env_cfg_entry_point.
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
        self.decimation = 4  # 4 physics steps per network action -> the network runs at 50 Hz
        self.episode_length_s = 20.0  # 20 s = 1000 network steps
        self.sim.dt = 0.005  # physics step 5 ms (200 Hz)
        self.sim.render_interval = self.decimation  # render once per network step, not every physics step
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15  # spare contact buffer for 4096 robots
        self.scene.contact_forces.update_period = self.sim.dt
        self.viewer.eye = (3.0, 3.0, 2.0)  # camera position in the Isaac Sim window
        self.viewer.lookat = (0.0, 0.0, 0.4)


@configclass
class WheelLeggedFlatEnvCfg_PLAY(WheelLeggedFlatEnvCfg):
    """Version for watching a trained model: 16 robots, no sensor noise, no pushes, no mass randomization."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 2.5
        self.episode_length_s = 40.0
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.base_com = None
        self.events.add_base_mass = None
