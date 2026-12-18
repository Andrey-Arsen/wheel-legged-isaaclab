"""Environment with rough terrain: slopes, bumps, waves, stones, stairs.

The class inherits from WheelLeggedFlatEnvCfg: actions, actor observations, rewards and randomization
are the same. Four things change:
  1. The ground is replaced by a terrain generator: a grid of 10 x 20 patches of 8 x 8 m.
  2. A curriculum is added: grid row = difficulty level (0 almost flat, 9 the hardest),
     column = terrain type. Succeed -> move to a harder level; fail -> move to an easier one.
  3. A height scanner is added: a grid of downward rays around the robot,
     187 points (17 x 11) with the ground height.
  4. The command becomes a heading instead of a turn rate (explained below).

"Blind" or "sighted" robot (POLICY_SEES_TERRAIN):
  False  the actor does not see the height map, only the IMU and encoders. Such a policy is easier to
         transfer to the real robot, but it finds steps with the wheel instead of seeing them in advance.
         The actor input stays at 25 numbers, so you can start from a model trained on Flat (--init_from).
  True   the actor sees a 1.6 x 1.0 m height map (25 + 187 = 212 numbers). Stairs work better,
         but the real robot needs a depth camera or a lidar. Training has to start from scratch.
  The critic always sees the height map: it is only needed during training.
"""

import math

import isaaclab.terrains as terrain_gen
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab_tasks.manager_based.locomotion.velocity import mdp as loco_mdp

from . import mdp
from .flat_env_cfg import WheelLeggedFlatEnvCfg

POLICY_SEES_TERRAIN = False

# Terrain generator. Sizes are chosen for this robot: wheel radius 7.8 cm, leg up to 0.6 m.
# Each type has a range (a, b): level 0 uses a, level 9 uses b, linear in between.
# proportion = share of grid columns given to this type (1.0 in total).
WHEEL_LEGGED_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),  # one patch, m
    border_width=20.0,  # flat strip around the whole map so robots do not fall off the edge
    num_rows=10,  # difficulty levels
    num_cols=20,  # patches by type
    horizontal_scale=0.1,  # height grid step, m
    vertical_scale=0.005,  # height step, m
    slope_threshold=0.75,  # slopes steeper than this become vertical walls
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.1),
        # even slopes (pyramid up and down), up to 0.35 = 19°
        "slope_up": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.15, slope_range=(0.0, 0.35), platform_width=2.0, border_width=0.25
        ),
        "slope_down": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.15, slope_range=(0.0, 0.35), platform_width=2.0, border_width=0.25
        ),
        # random bumps 1-6 cm high, like soil or grass
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.15, noise_range=(0.01, 0.06), noise_step=0.01, border_width=0.25
        ),
        # waves with an amplitude up to 12 cm
        "waves": terrain_gen.HfWaveTerrainCfg(
            proportion=0.1, amplitude_range=(0.0, 0.12), num_waves=4, border_width=0.25
        ),
        # "stones": a grid of 45 x 45 cm blocks of random height up to 8 cm
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.1, grid_width=0.45, grid_height_range=(0.01, 0.08), platform_width=2.0
        ),
        # stairs up and down, step height 2 to 12 cm, step depth 40 cm
        "stairs_up": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.125, step_height_range=(0.02, 0.12), step_width=0.4,
            platform_width=3.0, border_width=1.0, holes=False,
        ),
        "stairs_down": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.125, step_height_range=(0.02, 0.12), step_width=0.4,
            platform_width=3.0, border_width=1.0, holes=False,
        ),
    },
)


@configclass
class WheelLeggedRoughEnvCfg(WheelLeggedFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()  # first everything as in Flat, then only the differences

        # ---- 1. terrain
        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="generator",
            terrain_generator=WHEEL_LEGGED_TERRAINS_CFG,
            max_init_terrain_level=3,  # at the start of training robots are spread over the easy levels 0..3
            collision_group=-1,
            physics_material=self.scene.terrain.physics_material,
            debug_vis=False,
        )
        self.sim.physics_material = self.scene.terrain.physics_material

        # ---- 3. height map: downward rays in a 1.6 x 1.0 m grid with a 10 cm step around the robot.
        # The rays start 20 m above the body and rotate only with the heading (yaw),
        # so that body tilt does not distort the map.
        self.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
        )
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt  # update once per network step

        # height_scan = body height above each point - 0.5 m, clipped to [-1, 1].
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 1.0),
        )
        self.observations.critic.height_scan = height_scan  # critic: 29 + 187 = 216 numbers
        if POLICY_SEES_TERRAIN:
            self.observations.policy.height_scan = height_scan.replace(noise=Unoise(n_min=-0.05, n_max=0.05))

        # ---- 2. terrain curriculum (function from the Isaac Lab quadruped example).
        # At the end of an episode: drove more than half a patch (4 m) -> harder level;
        # drove less than half of what the command required -> easier level.
        # In tensorboard: Curriculum/terrain_levels.
        self.curriculum.terrain_levels = CurrTerm(func=loco_mdp.terrain_levels_vel)

        # ---- 4. heading command.
        # With a random turn rate wz the robot drives in circles and almost never gets 4 m away from the start,
        # so the curriculum never raises the level. With a heading the robot gets a random direction,
        # turns towards it and drives straight. wz is computed from the heading error: wz = 0.5 * error.
        self.commands.base_velocity.heading_command = True
        self.commands.base_velocity.rel_heading_envs = 1.0
        self.commands.base_velocity.heading_control_stiffness = 0.5
        self.commands.base_velocity.ranges.heading = (-math.pi, math.pi)

        # ---- reward adjustments for rough terrain
        # Height is measured from the ground under the robot (from the height map), not from z = 0.
        # Our own safe version: a ray that hits nothing gives inf, and the standard function turns it into NaN.
        self.rewards.base_height_l2.func = mdp.base_height_l2_safe
        self.rewards.base_height_l2.params["sensor_cfg"] = SceneEntityCfg("height_scanner")
        self.rewards.base_height_l2.weight = -10.0
        # Keep the body level even on a slope. The legs may differ here
        # (on a side slope one leg is shorter), so the asymmetry penalty is weaker than on Flat.
        self.rewards.flat_orientation_l2.weight = -5.0
        self.rewards.ang_vel_xy_l2.weight = -0.1  # less body rocking
        self.rewards.leg_symmetry.weight = -0.3
        self.rewards.leg_deviation.weight = -0.05
        self.rewards.lin_vel_z_l2.weight = -0.5  # vertical velocity is unavoidable on stairs

        self.scene.num_envs = 4096
        self.viewer.eye = (6.0, 6.0, 4.0)


@configclass
class WheelLeggedRoughEnvCfg_PLAY(WheelLeggedRoughEnvCfg):
    """Playback version: 50 robots on a small 5 x 8 map, all difficulty levels at once."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.terrain.terrain_generator.num_rows = 5
        self.scene.terrain.terrain_generator.num_cols = 8
        self.scene.terrain.max_init_terrain_level = None  # robots on all levels, not only 0..3
        self.curriculum.terrain_levels = None
        self.episode_length_s = 40.0
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.base_com = None
        self.events.add_base_mass = None
