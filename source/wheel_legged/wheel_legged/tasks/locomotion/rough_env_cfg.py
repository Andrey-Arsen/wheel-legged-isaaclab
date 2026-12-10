"""Среда с неровной местностью: уклоны, кочки, ступеньки, камни/ящики, волны.

Наследуется от flat_env_cfg: всё (действия, награды, рандомизация) то же самое, меняется только:
  1. пол -> генератор местности (сетка 10 x 20 участков, каждый 8 x 8 м);
  2. curriculum: строки = сложность (0 — почти ровно, 9 — максимально), столбцы = тип местности.
     Робот проехал далеко -> переводят на участок сложнее; не справился -> на проще;
  3. датчик высоты (height scanner): сетка лучей вниз вокруг робота = "карта высот".

Слепой или зрячий робот?
  POLICY_SEES_TERRAIN = False -> актор НЕ видит карту высот (только IMU + энкодеры).
     Такую политику проще перенести на реального робота (не нужна камера/лидар),
     но ступеньки он будет "нащупывать", а не видеть заранее.
  POLICY_SEES_TERRAIN = True  -> актор видит карту высот 1.6 x 1.0 м. Лучше на ступеньках,
     но на реальном роботе тогда нужна карта высот с камеры глубины / лидара.
  Критик видит карту высот всегда (он нужен только при обучении).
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

# Размеры подобраны под твоего робота: радиус колеса 7.8 см, длина ноги до 0.6 м.
# Диапазоны "(легко, трудно)": на уровне 0 берётся первое число, на уровне 9 второе.
WHEEL_LEGGED_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,  # уровни сложности
    num_cols=20,  # участки по типам (пропорции ниже)
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.1),
        # ровные уклоны (горки) вверх и вниз: до 0.35 = ~19°
        "slope_up": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.15, slope_range=(0.0, 0.35), platform_width=2.0, border_width=0.25
        ),
        "slope_down": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.15, slope_range=(0.0, 0.35), platform_width=2.0, border_width=0.25
        ),
        # случайные кочки (как грунт/трава)
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.15, noise_range=(0.01, 0.06), noise_step=0.01, border_width=0.25
        ),
        # волны
        "waves": terrain_gen.HfWaveTerrainCfg(
            proportion=0.1, amplitude_range=(0.0, 0.12), num_waves=4, border_width=0.25
        ),
        # "камни/ящики": сетка блоков случайной высоты
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.1, grid_width=0.45, grid_height_range=(0.01, 0.08), platform_width=2.0
        ),
        # лестница вверх и вниз (пирамида): ступенька до 12 см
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
        super().__post_init__()

        # ---- 1. местность
        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="generator",
            terrain_generator=WHEEL_LEGGED_TERRAINS_CFG,
            max_init_terrain_level=3,  # стартуем на лёгких уровнях 0..3
            collision_group=-1,
            physics_material=self.scene.terrain.physics_material,
            debug_vis=False,
        )
        self.sim.physics_material = self.scene.terrain.physics_material

        # ---- 3. карта высот: лучи сверху вниз в сетке 1.6 x 1.0 м (шаг 10 см) вокруг робота
        self.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
        )
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 1.0),
        )
        self.observations.critic.height_scan = height_scan
        if POLICY_SEES_TERRAIN:
            self.observations.policy.height_scan = height_scan.replace(noise=Unoise(n_min=-0.05, n_max=0.05))

        # ---- 2. curriculum по местности
        # Правило: проехал за эпизод > 4 м (половина участка) -> уровень сложнее;
        #          проехал < половины того, что требовала команда -> уровень проще.
        self.curriculum.terrain_levels = CurrTerm(func=loco_mdp.terrain_levels_vel)
        # ВАЖНО для curriculum: команда = случайное НАПРАВЛЕНИЕ (heading), а не случайная скорость поворота.
        # Со случайной wz робот ездит по кругу, никогда не уезжает на 4 м и curriculum "застревает" на уровне 0.
        # С heading робот разворачивается к цели и едет прямо (wz считается из ошибки направления).
        self.commands.base_velocity.heading_command = True
        self.commands.base_velocity.rel_heading_envs = 1.0
        self.commands.base_velocity.heading_control_stiffness = 0.5
        self.commands.base_velocity.ranges.heading = (-math.pi, math.pi)

        # ---- поправки наград для неровной местности
        # высота считается ОТНОСИТЕЛЬНО земли под роботом (по карте высот), а не от z=0
        # (safe-версия: лучи сканера, ни во что не попавшие, дают inf -> NaN в обучении)
        self.rewards.base_height_l2.func = mdp.base_height_l2_safe
        self.rewards.base_height_l2.params["sensor_cfg"] = SceneEntityCfg("height_scanner")
        self.rewards.base_height_l2.weight = -10.0
        # корпус ровно (горизонтально) даже на горке/лестнице: бёдра наклоняют корпус относительно ног,
        # разная длина левой/правой ноги компенсирует боковой наклон. Ноги при этом могут быть несимметричны.
        self.rewards.flat_orientation_l2.weight = -5.0
        self.rewards.ang_vel_xy_l2.weight = -0.1  # меньше "качки" корпуса
        self.rewards.leg_symmetry.weight = -0.3
        self.rewards.leg_deviation.weight = -0.05
        self.rewards.lin_vel_z_l2.weight = -0.5  # на ступеньках вертикальная скорость неизбежна

        self.scene.num_envs = 4096
        self.viewer.eye = (6.0, 6.0, 4.0)


@configclass
class WheelLeggedRoughEnvCfg_PLAY(WheelLeggedRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        # поменьше поле, все уровни сложности сразу
        self.scene.terrain.terrain_generator.num_rows = 5
        self.scene.terrain.terrain_generator.num_cols = 8
        self.scene.terrain.max_init_terrain_level = None
        self.curriculum.terrain_levels = None
        self.episode_length_s = 40.0
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.base_com = None
        self.events.add_base_mass = None
