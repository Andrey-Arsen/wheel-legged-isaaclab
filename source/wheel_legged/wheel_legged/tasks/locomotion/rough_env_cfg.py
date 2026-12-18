"""Среда с неровной местностью: горки, кочки, волны, камни, лестницы.

Класс наследуется от WheelLeggedFlatEnvCfg: действия, наблюдения актора, награды и рандомизация
те же самые. Меняются четыре вещи:
  1. Пол заменяется генератором местности: сетка 10 x 20 участков по 8 x 8 м.
  2. Появляется curriculum: строка сетки = уровень сложности (0 почти ровно, 9 максимально),
     столбец = тип местности. Справился - переводят на уровень сложнее, не справился - на проще.
  3. Появляется датчик высоты (height scanner): сетка лучей сверху вниз вокруг робота,
     187 точек (17 x 11) с высотой земли.
  4. Команда становится направлением (heading), а не скоростью поворота (объяснение ниже).

Робот "слепой" или "зрячий" (POLICY_SEES_TERRAIN):
  False  актор не видит карту высот, только IMU и энкодеры. Такую политику проще перенести
         на реального робота, но ступеньки она находит колесом, а не видит заранее.
         Вход актора остаётся 25 чисел, поэтому можно начать с модели, обученной на Flat (--init_from).
  True   актор видит карту высот 1.6 x 1.0 м (25 + 187 = 212 чисел). Лестницы получаются лучше,
         но на реальном роботе нужна камера глубины или лидар. Учить придётся с нуля.
  Критик видит карту высот всегда: он нужен только при обучении.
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

# Генератор местности. Размеры подобраны под этого робота: радиус колеса 7.8 см, нога до 0.6 м.
# Диапазон (a, b) у каждого типа: на уровне 0 берётся a, на уровне 9 берётся b, между ними линейно.
# proportion - доля столбцов сетки, отданная этому типу (в сумме 1.0).
WHEEL_LEGGED_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),  # один участок, м
    border_width=20.0,  # ровная полоса вокруг всей карты, чтобы робот не упал с края
    num_rows=10,  # уровни сложности
    num_cols=20,  # участки по типам
    horizontal_scale=0.1,  # шаг сетки высот, м
    vertical_scale=0.005,  # шаг по высоте, м
    slope_threshold=0.75,  # склоны круче этого превращаются в вертикальные стенки
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.1),
        # ровные уклоны (пирамида вверх и вниз), до 0.35 = 19°
        "slope_up": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.15, slope_range=(0.0, 0.35), platform_width=2.0, border_width=0.25
        ),
        "slope_down": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.15, slope_range=(0.0, 0.35), platform_width=2.0, border_width=0.25
        ),
        # случайные кочки высотой 1-6 см, как грунт или трава
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.15, noise_range=(0.01, 0.06), noise_step=0.01, border_width=0.25
        ),
        # волны амплитудой до 12 см
        "waves": terrain_gen.HfWaveTerrainCfg(
            proportion=0.1, amplitude_range=(0.0, 0.12), num_waves=4, border_width=0.25
        ),
        # "камни": сетка блоков 45 x 45 см случайной высоты до 8 см
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.1, grid_width=0.45, grid_height_range=(0.01, 0.08), platform_width=2.0
        ),
        # лестницы вверх и вниз, ступенька от 2 до 12 см, глубина ступени 40 см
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
        super().__post_init__()  # сначала всё как в Flat, дальше только отличия

        # ---- 1. местность
        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="generator",
            terrain_generator=WHEEL_LEGGED_TERRAINS_CFG,
            max_init_terrain_level=3,  # в начале обучения роботы раскиданы по лёгким уровням 0..3
            collision_group=-1,
            physics_material=self.scene.terrain.physics_material,
            debug_vis=False,
        )
        self.sim.physics_material = self.scene.terrain.physics_material

        # ---- 3. карта высот: лучи сверху вниз в сетке 1.6 x 1.0 м с шагом 10 см вокруг робота.
        # Лучи стартуют на 20 м выше корпуса и поворачиваются только по курсу (yaw),
        # чтобы наклон корпуса не искажал карту.
        self.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
        )
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt  # обновлять раз в шаг сети

        # height_scan = высота корпуса над каждой точкой - 0.5 м, обрезанная до [-1, 1].
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 1.0),
        )
        self.observations.critic.height_scan = height_scan  # критик: 29 + 187 = 216 чисел
        if POLICY_SEES_TERRAIN:
            self.observations.policy.height_scan = height_scan.replace(noise=Unoise(n_min=-0.05, n_max=0.05))

        # ---- 2. curriculum по местности (функция из примера с четвероногими роботами Isaac Lab).
        # В конце эпизода: проехал больше половины участка (4 м) -> уровень сложнее;
        # проехал меньше половины того, что требовала команда -> уровень проще.
        # В tensorboard: Curriculum/terrain_levels.
        self.curriculum.terrain_levels = CurrTerm(func=loco_mdp.terrain_levels_vel)

        # ---- 4. команда-направление.
        # Со случайной скоростью поворота wz робот ездит по кругу и почти никогда не уезжает на 4 м от старта,
        # поэтому curriculum не повышает уровень. С heading робот получает случайное направление,
        # разворачивается к нему и едет прямо. wz считается из ошибки направления: wz = 0.5 * ошибка.
        self.commands.base_velocity.heading_command = True
        self.commands.base_velocity.rel_heading_envs = 1.0
        self.commands.base_velocity.heading_control_stiffness = 0.5
        self.commands.base_velocity.ranges.heading = (-math.pi, math.pi)

        # ---- поправки наград для неровной местности
        # Высота считается от земли под роботом (по карте высот), а не от z = 0.
        # Своя safe-версия: луч, ни во что не попавший, даёт inf, а стандартная функция превращает его в NaN.
        self.rewards.base_height_l2.func = mdp.base_height_l2_safe
        self.rewards.base_height_l2.params["sensor_cfg"] = SceneEntityCfg("height_scanner")
        self.rewards.base_height_l2.weight = -10.0
        # Корпус держим горизонтально и на горке. Ноги при этом могут стоять по-разному
        # (на боковом склоне одна нога короче), поэтому штраф за асимметрию слабее, чем на Flat.
        self.rewards.flat_orientation_l2.weight = -5.0
        self.rewards.ang_vel_xy_l2.weight = -0.1  # меньше раскачивания корпуса
        self.rewards.leg_symmetry.weight = -0.3
        self.rewards.leg_deviation.weight = -0.05
        self.rewards.lin_vel_z_l2.weight = -0.5  # на ступеньках вертикальная скорость неизбежна

        self.scene.num_envs = 4096
        self.viewer.eye = (6.0, 6.0, 4.0)


@configclass
class WheelLeggedRoughEnvCfg_PLAY(WheelLeggedRoughEnvCfg):
    """Версия для просмотра: 50 роботов на маленькой карте 5 x 8, все уровни сложности сразу."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.terrain.terrain_generator.num_rows = 5
        self.scene.terrain.terrain_generator.num_cols = 8
        self.scene.terrain.max_init_terrain_level = None  # роботы на всех уровнях, а не только на 0..3
        self.curriculum.terrain_levels = None
        self.episode_length_s = 40.0
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.base_com = None
        self.events.add_base_mass = None
