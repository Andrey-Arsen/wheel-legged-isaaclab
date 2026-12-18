"""Настройки обучения: алгоритм PPO из библиотеки rsl_rl (ETH Zurich, Robotic Systems Lab).

Как идёт одна итерация обучения:
  1. Сбор опыта. Каждый из 4096 роботов делает num_steps_per_env = 24 шага со своей текущей сетью.
     Получается 4096 * 24 = 98 304 переходов (наблюдение, действие, награда).
  2. Обновление сетей. Эти данные делятся на num_mini_batches = 4 части и прогоняются
     num_learning_epochs = 5 раз. Всего 20 шагов градиентного спуска.
  3. Данные выбрасываются (PPO - on-policy алгоритм), начинается следующая итерация.

Две сети:
  актор  (policy)  наблюдения -> действия. Именно он потом управляет роботом.
  критик (value)   наблюдения -> ожидаемая будущая награда. Нужен только при обучении,
                   чтобы понять, какие действия оказались лучше ожидаемого.
"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class WheelLeggedFlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24  # шагов каждого робота до обновления сети (24 шага = 0.48 с)
    max_iterations = 3000  # можно поменять из командной строки: --max_iterations N
    save_interval = 100  # сохранять model_N.pt каждые 100 итераций
    experiment_name = "wheel_legged_flat"  # папка logs/rsl_rl/wheel_legged_flat/<дата-время>/
    # Какая группа наблюдений (из ObservationsCfg) идёт в какую сеть.
    # Актор видит только "policy" (как на реальном роботе), критик видит "critic" (больше данных).
    # Такая схема называется асимметричный actor-critic.
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,  # начальный шум действий: в начале обучения робот пробует разное
        actor_obs_normalization=True,  # нормировать входы (вычесть среднее, поделить на std)
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 128, 64],  # 25 -> 256 -> 128 -> 64 -> 6
        critic_hidden_dims=[512, 256, 128],  # 29 -> 512 -> 256 -> 128 -> 1
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,  # вес ошибки критика в общей функции потерь
        use_clipped_value_loss=True,
        clip_param=0.2,  # за одно обновление вероятность действия меняется не больше чем на ±20%
        entropy_coef=0.005,  # небольшая награда за случайность, чтобы робот не перестал пробовать новое слишком рано
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",  # шаг обучения сам уменьшается или растёт, чтобы KL держался около desired_kl
        gamma=0.99,  # коэффициент дисконтирования: награда через 100 шагов (2 с) весит 0.99^100 = 0.37
        lam=0.95,  # lambda для GAE (оценка преимущества)
        desired_kl=0.01,
        max_grad_norm=1.0,  # ограничение градиента
    )


@configclass
class WheelLeggedRoughPPORunnerCfg(WheelLeggedFlatPPORunnerCfg):
    """Неровная местность: задача сложнее, поэтому больше итераций."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 6000
        self.experiment_name = "wheel_legged_rough"  # папка logs/rsl_rl/wheel_legged_rough/
        # Актор того же размера, что у Flat, поэтому Rough можно начать с обученной Flat-модели (--init_from).
        # Шум действий храним как log(std): std = exp(log_std) всегда больше нуля.
        # С вариантом "scalar" при долгом обучении std уходил ниже нуля и обучение падало с ошибкой
        # "normal expects all elements of std >= 0.0".
        # Старые модели (с "std") загружаются через scripts/rsl_rl/partial_load.py, он переводит std в log_std.
        self.policy.noise_std_type = "log"
