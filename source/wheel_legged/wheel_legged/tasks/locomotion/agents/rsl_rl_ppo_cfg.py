"""Гиперпараметры PPO (библиотека rsl_rl от ETH/RSL — ею же пользуются оба примера)."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class WheelLeggedFlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24  # шагов на каждую из 4096 сред перед одним обновлением -> 98k переходов
    max_iterations = 3000
    save_interval = 100  # чекпоинт model_XXX.pt каждые 100 итераций
    experiment_name = "wheel_legged_flat"  # -> logs/rsl_rl/wheel_legged_flat/<дата-время>/
    # асимметричный actor-critic: актор видит только то, что есть на реальном роботе (группа "policy"),
    # критик ещё и "привилегированную" информацию (группа "critic", напр. точную линейную скорость)
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 128, 64],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class WheelLeggedRoughPPORunnerCfg(WheelLeggedFlatPPORunnerCfg):
    """Неровная местность: задача сложнее -> больше итераций."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 6000
        self.experiment_name = "wheel_legged_rough"  # -> logs/rsl_rl/wheel_legged_rough/
        # актор ТОГО ЖЕ размера, что у Flat -> можно начать Rough с обученной Flat-модели (--init_from)
        # шум политики храним как log(std): std = exp(log_std) всегда > 0.
        # С "scalar" при долгом обучении std уходил ниже нуля -> "normal expects all elements of std >= 0.0".
        # Старые модели (с "std") грузятся через partial_load (конвертация std -> log_std).
        self.policy.noise_std_type = "log"
