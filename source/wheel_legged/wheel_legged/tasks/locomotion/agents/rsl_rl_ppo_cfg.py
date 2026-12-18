"""Training settings: the PPO algorithm from the rsl_rl library (ETH Zurich, Robotic Systems Lab).

How one training iteration works:
  1. Collecting experience. Each of the 4096 robots makes num_steps_per_env = 24 steps with its current network.
     That gives 4096 * 24 = 98,304 transitions (observation, action, reward).
  2. Updating the networks. This data is split into num_mini_batches = 4 parts and passed through
     num_learning_epochs = 5 times. 20 gradient descent steps in total.
  3. The data is thrown away (PPO is an on-policy algorithm) and the next iteration starts.

Two networks:
  actor  (policy)  observations -> actions. This is what later controls the robot.
  critic (value)   observations -> expected future reward. Needed only during training,
                   to tell which actions turned out better than expected.
"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class WheelLeggedFlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24  # steps per robot before a network update (24 steps = 0.48 s)
    max_iterations = 3000  # can be changed from the command line: --max_iterations N
    save_interval = 100  # save model_N.pt every 100 iterations
    experiment_name = "wheel_legged_flat"  # folder logs/rsl_rl/wheel_legged_flat/<date-time>/
    # Which observation group (from ObservationsCfg) goes into which network.
    # The actor sees only "policy" (as on the real robot), the critic sees "critic" (more data).
    # This scheme is called asymmetric actor-critic.
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,  # initial action noise: early in training the robot tries different things
        actor_obs_normalization=True,  # normalize inputs (subtract the mean, divide by std)
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 128, 64],  # 25 -> 256 -> 128 -> 64 -> 6
        critic_hidden_dims=[512, 256, 128],  # 29 -> 512 -> 256 -> 128 -> 1
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,  # weight of the critic error in the total loss
        use_clipped_value_loss=True,
        clip_param=0.2,  # in one update an action probability changes by at most ±20%
        entropy_coef=0.005,  # a small reward for randomness so the robot does not stop exploring too early
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",  # the learning rate goes down or up by itself to keep KL near desired_kl
        gamma=0.99,  # discount factor: a reward 100 steps (2 s) ahead weighs 0.99^100 = 0.37
        lam=0.95,  # lambda for GAE (advantage estimation)
        desired_kl=0.01,
        max_grad_norm=1.0,  # gradient clipping
    )


@configclass
class WheelLeggedRoughPPORunnerCfg(WheelLeggedFlatPPORunnerCfg):
    """Rough terrain: a harder task, so more iterations."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 6000
        self.experiment_name = "wheel_legged_rough"  # folder logs/rsl_rl/wheel_legged_rough/
        # The actor has the same size as in Flat, so Rough can start from a trained Flat model (--init_from).
        # The action noise is stored as log(std): std = exp(log_std) is always positive.
        # With the "scalar" option std went below zero during long training and training crashed with
        # "normal expects all elements of std >= 0.0".
        # Old models (with "std") are loaded via scripts/rsl_rl/partial_load.py, which converts std to log_std.
        self.policy.noise_std_type = "log"
