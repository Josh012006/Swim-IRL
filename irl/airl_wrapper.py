'''AIRL (Fu, Luo & Levine, 2018) via the `imitation` library -- unlike
GCL, the adversarial training loop itself is NOT hand-implemented here;
imitation's maintained AIRL trainer handles it (verified against
imitation==1.0.1). Our job is the adapter work: converting our own
demonstration format into imitation's TrajectoryWithRew, wrapping
NanoGoal-RL's Dict observation space into a Box(15,) representation, and
making sure the generator's rollouts respect seed_mode the same way
GCL's do.

IMPORTANT: this deliberately does NOT use gymnasium's built-in
FlattenObservation wrapper. Verified: it flattens Dict spaces
ALPHABETICALLY by key (agent, delta_goal, lidar, mvt) -- a different
order than sim.nanogoal_adapter.flatten_observation's (agent, mvt,
delta_goal, lidar), which GCL's reward network was built around. Using
the built-in wrapper here would silently make AIRL's state representation
inconsistent with GCL's, even though both would nominally be "the same
15-dim vector" -- breaking any later Phase 3 comparison. FlattenedNanoGoalEnv
below reuses our own flatten_observation instead.

SEED_MODE: unlike GCL (where WE own the rollout-collection loop and
explicitly draw seeds respecting seed_mode), AIRL's generator rollouts are
collected internally by imitation/SB3, on a schedule we don't control
call-by-call. sim.nanogoal_adapter.SeedModeEnv fixes this the same way as
for GCL, at the env level: every reset() -- no matter which internal code
path triggers it -- draws its own seed from seed_mode's pool, ignoring
whatever seed (if any) the caller passed in.

State-only reward (use_action=False): AIRL's strongest disentanglement
guarantee (dynamics-invariance) applies specifically to state-only reward
under deterministic dynamics -- consistent with GCL's own state-only
design. Same known simplification re: NanoGoal-RL's actual action-dependent
effort term applies here too (see README Limitations) -- not just to GCL.

PARALLELISM: unlike GCL, no manual weight-sync is needed here -- imitation
owns the entire training loop (reward net + generator policy updates)
within ONE process, so a SubprocVecEnv passed as `venv` works with
ordinary SB3 semantics, no extra plumbing required on our side.
'''
import json
import os

import numpy as np
import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from imitation.algorithms.adversarial.airl import AIRL
from imitation.rewards.reward_nets import BasicShapedRewardNet, RewardNet
from imitation.data.types import TrajectoryWithRew
from imitation.util import logger as imit_logger

from sim.nanogoal_adapter import create_env, flatten_observation, load_test_seeds, SeedModeEnv


class FlattenedNanoGoalEnv(gym.ObservationWrapper):
    """Wraps NanoGoal-RL's Dict observation into the same flat Box(15,)
    representation used throughout Phase 0b -- see module docstring for
    why this can't be gymnasium's built-in FlattenObservation.
    """
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(15,), dtype=np.float32
        )

    def observation(self, observation):
        return flatten_observation(observation)


def _to_imitation_trajectory(traj: dict) -> TrajectoryWithRew:
    """Converts one of our own rollout()-format dicts into imitation's
    own trajectory type. terminal=True always: demonstrations passed to
    train_airl are pre-filtered to is_success=True by
    data.simulate_nanogoal, and NanoGoal-RL's success is a genuine
    terminated=True (goal reached), not a time truncation."""
    return TrajectoryWithRew(
        obs=traj["observations"],
        acts=traj["actions"],
        infos=None,
        terminal=True,
        rews=traj["rewards"].astype(np.float32),
    )


def _make_env(nanogoal_path, test_seeds, seed_mode, worker_idx, seed):
    def _init():
        base_env = create_env(nanogoal_path)
        flat_env = FlattenedNanoGoalEnv(base_env)
        seeded = SeedModeEnv(
            flat_env, test_seeds, seed_mode,
            rng=np.random.default_rng(seed + 1000 * worker_idx),
        )
        return Monitor(seeded)
    return _init


def _save_checkpoint(checkpoint_dir: str, reward_net, gen_algo, timesteps_done):
    # Numbered by timesteps_done (AIRL's natural unit -- it has no
    # discrete "iterations" the way GCL does), NOT overwritten in place
    # -- mirrors irl/gcl.py's own numbered-checkpoint fix, for the same
    # reason: the previous fixed-filename version made a run's full
    # checkpoint history disappear the moment a NEWER checkpoint was
    # saved, leaving only the single latest snapshot ever available --
    # no way to pick an earlier one if training degraded later (see
    # experiments/finalize_gcl_checkpoint.py's own motivation).
    os.makedirs(checkpoint_dir, exist_ok=True)
    suffix = f"ts{timesteps_done}"
    torch.save(reward_net.state_dict(), os.path.join(checkpoint_dir, f"reward_net_{suffix}.pt"))
    gen_algo.save(os.path.join(checkpoint_dir, f"gen_algo_{suffix}"))
    with open(os.path.join(checkpoint_dir, f"state_{suffix}.json"), "w") as f:
        json.dump({"timesteps_done": timesteps_done}, f)
    print(f"[checkpoint] saved at {timesteps_done} timesteps -> {checkpoint_dir}")


def _find_latest_checkpoint_timesteps(checkpoint_dir: str) -> int | None:
    """Scans checkpoint_dir for state_ts*.json files and returns the
    highest timesteps_done found, or None if there are none (e.g. a
    fresh checkpoint_dir, or one written by the old overwrite-in-place
    format -- that older format is NOT auto-detected here, so a
    checkpoint_dir carried over from before this change starts a fresh
    run rather than silently resuming from a differently-shaped state).
    """
    if not os.path.isdir(checkpoint_dir):
        return None
    timesteps = []
    for name in os.listdir(checkpoint_dir):
        if name.startswith("state_ts") and name.endswith(".json"):
            try:
                timesteps.append(int(name[len("state_ts"):-len(".json")]))
            except ValueError:
                continue
    return max(timesteps) if timesteps else None


def train_airl(
    nanogoal_path: str,
    demonstrations: list[dict],
    seed_mode: str,
    n_training_steps: int,
    demo_batch_size: int = 64,
    n_envs: int = 1,
    seed: int = 0,
    checkpoint_dir: str | None = None,
    checkpoint_every: int = 1_000_000,
    tb_log_dir: str | None = None,
    tb_log_name: str = "airl",
) -> tuple[RewardNet, PPO]:
    """Wires our environment/demonstrations into imitation's AIRL
    trainer. The policy (gen_algo) starts from scratch, same reasoning as
    GCL's train_gcl -- the pretrained easy/medium checkpoints are only
    used to GENERATE demonstrations, never to warm-start the algorithm
    being validated.

    n_training_steps is the OVERALL budget for this seed_mode (see
    experiments/phase0b_gcl_training.py's BUDGET table -- the same table
    applies here, since both methods are being validated against the same
    calibration). Run in checkpoint_every-sized chunks internally
    (verified: repeated AIRL.train() calls on the same trainer continue
    training rather than restarting) so unattended multi-hour runs can be
    resumed after an interruption. checkpoint_every must be at least
    gen_algo's own n_steps (2048 by default here, unset explicitly) --
    imitation's AIRL.train() asserts on this and fails loudly if not (
    verified: total_timesteps=128 raises "No updates (need at least 2048
    timesteps)"), never silently under-runs the requested chunk the way
    SB3's own policy.learn() does in irl/gcl.py.

    tb_log_dir/tb_log_name: if given, everything imitation logs (the
    discriminator's disc/* scalars AND the generator's gen/* PPO scalars,
    under imitation's raw/ and mean/ prefixes) is written as TensorBoard
    events to tb_log_dir/tb_log_name, plus stdout and a progress.csv in
    the same folder. This has to go through imitation's own logger
    (custom_logger below), NOT PPO(tensorboard_log=...): AIRL's
    constructor replaces its gen_algo's logger with its own
    (AdversarialTrainer.__init__ -> gen_algo.set_logger(self.logger)),
    so a tensorboard_log passed to PPO is silently discarded, and
    imitation's default logger only writes stdout/log/csv to a temp
    folder, never TensorBoard (verified against imitation==1.0.1).

    Returns (reward_net, gen_algo) -- reward_net.predict(...) gives the
    recovered state-only reward; gen_algo is the trained policy, usable
    directly with eval.recovery_continuous.evaluate_policy_under_true_reward.
    """
    test_seeds = load_test_seeds(nanogoal_path)

    if n_envs > 1:
        venv = SubprocVecEnv(
            [_make_env(nanogoal_path, test_seeds, seed_mode, i, seed) for i in range(n_envs)]
        )
    else:
        venv = DummyVecEnv([_make_env(nanogoal_path, test_seeds, seed_mode, 0, seed)])

    imitation_demonstrations = [_to_imitation_trajectory(t) for t in demonstrations]

    reward_net = BasicShapedRewardNet(
        observation_space=venv.observation_space,
        action_space=venv.action_space,
        use_action=False,  # state-only, see module docstring
    )

    timesteps_done = 0
    latest_checkpoint_timesteps = (
        _find_latest_checkpoint_timesteps(checkpoint_dir) if checkpoint_dir else None
    )
    resuming = latest_checkpoint_timesteps is not None
    if resuming:
        assert checkpoint_dir is not None  # narrowing: latest_checkpoint_timesteps is
                                            # only non-None when checkpoint_dir was given
        suffix = f"ts{latest_checkpoint_timesteps}"
        reward_net.load_state_dict(torch.load(os.path.join(checkpoint_dir, f"reward_net_{suffix}.pt")))
        gen_algo = PPO.load(os.path.join(checkpoint_dir, f"gen_algo_{suffix}"), env=venv, device="cpu")
        timesteps_done = latest_checkpoint_timesteps
        print(f"[checkpoint] resuming from {timesteps_done}/{n_training_steps} timesteps")
    else:
        # No tensorboard_log here on purpose -- see the tb_log_dir note in
        # the docstring: AIRL overrides gen_algo's logger anyway.
        gen_algo = PPO("MlpPolicy", venv, seed=seed, verbose=1, device="cpu")

    custom_logger = None
    if tb_log_dir:
        custom_logger = imit_logger.configure(
            folder=os.path.join(tb_log_dir, tb_log_name),
            format_strs=["tensorboard", "stdout", "csv"],
        )

    airl_trainer = AIRL(
        demonstrations=imitation_demonstrations,
        demo_batch_size=demo_batch_size,
        venv=venv,
        gen_algo=gen_algo,
        reward_net=reward_net,
        # NanoGoal-RL's episodes are inherently variable-length (up to 800
        # steps, see env.py's timelimit). imitation's default check rejects
        # this because episode length can itself leak reward-relevant
        # information -- concretely here: our demonstrations are ALL
        # successes (short-to-medium length), while the generator's early
        # rollouts are often failures that run to the truncation cap, so
        # the discriminator could learn "short = expert" as a shortcut
        # instead of the real state-based reward structure. Accepting this
        # documented risk rather than resolving it -- see README
        # Limitations. GCL has no equivalent built-in check surfacing the
        # same risk, but is not necessarily immune to it either.
        allow_variable_horizon=True,
        custom_logger=custom_logger,
    )

    while timesteps_done < n_training_steps:
        chunk = min(checkpoint_every, n_training_steps - timesteps_done)
        airl_trainer.train(total_timesteps=chunk)
        timesteps_done += chunk
        print(f"[train_airl] {timesteps_done}/{n_training_steps} timesteps")

        if checkpoint_dir:
            assert checkpoint_dir is not None  # narrowing: bool(checkpoint_dir) guarantees str
            _save_checkpoint(checkpoint_dir, reward_net, gen_algo, timesteps_done)

    venv.close()
    return reward_net, gen_algo