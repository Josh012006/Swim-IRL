"""Frozen-reward test: is a recovered AIRL reward good ON ITS OWN?

Every earlier AIRL result judges the reward through the adversarial generator
(success of the generator that was trained against the discriminator while the
reward was still moving). That generator is erratic (see docs/next_steps.md,
"Results of the two branch28 arms"), so its success says little about the
reward itself. Here the reward network is FROZEN and a brand-new PPO policy is
trained from scratch on it, in the real environment, with no discriminator.
If that PPO learns to reach the goal, the reward is usable; if not, it is not,
whatever AIRL's own dynamics did.

Arms (`--arm`):
  true                      control: the environment's TRUE reward, same budget.
                            Fixes what a fresh PPO can reach at this budget, so a
                            failure with a recovered reward can be read.
  default_28M/40M/180M      AIRL base reward of the default run at that step
                            (28M/40M: checkpoint on the training machine only;
                            180M: models/).
  branch28_ctrl_40M,
  branch28_std01_40M        base reward of the two intervention arms at 40M
                            (models/).
  --reward-net PATH         any BasicShapedRewardNet state_dict (arm "custom").

Which reward: the `base` part of imitation's BasicShapedRewardNet (state only,
use_action=False), i.e. what AIRL calls reward_test and what Phase 0b compares
with the true reward. NOT the shaped f = base + gamma*h(s') - h(s) that the
adversarial generator was trained on: the shaping terms telescope along an
episode, so they do not change the optimal policy in the discounted infinite
horizon, but here an episode ENDS on success, and the choice is a deliberate
one -- see the README's Limitations. Two things to keep in mind when reading
results:
  * The reward is identified up to the usual AIRL ambiguities, and because the
    episode terminates on success the SIGN of the per-step reward matters
    (positive: staying alive pays; negative: finishing fast pays). The mean
    scaled reward on expert transitions is logged to make that visible.
  * Scale: rewards are divided by ONE constant per arm (RMS of the reward over
    expert transitions), never centred. A positive rescale does not change the
    optimal policy; it only keeps PPO's value function in a sane range (the
    AIRL rewards are of order 1e2 per step).

Protocol: PPO("MlpPolicy", default hyper-parameters, ent_coef=0, 2 envs x 2048
steps per update -- exactly the AIRL generator's settings), training episodes
drawn from the same seed pool as the AIRL generator's (SeedModeEnv, "easy"),
evaluation every `--eval-every` steps on (a) the standard 60 arbitrary seeds of
the checkpoint scans (rng seed 0) and (b) 60 seeds of the training pool,
deterministic actions, TRUE success and return. The expert's success on the same
two sets is 0.73 and 0.99.

Resumable (a checkpoint every eval, kept in experiments/results/checkpoints/,
which the CI backs up across checkouts); finished arms are a no-op when
re-entered.

Usage (repo root):
    python -m experiments.frozen_reward_ppo --arm true --steps 3000000
    python -m experiments.frozen_reward_ppo --arm branch28_ctrl_40M
Outputs: experiments/results/phase0b_frozen_reward_<arm>.csv (one row per eval),
         models/phase0b_frozen_<arm>_policy.zip
"""
import argparse
import csv
import json
import os
import re
import time

import numpy as np
import torch
from imitation.rewards.reward_nets import BasicShapedRewardNet
from imitation.rewards.reward_wrapper import RewardVecEnvWrapper
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnvWrapper

from irl.airl_wrapper import FlattenedNanoGoalEnv, _make_env
from sim.nanogoal_adapter import (
    create_env, load_policy, load_test_seeds, rollout, sample_seed_from_mode,
)

NANOGOAL_PATH = "external/NanoGoal-RL"
SEED_MODE = "easy"
N_EVAL_SEEDS = 60  # same as the checkpoint scans
RESULTS_DIR = "experiments/results"
CHECKPOINT_ROOT = "experiments/results/checkpoints"

ARM_REWARD_NETS: dict[str, str | None] = {
    "true": None,
    "default_28M": f"{CHECKPOINT_ROOT}/airl_easy_easy/reward_net_ts28000000.pt",
    "default_40M": f"{CHECKPOINT_ROOT}/airl_easy_easy/reward_net_ts40000000.pt",
    "default_180M": "models/phase0b_airl_easy_easy_reward_net.pt",
    "branch28_ctrl_40M": "models/phase0b_airl_easy_easy_branch28_ctrl_reward_net.pt",
    "branch28_std01_40M": "models/phase0b_airl_easy_easy_branch28_std01_reward_net.pt",
}


class FixedScaleReward(VecEnvWrapper):
    """Divides every reward by one constant (positive rescale, no centring)."""

    def __init__(self, venv, scale: float):
        super().__init__(venv)
        self.inv_scale = 1.0 / scale

    def reset(self):
        return self.venv.reset()

    def step_wait(self):
        obs, rew, done, info = self.venv.step_wait()
        return obs, rew * self.inv_scale, done, info


def load_base_reward(path: str, obs_space, act_space):
    net = BasicShapedRewardNet(observation_space=obs_space, action_space=act_space, use_action=False)
    net.load_state_dict(torch.load(path, map_location="cpu"))
    net.eval()  # frozen: the input RunningNorm must not update its statistics
    for p in net.parameters():
        p.requires_grad_(False)
    return net.base


def expert_reference(seeds):
    """Expert transitions (successful episodes) on the given seeds: (S, A, S', done, true_rewards)."""
    env = create_env(NANOGOAL_PATH)
    expert = load_policy(NANOGOAL_PATH, SEED_MODE, create_env(NANOGOAL_PATH))
    S, A, S2, D, R = [], [], [], [], []
    for s in seeds:
        t = rollout(env, expert, seed=int(s), deterministic=True)
        if not t["is_success"]:
            continue
        o, a = t["observations"], t["actions"]
        done = np.zeros(len(a), bool)
        done[-1] = True
        S.append(o[:-1]); A.append(a); S2.append(o[1:]); D.append(done); R.append(t["rewards"])
    cat = np.concatenate
    return cat(S), cat(A), cat(S2), cat(D), cat(R)


def evaluate(policy, env, seeds):
    succ, rets, lens = [], [], []
    for s in seeds:
        t = rollout(env, policy, seed=int(s), deterministic=True)
        succ.append(bool(t["is_success"]))
        rets.append(float(np.sum(t["rewards"])))
        lens.append(len(t["actions"]))
    return float(np.mean(succ)), float(np.mean(rets)), float(np.mean(lens))


def _latest_label(ckpt_dir: str) -> int | None:
    if not os.path.isdir(ckpt_dir):
        return None
    labels = [int(m.group(1)) for n in os.listdir(ckpt_dir) if (m := re.fullmatch(r"state_ts(\d+)\.json", n))]
    return max(labels) if labels else None


FIELDS = ["arm", "label_timesteps", "timesteps", "success_random", "return_random", "len_random",
          "success_pool", "return_pool", "len_pool", "wall_s_total"]


def run_arm(arm, steps, eval_every, n_envs, seed, n_eval_seeds=N_EVAL_SEEDS, reward_net_path=None,
            results_dir=RESULTS_DIR, checkpoint_root=CHECKPOINT_ROOT, models_dir="models",
            n_ref_seeds=20):
    if reward_net_path is None:
        if arm not in ARM_REWARD_NETS:
            raise ValueError(f"unknown arm {arm!r}; known: {sorted(ARM_REWARD_NETS)} (or pass --reward-net)")
        reward_net_path = ARM_REWARD_NETS[arm]
    if reward_net_path is not None and not os.path.exists(reward_net_path):
        raise FileNotFoundError(f"reward net for arm {arm!r} not found: {reward_net_path}")

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    ckpt_dir = os.path.join(checkpoint_root, f"frozen_{arm}")
    csv_path = os.path.join(results_dir, f"phase0b_frozen_reward_{arm}.csv")
    final_path = os.path.join(models_dir, f"phase0b_frozen_{arm}_policy")

    n_chunks = -(-steps // eval_every)
    latest = _latest_label(ckpt_dir)
    if latest is not None and latest >= n_chunks * eval_every and os.path.exists(final_path + ".zip"):
        print(f"[frozen:{arm}] already finished ({latest} steps) -- nothing to do")
        return

    test_seeds = load_test_seeds(NANOGOAL_PATH)
    eval_env = FlattenedNanoGoalEnv(create_env(NANOGOAL_PATH))
    eval_rng = np.random.default_rng(0)  # same seed drawing as scan_airl_checkpoints.py
    seeds_random = [int(s) for s in eval_rng.integers(0, 1_000_000, size=n_eval_seeds)]
    pool_rng = np.random.default_rng(1)
    seeds_pool = [sample_seed_from_mode(test_seeds, SEED_MODE, pool_rng) for _ in range(n_eval_seeds)]

    base = None if reward_net_path is None else load_base_reward(
        reward_net_path, eval_env.observation_space, eval_env.action_space)

    # --- one fixed scale per arm, from expert transitions (restored on resume)
    state = None
    if latest is not None:
        with open(os.path.join(ckpt_dir, f"state_ts{latest}.json")) as f:
            state = json.load(f)
    if state is not None:
        scale, expert_mean_scaled = state["scale"], state["expert_mean_scaled_reward"]
    else:
        ref_rng = np.random.default_rng(123)
        ref_seeds = [sample_seed_from_mode(test_seeds, SEED_MODE, ref_rng) for _ in range(n_ref_seeds)]
        S, A, S2, D, R_true = expert_reference(ref_seeds)
        R = R_true if base is None else np.asarray(base.predict(S, A, S2, D), dtype=np.float64)
        scale = float(max(np.sqrt(np.mean(np.square(R))), 1e-8))
        expert_mean_scaled = float(np.mean(R) / scale)
    print(f"[frozen:{arm}] reward={'TRUE env reward' if base is None else reward_net_path}  "
          f"scale(RMS on expert transitions)={scale:.4g}  mean scaled reward on expert transitions="
          f"{expert_mean_scaled:+.3f}  (positive: staying alive pays; negative: finishing fast pays)")

    makers = [_make_env(NANOGOAL_PATH, test_seeds, SEED_MODE, i, seed) for i in range(n_envs)]
    venv = SubprocVecEnv(makers) if n_envs > 1 else DummyVecEnv(makers)
    if base is not None:
        venv = RewardVecEnvWrapper(
            venv, lambda obs, acts, next_obs, dones: np.asarray(base.predict(obs, acts, next_obs, dones)))
    venv = FixedScaleReward(venv, scale)

    rows, t0_offset = [], 0.0
    if latest is not None:
        model = PPO.load(os.path.join(ckpt_dir, f"ppo_ts{latest}"), env=venv, device="cpu")
        model.set_random_seed(seed + latest)
        if os.path.exists(csv_path):
            with open(csv_path) as f:
                rows = [r for r in csv.DictReader(f) if int(r["label_timesteps"]) <= latest]
            t0_offset = float(rows[-1]["wall_s_total"]) if rows else 0.0
        done_labels = latest
        print(f"[frozen:{arm}] resuming from checkpoint {latest} ({model.num_timesteps} real steps)")
    else:
        model = PPO("MlpPolicy", venv, seed=seed, verbose=1, device="cpu", ent_coef=0.0)
        done_labels = 0

    t_start = time.time()
    while done_labels < n_chunks * eval_every:
        model.learn(total_timesteps=eval_every, reset_num_timesteps=False, progress_bar=False)
        done_labels += eval_every
        s_r, r_r, l_r = evaluate(model, eval_env, seeds_random)
        s_p, r_p, l_p = evaluate(model, eval_env, seeds_pool)
        wall = t0_offset + time.time() - t_start
        rows.append({
            "arm": arm, "label_timesteps": done_labels, "timesteps": model.num_timesteps,
            "success_random": s_r, "return_random": r_r, "len_random": l_r,
            "success_pool": s_p, "return_pool": r_p, "len_pool": l_p, "wall_s_total": round(wall, 1),
        })
        print(f"[frozen:{arm}] {model.num_timesteps/1e6:6.2f}M steps  success random {s_r:.3f} / pool {s_p:.3f}  "
              f"return random {r_r:+.1f}  len {l_r:.0f}  ({model.num_timesteps / max(wall, 1e-9):.0f} steps/s overall)",
              flush=True)
        os.makedirs(ckpt_dir, exist_ok=True)
        model.save(os.path.join(ckpt_dir, f"ppo_ts{done_labels}"))
        with open(os.path.join(ckpt_dir, f"state_ts{done_labels}.json"), "w") as f:
            json.dump({"label_timesteps": done_labels, "timesteps": int(model.num_timesteps),
                       "scale": scale, "expert_mean_scaled_reward": expert_mean_scaled}, f)
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)

    model.save(final_path)
    venv.close()
    print(f"[frozen:{arm}] done -> {csv_path}, {final_path}.zip")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, help=f"one of {sorted(ARM_REWARD_NETS)}, or any name with --reward-net")
    ap.add_argument("--reward-net", default=None, help="path of a BasicShapedRewardNet state_dict (overrides the arm's default)")
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--eval-every", type=int, default=500_000)
    ap.add_argument("--n-envs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-eval-seeds", type=int, default=N_EVAL_SEEDS)
    a = ap.parse_args()
    run_arm(a.arm, a.steps, a.eval_every, a.n_envs, a.seed, a.n_eval_seeds, a.reward_net)


if __name__ == "__main__":
    main()
