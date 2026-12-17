"""Why is an AIRL policy's TRAINING success (rollouts logged by imitation) about
twice its held-out evaluation success?

Two differences exist between the two measurements, and this script separates
them on the final model of a cell (models/phase0b_airl_{cell}_policy.zip):

  seed distribution
    - "train pool": seeds drawn the way training draws them, i.e.
      sim.nanogoal_adapter.sample_seed_from_mode(test_seeds, seed_mode, rng)
      (SeedModeEnv: for seed_mode "easy" only the held-out EASY seeds).
    - "random": rng.integers(0, 1_000_000), the way every evaluation script of
      this repo draws its held-out seeds (evaluate_final_airl_model.py,
      scan_airl_checkpoints.py, ...): arbitrary seeds, not restricted to the
      easy pool.
  action mode
    - stochastic: actions sampled from the policy's Gaussian, as in training
      rollouts.
    - deterministic: the policy mean, as in every evaluation script.

The expert (deterministic) is evaluated on both seed sets, so the effect of the
seed distribution on a policy that is known to be good is visible too.

Read-only (never touches git or models/). Usage, from the repo root:
    python -m experiments.eval_seed_distribution_gap --cell easy_easy --n-seeds 100
Writes experiments/results/phase0b_airl_{cell}_seed_distribution_gap.json
"""
import argparse
import json
import time

import numpy as np
import torch
from stable_baselines3 import PPO

from sim.nanogoal_adapter import (
    SEED_MODE_PROPORTIONS, create_env, load_policy, load_test_seeds, rollout, sample_seed_from_mode,
)
from irl.airl_wrapper import FlattenedNanoGoalEnv

NANOGOAL_PATH = "external/NanoGoal-RL"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(c - h), float(c + h)


def run(env, policy, seeds, deterministic):
    succ, rets, lens = [], [], []
    for s in seeds:
        t = rollout(env, policy, seed=s, deterministic=deterministic)
        succ.append(bool(t["is_success"]))
        rets.append(float(np.sum(t["rewards"])))
        lens.append(len(t["actions"]))
    k = int(sum(succ))
    lo, hi = wilson(k, len(seeds))
    return {"n": len(seeds), "successes": k, "success_rate": k / len(seeds),
            "wilson95": [lo, hi], "mean_return": float(np.mean(rets)),
            "mean_ep_len": float(np.mean(lens))}


def main(cell: str, n_seeds: int, seed: int) -> None:
    model_difficulty, rest = cell.split("_", 1)
    # suffixed variants ("easy_stabilized_noent") keep their base seed mode: longest known prefix
    seed_mode = next(k for k in sorted(SEED_MODE_PROPORTIONS, key=len, reverse=True) if rest.startswith(k))
    torch.manual_seed(seed)

    test_seeds = load_test_seeds(NANOGOAL_PATH)
    rng_pool = np.random.default_rng(seed + 1)
    seed_sets = {
        "random": [int(s) for s in np.random.default_rng(seed).integers(0, 1_000_000, size=n_seeds)],
        "train_pool": [sample_seed_from_mode(test_seeds, seed_mode, rng_pool) for _ in range(n_seeds)],
    }

    expert_env = create_env(NANOGOAL_PATH)
    expert = load_policy(NANOGOAL_PATH, model_difficulty, create_env(NANOGOAL_PATH))
    rec_env = FlattenedNanoGoalEnv(create_env(NANOGOAL_PATH))
    rec = PPO.load(f"models/phase0b_airl_{cell}_policy", env=rec_env, device="cpu")

    out = {"cell": cell, "seed_mode": seed_mode, "n_seeds": n_seeds, "seed": seed, "results": {}}
    t0 = time.time()
    for dist, seeds in seed_sets.items():
        out["results"][f"expert|{dist}|deterministic"] = run(expert_env, expert, seeds, True)
        print(f"expert        {dist:10s} deterministic: {out['results'][f'expert|{dist}|deterministic']}", flush=True)
        for det in (True, False):
            key = f"recovered|{dist}|{'deterministic' if det else 'stochastic'}"
            out["results"][key] = run(rec_env, rec, seeds, det)
            print(f"recovered     {dist:10s} {'deterministic' if det else 'stochastic':13s}: {out['results'][key]}", flush=True)
    out["seconds"] = time.time() - t0
    path = f"experiments/results/phase0b_airl_{cell}_seed_distribution_gap.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("saved", path, f"({out['seconds']:.0f}s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cell", required=True, help="e.g. easy_easy or easy_easy_stabilized_noent")
    p.add_argument("--n-seeds", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    main(a.cell, a.n_seeds, a.seed)
