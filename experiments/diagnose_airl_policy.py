"""Diagnose a FINAL AIRL model (models/phase0b_airl_{cell}_*) on two axes that
the success rate alone cannot separate:

  1. Is the learned REWARD informative?  AUC of the shaping term f(s,a,s')
     alone (expert vs recovered transitions) and the balanced accuracy of the
     discriminator reconstructed as in imitation's AIRL
     (logit = f - log pi(a|s)), plus how improbable the expert's actions are
     under the policy (median |z|, median log pi).
  2. Is the learned POLICY healthy?  Per-dimension std, and the share of visited
     states where the Gaussian policy's MEAN action lies outside the
     environment's action bounds ([-1, 1]). A mean far outside the bounds means
     the clipped action is constant there, so the reward gradient w.r.t. the
     mean vanishes: the policy cannot be improved any more.

Why this exists: the "stabilized" run (reward rescaling + ent_coef=0.01 + slower
discriminator + larger demo batch) ended with success 0.033 although its reward
looked BETTER than the default run's (AUC of f 0.72 -> 0.91); this script is what
showed the policy's std (~260) and mean action (~600 on dim 0) had run far
outside the action bounds. See docs/airl_easy_easy.md.

Read-only (never touches git or models/). Re-running a cell replaces its row.

Usage (repo root):
    python -m experiments.diagnose_airl_policy --cell easy_easy
    python -m experiments.diagnose_airl_policy --cell easy_easy_stabilized --n-seeds 60
Output: experiments/results/phase0b_airl_policy_diagnostics.csv  (one row per cell)
"""
import argparse
import csv
import os
import shutil
import tempfile

import numpy as np
import torch
from stable_baselines3 import PPO

from sim.nanogoal_adapter import create_env, load_policy
from irl.airl_wrapper import FlattenedNanoGoalEnv
from experiments.scan_airl_checkpoints import collect_transitions, evaluate_checkpoint

NANOGOAL_PATH = "external/NanoGoal-RL"
OUT_CSV = "experiments/results/phase0b_airl_policy_diagnostics.csv"
FIELDS = [
    "cell", "n_seeds", "success_rate", "mean_return", "auc_f_alone", "disc_acc_reconstructed",
    "expert_median_abs_z", "expert_median_logpi", "policy_std_dim0", "policy_std_dim1",
    "mean_action_dim0", "mean_action_dim1", "frac_states_mean_action_out_of_bounds",
]


def saturation(policy: PPO, env, n_episodes: int = 10, max_steps: int = 400):
    """Mean action (pre-clipping) of the Gaussian policy along deterministic rollouts."""
    lo, hi = env.action_space.low, env.action_space.high
    mus = []
    for s in range(n_episodes):
        obs, _ = env.reset(seed=1000 + s)
        done, t = False, 0
        while not done and t < max_steps:
            with torch.no_grad():
                dist = policy.policy.get_distribution(torch.as_tensor(obs[None], dtype=torch.float32))
            mus.append(dist.distribution.mean.numpy()[0])
            action, _ = policy.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(action)
            done, t = term or trunc, t + 1
    mus = np.array(mus)
    out_of_bounds = float(np.mean(((mus > hi) | (mus < lo)).any(axis=1)))
    return mus.mean(axis=0), out_of_bounds


def main(cell: str, n_seeds: int, seed: int) -> None:
    model_difficulty = cell.split("_", 1)[0]
    models = "models"
    reward_src = f"{models}/phase0b_airl_{cell}_reward_net.pt"
    policy_src = f"{models}/phase0b_airl_{cell}_policy.zip"

    rng = np.random.default_rng(seed)
    seeds = [int(s) for s in rng.integers(0, 1_000_000, size=n_seeds)]
    expert_env = create_env(NANOGOAL_PATH)
    rec_env = FlattenedNanoGoalEnv(create_env(NANOGOAL_PATH))
    expert = load_policy(NANOGOAL_PATH, model_difficulty, create_env(NANOGOAL_PATH))
    Se, Ae, S2e, De, *_ = collect_transitions(expert_env, expert, seeds, True)

    # evaluate_checkpoint reads reward_net_ts{N}.pt / gen_algo_ts{N}.zip from a directory
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(reward_src, os.path.join(tmp, "reward_net_ts1.pt"))
        shutil.copy(policy_src, os.path.join(tmp, "gen_algo_ts1.zip"))
        row = evaluate_checkpoint(tmp, 1, rec_env, (Se, Ae, S2e, De), seeds,
                                  rec_env.observation_space, rec_env.action_space)
        policy = PPO.load(os.path.join(tmp, "gen_algo_ts1"), env=rec_env, device="cpu")
        mean_action, frac_oob = saturation(policy, rec_env)
        std = policy.policy.log_std.exp().detach().numpy()

    new = {
        "cell": cell, "n_seeds": n_seeds, "success_rate": row["success_rate"],
        "mean_return": row["mean_return"], "auc_f_alone": row["auc_f_alone"],
        "disc_acc_reconstructed": row["disc_acc_reconstructed"],
        "expert_median_abs_z": row["expert_median_abs_z"], "expert_median_logpi": row["expert_median_logpi"],
        "policy_std_dim0": float(std[0]), "policy_std_dim1": float(std[1]),
        "mean_action_dim0": float(mean_action[0]), "mean_action_dim1": float(mean_action[1]),
        "frac_states_mean_action_out_of_bounds": frac_oob,
    }
    rows = []
    if os.path.exists(OUT_CSV):
        with open(OUT_CSV, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["cell"] != cell]
    rows.append(new)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in new.items()})
    print(f"Saved {OUT_CSV}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", required=True, help="e.g. easy_easy, easy_easy_stabilized")
    parser.add_argument("--n-seeds", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    main(args.cell, args.n_seeds, args.seed)
