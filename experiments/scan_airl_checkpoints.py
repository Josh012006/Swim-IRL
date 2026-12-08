"""Scan an AIRL cell's checkpoint history and report, per checkpoint, how the
recovered policy and the AIRL discriminator behave -- to answer "was the
policy better earlier, and WHEN does it degrade?" without retraining.

Why this exists: the 180M-timestep easy_easy run ended with a recovered policy
far below the expert (success 0.27 vs 0.83) and a training log (last 5M steps
only) showing a saturated discriminator (disc_acc ~0.97, flat) and a nearly
deterministic policy (std ~0.027). The log has no earlier history, but every
1M-timestep checkpoint was saved (irl/airl_wrapper._save_checkpoint), so the
history can be reconstructed from them.

Per checkpoint it computes (30 held-out seeds by default, deterministic
rollouts, same seed drawing as evaluate_final_airl_model.py):
  - success_rate and mean true return of the recovered policy (the expert is
    evaluated once and shared by every row)
  - policy std (mean over action dims)
  - |z| of the EXPERT's actions under the policy (median over expert
    transitions) and median log pi(a_expert | s): how improbable the expert's
    behaviour is under the policy
  - balanced discriminator accuracy reconstructed as in imitation's AIRL
    (logit = f(s,a,s') - log pi(a|s), expert vs recovered transitions), and
    the AUC of f ALONE: if accuracy is high but the AUC is low, the
    discriminator wins through log pi rather than through the reward
  - mean f on expert vs recovered states

Purely local and read-only: never touches git or models/. Needs the
checkpoint directory (gitignored, only on the machine that trained the cell).

Usage (from the repo root, on the training machine):
    python -m experiments.scan_airl_checkpoints --cell easy_easy
    python -m experiments.scan_airl_checkpoints --cell easy_easy --n-checkpoints 20
    python -m experiments.scan_airl_checkpoints --cell easy_easy --timesteps 20000000 60000000 100000000
Outputs experiments/results/phase0b_airl_{cell}_checkpoint_scan.{csv,png}
"""
import argparse
import csv
import glob
import os
import re

import numpy as np
import torch
from scipy.stats import mannwhitneyu
from stable_baselines3 import PPO
from imitation.rewards.reward_nets import BasicShapedRewardNet

from sim.nanogoal_adapter import create_env, load_policy, rollout
from irl.airl_wrapper import FlattenedNanoGoalEnv

N_EVAL_SEEDS = 30  # same as evaluate_final_airl_model.py / phase0b_airl_training.py


def list_checkpoints(checkpoint_dir: str) -> list[int]:
    """Timesteps of every checkpoint having BOTH its reward net and policy."""
    found = []
    for path in glob.glob(os.path.join(checkpoint_dir, "reward_net_ts*.pt")):
        ts = int(re.search(r"reward_net_ts(\d+)\.pt$", path).group(1))
        if os.path.exists(os.path.join(checkpoint_dir, f"gen_algo_ts{ts}.zip")):
            found.append(ts)
    return sorted(found)


def pick_evenly(timesteps: list[int], n: int) -> list[int]:
    if n >= len(timesteps):
        return timesteps
    idx = np.unique(np.linspace(0, len(timesteps) - 1, n).round().astype(int))
    return [timesteps[i] for i in idx]


def collect_transitions(env, policy, seeds, successes_only: bool):
    """Returns (S, A, S', done, n_success, mean_true_return) over the seeds."""
    S, A, S2, D, succ, rets = [], [], [], [], [], []
    for s in seeds:
        t = rollout(env, policy, seed=s, deterministic=True)
        succ.append(bool(t["is_success"]))
        rets.append(float(np.sum(t["rewards"])))
        if successes_only and not t["is_success"]:
            continue
        o, a = t["observations"], t["actions"]
        done = np.zeros(len(a), bool)
        done[-1] = True
        S.append(o[:-1]); A.append(a); S2.append(o[1:]); D.append(done)
    cat = lambda x: np.concatenate(x)
    return cat(S), cat(A), cat(S2), cat(D), float(np.mean(succ)), float(np.mean(rets))


def log_pi_and_z(policy: PPO, S: np.ndarray, A: np.ndarray):
    obs = torch.as_tensor(S, dtype=torch.float32)
    act = torch.as_tensor(A, dtype=torch.float32)
    with torch.no_grad():
        _, logp, _ = policy.policy.evaluate_actions(obs, act)
        dist = policy.policy.get_distribution(obs).distribution
        z = ((act - dist.mean) / dist.stddev).abs().max(dim=1).values
    return logp.numpy(), z.numpy()


def evaluate_checkpoint(checkpoint_dir, ts, rec_env, expert_data, seeds, obs_space, act_space):
    policy = PPO.load(os.path.join(checkpoint_dir, f"gen_algo_ts{ts}"), env=rec_env, device="cpu")
    reward_net = BasicShapedRewardNet(
        observation_space=obs_space, action_space=act_space, use_action=False
    )
    reward_net.load_state_dict(torch.load(os.path.join(checkpoint_dir, f"reward_net_ts{ts}.pt")))
    reward_net.eval()

    Se, Ae, S2e, De = expert_data
    Sg, Ag, S2g, Dg, success_rate, mean_return = collect_transitions(rec_env, policy, seeds, False)

    lp_e, z_e = log_pi_and_z(policy, Se, Ae)
    lp_g, _ = log_pi_and_z(policy, Sg, Ag)
    f_e = reward_net.predict(Se, Ae, S2e, De)
    f_g = reward_net.predict(Sg, Ag, S2g, Dg)
    logit_e, logit_g = f_e - lp_e, f_g - lp_g
    acc = 0.5 * float((logit_e > 0).mean()) + 0.5 * float((logit_g < 0).mean())
    auc_f = float(mannwhitneyu(f_e, f_g).statistic / (len(f_e) * len(f_g)))
    return {
        "timesteps": ts,
        "success_rate": success_rate,
        "mean_return": mean_return,
        "policy_std": float(policy.policy.log_std.exp().mean().item()),
        "expert_median_abs_z": float(np.median(z_e)),
        "expert_median_logpi": float(np.median(lp_e)),
        "disc_acc_reconstructed": acc,
        "auc_f_alone": auc_f,
        "mean_f_expert": float(f_e.mean()),
        "mean_f_recovered": float(f_g.mean()),
    }


def plot_scan(rows, expert_success, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts = np.array([r["timesteps"] for r in rows]) / 1e6
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    panels = [
        ("success_rate", "success rate (recovered policy)", False),
        ("policy_std", "policy std (mean over dims)", True),
        ("expert_median_abs_z", "median |z| of expert actions under pi", True),
        ("disc_acc_reconstructed", "discriminator accuracy (reconstructed)", False),
        ("auc_f_alone", "AUC of f alone (expert vs recovered)", False),
        ("mean_return", "mean true return (recovered policy)", False),
    ]
    for ax, (key, title, log) in zip(axes.ravel(), panels):
        ax.plot(ts, [r[key] for r in rows], marker="o")
        ax.set_title(title, fontsize=10)
        if log:
            ax.set_yscale("log")
        ax.grid(alpha=0.3)
    axes[0, 0].axhline(expert_success, color="gray", ls="--", label="expert")
    axes[0, 0].legend()
    for ax in axes[1]:
        ax.set_xlabel("timesteps (millions)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(cell, checkpoint_dir, timesteps, n_checkpoints, seed, n_seeds):
    nanogoal_path = "external/NanoGoal-RL"
    model_difficulty = cell.split("_", 1)[0]
    checkpoint_dir = checkpoint_dir or f"experiments/results/checkpoints/airl_{cell}"

    available = list_checkpoints(checkpoint_dir)
    if not available:
        raise FileNotFoundError(f"No complete checkpoints (reward_net + gen_algo) in {checkpoint_dir}")
    if timesteps:
        missing = [t for t in timesteps if t not in available]
        if missing:
            raise FileNotFoundError(f"Not in {checkpoint_dir}: {missing}. Available: {available[:3]}...{available[-3:]}")
        chosen = sorted(timesteps)
    else:
        chosen = pick_evenly(available, n_checkpoints)
    print(f"{len(available)} checkpoints available, scanning {len(chosen)}: {chosen}")

    rng = np.random.default_rng(seed)
    seeds = [int(s) for s in rng.integers(0, 1_000_000, size=n_seeds)]

    expert_env = create_env(nanogoal_path)
    rec_env = FlattenedNanoGoalEnv(create_env(nanogoal_path))
    expert = load_policy(nanogoal_path, model_difficulty, create_env(nanogoal_path))
    Se, Ae, S2e, De, expert_success, expert_return = collect_transitions(expert_env, expert, seeds, True)
    print(f"expert: success_rate={expert_success:.3f} mean_return={expert_return:.2f} "
          f"({len(Ae)} transitions from successful episodes, as in training demos)")

    rows = []
    for ts in chosen:
        row = evaluate_checkpoint(
            checkpoint_dir, ts, rec_env, (Se, Ae, S2e, De), seeds,
            rec_env.observation_space, rec_env.action_space,
        )
        rows.append(row)
        print(f"ts={ts/1e6:7.1f}M  success={row['success_rate']:.3f}  std={row['policy_std']:.4f}  "
              f"med|z|_expert={row['expert_median_abs_z']:.1f}  disc_acc={row['disc_acc_reconstructed']:.3f}  "
              f"AUC(f)={row['auc_f_alone']:.3f}", flush=True)

    out_base = f"experiments/results/phase0b_airl_{cell}_checkpoint_scan"
    os.makedirs("experiments/results", exist_ok=True)
    with open(out_base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    plot_scan(rows, expert_success, out_base + ".png")
    print(f"Saved {out_base}.csv and {out_base}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", type=str, required=True, help="e.g. easy_easy")
    parser.add_argument("--checkpoint-dir", type=str, default=None,
                        help="default: experiments/results/checkpoints/airl_{cell}")
    parser.add_argument("--timesteps", type=int, nargs="+", default=None,
                        help="explicit checkpoint timesteps (e.g. 20000000 60000000); default: evenly spaced")
    parser.add_argument("--n-checkpoints", type=int, default=12,
                        help="how many evenly spaced checkpoints to scan when --timesteps is not given")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-seeds", type=int, default=N_EVAL_SEEDS)
    args = parser.parse_args()
    main(args.cell, args.checkpoint_dir, args.timesteps, args.n_checkpoints, args.seed, args.n_seeds)
