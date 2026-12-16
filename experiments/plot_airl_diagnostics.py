"""Figures for the AIRL easy_easy investigation (docs/airl_easy_easy.md).

  --summary             success rate (GCL / AIRL variants, 30 held-out seeds, 95 % Wilson
                        interval) next to the reward-vs-policy diagnostics of
                        experiments/diagnose_airl_policy.py (AUC of f alone; share of visited
                        states whose mean action is out of the action bounds).
                        -> docs/figures/airl_easy_easy_summary.png
  --training-curves CELL  policy std, discriminator accuracy, training success and true return
                        from the cell's TensorBoard event files.
                        -> docs/figures/airl_{CELL}_training_curves.png

Everything is read from committed artifacts (experiments/results/*.json|csv,
logs/tensorboard/phase0b_airl/{cell}/), nothing is hand-entered. Cells that have not been
run yet are skipped.

A run interrupted and resumed from checkpoints leaves one TensorBoard event file per
process, each restarting its iteration counter at 1. The x axis is rebuilt from
--segment-starts-m (millions of steps at which each file starts, in file order; the
resume checkpoints; or --last-segment-only when a restart began a fresh run). Without it every file is assumed to continue where the previous one
ended, which over-counts any iterations recomputed after a resume; the last file's exact
start is available in progress.csv (`gen/time/total_timesteps`).

Usage:
    python -m experiments.plot_airl_diagnostics --summary
    python -m experiments.plot_airl_diagnostics --training-curves easy_easy_stabilized \\
        --segment-starts-m 0 2 21.99
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "experiments/results"
FIG = "docs/figures"
STEPS_PER_ITER = 4096  # 2 envs x PPO n_steps=2048 (see irl/airl_wrapper.py)

# (label, json path, diagnostics cell or None, colour)
ENTRIES = [
    ("GCL", f"{RES}/phase0b_gcl_easy_easy_final_evaluation.json", None, "#2a7f62"),
    ("AIRL\ndefault", f"{RES}/phase0b_airl_easy_easy_final_evaluation.json", "easy_easy", "#8a8a8a"),
    ("AIRL\nstabilized", f"{RES}/phase0b_airl_easy_easy_stabilized_final_evaluation.json",
     "easy_easy_stabilized", "#1f4e9c"),
    ("AIRL stab.\nno entropy", f"{RES}/phase0b_airl_easy_easy_stabilized_noent_final_evaluation.json",
     "easy_easy_stabilized_noent", "#c9731c"),
]


def wilson(k: int, n: int, z: float = 1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def summary() -> None:
    present = [e for e in ENTRIES if os.path.exists(e[1])]
    diag = {}
    path = f"{RES}/phase0b_airl_policy_diagnostics.csv"
    if os.path.exists(path):
        with open(path, newline="") as f:
            diag = {r["cell"]: r for r in csv.DictReader(f)}

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.5, 3.2), gridspec_kw={"width_ratios": [1.2, 1]})
    expert = None
    labels, rates, cis, cols = [], [], [], []
    for label, jpath, _, col in present:
        with open(jpath) as f:
            j = json.load(f)
        n = j["n_eval_seeds"]
        expert = (j["expert_success_rate"], n)
        k = round(j["recovered_success_rate"] * n)
        labels.append(label); rates.append(k / n); cis.append(wilson(k, n)); cols.append(col)
    xs = np.arange(len(labels))
    for x, r, (lo, hi), c in zip(xs, rates, cis, cols):
        a.bar(x, r, color=c, width=0.6)
        a.errorbar(x, r, yerr=[[r - lo], [hi - r]], color="black", lw=1, capsize=3)
    if expert:
        a.axhline(expert[0], color="#6B6B6B", ls="--", lw=1)
        a.text(len(xs) - 0.5, expert[0] + 0.02, "expert", color="#6B6B6B", fontsize=8, ha="right")
    a.set_xticks(xs); a.set_xticklabels(labels, fontsize=8)
    a.set_ylim(0, 1.05); a.set_ylabel("Success rate (30 held-out seeds)")
    a.set_title("Behaviour of the recovered policy", loc="left", fontsize=9)

    cells = [(e[0], e[2], e[3]) for e in present if e[2] in diag]
    if cells:
        w = 0.8 / len(cells)
        for i, (label, cell, col) in enumerate(cells):
            vals = [float(diag[cell]["auc_f_alone"]), float(diag[cell]["frac_states_mean_action_out_of_bounds"])]
            xb = np.arange(2) - 0.4 + w * (i + 0.5)
            b.bar(xb, vals, w, color=col, label=label.replace("\n", " "))
            for xi, v in zip(xb, vals):
                b.text(xi, v + 0.02, f"{v:.2g}", ha="center", fontsize=7)
        b.set_xticks(range(2))
        b.set_xticklabels(["Reward separates expert\n(AUC of f alone)",
                           "Policy saturated\n(states with mean action\nout of bounds)"], fontsize=8)
        b.set_ylim(0, 1.4); b.legend(loc="upper left", fontsize=7, frameon=False, ncol=1)
    b.set_title("Reward vs policy health", loc="left", fontsize=9)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    out = f"{FIG}/airl_easy_easy_summary.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("saved", out)


def _read_segments(cell: str):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    base = f"logs/tensorboard/phase0b_airl/{cell}"
    files = sorted(glob.glob(f"{base}/events.out.tfevents.*"), key=lambda f: int(os.path.basename(f).split(".")[3]))  # events.out.tfevents.<unix time>.<host>.<pid>.<n>
    segs = []
    for f in files:
        ea = EventAccumulator(f, size_guidance={"scalars": 0})
        ea.Reload()
        segs.append({t.replace("mean/", ""): [(e.step, e.value) for e in ea.Scalars(t)]
                     for t in ea.Tags()["scalars"]})
    return segs


def training_curves(cell: str, starts_m: list[float] | None, last_only: bool = False) -> None:
    segs = _read_segments(cell)
    if last_only:  # earlier event files belong to a process that was restarted from scratch
        segs, starts_m = segs[-1:], None
    if not segs:
        raise SystemExit(f"no TensorBoard event files for {cell}")
    n = len(segs)
    starts = [s * 1e6 for s in starts_m] if starts_m else None

    def series(tag):
        xs, ys, cursor = [], [], 0.0
        for k, seg in enumerate(segs):
            if tag not in seg:
                continue
            steps = np.array([s for s, _ in seg[tag]]); vals = np.array([v for _, v in seg[tag]])
            x0 = starts[k] if starts else cursor
            x = x0 + (steps - 1) * STEPS_PER_ITER
            end = starts[k + 1] if (starts and k + 1 < n) else np.inf  # drop iterations recomputed after a resume
            keep = x < end
            xs.append(x[keep]); ys.append(vals[keep]); cursor = x[keep][-1] if keep.any() else cursor
        x, y = np.concatenate(xs) / 1e6, np.concatenate(ys)
        order = np.argsort(x)
        return x[order], y[order]

    panels = [("gen/train/std", "Policy std (log)", True, None),
              ("disc/disc_acc", "Discriminator accuracy", False, (0.25, 1.0)),
              ("gen/rollout/success_rate", "Train success rate", False, (0, None)),
              ("gen/rollout/ep_rew_mean", "Train true return", False, None)]
    fig, axs = plt.subplots(2, 2, figsize=(7.5, 4.8), sharex=True)
    for ax, (tag, ylabel, log, lim) in zip(axs.ravel(), panels):
        x, y = series(tag)
        sm = np.convolve(y, np.ones(50) / 50, mode="same")
        ax.plot(x, y, color="#1f4e9c", alpha=0.15, lw=0.5)
        ax.plot(x[25:-25], sm[25:-25], color="#1f4e9c", lw=1.6)
        if log:
            ax.set_yscale("log")
        if lim:
            ax.set_ylim(*lim) if lim[1] is not None else ax.set_ylim(bottom=lim[0])
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axs[1]:
        ax.set_xlabel("Environment steps (M)")
    axs[0, 0].axhline(1.0, color="#6B6B6B", ls="--", lw=0.8)
    axs[0, 1].axhline(0.5, color="#6B6B6B", ls="--", lw=0.8)
    fig.suptitle(f"AIRL {cell}: training curves (thin: per iteration; thick: 50-iteration mean)",
                 x=0.01, ha="left", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(FIG, exist_ok=True)
    out = f"{FIG}/airl_{cell}_training_curves.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--summary", action="store_true")
    p.add_argument("--training-curves", metavar="CELL")
    p.add_argument("--last-segment-only", action="store_true",
                   help="use only the last event file (when the run was restarted from scratch, "
                        "so the earlier file(s) are an abandoned partial run)")
    p.add_argument("--segment-starts-m", type=float, nargs="+", default=None,
                   help="start (millions of steps) of each TensorBoard event file, in file order")
    a = p.parse_args()
    if a.summary:
        summary()
    if a.training_curves:
        training_curves(a.training_curves, a.segment_starts_m, a.last_segment_only)
    if not (a.summary or a.training_curves):
        p.error("nothing to do: pass --summary and/or --training-curves CELL")
