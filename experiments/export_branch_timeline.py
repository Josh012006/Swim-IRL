"""Rebuild one training-curve table per `branch*` arm from its TensorBoard event
files (logs/tensorboard/phase0b_airl/easy_easy_<arm>/), because the arms'
top-level progress.csv can be EMPTY or partial: a service restart re-enters
every flagged variant in order, and a variant that is already complete still
opens a logger (writing an empty progress.csv and a near-empty event file) before
finding nothing left to train. The event files and raw/gen/progress.csv keep
the real history.

Segments (one event file per process, in file order) are stitched together:
iteration k of a segment is at absolute step
    raw/gen total_timesteps of that iteration  (last segment: from raw/gen/progress.csv)
    or start + 4096 * (k - 1)                  (earlier segments)
and a later segment REPLACES the part of an earlier one it overlaps (a resumed
process redoes the steps since its checkpoint).

Usage (repo root, venv):  python -m experiments.export_branch_timeline branch28_ctrl branch28_std01
Writes experiments/results/phase0b_airl_easy_easy_<arm>_training_timeline.csv
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

STEPS_PER_ITERATION = 4096  # 2 envs x 2048
TAGS = {
    "std": "mean/gen/train/std",
    "disc_acc": "mean/disc/disc_acc",
    "disc_acc_expert": "mean/disc/disc_acc_expert",
    "disc_acc_gen": "mean/disc/disc_acc_gen",
    "success_rate": "mean/gen/rollout/success_rate",
    "ep_len_mean": "mean/gen/rollout/ep_len_mean",
    "ep_rew_mean": "mean/gen/rollout/ep_rew_mean",
    "entropy_loss": "mean/gen/train/entropy_loss",
}


def segments(base: str) -> list[pd.DataFrame]:
    files = sorted(glob.glob(os.path.join(base, "events.out.tfevents.*")),
                   key=lambda f: int(os.path.basename(f).split(".")[3]))
    out = []
    for f in files:
        ea = EventAccumulator(f, size_guidance={"scalars": 0})
        ea.Reload()
        if TAGS["std"] not in ea.Tags()["scalars"]:
            continue  # empty no-op segment
        cols = {name: [e.value for e in ea.Scalars(tag)] for name, tag in TAGS.items() if tag in ea.Tags()["scalars"]}
        steps = [e.step for e in ea.Scalars(TAGS["std"])]
        d = pd.DataFrame(cols)
        d.insert(0, "iteration", steps)
        out.append(d)
    return out


def main(arm: str, start_timesteps: int | None) -> None:
    base = f"logs/tensorboard/phase0b_airl/easy_easy_{arm}"
    segs = segments(base)
    raw = pd.read_csv(os.path.join(base, "raw", "gen", "progress.csv"))
    ts_raw = raw["raw/gen/time/total_timesteps"].values  # last segment: one row per iteration
    assert len(segs[-1]) == len(ts_raw), (len(segs[-1]), len(ts_raw))
    segs[-1].insert(1, "timesteps", ts_raw)
    if len(segs) > 1:
        # earlier segments have no step count in their events: they started at the branch checkpoint
        assert start_timesteps is not None, (
            "several segments: give --start-timesteps (the branch checkpoint's num_timesteps = "
            "first raw/gen total_timesteps of a single-segment arm sharing the branch point)")
        for d in segs[:-1]:
            d.insert(1, "timesteps", start_timesteps + STEPS_PER_ITERATION * (d["iteration"] - 1))
    for i, d in enumerate(segs):
        d.insert(0, "segment", i)
    table = pd.concat(segs, ignore_index=True)
    # a later segment replaces what an earlier one logged from its own first step on
    keep = np.ones(len(table), dtype=bool)
    for i in range(len(segs) - 1):
        keep &= ~((table["segment"].values == i) & (table["timesteps"].values >= segs[i + 1]["timesteps"].min()))
    table = table[keep].sort_values("timesteps").reset_index(drop=True)
    path = f"experiments/results/phase0b_airl_easy_easy_{arm}_training_timeline.csv"
    table.to_csv(path, index=False)
    print(f"{arm}: {len(segs)} segment(s) -> {len(table)} iterations, "
          f"timesteps {table['timesteps'].min()/1e6:.2f}M-{table['timesteps'].max()/1e6:.2f}M, saved {path}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+", help="e.g. branch28_ctrl branch28_std01")
    ap.add_argument("--start-timesteps", type=int, default=None,
                    help="num_timesteps of the branch checkpoint (needed for arms resumed after an interruption)")
    a = ap.parse_args()
    for arm in a.arms:
        main(arm, a.start_timesteps)
