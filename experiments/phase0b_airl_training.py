"""Phase 0b AIRL experiment: same 2x2 grid as
experiments/phase0b_gcl_training.py, same BUDGET calibration (see that
file's docstring), same --cell/--quick/--n-envs interface -- kept as a
SEPARATE script rather than folded into the GCL one, since GCL and AIRL
are independently-validated methods per the Roadmap (Phase 0b's
completion criterion is both, evaluated separately, not a combined
average).

"hard" was dropped from both axes (model_difficulty and seed_mode) --
see phase0b_gcl_training.py's module docstring and README Limitations.

Usage (local smoke test):
    python -m experiments.phase0b_airl_training --seed 0 --quick

Usage (real run, one cell, meant for a remote/background machine):
    python -m experiments.phase0b_airl_training --seed 0 --cell easy_easy --n-envs 4

Usage (stabilized variants, see STABILIZED_PARAMS / STABILIZED_NOENT_PARAMS below):
    python -m experiments.phase0b_airl_training --seed 0 --cell easy_easy --n-envs 2 --variant stabilized
    python -m experiments.phase0b_airl_training --seed 0 --cell easy_easy --n-envs 2 --variant stabilized_noent

Usage (intervention runs resumed from a copy of a default-run checkpoint, see BRANCH_VARIANTS;
needs the default run's checkpoints, i.e. the training machine):
    python -m experiments.phase0b_airl_training --seed 0 --cell easy_easy --n-envs 2 --variant branch28_std01

VARIANTS: "default" is the original configuration (nothing changes for
existing cells, checkpoints or models). "stabilized" turns on the
stabilization knobs of irl.airl_wrapper.train_airl together; its outputs
get a "_stabilized" suffix (checkpoints/airl_easy_easy_stabilized/,
models/phase0b_airl_easy_easy_stabilized_*) so it can NEVER resume from, or
overwrite, the default variant's checkpoints and models -- including with
--fresh, which only clears the variant's own checkpoint directory.
"""
import argparse
import os
import shutil

import numpy as np
import torch

from data.simulate_nanogoal import generate_nanogoal_demonstrations
from sim.nanogoal_adapter import create_env, load_policy
from irl.airl_wrapper import train_airl, FlattenedNanoGoalEnv
from eval.recovery_continuous import sampled_recovery_gap
from experiments.plotting_phase0b import plot_recovery_grid_heatmap
from experiments.phase0b_gcl_training import BUDGET, QUICK_PARAMS, MODEL_DIFFICULTIES, SEED_MODES

NANOGOAL_PATH = "external/NanoGoal-RL"
N_EVAL_SEEDS = 30
CHECKPOINT_EVERY_TIMESTEPS = 1_000_000  # must be >= gen_algo's own n_steps
                                          # (2048 default) -- see
                                          # irl/airl_wrapper.py docstring

# What the original 180M-step easy_easy run used -- every value is the
# library default, kept explicit so it is visible what "stabilized" changes.
DEFAULT_PARAMS = dict(
    ent_coef=0.0,
    normalize_reward=False,
    disc_lr=None,                # None -> imitation's default Adam lr (1e-3)
    n_disc_updates_per_round=2,  # imitation's default
    demo_batch_size=64,
    total_timesteps=None,        # None -> BUDGET[seed_mode]["total_timesteps"]
    # Intervention knobs, off for every variant that is not a "branch*" one
    # (see BRANCH_VARIANTS below):
    branch_from=None,            # (source variant, timesteps): copy that checkpoint first
    min_std=None,
    override_ent_coef_on_resume=False,
    reseed_on_resume=False,
)

# Preset for the follow-up run to the easy_easy diagnosis (checkpoint scans
# of the 180M-step run: success never above ~0.37 on 60 seeds vs 0.73 for
# the expert, discriminator saturated from ~10M steps, policy std collapsed
# to ~0.03, learned reward at ~1e2 per step). All five changes are applied
# TOGETHER, so a gain cannot be attributed to any single one -- this is a
# "does a sane configuration reach the expert at all" run, not an ablation.
# The VALUES are untested starting guesses, not tuned:
#   ent_coef=0.01          the usual PPO entropy bonus, sized for a
#                          unit-scale reward (hence normalize_reward)
#   normalize_reward=True  generator reward / running RMS, no centering
#   disc_lr=3e-4           ~3x slower than imitation's 1e-3 ...
#   n_disc_updates_per_round=1   ... and half the updates per round
#   demo_batch_size=256    4x larger expert/generator batches per update
#   total_timesteps=30M    past the 36-40M window where the first run's
#                          success rate fell, while staying ~2 days on the
#                          2-vCPU runner (~157 env steps/s). Checkpoints are
#                          written every 1M, so the run can be stopped early
#                          and finalized with experiments/finalize_airl_checkpoint.py.
STABILIZED_PARAMS = dict(
    ent_coef=0.01,
    normalize_reward=True,
    disc_lr=3e-4,
    n_disc_updates_per_round=1,
    demo_batch_size=256,
    total_timesteps=30_000_000,
)

# Follow-up to the "stabilized" run (easy_easy, 30M steps): its policy std
# exploded (1 -> ~260, action bounds are +-1) and the mean action saturated
# (99.5 % of visited states out of bounds) while the learned reward got
# BETTER (AUC of f alone 0.72 -> 0.91). ent_coef=0.01 is the prime suspect
# (the entropy bonus is unopposed while the discriminator is at chance, and
# once actions are clipped the reward gradient vanishes). This preset is
# IDENTICAL to "stabilized" except ent_coef=0.0, so the pair isolates what
# the three other changes (reward rescaling, slower discriminator, larger
# demo batch) bring on their own.
STABILIZED_NOENT_PARAMS = {**STABILIZED_PARAMS, "ent_coef": 0.0}

# INTERVENTION RUNS ("branch*"): resume a COPY of one checkpoint of the default
# 180M-step run and change a single thing, to test the hypothesis that the
# default run's plateau (success ~0.1-0.2 from ~36M steps) comes from its
# collapsed policy std (~0.03) and saturated discriminator (~0.96), because
# the one run that improved steadily (stabilized_noent) did so while its std
# rose again from ~0.03 to ~0.1. Everything else is the default configuration
# (library defaults, no reward rescaling) so the only difference with the
# original continuation is the intervention. total_timesteps is the ABSOLUTE
# final step count (the branch point is where counting resumes).
#   branch28_*  from 28M, to 40M: the default's success was 0.30 at 28M and
#               fell to 0.10 by 36-40M in its fine scan (60 seeds), so a
#               change that prevents that decline shows within 12M steps.
#               _ctrl changes nothing else (same random seed as the other
#               arms): it measures how reproducible that decline is from the
#               same starting point, without which a single treated arm
#               cannot be read (run-to-run spread is large, see
#               docs/airl_easy_easy.md).
#   branch60_*  from 60M, to 70M: starts inside the plateau (std 0.03,
#               success ~0.13) and asks whether lifting the std out of it
#               raises success (baseline: the default's own scans, flat at
#               0.07-0.2 from 40M to 180M).
# min_std=0.1 is where stabilized_noent was improving (0.05-0.13); it is one
# value, not a dose-response. ent_coef=1e-3 is the weak version of the knob
# that exploded at 1e-2 (stabilized); watch policy std in TensorBoard.
_BRANCH = dict(reseed_on_resume=True)
BRANCH_VARIANTS = {
    "branch28_ctrl":   {**DEFAULT_PARAMS, **_BRANCH, "branch_from": ("default", 28_000_000), "total_timesteps": 40_000_000},
    "branch28_ent1e3": {**DEFAULT_PARAMS, **_BRANCH, "branch_from": ("default", 28_000_000), "total_timesteps": 40_000_000,
                        "ent_coef": 1e-3, "override_ent_coef_on_resume": True},
    "branch28_std01":  {**DEFAULT_PARAMS, **_BRANCH, "branch_from": ("default", 28_000_000), "total_timesteps": 40_000_000,
                        "min_std": 0.1},
    "branch60_std01":  {**DEFAULT_PARAMS, **_BRANCH, "branch_from": ("default", 60_000_000), "total_timesteps": 70_000_000,
                        "min_std": 0.1},
}

VARIANTS = {
    "default": DEFAULT_PARAMS,
    "stabilized": STABILIZED_PARAMS,
    "stabilized_noent": STABILIZED_NOENT_PARAMS,
    **BRANCH_VARIANTS,
}


def branch_checkpoint(src_dir: str, dst_dir: str, timesteps: int) -> bool:
    """Copies ONE checkpoint (reward net, generator, state file) from src_dir
    into dst_dir so that train_airl's auto-resume picks it up. Does nothing
    (returns False) if dst_dir already holds a checkpoint -- an interrupted
    branch run must continue from its own latest checkpoint, never be reset
    to the branch point. Raises FileNotFoundError if the source is missing
    (checkpoints are gitignored and exist only on the training machine)."""
    from irl.airl_wrapper import _find_latest_checkpoint_timesteps
    if _find_latest_checkpoint_timesteps(dst_dir) is not None:
        return False
    names = [f"reward_net_ts{timesteps}.pt", f"gen_algo_ts{timesteps}.zip", f"state_ts{timesteps}.json"]
    missing = [n for n in names if not os.path.exists(os.path.join(src_dir, n))]
    if missing:
        raise FileNotFoundError(f"cannot branch from {src_dir} at {timesteps}: missing {missing}")
    os.makedirs(dst_dir, exist_ok=True)
    for n in names:
        shutil.copy2(os.path.join(src_dir, n), os.path.join(dst_dir, n))
    return True


def output_name(model_difficulty: str, seed_mode: str, variant: str) -> str:
    """Name used for checkpoint dir, models/ files and TensorBoard run --
    plain "easy_easy" for the default variant (unchanged from before),
    "easy_easy_stabilized" / "easy_easy_stabilized_noent" otherwise. Evaluation scripts take it as --cell:
    they only read the model difficulty off its first "_"-separated part."""
    base = f"{model_difficulty}_{seed_mode}"
    return base if variant == "default" else f"{base}_{variant}"


def run_cell(
    model_difficulty: str,
    seed_mode: str,
    quick: bool,
    n_envs: int,
    seed: int,
    fresh: bool = False,
    variant: str = "default",
    overrides: dict | None = None,
) -> dict:
    airl_params = {**VARIANTS[variant], **{k: v for k, v in (overrides or {}).items() if v is not None}}
    params = QUICK_PARAMS if quick else BUDGET[seed_mode]
    total_timesteps = (
        params["total_timesteps"] if quick or airl_params["total_timesteps"] is None
        else airl_params["total_timesteps"]
    )
    rng = np.random.default_rng(seed)

    demonstrations, demo_stats = generate_nanogoal_demonstrations(
        NANOGOAL_PATH, model_difficulty, seed_mode,
        n_target_successes=params["n_target_successes"], rng=rng,
    )

    cell_name = output_name(model_difficulty, seed_mode, variant)
    print(f"[run_cell] variant={variant} outputs={cell_name} "
          f"total_timesteps={total_timesteps} airl_params={airl_params}")
    checkpoint_dir = f"experiments/results/checkpoints/airl_{cell_name}"

    # Same reasoning as phase0b_gcl_training.py's run_cell -- checkpoint_dir
    # survives every workflow checkout by design (see
    # .github/workflows/train_phase0b.yml), so train_airl's own auto-resume
    # (irl/airl_wrapper.py) will silently continue a PREVIOUS run,
    # including its timestep count, unless explicitly cleared first.
    if fresh and os.path.isdir(checkpoint_dir):
        shutil.rmtree(checkpoint_dir)
        print(f"--fresh: cleared {checkpoint_dir} before starting")

    if airl_params["branch_from"] is not None and not quick:
        src_variant, branch_ts = airl_params["branch_from"]
        src_dir = f"experiments/results/checkpoints/airl_{output_name(model_difficulty, seed_mode, src_variant)}"
        copied = branch_checkpoint(src_dir, checkpoint_dir, branch_ts)
        print(f"[branch] {'copied' if copied else 'kept existing checkpoints in'} {checkpoint_dir} "
              f"(source {src_dir} @ {branch_ts})")

    reward_net, recovered_policy = train_airl(
        NANOGOAL_PATH, demonstrations, seed_mode,
        n_training_steps=total_timesteps,
        demo_batch_size=airl_params["demo_batch_size"],
        n_envs=n_envs,
        seed=seed,
        checkpoint_dir=checkpoint_dir,
        checkpoint_every=2048 if quick else CHECKPOINT_EVERY_TIMESTEPS,
        tb_log_dir="logs/tensorboard/phase0b_airl",
        tb_log_name=cell_name,
        ent_coef=airl_params["ent_coef"],
        normalize_reward=airl_params["normalize_reward"],
        disc_lr=airl_params["disc_lr"],
        n_disc_updates_per_round=airl_params["n_disc_updates_per_round"],
        min_std=airl_params["min_std"],
        override_ent_coef_on_resume=airl_params["override_ent_coef_on_resume"],
        reseed_on_resume=airl_params["reseed_on_resume"],
    )

    # Final artifacts -- same models/ convention as
    # phase0b_gcl_training.py's run_cell, see its comment for why this is
    # separate from experiments/results/checkpoints/. reward_net here is
    # imitation's BasicShapedRewardNet, not our own RewardNetwork class --
    # reconstruct with the same observation_space/action_space/
    # use_action=False it was built with (see irl/airl_wrapper.py) before
    # calling load_state_dict() on it.
    os.makedirs("models", exist_ok=True)
    torch.save(reward_net.state_dict(), f"models/phase0b_airl_{cell_name}_reward_net.pt")
    recovered_policy.save(f"models/phase0b_airl_{cell_name}_policy")

    expert_policy = load_policy(NANOGOAL_PATH, model_difficulty, create_env(NANOGOAL_PATH))
    expert_eval_env = create_env(NANOGOAL_PATH)
    # recovered_policy (AIRL's gen_algo) is an MlpPolicy trained on the
    # flattened Box(15,) representation, NOT the raw Dict env the expert
    # uses -- must evaluate it through the same FlattenedNanoGoalEnv
    # wrapper it was trained with, or SB3 raises an assertion error
    # immediately (verified) rather than silently misbehaving
    recovered_eval_env = FlattenedNanoGoalEnv(create_env(NANOGOAL_PATH))
    eval_seeds = [int(s) for s in rng.integers(0, 1_000_000, size=N_EVAL_SEEDS)]
    gap = sampled_recovery_gap(
        expert_eval_env, expert_policy, recovered_eval_env, recovered_policy, eval_seeds
    )

    return {"demo_stats": demo_stats, "reward_net": reward_net, "gap": gap}


def main(
    seed: int, quick: bool, n_envs: int, single_cell: str | None, fresh: bool,
    variant: str = "default", overrides: dict | None = None,
) -> None:
    os.makedirs("experiments/results", exist_ok=True)

    if single_cell is not None:
        model_difficulty, seed_mode = single_cell.split("_", 1)
        cells = [(model_difficulty, seed_mode)]
    else:
        cells = [(m, s) for m in MODEL_DIFFICULTIES for s in SEED_MODES]

    return_gap_grid = np.full((len(MODEL_DIFFICULTIES), len(SEED_MODES)), np.nan)
    success_gap_grid = np.full((len(MODEL_DIFFICULTIES), len(SEED_MODES)), np.nan)

    for model_difficulty, seed_mode in cells:
        model_path = f"{NANOGOAL_PATH}/models/ppo_nanogoal_{model_difficulty}.zip"
        if not os.path.exists(model_path):
            print(f"WARNING: {model_path} not found -- skipping '{model_difficulty}'")
            continue

        cell_name = output_name(model_difficulty, seed_mode, variant)
        print(f"=== cell {cell_name} ===")
        result = run_cell(
            model_difficulty, seed_mode, quick, n_envs, seed,
            fresh=fresh, variant=variant, overrides=overrides,
        )

        i = MODEL_DIFFICULTIES.index(model_difficulty)
        j = SEED_MODES.index(seed_mode)
        return_gap_grid[i, j] = result["gap"]["return_gap"]
        success_gap_grid[i, j] = result["gap"]["success_rate_gap"]

        print(
            f"{cell_name}: demo success rates={result['demo_stats']['success_rate']}  "
            f"return_gap={result['gap']['return_gap']:.3f}  "
            f"success_rate_gap={result['gap']['success_rate_gap']:.3f}"
        )

    if single_cell is None:
        heatmap_suffix = "" if variant == "default" else f"_{variant}"
        plot_recovery_grid_heatmap(
            return_gap_grid, MODEL_DIFFICULTIES, SEED_MODES,
            metric_name="AIRL: return gap (expert - recovered, under true reward)",
            output_path=f"experiments/results/phase0b_airl_return_gap_heatmap{heatmap_suffix}.png",
        )
        plot_recovery_grid_heatmap(
            success_gap_grid, MODEL_DIFFICULTIES, SEED_MODES,
            metric_name="AIRL: success rate gap (expert - recovered)",
            output_path=f"experiments/results/phase0b_airl_success_gap_heatmap{heatmap_suffix}.png",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument(
        "--cell", type=str, default=None,
        help="e.g. easy_easy, medium_easy_medium -- run exactly one cell instead of the full grid",
    )
    parser.add_argument(
        "--fresh", action="store_true",
        help="clear any existing checkpoint for the cell(s) being run before "
             "starting, instead of auto-resuming from it -- use this whenever "
             "hyperparameters changed since the last run of this cell",
    )
    parser.add_argument(
        "--variant", choices=sorted(VARIANTS), default="default",
        help="hyperparameter preset (see DEFAULT_PARAMS / STABILIZED_PARAMS). "
             "Non-default variants write to their own checkpoint dir and "
             "models/ files (suffix _<variant>) and never touch the default "
             "variant's.",
    )
    parser.add_argument("--ent-coef", type=float, default=None, help="override the variant's PPO ent_coef")
    parser.add_argument("--disc-lr", type=float, default=None, help="override the variant's discriminator lr")
    parser.add_argument("--n-disc-updates", type=int, default=None,
                        help="override the variant's n_disc_updates_per_round")
    parser.add_argument("--demo-batch-size", type=int, default=None, help="override the variant's demo_batch_size")
    parser.add_argument("--total-timesteps", type=int, default=None,
                        help="override the variant's (or BUDGET's) total timesteps; ignored with --quick")
    parser.add_argument("--normalize-reward", dest="normalize_reward", action="store_true", default=None,
                        help="force reward normalization on (default: the variant's setting)")
    parser.add_argument("--no-normalize-reward", dest="normalize_reward", action="store_false",
                        help="force reward normalization off")
    args = parser.parse_args()
    overrides = dict(
        ent_coef=args.ent_coef, disc_lr=args.disc_lr, n_disc_updates_per_round=args.n_disc_updates,
        demo_batch_size=args.demo_batch_size, total_timesteps=args.total_timesteps,
        normalize_reward=args.normalize_reward,
    )
    main(args.seed, args.quick, args.n_envs, args.cell, args.fresh, args.variant, overrides)