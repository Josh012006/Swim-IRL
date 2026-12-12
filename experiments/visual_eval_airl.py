"""Visual consistency check for an AIRL cell's FINAL result -- the AIRL
counterpart of experiments/visual_eval_gcl.py (same rendering mechanism,
same seed drawing, same side-by-side GIF layout: left = expert, right =
recovered policy), reusing its helpers.

The one real difference: AIRL's recovered policy (gen_algo, an MlpPolicy)
was trained on FLATTENED Box(15,) observations
(irl.airl_wrapper.FlattenedNanoGoalEnv), while the render env returns
NanoGoal-RL's native Dict observations -- so the recovered policy is
wrapped to flatten each observation before predict(), exactly as
sim.nanogoal_adapter.flatten_observation does in training.

With the same --n-seeds / --seed as visual_eval_gcl.py (defaults: 6 / 0),
the SAME world seeds are drawn, so GCL's and AIRL's GIFs can be compared
seed by seed. Purely local and read-only on models/: no git operations.

Usage:
    python -m experiments.visual_eval_airl --cell easy_easy
    python -m experiments.visual_eval_airl --cell easy_easy --seed_value 2314 1937
Output: experiments/results/visual_eval/phase0b_airl_{cell}_seed{S}.gif
"""
import argparse
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import torch
from stable_baselines3 import PPO

from sim.nanogoal_adapter import SEED_MODE_PROPORTIONS, flatten_observation, load_policy
from experiments.visual_eval_gcl import (
    MODELS_DIR, NANOGOAL_PATH, OUTPUT_DIR,
    make_render_env, pick_seeds, play_episode, side_by_side,
)


class FlattenedObsPolicy:
    """Adapts an MlpPolicy trained on flattened observations to the native
    Dict observations the render env returns."""

    def __init__(self, policy: PPO):
        self.policy = policy

    def predict(self, obs, deterministic: bool = True):
        return self.policy.predict(flatten_observation(obs), deterministic=deterministic)


def main(cell: str, seed_values: list[int] | None, n_seeds: int, rng_seed: int,
         fps: int, stride: int) -> None:
    torch.set_num_threads(1)
    model_difficulty, seed_mode = cell.split("_", 1)
    # cell may carry a variant suffix (phase0b_airl_training.output_name), e.g. "easy_stabilized_noent":
    # keep the longest known seed_mode that prefixes it.
    for known in sorted(SEED_MODE_PROPORTIONS, key=len, reverse=True):
        if seed_mode == known or seed_mode.startswith(known + "_"):
            seed_mode = known
            break
    if seed_mode not in SEED_MODE_PROPORTIONS:
        raise ValueError(f"Unknown seed_mode '{seed_mode}' in cell '{cell}'")

    env = make_render_env(NANOGOAL_PATH)
    expert_policy = load_policy(NANOGOAL_PATH, model_difficulty, env)
    recovered_policy = FlattenedObsPolicy(
        PPO.load(str(MODELS_DIR / f"phase0b_airl_{cell}_policy"), device="cpu")
    )

    seeds = seed_values if seed_values else pick_seeds(cell, n_seeds, rng_seed)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Cell '{cell}' (AIRL): {len(seeds)} seed(s): {seeds}\n")
    print(f"{'seed':>8} | {'expert':^28} | {'recovered':^28}")
    n_expert_ok = n_recovered_ok = 0
    original_cwd = os.getcwd()
    os.chdir(NANOGOAL_PATH)  # NanoEnv loads its sprites relative to this folder
    try:
        for seed in seeds:
            expert = play_episode(env, expert_policy, seed)
            recovered = play_episode(env, recovered_policy, seed)
            n_expert_ok += expert["success"]
            n_recovered_ok += recovered["success"]
            print(
                f"{seed:>8} | ok={str(expert['success']):<5} steps={expert['steps']:<4} "
                f"R={expert['return']:>8.1f} | ok={str(recovered['success']):<5} "
                f"steps={recovered['steps']:<4} R={recovered['return']:>8.1f}"
            )
            frames = side_by_side(expert, recovered, stride, recovered_label="AIRL-RECOVERED")
            path = OUTPUT_DIR / f"phase0b_airl_{cell}_seed{seed}.gif"
            frames[0].save(
                path, save_all=True, append_images=frames[1:],
                duration=int(1000 / fps), loop=0,
            )
    finally:
        os.chdir(original_cwd)

    env.close()
    print(
        f"\nSuccess on these seeds: expert {n_expert_ok}/{len(seeds)}, "
        f"recovered {n_recovered_ok}/{len(seeds)}. GIFs in experiments/results/visual_eval/"
    )
    print("Too few seeds for statistics -- see evaluate_final_airl_model.py for the "
          "30-seed numbers; this is a visual sanity check only.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cell", required=True, help="e.g. easy_easy")
    parser.add_argument("--seed_value", type=int, nargs="+", default=None,
                        help="exact world seed(s); overrides --n-seeds")
    parser.add_argument("--n-seeds", type=int, default=3,
                        help="how many held-out seeds to draw if --seed_value is not given")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for drawing held-out seeds")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--frame-stride", type=int, default=1,
                        help="keep every k-th frame (>1 gives smaller GIFs)")
    args = parser.parse_args()
    main(args.cell, args.seed_value, args.n_seeds, args.seed, args.fps, args.frame_stride)
