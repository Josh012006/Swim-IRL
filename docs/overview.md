# What we are testing in Phase 0b, and how to read it

*Detailed documentation. The README carries the project's objective and the
headline results; this folder keeps the reasoning and the evidence.*

| Page | Content |
|---|---|
| **this page** | the question Phase 0b asks, the testbed, the metrics, the vocabulary |
| [`gcl_easy_easy.md`](gcl_easy_easy.md) | what GCL recovered on `easy_easy`, with the figures and GIFs |
| [`airl_easy_easy.md`](airl_easy_easy.md) | what AIRL did on the same cell, the diagnostics, the stabilization experiments |
| [`next_steps.md`](next_steps.md) | open questions and the planned order of work |

## 1. Why a simulation before the worm

The project's goal is to infer, from real *C. elegans* trajectories, a reward
under which the observed behaviour is *as if* optimal (see the README's
Objective; this is an explicit as-if model, never "the worm's true reward").
IRL is ill-posed, so a method that returns *a* reward on real data proves
nothing by itself: we cannot tell a good method from a bad one when the
ground truth is unknown. Phase 0 therefore runs each method on a simulated
agent whose reward **we chose**, and asks whether the pipeline gets back
something that explains the behaviour. Phase 0a did this on a tabular
gridworld with linear MaxEnt IRL. Phase 0b repeats it on a **continuous**
environment, with the two methods that scale to continuous state: GCL
(sampling-based MaxEnt IRL) and AIRL.

No real data is touched until both are validated (the README's rule).

## 2. The testbed

[NanoGoal-RL v2](https://github.com/Josh012006/NanoGoal-RL/tree/v2) (a
2D nano-robot reaching a goal among obstacles; submodule in
`external/NanoGoal-RL`). Its PPO-trained policies play the **expert**; their
successful episodes are the **demonstrations**. The reward the expert was
trained on is the **ground truth** that the IRL method must not see.

The 2×2 grid is `model_difficulty` ∈ {easy, medium} × `seed_mode` ∈ {easy,
easy_medium} (`hard` was dropped, see the README's Limitations). Everything so
far concerns one cell, **`easy_easy`**.

Observation (15 numbers): agent state, motion, goal offset and lidar readings.
Action: two continuous values in [−1, 1]. Both recovered rewards are
**state-only** (`r(s)`; for AIRL `use_action=False`), a documented
simplification.

## 3. The two methods, in one paragraph each

**GCL** learns a reward network by maximum-entropy IRL: raise the reward of
demonstrated trajectories, lower it on trajectories sampled by a policy that
is itself being trained (PPO) on the current reward. Importance weights
correct for the sampler not being the optimal policy (`irl/gcl.py`; their
three versions and the clipping compromise are in the README's Limitations).

**AIRL** (via the `imitation` library) trains a discriminator
`D = exp f / (exp f + π)` to separate expert from generator transitions, while
the generator PPO is rewarded with the discriminator's log-odds. The reward
network is `f(s, a, s')`; the *recovered reward* is its base term, and the
discriminator's logit is `f(s,a,s') − log π(a|s)`, which means **the policy
itself is an input of the discriminator**. This matters below.

## 4. The metrics

All computed on held-out world seeds (30 for final evaluations; 60 for the
diagnostic scans), with deterministic rollouts.

* **Success rate / `success_rate_gap`** — fraction of episodes reaching the
  goal for the recovered policy, versus the expert on the same seeds.
* **`return_gap`** — expert's mean *true-reward* return minus the recovered
  policy's (`eval/recovery_continuous.sampled_recovery_gap`). It is the
  continuous analogue of Phase 0a's EVD. Not guaranteed ≥ 0: the expert is
  imperfect.
* **Reward-component correlations** — the recovered reward against
  distance-to-goal (expected negative) and nearest-obstacle distance
  (expected positive). A qualitative sanity check, weak by construction
  because the true reward is strongly non-linear.
* **AUC of `f` alone** (AIRL diagnostics) — probability that the learned
  reward ranks an expert transition above a recovered-policy transition.
  Measures whether *the reward* is informative, independently of what the
  policy does with it. 0.5 = no information.
* **Share of states with the mean action out of bounds** — whether the
  Gaussian policy's mean has left the action box [−1, 1]. When it has, the
  environment sees the same clipped action wherever the mean moves, so the
  reward carries no gradient for the mean any more.

Statistical note: with 30 seeds a success rate carries a ±0.09 standard error
(95 % Wilson intervals are in the figures); 60 seeds give ±0.06. Training was
run with a **single training seed** per configuration, so differences smaller
than the seed-to-seed spread (unmeasured) must not be over-read.

## 5. Two levels of testing a recovered reward

What the numbers so far evaluate is the policy produced **inside the
method's own loop**, trained only on the learned reward (never on the true
one). A stricter and cleaner test — **freeze the recovered reward, train a
brand-new policy from scratch on it in the real environment, and evaluate
that** — separates "the reward is good" from "the adversarial/iterative
training dynamics are well-behaved". It has not been run for either method and
is the first item of [`next_steps.md`](next_steps.md). It matters most for
AIRL, whose reward can be good while its generator is not (section 3 of
[`airl_easy_easy.md`](airl_easy_easy.md)).

## 6. Reproducing

Every figure on these pages is regenerated from committed artifacts:

```bash
python -m experiments.evaluate_final_gcl_model  --cell easy_easy --n-component-episodes 100
python -m experiments.evaluate_final_airl_model --cell easy_easy_stabilized
python -m experiments.diagnose_airl_policy      --cell easy_easy_stabilized --n-seeds 60
python -m experiments.visual_eval_airl          --cell easy_easy_stabilized --n-seeds 6
python -m experiments.plot_airl_diagnostics --summary
python -m experiments.plot_airl_diagnostics --training-curves easy_easy_stabilized --segment-starts-m 0 2 21.99
```

(`--cell` takes the run's output name: plain `easy_easy` is the default AIRL
configuration, a suffix names a variant — see
`experiments/phase0b_airl_training.py`.)
