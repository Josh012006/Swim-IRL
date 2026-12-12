# AIRL on `easy_easy` — what we observed and what it tells us

*Detailed Phase 0b documentation. Read [`overview.md`](overview.md) first for
the metrics and vocabulary; the same cell under GCL is in
[`gcl_easy_easy.md`](gcl_easy_easy.md).*

AIRL is not behaving like GCL on this cell yet. This page documents what was
measured, in the order the experiments were run, what each result does and
does not support, and what is still open. **These are diagnostic experiments
on one cell with one training seed: they describe how this implementation
behaves under these settings, not a verdict on AIRL.**

![Success rate and reward-vs-policy diagnostics for GCL and the AIRL variants](figures/airl_easy_easy_summary.png)

*Left: success of the recovered policy on 30 held-out seeds (bars: rate;
whiskers: 95 % Wilson interval; dashed: expert). Right: left group, AUC of the
learned `f` alone (does the reward separate expert from recovered
transitions?); right group, share of visited states where the policy's mean
action lies outside the action bounds (computed by
`experiments/diagnose_airl_policy.py`, 60 seeds).*

| Run (easy_easy) | Success (30 seeds) | return_gap | corr. dist_goal / min_lidar |
|---|---|---|---|
| Expert | 0.833 | — | — |
| GCL (700 iterations) | 0.767 | 20.0 | −0.364 / +0.654 |
| AIRL default (180M steps) | 0.267 | 95.4 | −0.484 / +0.335 |
| AIRL stabilized (30M steps) | 0.033 | 133.3 | −0.471 / +0.635 |
| AIRL stabilized, no entropy bonus (30M) | *running — see section 4* | | |

## 1. The default run (180M steps): a policy that improves, then degrades

The first full run used `imitation`'s defaults (`ent_coef=0`, no reward
normalization, discriminator lr 1e-3, 2 discriminator updates per round,
`demo_batch_size=64`) for the 180M-step `BUDGET`. Its final policy reaches a
0.267 success rate (0.18 on a 60-seed re-evaluation of the same model; the
spread between 0.18 and 0.27 across seed sets and machines is itself a
measure of the noise on these numbers). The visual check agrees with the
numbers: the agent's behaviour is coherent rather than random, but it does
not reach the goal.

![Expert (left) vs default-AIRL policy (right), seed 1937](../experiments/results/visual_eval/phase0b_airl_easy_easy_seed1937.gif)

The TensorBoard history of this run was lost (logging was only fixed late),
so it was reconstructed from the 1M-step checkpoints
(`experiments/scan_airl_checkpoints.py`).

![Coarse scan, 20 checkpoints, 30 seeds](../experiments/results/phase0b_airl_easy_easy_checkpoint_scan_coarse.png)

![Fine scan, 20M–40M steps every 2M, 60 seeds](../experiments/results/phase0b_airl_easy_easy_checkpoint_scan_fine.png)

What the scans show:

* The success rate of the recovered policy never gets near the expert
  (best checkpoints around 0.35–0.43 against 0.73–0.83), and it declines on
  average after ~30M steps (mean 0.27 over 20–30M, 0.12 over 32–40M in the
  fine scan), with large checkpoint-to-checkpoint volatility. The early
  "0.43 peak" of the coarse scan was partly selection bias (best of 20
  checkpoints on 30 seeds); the 60-seed fine scan puts the same region at
  ≈0.3.
* The discriminator is saturated from about 10M steps (balanced accuracy
  ≈ 0.94–0.97) and the policy's standard deviation collapses to ≈ 0.03 (the
  final model: 0.017 / 0.037 on the two action dimensions).
* In the final model the expert's actions sit at a median **22σ** from the
  policy's mean (median log π ≈ −300): under the policy, the demonstrated
  behaviour is essentially impossible.
* The discriminator's accuracy (≈ 0.96) is far higher than what `f` alone
  supports (AUC 0.72–0.74). Since the logit is `f − log π`, **the
  discriminator is winning mostly through the −log π term**, i.e. by noticing
  how improbable the expert's actions are under a near-deterministic
  generator, not by reading the reward.

This is a coherent description of a *saturated* adversarial game: a
discriminator that already separates the two distributions gives the generator
a reward that is large in magnitude (≈ −87 per step at the end) and poorly
informative, while the policy has become too narrow to explore its way out.
We did **not** run the ablations that would prove this chain of causes; it is
the working hypothesis that motivated the next experiment.

## 2. The stabilized run (30M steps): four changes at once

Four changes aimed at the saturated regime were applied **together**
(`STABILIZED_PARAMS` in `experiments/phase0b_airl_training.py`; the values are
untested starting guesses, not tuned):

| Change | Value | Intended effect |
|---|---|---|
| Reward rescaling | generator reward ÷ running RMS (no mean-centering — centering would bias an episodic, terminate-on-success task toward staying alive) | O(1) reward instead of ~−90 |
| `ent_coef` | 0.01 (default 0) | keep the policy stochastic |
| Discriminator slowed | lr 3e-4 (default 1e-3), 1 update/round (default 2) | avoid the discriminator saturating early |
| `demo_batch_size` | 256 (default 64) | less noisy discriminator updates |

Result: **success 0.033 (1/30), return_gap 133** — worse than the default run.

![Training curves of the stabilized run](figures/airl_easy_easy_stabilized_training_curves.png)

*The run was interrupted and resumed twice from checkpoints; the x axis is
rebuilt from the three TensorBoard segments (approximate before 22M).*

What happened, from the training log and the diagnostic script:

* The policy's std rises from 1 to about 260 over the first ~15M steps and
  never comes back (action bounds are ±1). In the first 2.9M steps, while the
  discriminator is at chance (accuracy ≈ 0.5, so the reward carries almost no
  signal), the std is already growing, which is what an unopposed entropy
  bonus would do.
* The mean action leaves the action box too: ≈ 600 on dimension 0, and the
  mean is out of bounds at essentially every visited state (the default
  model: 5 %). After clipping, the environment receives the same bang-bang
  action regardless of small changes in the mean, so the reward cannot
  improve the policy any more. Training-time success stays at ≈ 0.01–0.02.
* The discriminator now reaches 0.88 accuracy instead of 0.97 — the slowed
  discriminator did stop it from saturating.
* **The learned reward is better, not worse.** The AUC of `f` alone rises from
  0.74 to **0.91**, the expert's actions are at ≈ 1.3σ instead of 22σ under
  the policy (the policy is broad now), and the component correlations
  (−0.47 / +0.64) are comparable with GCL's. The mean learned `f` on expert
  transitions is −11.7 against −15.9 on the policy's.

![Expert (left) vs stabilized-AIRL policy (right), seed 2314](../experiments/results/visual_eval/phase0b_airl_easy_easy_stabilized_seed2314.gif)

![Learned reward vs distance-to-goal and obstacle distance, stabilized run](../experiments/results/phase0b_airl_easy_easy_stabilized_final_reward_components.png)

**How to read it.** The outcome is consistent with the entropy bonus being the
culprit (with a rescaled O(1) reward that is still uninformative early on,
the bonus is relatively large and nothing opposes it),
but the four changes were bundled, so this run cannot attribute anything to
any single one. What it does show is that the **reward and the policy can come
apart in this setup**: a reward that separates expert from non-expert
transitions (AUC 0.91) coexisting with a generator that cannot use it. That
separation is the reason the second experiment is designed as below, and the
reason a "does the learned reward itself work" test (next-steps item 1) is
more informative than the generator's score.

## 3. What the stabilized run does and does not show

*Supported by the measurements:*
the stabilized policy is saturated (std ≈ 260, mean action ≈ 600);
the discriminator no longer saturates; `f` separates expert from policy
transitions better than in the default run.

*Hypotheses, not tested:*
that `ent_coef=0.01` caused the std explosion (the first 3M steps are
suggestive, no ablation yet); that the other three changes are responsible for
the better reward; that clipping makes the saturated policy irrecoverable.

*Not yet measured:* variance across training seeds; whether the better reward
yields a good policy when trained on it in isolation; the other cells of the grid.

## 4. Next experiment: the same configuration without the entropy bonus

`stabilized_noent` is **identical to `stabilized` except `ent_coef = 0`**
(`STABILIZED_NOENT_PARAMS`; a unit test pins that it differs by this field
only). Its outputs carry the suffix `_stabilized_noent`
(`models/phase0b_airl_easy_easy_stabilized_noent_*`,
`logs/tensorboard/phase0b_airl_easy_easy_stabilized_noent/`) and it cannot
touch the other runs' files. Same 30M-step budget.

Reading it together with section 2 (one-field difference, so the pair
isolates the entropy bonus' effect *given* the three other changes; the
three other changes' effect is read relative to the default run):

* If the policy no longer explodes and success rises clearly above the default
  run's range (≈0.2–0.35 on these metrics), the entropy bonus was a main
  cause of the saturation and rescaling + slowed discriminator + larger batch
  help on their own.
* If the policy stays well-behaved but success does not move, the remaining
  limitation is not the entropy bonus; the AUC and policy diagnostics
  indicate whether it lies in the reward or in the generator.
* If it saturates anyway, the cause lies elsewhere (e.g. the unbounded
  Gaussian policy interacting with action clipping, regardless of the bonus).

Launch it with the flag file (`train_airl_easy_easy_stabilized_noent=true`,
`fresh_…=true`); evaluate it with the commands in [`overview.md`](overview.md#6-reproducing)
using `--cell easy_easy_stabilized_noent`. This page and the README will be
updated with its numbers.

## 5. Caveats common to all the above

* One training seed per configuration; the default run's own final-model
  success changes by 0.1 between seed sets and machines.
* AIRL runs with `allow_variable_horizon=True`; episode length can encode
  reward-relevant information (successes are short), so "short = expert" is a
  shortcut available to the discriminator (see the README's Limitations).
* Only the generator's policy has been evaluated, not a policy retrained on the
  frozen recovered reward ([`overview.md`](overview.md#5-two-levels-of-testing-a-recovered-reward)).
