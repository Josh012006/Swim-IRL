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
| AIRL stabilized, no entropy bonus (30M) | 0.100 | 94.2 | −0.149 / +0.252 |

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

### Why the training success (≈ 0.38) is about twice the held-out success

During the last 5M steps the generator's own rollouts succeed ≈ 38 % of the
time, while the same final model scores 0.18–0.27 with the evaluation scripts.
Two differences exist between the measurements, and the final model was
evaluated on 200 seeds for each combination
(`experiments/eval_seed_distribution_gap.py`):

| | Seeds from the training pool (`easy`) | Arbitrary seeds (the evaluation scripts' draw) |
|---|---|---|
| Expert | 0.99 (0.96–1.00) | 0.70 (0.63–0.75) |
| Recovered policy, deterministic (mean action) | 0.39 (0.33–0.46) | 0.26 (0.20–0.32) |
| Recovered policy, stochastic (sampled actions) | 0.42 (0.35–0.49) | 0.25 (0.19–0.31) |

* **Stochastic vs deterministic does not matter** (0.42 vs 0.39 and 0.25 vs
  0.26, well inside the intervals): the policy's std is ≈ 0.03.
* **The seed distribution does.** Training draws every episode's seed from the
  held-out `easy` pool (`SeedModeEnv`); the evaluation scripts draw integers
  at random, which includes layouts outside that pool, where even the expert
  succeeds only 70 % of the time (0.83 and 0.73 on the 30- and 60-seed
  evaluations: the spread between seed sets is sampling noise). The 0.38 of
  the training log is the pool figure, not a different action rule.
* **Relative to the expert the policy is at the same place on both
  distributions** (0.39 / 0.99 ≈ 0.39 and 0.26 / 0.70 ≈ 0.37): the gap is not
  an artefact of one seed set. All methods (GCL included) are evaluated on the
  same arbitrary seeds, so comparisons between them stand; absolute success
  rates in this documentation are on that distribution, and a second column on
  pool seeds would match each cell's `seed_mode`.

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

## 3. The same configuration without the entropy bonus (`stabilized_noent`)

`stabilized_noent` is **identical to `stabilized` except `ent_coef = 0`**
(`STABILIZED_NOENT_PARAMS`; a unit test pins that it differs by this field
only; outputs carry the suffix `_stabilized_noent` and cannot touch the other
runs' files; same 30M-step budget). It tests the entropy-bonus hypothesis, and
read against the default run it shows what rescaling + slowed discriminator +
larger demo batch bring on their own.

![Training curves of the stabilized_noent run](figures/airl_easy_easy_stabilized_noent_training_curves.png)

*Curves of the complete 30M-step process (see the note on the restart below).*

**Result: success 0.100 (3/30; 0.133 on 60 seeds), return_gap 94.2.**

![Expert (left) vs noent-AIRL policy (right), seed 2314: it heads to the goal, then circles next to it](../experiments/results/visual_eval/phase0b_airl_easy_easy_stabilized_noent_seed2314.gif)

What was measured:

* **The std no longer explodes.** It falls from 1 to ≈ 0.03 by ~10M steps then
  drifts back to ≈ 0.1 (final 0.088 / 0.077 on the two dimensions); the mean
  action is out of the bounds at 11 % of visited states (stabilized run: 100 %,
  default: 5 %). This is the outcome the entropy-bonus hypothesis predicted.
* **The discriminator saturates again.** Accuracy ≈ 0.95–0.99 between 5M and
  20M steps (the default run's regime), easing to ≈ 0.84–0.89 over the last
  5M. Reconstructed accuracy of the final model 0.92; the expert's actions sit
  at ≈ 4.8σ from the policy (default 22σ, stabilized 1.3σ).
* **The better reward of the stabilized run is not reproduced.** AUC of `f`
  alone is 0.66 (default 0.74, stabilized 0.91) and the correlations with
  goal distance / obstacle proximity are −0.15 / +0.25 (stabilized −0.47 /
  +0.64, GCL −0.36 / +0.65).
* **Behaviour: it navigates, then stalls.** On the 6 replayed seeds it reaches
  the goal once (seed 3817, 285 steps); on the other five it crosses the map
  towards the goal and avoids obstacles, but then circles or jitters in a small
  region and runs to the 802-step timeout (GIF above; the seed-1937 episode
  ends jittering beside an obstacle). Its mean true return on 60 seeds is
  −5.1, against −38.6 for the default run's *final* model and −78.9 for the
  stabilized one — but the default's final model is a late, degraded
  checkpoint; compared at matched steps (below) the two runs are close on
  return and the default is ahead on success.
* **It was still improving at the end.** Training-time success by 5M-step
  block: 0.08, 0.05, 0.10, 0.10, 0.13, 0.19; mean true return ≈ −10 over the
  last 4M steps. Whether more steps would continue the trend is unknown (the
  180M default run did not improve with budget, but it is a different regime).

### Same metric, same steps: the `noent` checkpoint scan

The comparisons above set `noent`'s training curves against the default run's
scans, which are not the same kind of measurement. To compare like with like,
every 1M-step checkpoint of `noent` was scanned with the script used for the
default run (`experiments/scan_airl_checkpoints.py`: deterministic rollouts on
held-out seeds, same metrics; 60 seeds, whose first 30 are the coarse-scan seeds).

![Default vs no-entropy-bonus checkpoints, 0–40M steps](figures/airl_default_vs_noent_checkpoint_scan.png)

*Open diamonds: the default run's fine scan (60 seeds, every 2M from 20M);
filled circles: its coarse scan (30 seeds). Bands in (a): 95 % Wilson intervals.
The default's coarse scan continues to 180M (see the figure under section 1).
Per-checkpoint data:
[`noent` CSV](../experiments/results/phase0b_airl_easy_easy_stabilized_noent_checkpoint_scan.csv).*

* **At matched steps the default is ahead on success.** 10M: 0.33 (30 seeds)
  vs 0.05; 20M: 0.37 (60 seeds) vs 0.10; 30M, both on 60 seeds: 0.35
  (95 % interval 0.24–0.48) vs 0.13 (0.07–0.24). Over the six checkpoints the two
  scans share (20, 22, …, 30M; 60 seeds each) the mean success is 0.27 vs 0.12.
  The default then falls to 0.1–0.17 from ~32M.
* **On mean return the two are close at 60 seeds** (−9 vs −20 over the same six
  checkpoints). The default's high returns at 20M and 29M (+27, +30) come from
  the 30-seed coarse scan and are not reproduced by the 60-seed re-scan at the
  same checkpoints (+13, −18), so they are partly noise.
* **`noent` improves steadily, slowly.** Mean success 0.03 over its first ten
  checkpoints (1–10M) and 0.12 over the last ten (21–30M); mean return −58
  → −18; peak 0.22 at 26M, 0.13 at 30M. This is the trend visible in the
  training curves, now confirmed on held-out seeds with deterministic
  rollouts. The default instead rises faster (≈0.33 by 10M) and then declines.
* **`noent` passes through an extreme saturation, then leaves it.** At 5–6M
  the discriminator reaches 0.995 accuracy while the AUC of `f` alone drops to
  0.22–0.24, *below* chance (the reward ranks recovered transitions above the
  expert's: the discriminator wins entirely through the `−log π` term). From
  ~16M the policy's std rises again (0.03 → 0.13 at 26–27M), the discriminator
  accuracy relaxes (0.97 → 0.89) and success and return rise. Across its 30
  checkpoints, return correlates with std (Spearman ρ = 0.59), with the expert's
  median |z| (ρ = −0.54) and with discriminator accuracy (ρ = −0.45), but not
  with the AUC of `f` (ρ = 0.13). Checkpoints of one run are autocorrelated, so
  these are descriptive, not tests. In the default run's 20 coarse checkpoints
  none of these correlates with return (all |ρ| ≤ 0.07).

**Restart note.** The first process of this run (13.4M steps) was abandoned and
the service restarted from scratch (the last event file starts again at
step 1 with a full 30M-step budget); only the second, complete process is
analysed above. I did not establish why the restart began a fresh run —
the `stabilized` run had resumed from its checkpoints after interruptions. The
abandoned attempt is nonetheless informative about variance (next point), and
its logs remain in the event files.

## 4. What the two stabilized runs show together

*Supported by the measurements:*

1. **The entropy bonus (0.01) is what made the policy saturate.** Same
   configuration, std ≈ 260 with it and ≤ 0.13 without it. One run per arm,
   but the effect is two orders of magnitude and the first 3M steps of the
   stabilized run (discriminator at chance) already showed the drift.
2. **Rescaling + slowed discriminator + larger batch did not, by themselves,
   speed up learning; at matched steps `noent` is behind the default.** On the
   same scan metric, `noent` has 0.13 success at 30M against 0.35 for the
   default's checkpoint (intervals 0.07–0.24 and 0.24–0.48, which touch), and
   0.12 vs 0.27 averaged over six shared checkpoints. The discriminator
   saturates earlier and harder (0.995 at 5M). The default's *final* model
   (0.27) and `noent`'s final model (0.10–0.13) are not the right pair to
   compare: the default had degraded by 180M.
3. **The good reward of the stabilized run came with the saturated, very
   noisy policy, not with the other three changes.** The same three changes
   without the entropy bonus gave a *worse* reward than the default (AUC 0.66
   vs 0.74).
4. **Run-to-run variance is large.** The abandoned first attempt of
   `stabilized_noent` (same configuration) at the same iterations (≈ 11.5M–13.4M
   steps) had a training success of 0.03 and std 0.02, against 0.13 and 0.04 for
   the complete run. Combined with the default run's 0.18–0.27 across seed
   sets, differences of ~0.1 in success between configurations cannot be
   attributed to the configuration with one run each.

*Hypotheses, not tested:*

* that the default run's plateau near 0.2 reflects staying in the saturated
  regime (std ≈ 0.03, discriminator ≈ 0.96) from ~65M onward, whereas
  `noent` improves once its std rises again and its discriminator relaxes —
  within-run correlations only; a small `ent_coef`, or a std floor, would test it;

* that the stabilized run's high AUC reflects the generator's broad, noisy
  samples acting as rich negatives for the discriminator (so `f` is forced to
  read states rather than action sharpness) — i.e. reward quality and policy
  noise are coupled in this setup;
* that a small but non-zero entropy coefficient, or a policy kept inside the
  action bounds, gives the useful part of that regime without the saturation;
* that clipping makes a saturated policy irrecoverable;
* that the 30M budget truncates the noent run's improvement.

*Not yet measured:* training-seed variance (needed to read any of the above
quantitatively); whether the stabilized reward yields a good policy when a
fresh policy is trained on it in isolation — the cleanest test of the second
hypothesis and the first item of [`next_steps.md`](next_steps.md); the other
cells of the grid.

## 5. Caveats common to all the above

* One training seed per configuration (plus one abandoned partial run of
  `stabilized_noent`, which already differs notably from the completed one);
  the default run's own final-model success changes by 0.1 between seed sets
  and machines.
* AIRL runs with `allow_variable_horizon=True`; episode length can encode
  reward-relevant information (successes are short), so "short = expert" is a
  shortcut available to the discriminator (see the README's Limitations).
* Only the generator's policy has been evaluated, not a policy retrained on the
  frozen recovered reward ([`overview.md`](overview.md#5-two-levels-of-testing-a-recovered-reward)).
