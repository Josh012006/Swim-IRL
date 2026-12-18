# Next steps

*Ordered by how much each one tells us per unit of compute. Nothing here is
done unless stated; see [`airl_easy_easy.md`](airl_easy_easy.md) for what has
been measured.*

## Done since the last update

**AIRL `stabilized_noent` on `easy_easy` (30M steps)** — the stabilized
configuration with `ent_coef = 0`. Result and reading in
[`airl_easy_easy.md`](airl_easy_easy.md#3-the-same-configuration-without-the-entropy-bonus-stabilized_noent):
the entropy bonus explains the policy saturation, but the three other changes
alone did not improve behaviour (success 0.10) and did not reproduce the
stabilized run's better reward. A checkpoint scan of the run (same protocol as
the default run's) shows a slow, steady improvement but, at matched steps, the
default is ahead (0.35 vs 0.13 at 30M). The default AIRL configuration is the
one retained for now.

## Testing the plateau hypothesis (H1) — first results, next launch

### Results of the two `branch28` arms (launched 2026-12-17, finished 2026-12-18)

![branch28 ctrl vs std01](figures/airl_branch28_training_curves.png)

*Training-log curves, 100-iteration rolling means (0.4M steps), generator's own
stochastic rollouts on seeds from the training pool; not the held-out protocol.
`std01` is stitched across an interruption at ≈ 32M (resume worked).*

| Arm (28M → 40M) | std | training success 28–32M | 34–40M | last 1M | held-out success at 40M (60 seeds, deterministic) | AUC of `f` | disc. acc. |
|---|---|---|---|---|---|---|---|
| `branch28_ctrl` (no change) | 0.066–0.099 | 0.62 | 0.74 | 0.75 | **0.333** | 0.75 | 0.93 |
| `branch28_std01` (floor 0.1) | 0.098–0.112 | 0.76 | 0.45 | 0.22 | **0.050** | 0.63 | 0.91 |
| default run, same step (fine scan) | 0.059 | — | — | — | 0.083 (36M 0.10, 38M 0.10) | 0.66 | 0.92 |

Reading, restricted to what these two runs show (one seed each):
* **The control did not reproduce the decline.** It resumed from the same
  28M checkpoint with the same hyper-parameters, its std fell to default-like
  values (0.07), and its success kept rising (training 0.53 → 0.75; held-out
  0.33 at 40M vs 0.08 for the original run). Under the rule fixed beforehand,
  the test has no room: the decline of the default run was **not reproducible**
  from its own 28M checkpoint, so `branch28_*` is **inconclusive for H1**. A
  collapsed std (0.07) and a saturated discriminator (0.93) are therefore not
  sufficient to produce the plateau within these 12M steps.
* **The std floor did not help; it ended worse than the control.** It kept the
  discriminator less saturated (0.88 vs 0.94 over 28–34M) and success was high
  (0.75–0.78) until ≈ 36M, then dropped to 0.24 within 4M steps (episodes
  ≈ 365 → ≈ 620 steps, return +61 → −12) while its std stayed at the floor. That
  is a collapse of its own, with the std unchanged, so it is a counter-example
  to "std too small ⇒ failure" for this arm, not a confirmation of the reverse.
  Whether it is an instability of resumed AIRL training generally or an effect
  of the floor cannot be told from one seed per arm.
* The pre-specified rule uses the 34/36/38/40M checkpoints; only the 40M
  endpoint is available from the repo (checkpoints stay on the runner). The
  scan command is in the launch section below.
* Side note: `branch28_ctrl`'s `progress.csv` is empty. A service restart
  (≈ 06:33 UTC on 18 Dec) re-entered the already finished control arm, which
  opened a logger and wrote an empty file; the TensorBoard event files are
  intact and `experiments/export_branch_timeline.py` rebuilds the per-arm
  timelines from them (`*_training_timeline.csv`).

### Decision for the remaining arms

* `branch28_ent1e3` is **held**: it starts from the same 28M checkpoint,
  where the control shows nothing to prevent.
* `branch60_std01` is **launched**: its reference is the default run's own
  plateau (62–70M checkpoints), not the control, so the rule above applies as
  written (supported if ≥ 0.25 held-out, not supported if ≤ 0.15). Caveat from
  the `branch28` result: this reference is itself a single run.

### Design (as prepared)

**Hypothesis H1.** The default run's plateau (success 0.1–0.2 from ~36M steps)
is caused by its collapsed policy std (≈ 0.03) and saturated discriminator
(≈ 0.96). Evidence so far is correlational and from one run: the only run that
improved steadily (`stabilized_noent`) did so while its std rose again from
0.03 to ~0.1 and its discriminator relaxed. An intervention tests it:
resume a **copy** of one default-run checkpoint, change one thing, compare with
an arm that changes nothing (the `branch*` variants of
`experiments/phase0b_airl_training.py`, `BRANCH_VARIANTS`).

| Variant | Starts from | Runs to | Change | New steps (≈ at 130 steps/s) |
|---|---|---|---|---|
| `branch28_ctrl` | default @ 28M | 40M | none (same seed as the other arms) | 12M (≈ 26 h) |
| `branch28_ent1e3` | default @ 28M | 40M | `ent_coef = 1e-3` | 12M (≈ 26 h) |
| `branch28_std01` | default @ 28M | 40M | policy std floored at 0.1 after every round | 12M (≈ 26 h) |
| `branch60_std01` | default @ 60M | 70M | std floored at 0.1 | 10M (≈ 21 h) |

28M is where the default's success was still 0.30 (fine scan, 60 seeds) before
falling to 0.08–0.17 over 32–40M, so a change that prevents the fall shows
within 12M steps; 60M is inside the plateau. The control arm is what makes the
treated arms readable: run-to-run spread is large (see
[`airl_easy_easy.md`](airl_easy_easy.md)). The std floor manipulates the
quantity under test directly; the entropy bonus only pushes on it (at 0.01 it
exploded the std to ≈ 260 in `stabilized`, so watch the std of the 1e-3 arm
in TensorBoard and stop it if it exceeds ~1). 0.1 is where `noent` was
improving: one value, not a dose–response.

**Decision rule, fixed before any result** (heuristic thresholds, 60 seeds per
checkpoint, mean over the even-numbered checkpoints 34, 36, 38, 40M; the default's
own scan gives 0.167, 0.167, 0.10, 0.083 there):
* the control arm must reproduce the decline (mean ≤ 0.20); otherwise the
  decline of the original run was not reproducible and the test has no room —
  report it as inconclusive;
* H1 is **supported** by an arm if its mean exceeds the control's by ≥ 0.10 and its
  last checkpoint is not below its 28M start; **not supported** if the
  difference is < 0.05 (the std is then not what limits success on this
  horizon); in between, inconclusive. For `branch60_std01` (62–70M, even
  checkpoints) the reference is the default's plateau, 0.07–0.20: supported if
  ≥ 0.25, not supported if ≤ 0.15.
* One seed per arm: a "supported" result is evidence for one more run, not a
  proof. Also read the same checkpoints' reward diagnostics (AUC of `f`,
  discriminator accuracy) with the scan.

**To launch / scan** (on the push that sets the flags, the runner runs the variants one
after the other, in the order of the list above): edit
`.github/ci/train_phase0b.flag`, set `train=true` and, for each wanted arm,
`train_airl_easy_easy_<variant>=true` (the flags `fresh_…` stay `false`: a
branch resumes its own checkpoints after an interruption; `--fresh` would
re-branch from the default run's copy). The default run's checkpoints must be
on the runner (`experiments/results/checkpoints/airl_easy_easy/`, gitignored):
the variant copies `*_ts28000000*` / `*_ts60000000*` from there and stops with
an explicit error if they are missing. Then scan each arm (the default's fine
scan used the same 60 seeds):

```bash
python -m experiments.scan_airl_checkpoints --cell easy_easy_branch28_ctrl --n-checkpoints 40 --n-seeds 60
python -m experiments.scan_airl_checkpoints --cell easy_easy_branch28_std01 --n-checkpoints 40 --n-seeds 60
```
(run these while no training is going on, or accept that they slow the
running arm: the runner has 2 vCPUs.)

The Adam state of the discriminator is not checkpointed, so every resume
restarts it — in every arm alike, including the control.

## Short term — understanding AIRL on `easy_easy`

1. **Test the recovered reward on its own** (now the priority: the stabilized
   reward is the best of the three AIRL rewards by AUC and correlation, yet
   its generator failed; this test says whether it is a usable reward). Freeze the AIRL base reward
   (and the GCL one for the same comparison), train a brand-new PPO policy
   from scratch on it in the real environment, evaluate it on the held-out
   seeds. This removes the adversarial dynamics from the question "is the
   reward good?". It is cheap (a standard PPO run, no discriminator) and
   directly relevant: the stabilized reward separates expert from non-expert
   transitions (AUC 0.91) while its own generator fails.
2. **Keep the default configuration and probe its plateau.** Its success
   sits near 0.2 from ~40M with std ≈ 0.03 and a saturated discriminator,
   while `noent` improved as its std rose again. Prepared above (hypothesis
   H1: control arm, entropy bonus 1e-3, std floor), to be compared with the
   same checkpoint-scan protocol.
   (The train/held-out gap of the default run is explained by the seed
   distribution, not by stochastic vs deterministic actions: see
   [`airl_easy_easy.md`](airl_easy_easy.md#why-the-training-success--038-is-about-twice-the-held-out-success).)
3. **Several training seeds first, then ablations.** One run per arm is
   inside the run-to-run spread (two runs of the same configuration already
   differ). Repeat the default and `stabilized_noent` configurations over
   several seeds before reading further single-run ablations (a small
   `ent_coef` such as 1e-3; one change at a time among rescaling, slowed
   discriminator, larger demo batch). Use the existing `--ent-coef --disc-lr
   --n-disc-updates --demo-batch-size --normalize-reward` overrides of
   `experiments/phase0b_airl_training.py`.
4. **Keep the policy inside the action box.** A squashed (tanh) Gaussian or a bounded `log_std` removes the regime where
   clipping flattens the reward gradient. This changes the policy class
   relative to GCL's, so it must be documented as such.
5. **Several training seeds** for the retained configurations, to measure the
   seed-to-seed spread against which differences must be judged.
6. **Understand the restart.** The noent run restarted from scratch once
   (a first 13.4M-step process was abandoned); check the training VM's service
   log to see whether a fresh-start flag can wipe progress on a restart, since
   the earlier stabilized run resumed from its checkpoints.
7. **Check the variable-horizon shortcut**: does the discriminator use episode
   length ("short = expert")? A discriminator evaluated on length-matched
   segments would tell.

## Medium term — finishing Phase 0b

* GCL and AIRL on the remaining cells (`easy_medium` seed mode, `medium`
  model), with the same evaluation and diagnostics.
* Report the reward-component correlations and partial dependence for the
  retained runs side by side, and investigate the inverted-U partial-dependence
  shapes seen in GCL (genuine structure vs off-manifold artifact).
* Close Phase 0b with the criterion stated in the README: both methods
  validated, evaluated separately.

## Later — toward the worm

* Phase 1: state/action representation and features for *C. elegans*
  (including the memory diagnostic — a memoryless state may be structurally
  insufficient).
* Phase 2: a real trajectory dataset of active swimmers, cleaning pipeline,
  IRL with the method(s) that passed Phase 0b.
* Phase 3: confront the inferred reward with the known mechanism
  (pirouette / weathervane): does the temporal-derivative feature dominate?
* Phase 4: robustness and transfer to other individuals and conditions.

Longer-term extensions are listed in the README's Future work.
