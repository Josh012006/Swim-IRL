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

## Prepared, not yet launched — testing the plateau hypothesis (H1)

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

**To launch** (on the push that sets the flags, the runner runs the variants one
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
```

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
