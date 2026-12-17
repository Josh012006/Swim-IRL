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
   while `noent` improved as its std rose again. Test whether a small entropy
   coefficient (e.g. 1e-3) or a std floor keeps the default in a productive
   regime; compare with the same checkpoint-scan protocol (30 and 60 seeds).
   Also evaluate the final default model with stochastic vs deterministic
   rollouts: its training success (≈0.38 over the last 5M steps) is about twice
   its held-out success, which is unexplained.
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
