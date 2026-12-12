# Next steps

*Ordered by how much each one tells us per unit of compute. Nothing here is
done unless stated; see [`airl_easy_easy.md`](airl_easy_easy.md) for what has
been measured.*

## Running now

**AIRL `stabilized_noent` on `easy_easy` (30M steps).** Same configuration as
the `stabilized` run with `ent_coef = 0`. It isolates the entropy bonus and
shows what reward rescaling + slowed discriminator + larger demo batch bring
on their own.

## Short term — understanding AIRL on `easy_easy`

1. **Test the recovered reward on its own.** Freeze the AIRL base reward
   (and the GCL one for the same comparison), train a brand-new PPO policy
   from scratch on it in the real environment, evaluate it on the held-out
   seeds. This removes the adversarial dynamics from the question "is the
   reward good?". It is cheap (a standard PPO run, no discriminator) and
   directly relevant: the stabilized reward separates expert from non-expert
   transitions (AUC 0.91) while its own generator fails.
2. **Ablate the remaining changes one at a time** relative to the best
   configuration so far: reward rescaling only, slowed discriminator only,
   larger demo batch only. Use the existing `--ent-coef --disc-lr
   --n-disc-updates --demo-batch-size --normalize-reward` overrides of
   `experiments/phase0b_airl_training.py`.
3. **Keep the policy inside the action box.** If the noent run still drifts, a
   squashed (tanh) Gaussian or a bounded `log_std` removes the regime where
   clipping flattens the reward gradient. This changes the policy class
   relative to GCL's, so it must be documented as such.
4. **Several training seeds** for the retained configurations, to measure the
   seed-to-seed spread against which differences must be judged.
5. **Check the variable-horizon shortcut**: does the discriminator use episode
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
