# Swim-IRL

**Inverse reinforcement learning** (IRL) on real trajectories of **active**
microscopic swimmers, to infer the reward function under which their
behavior is *as if* optimal.

## Motivation

Active microscopic swimmers — bacteria, migrating cells, nematodes — clearly
behave in a directed, purposeful way in response to chemical gradients, but
we rarely have direct access to "the" objective driving that behavior. IRL
offers a principled way to ask: what is the simplest reward function under
which the observed behavior is (quasi-)optimal? Swim-IRL builds that
pipeline from scratch, starting with a fully simulated, controlled testbed
before ever touching real data.

## Objective

> Find the simplest reward function under which the observed behavior is
> quasi-optimal, then test whether that reward is (a) interpretable,
> (b) predictive out-of-sample, (c) consistent with the known
> biochemical/neural mechanism.

This is **not** "discovering the animal's true reward." It is an explicit
*as-if* model. IRL is ill-posed — several different reward functions can
explain the same trajectories — and this project is meant to handle that
ambiguity, not hide it.

## Target organism

***C. elegans*** — chemotaxis. The literature already decomposes navigation
into two parallel mechanisms:
- **pirouette** (klinokinesis): sharp reorientations, triggered when the
  perceived concentration *drops* over time;
- **weathervane** (klinotaxis): gradual curving of the heading toward the
  gradient.

This is a good test case for IRL: biology has already proposed a two-channel
behavioral structure — IRL should either recover it from behavior alone, or
give a clear reason why it doesn't.

## Approach

- **Linear MaxEnt IRL** (Ziebart, Maas, Bagnell & Dey, AAAI 2008) first —
  prioritizing interpretability, over reward features that are isolable and
  testable one at a time. Validated on a small tabular gridworld before
  anything else (Phase 0a).
- **Deep MaxEnt IRL** (Wulfmeier, Ondruska & Posner, 2015 — see References)
  extends linear MaxEnt to a nonlinear (neural) reward, but keeps the same
  exact tabular DP — which doesn't scale to a continuous environment like
  NanoGoal-RL. So in practice it's implemented here as **Guided Cost
  Learning** (Finn, Levine & Abbeel, ICML 2016 — see References): the
  sampling-based descendant of the same idea, usable on continuous state.
  A reward network is trained via importance-sampled maximum-entropy IRL.
  Policy optimization is handed off to an existing RL library
  (Stable-Baselines3 / PPO), so the effort goes into the reward-learning
  loop itself, not into reimplementing policy gradients. The recovered
  reward here is **state-only** (r(s), consistent with AIRL's state-only
  design below) — a deliberate simplification, since NanoGoal-RL's actual
  reward includes a genuinely action-dependent term (a penalty on the
  raw `dv`/`dtheta` changes, to discourage spinning) that a state-only
  reward structurally cannot represent. The working hypothesis is that
  this term is minor relative to the state-dependent goal-distance and
  collision terms, so state-only recovery should still capture the
  dominant structure — untested until Phase 0b's results are in, and
  exactly the kind of gap Phase 3's mechanism-consistency comparison is
  meant to catch, not something assumed away.
- **AIRL** (Fu, Luo & Levine, 2018) via the `imitation` library
  (HumanCompatibleAI), for a more transferable, dynamics-independent
  reward over continuous state.
- Both continuous-state methods (Deep MaxEnt / AIRL) are validated on a
  second synthetic testbed before touching real data: the continuous,
  known-reward environment from
  [NanoGoal-RL v2](https://github.com/Josh012006/NanoGoal-RL/tree/v2),
  reused here as a controlled continuous-control sanity check, independent
  of the worm data (Phase 0b).
- Core difficulty: the worm's decisions are not observed directly, only its
  position/posture over time → heading, speed, and reorientation events
  (pirouette vs. weathervane) will need to be reconstructed from real
  trajectories before IRL can be run (Phase 2).

## References

Key papers this project builds on — read before implementing the
corresponding phase.

- [x] Ziebart, B. D., Maas, A., Bagnell, J. A., & Dey, A. K. (2008).
  *Maximum Entropy Inverse Reinforcement Learning*. AAAI.
  [PDF](https://cdn.aaai.org/AAAI/2008/AAAI08-227.pdf)
  Core method for Phase 0a — resolves the ambiguity of choosing among reward
  functions that equally explain the observed behavior, via the principle
  of maximum entropy.
- [x] Wulfmeier, M., Ondruska, P., & Posner, I. (2015). *Maximum Entropy
  Deep Inverse Reinforcement Learning*.
  [arXiv:1507.04888](https://arxiv.org/abs/1507.04888)
  Extends Ziebart 2008 to a nonlinear (neural) reward, still via exact
  tabular DP. Origin of the term "Deep MaxEnt IRL" used in this project —
  see the Finn et al. 2016 entry below for the continuous-state version
  actually implemented (Phase 0b, Phase 1).
- [x] Finn, C., Levine, S., & Abbeel, P. (2016). *Guided Cost Learning: Deep
  Inverse Optimal Control via Policy Optimization*. ICML.
  [arXiv:1603.00448](https://arxiv.org/abs/1603.00448)
  Sample-based descendant of Wulfmeier 2015, usable on continuous
  state/action spaces — this is what "Deep MaxEnt IRL" concretely means in
  this project (Phase 0b, Phase 1).
- [x] Fu, J., Luo, K., & Levine, S. (2018). *Learning Robust Rewards with
  Adversarial Inverse Reinforcement Learning*. ICLR.
  [arXiv:1710.11248](https://arxiv.org/abs/1710.11248)
  Planned extension (Phase 1+) — decouples the recovered reward from
  environment dynamics for better transfer across conditions, relevant to
  Phase 4.
- [x] Vergassola, M., Villermaux, E., & Shraiman, B. I. (2007). *'Infotaxis'
  as a strategy for searching without gradients*. Nature, 445(7126), 406–409.
  [Nature](https://www.nature.com/articles/nature05464) ·
  [free PDF](https://faculty.washington.edu/minster/bio_inspired_robotics/research_articles/vergassola_vellermaux_shraiman_infotaxis_searching_without_gradients_nature2007.pdf)
  Basis for the candidate "information" reward feature (Phase 1).
- [ ] Chen, K. S., Pillow, J. W., & Leifer, A. M. (2026). *State-switching
  navigation strategies in Caenorhabditis elegans are beneficial for
  chemotaxis*. PNAS, 123(25), e2519999123.
  [Free full text (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12324552/) ·
  [arXiv preprint](https://arxiv.org/abs/2508.00191)
  Not a blog post — no popular write-up of this specific result was found,
  so this links the paper itself (free either way). Directly relevant to
  the Phase 1 action-space decision: argues the pirouette/weathervane
  split isn't two parallel per-timestep channels, but two persistent
  internal states the animal switches between, driven by sensory input.
  Read this one last, once Option A's own results are in hand.
- [x] Gleave, A., Taufeeque, M., Rocamonde, J., Jenner, E., Wang, S. H.,
  Toyer, S., Ernestus, M., Belrose, N., Emmons, S., & Russell, S. (2022).
  *imitation: Clean Imitation Learning Implementations*.
  [arXiv:2211.11972](https://arxiv.org/abs/2211.11972)
  Not a method to read before implementing, like the others above — the
  software library `irl/airl_wrapper.py` is built on
  (HumanCompatibleAI/imitation, verified against v1.0.1). Cited here for
  the same reason the papers are: the actual adversarial training loop in
  AIRL is this library's, not reimplemented in this project (unlike GCL).
  ```bibtex
  @misc{gleave2022imitation,
    author = {Gleave, Adam and Taufeeque, Mohammad and Rocamonde, Juan and Jenner, Erik and Wang, Steven H. and Toyer, Sam and Ernestus, Maximilian and Belrose, Nora and Emmons, Scott and Russell, Stuart},
    title = {imitation: Clean Imitation Learning Implementations},
    year = {2022},
    howPublished = {arXiv:2211.11972v1 [cs.LG]},
    archivePrefix = {arXiv},
    eprint = {2211.11972},
    primaryClass = {cs.LG},
    url = {https://arxiv.org/abs/2211.11972},
  }
  ```

## Roadmap (phases)

**Phase 0a — Tabular simulation validation (blocking).**
Build a small discretized/tabular simulated swimmer with a CHOSEN
ground-truth reward, verify that linear MaxEnt IRL recovers it, on ≥ 3
different test rewards.

**Phase 0b — Continuous simulation validation (blocking).**
Same validation, one level up in complexity: verify that Deep MaxEnt IRL
(Guided Cost Learning) and AIRL each recover a sensible reward on a
continuous-control environment with a known ground-truth reward, before
either method ever sees worm data. Testbed:
[NanoGoal-RL v2](https://github.com/Josh012006/NanoGoal-RL/tree/v2),
reused as an external, already-known-reward environment (not
reimplemented). Real data is off limits until **both** Phase 0a and Phase
0b are met.

**Phase 1 — State/action representation + features.**
Candidate state: local concentration, estimated local gradient, temporal
derivative of concentration, speed, heading. **Known gap**: none of these
carry memory beyond a single instant — see the memory diagnostic below
before finalizing this list.

Candidate features: concentration, velocity-gradient alignment, temporal
derivative (chemotaxis hypothesis), effort cost, information term
(infotaxis, Vergassola 2007 — see References). The information feature
must be the **prospective, action-conditioned** expected reduction in the
entropy of a Bayesian posterior over source location — not the
retrospective realized reduction — since the DP needs a value that varies
across candidate actions at the same state. Unlike the other four
features, this one requires standing up an actual belief-state filter,
not just a direct formula: budget for that separately. Whether it earns a
nonzero weight at all is an open empirical question, not a given —
infotaxis was developed for turbulent, sparse-cue search, and the NaCl
assay's gradient may be smooth enough that gradient-climbing features
already do all the work.

**Action space (resolved)**: unified action space — a single turning angle
discretized into $N$ bins ($N$ left symbolic, TBD once an empirical
criterion is chosen — not to be pinned to a specific value yet).
Deliberately doesn't encode the pirouette/weathervane split, so this phase
can test whether that structure emerges from behavior alone rather than
assuming it. The two-channel, biologically-structured action space
(continuous weathervane + discrete pirouette) is kept as a second,
explicit parameterization for comparison once Phase 0b's methods (Guided
Cost Learning / AIRL) are available — it isn't compatible with Phase 0a's
exact tabular DP without further discretization anyway.

**Memory diagnostic — do this before finalizing the state above.**
Order of operations, once real trajectories are available (Phase 2):
1. Compute the inter-turn-interval distribution from real trajectories;
   fit single vs. double exponential (as in Chen, Pillow & Leifer 2026 —
   see References).
2. Single exponential fits well → the memoryless candidate state above is
   fine as planned; proceed.
3. Double exponential fits better → augment the state with a short window
   of recent history (e.g. running turn-rate over the last few seconds, an
   EMA of dC/dt, time-since-last-turn) before running IRL. This stays
   inside the existing MaxEnt/GCL/AIRL machinery — just a wider state.
4. Only if the augmented state still can't reproduce the double-exponential
   signature in recovered/simulated behavior → escalate to an explicit
   latent-state (POMDP-style) extension. Treat this as a documented
   limitation/future-work item, not a default plan (see Limitations,
   Future work).

**Phase 2 — Real data.**
Load *C. elegans* trajectories in a gradient (NaCl or odorant). Cleaning,
interpolation, speed estimation, pirouette/weathervane segmentation.
Not allowed: passive (purely Brownian) particles → degenerate reward.

**Phase 3 — Comparison to the known mechanism.**
For the linear model: does the "temporal derivative" feature emerge as
dominant, consistent with what is known about the real sensory mechanism?
For Deep MaxEnt / AIRL, the reward is no longer a transparent linear sum,
so mechanism-consistency is tested via feature ablation / sensitivity
analysis instead of reading off a weight directly. This phase also
compares interpretability and mechanism-consistency across all three
recovered rewards (linear MaxEnt, Deep MaxEnt, AIRL).

**Phase 4 — Robustness & transfer.**
Does the inferred reward predict unseen trajectories, other individuals,
other gradient conditions?

## Progress

- [x] Phase 0a — tabular simulation validation
- [ ] Phase 0b — continuous simulation validation
  - [x] GCL on `easy_easy`: behavioural recovery close to the expert
  - [ ] AIRL on `easy_easy`: diagnosed, not yet recovering (three configurations run; next: test the recovered reward on its own)
  - [ ] remaining cells of the 2×2 grid
- [ ] Phase 1 — state/action representation
- [ ] Phase 2 — real data
- [ ] Phase 3 — comparison to the known mechanism
- [ ] Phase 4 — robustness & transfer

*(Phase 0a is implemented and validated. Phase 0b's two methods are
implemented and run end-to-end on the real environment through a remote
training pipeline; GCL has a first real recovery result on the `easy_easy`
cell, AIRL does not yet. The detailed evidence is in [`docs/`](docs/README.md).)*

## Results

The headline results are below; the full evidence (figures, GIFs, numbers,
caveats, planned work) is in [`docs/`](docs/README.md): the
[overview of what Phase 0b tests and how to read the metrics](docs/overview.md),
[GCL on `easy_easy`](docs/gcl_easy_easy.md),
[AIRL on `easy_easy`](docs/airl_easy_easy.md) and the
[next steps](docs/next_steps.md).

### Phase 0a — tabular recovery (done)

Linear MaxEnt IRL recovers a
behaviorally correct reward — Expected Value Difference (EVD) = 0 — on
all 3 ground-truth reward modes tested on the 6×6 gridworld: pure
goal-seeking, pure obstacle-avoidance, and a mixed reward (see
`experiments/phase0a_recovery.py` for the exact theta vectors, now over
just `dist_goal`/`dist_obstacle` — `row`/`col` were dropped, see
Limitations). Regenerate with:

```bash
python -m experiments.phase0a_recovery --seed 0
```

![Phase 0a recovery: theta_true vs theta_hat per reward mode, with EVD annotated](experiments/results/phase0a_recovery.png)

**What EVD = 0 does and doesn't establish.** EVD gives real confidence:
the recovered policy is behaviorally indistinguishable from the
truly-optimal one under the true reward, from any valid start state — not
a weak claim, and one that held up after real debugging (an optimizer
instability, and a feature-collinearity issue, both documented below).
But `theta_hat` itself doesn't fully converge to `theta_true` numerically
even once optimization has genuinely plateaued (see Limitations) — so
linear MaxEnt IRL, on this tabular setup, recovers *behavior* reliably
without recovering the *reward's individual weights* uniquely. That's the
ill-posedness this project names as a starting principle (see Objective),
now observed directly rather than assumed.

### Phase 0b — continuous testbed (NanoGoal-RL v2, cell `easy_easy`)

The question: do GCL and AIRL, run on demonstrations of an expert whose reward
we know, give back a reward under which a policy behaves like the expert —
before any real data is touched? The recovered reward is state-only; the
evaluated policy is the one trained against the learned reward only, never the
true one. Metrics and vocabulary: [`docs/overview.md`](docs/overview.md).

| Run (`easy_easy`, 30 held-out seeds) | Success | return_gap | corr. with dist_goal / min_lidar |
|---|---|---|---|
| Expert | 0.833 | — | — |
| **GCL** (700 iterations) | **0.767** | 20.0 | −0.364 / +0.654 |
| AIRL, library defaults (180M steps) | 0.267 | 95.4 | −0.484 / +0.335 |
| AIRL, stabilized (30M steps) | 0.033 | 133.3 | −0.471 / +0.635 |
| AIRL, stabilized without entropy bonus (30M steps) | 0.100 | 94.2 | −0.149 / +0.252 |

With 30 seeds a success rate has a standard error of about ±0.09, and each
row is a single training run.

**GCL recovers a usable reward.** A policy trained only on GCL's reward
reaches 0.767 against the expert's 0.833; the reward has the right sign on
both known components (goal distance, obstacle distance). Replayed on the
same world seeds, the recovered policy follows the expert's route on 5 of 6
seeds (left: expert, right: recovered policy; seed 1937, both finish in 111
steps):

![Expert (left) vs GCL-recovered policy (right), seed 1937, easy_easy](experiments/results/visual_eval/phase0b_gcl_easy_easy_seed1937.gif)

![GCL recovered reward and true reward against distance-to-goal and nearest-obstacle distance](experiments/results/phase0b_gcl_easy_easy_final_reward_components.png)

The sixth seed (2314) is a failure kept in the record. Full detail, the
partial-dependence plots and the other GIFs:
[`docs/gcl_easy_easy.md`](docs/gcl_easy_easy.md).

**AIRL behaves differently, and we have measured how.** With library defaults
the generator's policy never gets near the expert (best checkpoints ≈ 0.3–0.4,
declining afterwards): the discriminator saturates (≈ 0.97) and the policy's
std collapses to ≈ 0.03; the discriminator wins mostly through the
`−log π(a|s)` term rather than through the reward (AUC of `f` alone ≈ 0.74).
A 30M-step run applying four changes together (reward rescaling, entropy bonus
0.01, slower discriminator, larger demo batch) *did* stop the discriminator
from saturating and produced a **better reward** (AUC of `f` 0.74 → 0.91,
component correlations comparable with GCL's) — but its policy's std grew to
≈ 260 and its mean action left the action bounds (±1) at every visited state,
so the generator could not use that reward (success 0.033). The same
configuration **without the entropy bonus** keeps the policy's std bounded
(≈ 0.03–0.13) — which supports the entropy bonus as the cause of that
saturation — but the discriminator saturates again, the reward is *not* as
good (AUC of `f` 0.66; correlations −0.15 / +0.25), and success is 0.10
(3/30; 0.13 on 60 seeds): the agent crosses the map towards the goal, avoids
obstacles, then circles near the goal until timeout. Scanning its checkpoints
with the same protocol as the default run shows a slow, steady improvement
(success 0.03 → 0.12, first vs last ten checkpoints), but at matched steps the
default run is ahead (0.35 vs 0.13 at 30M, 60 seeds each) before it degrades
after ~32M. Two runs of this last configuration (one abandoned at 13M
steps) already differ visibly, so with one run per arm, small differences are
inside the run-to-run spread.

![Success rate and reward-vs-policy diagnostics, GCL and AIRL variants](docs/figures/airl_easy_easy_summary.png)

What this means for the project: the pipeline *measures* what it should
(behavioural gap, reward diagnostics), and AIRL's failure on this cell is
localized rather than mysterious — the reward and the generator are separable
questions (a good reward, AUC 0.91, coexisted with a generator that could not
use it), and the next experiments are designed to separate them: train a fresh
policy on each frozen reward, then repeat the best configurations over several
training seeds. Details, the
checkpoint scans, the training curves and the reasoning:
[`docs/airl_easy_easy.md`](docs/airl_easy_easy.md);
plan: [`docs/next_steps.md`](docs/next_steps.md).

Not yet checked: the other cells (`medium`, `easy_medium`), variance across
training seeds, and the comparison between methods on a policy retrained from
scratch on each frozen reward.


## Reproducibility

Every experiment must be rerunnable end-to-end from a single command with a
fixed seed. Figures and metrics are regenerated by that command, never
hand-edited. Some regenerated artifacts (e.g.
`experiments/results/phase0a_recovery.png`) are committed anyway, so they
render inline in this README — but they stay fully disposable: deleting
them and rerunning the experiment command recreates them exactly.

## Limitations

**Known from the start (principles, not empirical findings yet):**
- IRL is ill-posed: several reward functions can explain the same behavior.
  This project will never claim to have found *the* worm's reward, only *a*
  simple reward consistent with what is observed.
- The inferred reward is an *as-if* model, not a claim about what the
  worm's nervous system actually computes.
- The default state design is memoryless (Markovian in the instantaneous
  state). Real *C. elegans* navigation may involve a persistent internal
  state lasting several seconds (Chen, Pillow & Leifer 2026 — see
  References) that a memoryless model structurally cannot reproduce (e.g.
  the double-exponential inter-turn-interval statistic). See Phase 1's
  memory diagnostic for the planned mitigation before this becomes an
  empirical finding rather than a known risk.

**Documented as the project progressed:**
- Early versions of Phase 0a's features included `row`/`col` (raw grid
  position). With a single fixed start state, they ended up collinear
  with `dist_goal` along the one start→goal path actually demonstrated,
  and recovered theta values diverged substantially from ground truth on
  those two features even when EVD = 0. Randomizing the start
  distribution (now uniform over non-obstacle cells) helped but didn't
  fully resolve it — some of that collinearity is structural, from having
  a goal fixed in a grid corner, not just an artifact of limited start
  diversity. `row`/`col` were dropped entirely; they didn't correspond to
  anything in the real worm project anyway.
- Even with only `dist_goal`/`dist_obstacle` remaining, some correlation
  persists, and it's mode-dependent: strong (correlation ≈ -0.7) when the
  ground-truth reward is goal-seeking-dominant, negligible (≈ 0.01) under
  pure obstacle-avoidance. Recovered weight on `dist_obstacle` in
  goal-seeking-dominant modes stays meaningfully nonzero even when ground
  truth is exactly 0 — EVD still correctly reports 0 in these cases: the
  recovered *behavior* is optimal, even though the individual feature
  weight isn't uniquely pinned down by the data.
- More optimization iterations do not fix this, and can make theta_hat
  drift numerically further from theta_true rather than closer:
  log-likelihood plateaus (near-zero gains) well before 300 iterations,
  while theta_hat keeps slowly moving along the collinear direction with
  essentially no likelihood gain to show for it — a textbook flat-ridge
  optimization signature, not a sign of insufficient training.
- Separately, a genuine optimizer bug was found and fixed along the way:
  `learning_rate=0.1` made the (provably concave) MaxEnt log-likelihood
  decrease at some iterations instead of increasing monotonically —
  optimizer instability, not expected behavior for a concave objective.
  Fixed by lowering to `learning_rate=0.02`, and now covered by a
  regression test (`tests/test_convergence_diagnostic.py`, using
  `eval/convergence_diagnostic.py`) so a learning rate creeping back up
  gets caught automatically instead of silently producing a bad theta_hat.
- Phase 0b's recovered reward is state-only (`r(s)`), but NanoGoal-RL's
  actual reward has a genuinely action-dependent term (a penalty on
  `dv`/`dtheta` changes, discouraging spinning) that a state-only reward
  structurally cannot represent. Proceeding anyway on the working
  hypothesis that this term is minor relative to the state-dependent
  goal-distance/collision terms — see Approach for the reasoning; this is
  untested until real Phase 0b results are in.
- `gymnasium.wrappers.FlattenObservation` was deliberately NOT used for
  AIRL's observation flattening: verified it orders `Dict` observation
  keys alphabetically (`agent, delta_goal, lidar, mvt`), not the order
  `sim/nanogoal_adapter.py`'s own `flatten_observation` uses (`agent,
  mvt, delta_goal, lidar`), which GCL's reward network was built around.
  Using the built-in wrapper would have silently made AIRL's state
  representation inconsistent with GCL's, breaking any later Phase 3
  comparison between the two recovered rewards without an error anywhere
  to signal it. `irl/airl_wrapper.py`'s `FlattenedNanoGoalEnv` reuses
  `flatten_observation` directly instead, guaranteeing identical
  ordering between both methods.
- AIRL training uses `allow_variable_horizon=True` (required by
  NanoGoal-RL's inherently variable-length episodes). This carries a
  documented risk: episode length can itself encode reward-relevant
  information — demonstrations are all successes (shorter), while the
  generator's early rollouts often run to the truncation cap (longer),
  so the discriminator could learn "short = expert" as a shortcut
  instead of the real state-based reward structure. GCL has no
  equivalent built-in check surfacing the same risk but is not
  necessarily immune to it either. Both cases are documented here rather
  than silently accepted.
- The Phase 0b grid was reduced from 3×3 to 2×2 (dropping `hard` from
  both axes — `model_difficulty` and `seed_mode`) after `hard` training
  on the NanoGoal-RL side completed but did not converge to an optimal
  policy. Validating GCL/AIRL against demonstrations generated by a
  known-suboptimal expert would confound "is the recovered reward wrong"
  with "was the demonstrator itself already broken" — so `hard` was
  excluded entirely, not skipped-and-worked-around. `seed_mode`'s
  `mixed` tier (which included hard seeds) was dropped along with it
  rather than redefined, since a mix missing its hardest category isn't
  the same experimental condition as the one originally planned. The
  grid is now: `model_difficulty` ∈ {easy, medium}, `seed_mode` ∈
  {easy, easy_medium}.

- **GCL's importance weights went through three versions** (all
  documented in `irl/gcl.py`'s docstring); the current one is a
  compromise, not a free lunch.
  - *v1 — per-trajectory weights, no clipping.* Effective Sample Size
    (ESS = 1 / Σ w²) was 1.00 out of 20 background trajectories, and still
    1.00 with 100: a single rollout dominated every reward update.
  - *v2 — per-decision (per-transition) pooling*, to spread the weight
    (cf. per-decision importance sampling, Precup et al. 2000). ESS
    improved, but the background term lost its scale-consistency with the
    demonstration term (`demo_term`): `reward_net` could shrink the loss
    by inflating its output uniformly instead of learning structure
    (`demo_term` / `bg_mean` stuck at ≈ 165, correlation with the true
    reward ≈ 0, episode length stuck at the 800-step cap). Reverted.
  - *v3 (current) — per-trajectory weights with log-ratio clipping* at a
    percentile of the N per-trajectory log-ratios (truncated importance
    sampling, Ionides 2008), default `clip_percentile = 50`. On N = 20
    background trajectories, the 95th percentile still gave ESS ≈ 1.43 / 20
    while the 50th gave ≈ 10.0 / 20. Clipping deliberately trades
    estimator bias (high-weight trajectories are damped) for variance, so
    this is a departure from textbook GCL, not a neutral implementation
    detail. `clip_percentile` is a hyperparameter chosen on ESS
    diagnostics (`experiments/diagnose_importance_weights.py`); it was
    not tuned against the true reward, but it was only validated on the
    `easy_easy` cell, and N = 20 background trajectories per iteration is
    small.
- **The `easy_easy` GCL result is one run, one seed, one cell.** The
  stopping point (iteration 700) was picked by scanning checkpoints with
  `experiments/query_reward_model.py --recovery-gap`, whose metric uses
  the *true* reward — so checkpoint selection itself uses ground truth,
  which is legitimate for a simulation-validation phase but would have no
  equivalent on real worm data (Phase 2). The final evaluation uses a
  different set of held-out seeds than the checkpoint scan, but it
  remains a single run: no variance across training seeds is reported
  yet. The expert itself only succeeds 0.833 of the time on those seeds,
  so `success_rate_gap` is measured against an imperfect demonstrator,
  and `sampled_recovery_gap` is not guaranteed to be ≥ 0 (see
  `eval/recovery_continuous.py`).
- The recovered reward's correlation with distance-to-goal and nearest
  obstacle is *larger* in magnitude than the true reward's. This is
  attributed to the true reward's strong non-linearity (dense small
  per-step values plus a ≈ +100 spike near the goal), but not proven; the
  inverted-U partial-dependence shapes are likewise uninterpreted (see
  Results).

- **AIRL on `easy_easy` is not recovering a usable policy yet, and the
  experiments so far are diagnostic, not conclusive.** One training seed per
  configuration (and two runs of the same `stabilized_noent` configuration —
  one abandoned at 13M steps — already differ visibly); the default run's own
  final-model success varies by ≈ 0.1 across seed sets and machines, so the
  success differences between the three AIRL runs are inside the noise. The
  "stabilized" run changed four things at once and its values are untested
  guesses; the follow-up without the entropy bonus supports the entropy bonus
  as the cause of its policy saturation (one run per arm). The conclusion that
  the default run's discriminator wins through `−log π` rather than the
  reward, and that reward quality and generator noise are coupled in this
  setup, remain *hypotheses consistent with the measurements*. The evaluated
  AIRL policy is the generator's, not a fresh policy trained on the frozen
  reward (same for GCL's). See [`docs/airl_easy_easy.md`](docs/airl_easy_easy.md).

## Technologies used

- Python
- NumPy / SciPy
- Gymnasium
- Stable-Baselines3 (PPO — the inner policy optimizer for Guided Cost
  Learning, and reused internally by `imitation`'s AIRL)
- `imitation`==1.0.1 (AIRL/GAIL — Gleave et al. 2022, see References)
- Matplotlib
- JAX (optional, for differentiable components)
- `trackpy` (optional, if starting from raw video)
- TensorFlow, PyGame, `wandb` (optional — only needed for Phase 0b,
  pulled in transitively through the NanoGoal-RL submodule)

## Installation

Tested to work identically on Windows, macOS, and Linux. Line endings are
normalized via `.gitattributes` to avoid CRLF/LF diff noise across
platforms.

```bash
git clone https://github.com/Josh012006/Swim-IRL.git
cd Swim-IRL
```

This repository uses [NanoGoal-RL](https://github.com/Josh012006/NanoGoal-RL)
(pinned to the `v2` branch) as a git submodule — it's the continuous
synthetic testbed for Phase 0b, not a runtime dependency of Phase 0a/1's
tabular work:

```bash
git submodule update --init --recursive
```

Create and activate a virtual environment:

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows (cmd.exe):**
```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Then, on any OS:
```bash
pip install -r requirements.txt
```

Phase 0b additionally needs NanoGoal-RL's own dependencies (TensorFlow,
Stable-Baselines3, PyGame, `wandb`) — install them only if you're working
on that phase:
```bash
pip install -r external/NanoGoal-RL/requirements.txt
```

## Usage

```bash
python -m experiments.phase0a_recovery --seed 0
```

Runs Phase 0a's 3 reward-recovery modes end to end and regenerates
`experiments/results/phase0a_recovery.png` (see Results below).

```bash
python -m experiments.phase0b_gcl_training --seed 0 --quick --cell easy_easy
python -m experiments.phase0b_airl_training --seed 0 --quick --cell easy_easy
```

Smoke tests for one cell each — completes in minutes, confirms the full
pipeline runs end to end. Drop `--quick` and remove `--cell` for a real
run (all cells, real budgets). For unattended remote execution on a
self-hosted runner, set the flag file and push instead:

```bash
# Edit .github/ci/train_phase0b.flag (one file for both algorithms):
# train=true
# train_gcl_easy_easy=true        ← per-algorithm, per-cell flags
# fresh_gcl_easy_easy=true        ← optional: discard checkpoints, restart from 0
# then:
git add .github/ci/train_phase0b.flag && git commit -m "trigger GCL cell easy_easy" && git push
```

AIRL variants have their own flags, e.g. `train_airl_easy_easy_stabilized_noent=true`
(+ `fresh_airl_easy_easy_stabilized_noent=true` for a clean start); their
checkpoints, models, logs and TensorBoard runs carry the variant suffix and
never overwrite the default run's.

GCL cells run before AIRL cells, sequentially, inside a single systemd
service. Monitor with:
```bash
sudo journalctl -u swim-irl-phase0b -f
tensorboard --logdir logs/tensorboard
```

Final models are committed to `models/` (reward network + policy per
cell). To evaluate one locally — no git operations, no checkpoints
needed — and regenerate the reward-component and partial-dependence
plots:

```bash
python -m experiments.evaluate_final_gcl_model --cell easy_easy --n-component-episodes 100
```

To replay the expert and the recovered policy side by side on the same
world seeds (one GIF per seed in `experiments/results/visual_eval/`, no
git operations; sprites are loaded relative to NanoGoal-RL's directory,
so the submodule must be initialized):

```bash
python -m experiments.visual_eval_gcl --cell easy_easy --n-seeds 6
python -m experiments.visual_eval_gcl --cell easy_easy --seed_value 2314 1937
```

The AIRL equivalents (`--cell` is the run's *output name*: plain `easy_easy`
for the default configuration, `easy_easy_stabilized` /
`easy_easy_stabilized_noent` for the variants of
`experiments/phase0b_airl_training.py`, selected with `--variant`):

```bash
python -m experiments.evaluate_final_airl_model --cell easy_easy_stabilized
python -m experiments.visual_eval_airl          --cell easy_easy_stabilized --n-seeds 6
python -m experiments.diagnose_airl_policy      --cell easy_easy_stabilized --n-seeds 60  # reward vs policy health
python -m experiments.scan_airl_checkpoints     --cell easy_easy   # needs the checkpoint dir (training machine only)
python -m experiments.plot_airl_diagnostics --summary             # -> docs/figures/
```

On the training machine, intermediate checkpoints can be scanned and a
chosen one finalized (copied to `models/`, evaluated, committed with
`[skip ci]`):

```bash
python -m experiments.query_reward_model --recovery-gap      # scan all checkpoints
python -m experiments.finalize_gcl_checkpoint  --cell easy_easy --iteration 700
python -m experiments.finalize_airl_checkpoint --cell easy_easy --timesteps N
```

Run both as modules (`python -m ...`), not as direct scripts (`python
experiments/foo.py`) — same import-path reason as running tests via
`python -m pytest` rather than `python tests/foo.py` directly. Every
subsequent milestone will get its own command added here as it lands.

## Repository structure

```
Swim-IRL/
  README.md
  requirements.txt
  docs/                   # detailed documentation (overview, GCL, AIRL, next steps)
    figures/              # figures generated by experiments/plot_airl_diagnostics.py
  external/
    NanoGoal-RL/        # git submodule, pinned to v2 — continuous testbed (Phase 0b)
  sim/
    gridworld.py         # tabular simulated swimmer (Phase 0a), reused for Phase 2
    features_gridworld.py # Phase 0a-only toy features (dist-to-goal,
                          # dist-to-obstacle) — separate from features.py,
                          # which is reserved for the real worm features
    nanogoal_adapter.py  # NanoGoal-RL's env/policies as-is (Phase 0b) --
                         # create_env, load_test_seeds, load_policy,
                         # flatten_observation, rollout
  irl/
    maxent_linear.py     # Phase 0a
    gcl.py               # Guided Cost Learning (Phase 0b, Phase 1) --
                         # RewardNetwork, RewardWrappedEnv,
                         # compute_importance_weights, reward_loss,
                         # train_gcl -- verified against the real
                         # easy model/environment
    airl_wrapper.py       # AIRL via imitation (Phase 0b, Phase 1); numbered
                         # checkpoints by timesteps --
                         # FlattenedNanoGoalEnv (NOT gymnasium's
                         # FlattenObservation, which orders Dict keys
                         # alphabetically -- inconsistent with GCL's own
                         # ordering, see Limitations), train_airl
  models/                 # final recovered reward networks + policies per
                          # cell (committed)
  logs/                   # TensorBoard logs from training runs (committed)
  features.py             # isolable reward features
  mdp.py                   # shared TabularMDP dataclass + coord_to_state/
                            # state_to_coord — no dependencies, importable
                            # from sim/, irl/, data/, eval/ without
                            # circular/backward imports
  data/
    loaders.py            # loading + cleaning of real trajectories
    simulate.py            # ground-truth trajectory generation (Phase 0a)
    simulate_nanogoal.py    # 2x2 agent x environment-mix demonstration
                              # grid generation (Phase 0b) -- hard dropped,
                              # see Limitations
  eval/
    recovery.py            # reward recovery metrics (Phase 0a)
    recovery_continuous.py  # sampling-based analogue of EVD for Phase
                              # 0b -- no exact DP available in continuous
                              # state, so compares sampled true-reward
                              # returns instead (NOT guaranteed >= 0,
                              # unlike Phase 0a's EVD -- see file docstring)
    predictive.py           # out-of-sample prediction (Phase 4)
    memory_diagnostic.py     # inter-turn-interval single vs double
                              # exponential check (Phase 1/2, run before
                              # finalizing the state)
    convergence_diagnostic.py # MaxEnt log-likelihood monotonicity check
                              # -- catches optimizer instability
                              # (too-large learning_rate) separately from
                              # feature-identifiability issues (Phase 0a
                              # only -- GCL/AIRL have no concavity
                              # guarantee to check against)
  experiments/             # reproducible scripts, one per milestone
    phase0a_recovery.py      # Phase 0a: 3 reward modes, recovery + plot
    phase0b_gcl_training.py  # Phase 0b GCL: 2x2 grid, --cell/--quick/--n-envs
    phase0b_airl_training.py  # Phase 0b AIRL: same interface as GCL, plus
                              # --variant {default,stabilized,stabilized_noent}
    diagnose_importance_weights.py # raw vs clipped ESS on the same rollouts
    query_reward_model.py    # scan checkpoints: reward/true-reward
                             # correlation, demo/background terms, --recovery-gap
    finalize_gcl_checkpoint.py   # copy a chosen checkpoint to models/,
                                 # evaluate, commit with [skip ci]
    finalize_airl_checkpoint.py  # same for AIRL (by timesteps)
    evaluate_final_gcl_model.py  # evaluate models/ only, no git
    evaluate_final_airl_model.py # same for AIRL (accepts variant cells, e.g.
                                 # easy_easy_stabilized)
    scan_airl_checkpoints.py     # per-checkpoint success / policy std / AUC of f
                                 # (training machine; checkpoints are gitignored)
    diagnose_airl_policy.py      # reward informativeness (AUC of f) vs policy
                                 # health (std, mean action out of bounds)
    visual_eval_airl.py      # same side-by-side GIFs for AIRL cells
    plot_airl_diagnostics.py # summary + training-curve figures for docs/
    visual_eval_gcl.py       # expert vs recovered policy, side-by-side GIFs on
                             # the same seeds (adapted from NanoGoal-RL's
                             # visual_eval.py); output in results/visual_eval/
    plotting.py              # shared plot helpers for Phase 0a reports
    plotting_phase0b.py       # Phase 0b plots: reward components, partial
                              # dependence
  tests/                   # at least the Phase 0a/0b tests
    conftest.py              # shared pytest fixtures (e.g. reference_mdp)
    test_maxent_linear.py     # irl/maxent_linear.py, vs. hand-derived values
    test_recovery.py          # eval/recovery.py
    test_simulate.py          # data/simulate.py
    test_convergence_diagnostic.py # eval/convergence_diagnostic.py
    test_nanogoal_integration.py # sim/nanogoal_adapter.py +
                              # data/simulate_nanogoal.py, against the
                              # real submodule/models
    test_gcl.py               # irl/gcl.py, pure shape/math checks
    test_gcl_integration.py    # irl/gcl.py's train_gcl, against real models
    test_airl_integration.py   # irl/airl_wrapper.py's train_airl + seed-mode
                              # wiring, against real models
  .github/
    workflows/
      tests.yml               # CI: runs pytest on every push (ubuntu-latest)
      train_phase0b.yml       # CI: reads train_phase0b.flag, launches the
                              # single systemd service on the self-hosted
                              # runner (GCL + AIRL in one workflow -- two
                              # workflows sharing a checkout dir interfered)
    ci/
      train_phase0b.flag      # train + train_/fresh_ pair per algorithm x 2x2
                              # cell, plus the AIRL stabilized variants;
                              # edit + push to trigger
      train_phase0b.sh        # systemd-backed script: GCL cells then AIRL
                              # cells sequentially, emails milestones,
                              # commits results/logs/models
```

## Future work

The near-term plan (AIRL ablations, testing the recovered reward with a
fresh policy, remaining cells) is in [`docs/next_steps.md`](docs/next_steps.md).
Longer-term:

- Cross-species comparison
- Link between the inferred reward and a signaling pathway
- Modular/transferable reward
- Bridge toward encoding a policy in a molecular substrate
- Explicit latent-state (POMDP-style) extension of the IRL pipeline, if
  Phase 1's memory diagnostic shows that an augmented but still Markovian
  state isn't enough to reproduce real navigation statistics

## Author

Josué Mongan

## License

MIT License