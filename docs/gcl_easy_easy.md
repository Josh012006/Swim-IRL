# GCL on `easy_easy` — what worked, and how far it goes

*Part of the detailed Phase 0b documentation — see [`overview.md`](overview.md)
for what is being tested and how to read the metrics, and
[`airl_easy_easy.md`](airl_easy_easy.md) for the same cell under AIRL.*

GCL is the method that has so far passed Phase 0b's behavioural test on the
continuous testbed. This page keeps the full evidence; the README only
carries the headline.

**Phase 0b — GCL recovers a usable reward on `easy_easy` (first real
result).** After a real diagnosis-and-fix cycle on the importance-sampling
step (see the README's Limitations for the full history: per-decision pooling fixed
an initial degeneracy — Effective Sample Size collapsing to ~1 out of 20
background trajectories — but silently broke the background term's
scale-consistency with `demo_term`, letting `reward_net` shrink the loss
by inflating its output uniformly instead of learning real structure;
reverted to pure per-trajectory weighting with log-ratio clipping, which
fixes both), a run on the `easy` model / `easy` seed_mode cell (budget:
1000 iterations, stopped and finalized at iteration 700 once the
behavioral recovery gap had stabilized) was evaluated with
`experiments/evaluate_final_gcl_model.py`:

- **Behavioral recovery** — the real test, the continuous analogue of
  Phase 0a's EVD (`eval/recovery_continuous.sampled_recovery_gap`): a
  policy trained *only* on GCL's recovered reward, never on the true
  one, reaches a 0.767 success rate on 30 held-out seeds, against the
  expert's own 0.833 (`success_rate_gap` = 0.067, `return_gap` = 20.0).
  A policy that never saw the true reward behaves close to the expert
  that generated its demonstrations.
- **Qualitative reward structure** — the recovered reward correlates
  negatively with distance-to-goal (r = -0.364) and positively with the
  nearest obstacle's distance (r = 0.654), over 100 held-out episodes
  (~19,000 pooled states) — the correct sign on both of NanoGoal-RL's
  known state-dependent reward components (goal-distance, collision
  avoidance). The true reward's own correlation with these same
  quantities is much weaker (-0.068, 0.036) — expected if the true
  relationship is strongly non-linear (confirmed directly on a real
  rollout: 0 exactly-zero steps out of 802, values from about -0.03 per
  step up to a +100 spike near the goal), which understates structure
  on both sides via a linear correlation, not just the recovered
  reward's.

![GCL recovered reward and true reward, each against distance-to-goal and nearest-obstacle distance, easy_easy, 100 held-out episodes](../experiments/results/phase0b_gcl_easy_easy_final_reward_components.png)

The bottom-left panel's visible upward trend as `min_lidar` increases is
the r = 0.654 correlation made visible — the recovered reward climbs
fairly consistently as the nearest obstacle gets farther. The top-right
panel (true reward, symlog scale) shows why a plain linear scale would
be misleading here: the dense per-step signal sits in a narrow band
around -0.03 to -0.1, visible as a distinct cluster rather than
collapsing against y = 0, with the isolated point near +100 at
`dist_goal` ≈ 0 standing out as the goal-reaching bonus mentioned above.

- **Partial dependence** (`experiments/plotting_phase0b.plot_partial_dependence`,
  sweeping each of the 15 input dimensions across its observed range
  with the other 14 held at their mean) — `lidar_0` and `delta_goal_0`
  show the expected monotone shape; several other dimensions (`agent_0`,
  `agent_1`, most `mvt_*` and `lidar_*`) show an inverted-U shape
  instead. Consistent between a 20-episode and a 100-episode check, so
  not sampling noise — either genuine learned structure or an artifact
  of evaluating held-out dimensions at an off-manifold reference point
  (a known limitation of partial dependence plots, not resolved either
  way here).

![GCL recovered reward's partial dependence on each of the 15 input dimensions, easy_easy](../experiments/results/phase0b_gcl_easy_easy_final_partial_dependence.png)

`lidar_0` (row 1, column 4) and `delta_goal_0` (row 2, column 1) trace a
clean, single-direction slope end to end — the monotone shape described
above. Most other panels — `agent_0`, `agent_1`, `mvt_0`-`mvt_2`, and
several `lidar_*` — instead rise partway through their range and fall
back down, an inverted-U rather than a straight trend, most visibly on
`agent_0`/`agent_1` in the top-left corner.

- **Visual consistency check** (`experiments/visual_eval_gcl.py`, adapted
  from NanoGoal-RL's own `visual_eval.py`) — the expert and the policy
  trained only on the recovered reward, replayed deterministically on the
  *same* world seeds. Six held-out seeds, drawn reproducibly from the test
  pool (`--n-seeds 6 --seed 0`, not hand-picked, and the one failure is
  kept below):

| seed | expert | recovered (GCL) |
|---|---|---|
| 2314 | success, 296 steps, return 69.7 | **failure**, 802 steps (truncated), return −38.2 |
| 8998 | success, 296 steps, return 108.9 | success, 310 steps, return 107.6 |
| 7318 | success, 189 steps, return 110.0 | success, 201 steps, return 109.3 |
| 1937 | success, 111 steps, return 110.5 | success, 111 steps, return 110.3 |
| 3817 | success, 158 steps, return 110.3 | success, 157 steps, return 109.9 |
| 6172 | success, 163 steps, return 110.2 | success, 165 steps, return 109.5 |

  Expert 6/6, recovered 5/6 — the same ballpark as the 0.833 vs 0.767
  measured over 30 seeds above (six seeds say nothing statistically; this
  is a visual sanity check, the 30-seed numbers remain the result). On the
  five successful seeds the recovered policy's true-reward return is within
  about 1.3 of the expert's and its episode length within 14 steps.
  In each GIF below, **left = expert, right = recovered policy**.

  *Seed 1937* — the two agents leave the same start and the dashed trails
  are nearly superimposable down to the goal; both finish in exactly 111
  steps:

![Expert (left) vs GCL-recovered policy (right), seed 1937, easy_easy](../experiments/results/visual_eval/phase0b_gcl_easy_easy_seed1937.gif)

  *Seed 3817* — same picture on a world with a large obstacle between the
  start and the goal: both agents follow the same route below it and reach
  the goal within one step of each other (158 vs 157):

![Expert (left) vs GCL-recovered policy (right), seed 3817, easy_easy](../experiments/results/visual_eval/phase0b_gcl_easy_easy_seed3817.gif)

  *Seed 7318* — the recovered policy also reaches the goal, but not by the
  identical route: its trail bends more before the final approach and it
  takes 12 more steps (201 vs 189). A difference of style, not of outcome:
  consistent with a reward that has the right overall structure without
  matching the true one exactly (see Limitations on ill-posedness):

![Expert (left) vs GCL-recovered policy (right), seed 7318, easy_easy](../experiments/results/visual_eval/phase0b_gcl_easy_easy_seed7318.gif)

  *Seed 2314 — the failure case.* The expert goes straight down past a
  small obstacle; the recovered policy never leaves the top-right corner
  of the map, against the dark overhang, until the 802-step truncation.
  This is the kind of failure the 0.067 `success_rate_gap` counts, and it
  is a stuck-near-an-obstacle behavior rather than a wrong-direction one.
  Why it happens (a local optimum of the recovered reward, or a policy that
  never explored out of that corner) was not diagnosed:

![Expert (left) vs GCL-recovered policy (right), seed 2314, easy_easy, failure case](../experiments/results/visual_eval/phase0b_gcl_easy_easy_seed2314.gif)

  The two remaining GIFs (seeds 8998 and 6172) are in
  `experiments/results/visual_eval/`.

Not yet checked: whether this holds on `medium_easy` or the
`easy_medium` seed_mode, and whether AIRL reaches a comparably close
behavioral match on the same `easy_easy` cell — the natural next
comparison, feeding directly into Phase 3's own cross-method comparison.

## What this result does and does not establish

- It is **one run, one training seed, one cell** (`easy` model × `easy`
  seed_mode). The stopping point (iteration 700) was chosen with the true
  reward, which is legitimate for simulation validation and has no analogue
  on real worm data (see the README's Limitations).
- Behavioural recovery is measured against an imperfect demonstrator (the
  expert succeeds 0.833 of the time on these seeds), so the gap is not
  guaranteed to be non-negative.
- The comparison with AIRL on the same cell is in
  [`airl_easy_easy.md`](airl_easy_easy.md). In both cases the evaluated policy
  is the one trained *inside* the method's own loop, against the learned
  reward only. A stricter test — freezing the recovered reward and training
  a brand-new policy from scratch on it — has not been run for either method
  yet (see [`next_steps.md`](next_steps.md)).
