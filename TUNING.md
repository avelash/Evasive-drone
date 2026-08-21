# Controller tuning log

How the drone went from evading threats at ~10 m/s to evading them at 20 m/s,
without adding an emergency burst mode.

Each round was driven by measurement, not guesswork: command a lateral step
from hover, time the displacement, and re-run the Phase 1 scenario.

---

## Starting point

| | |
|---|---|
| position gains | `kp=2.0, kd=1.5` |
| attitude gains | `kp=6.0, kd=1.0` |
| max tilt | 0.26 rad (15°) |
| dodge 0.5 m | 0.98 s |
| reliable evasion up to | **~10 m/s** |

---

## Round 1 — the position loop was under-driving

**Problem.** The drone looked sluggish. It was not hitting any physical
limit: the outer loop computes `accel = kp x error`, so a typical 0.6 m dodge
asked for only 7° of tilt out of the 15° available — **47% of the envelope**.

**Change.** `xy_gains` 2.0/1.5 → `8.0/3.5`, `attitude_gains` kp 6 → 10, max
tilt 15° → 35°. Raising `kd` alongside `kp` is what kept it damped.

**Outcome.** Faster *and* steadier:

| | before | after |
|---|---|---|
| dodge 0.5 m | 0.98 s | **0.498 s** |
| dead time | 0.13 s | **0.084 s** |
| overshoot | 20.8% | **12.8%** |
| recovery from a hit | 7.84 s | **3.83 s** |
| hover drift | 0.000 m | 0.000 m |
| reliable evasion | ~10 m/s | **~16–18 m/s** |

---

## Round 2 — the planner's model of the drone was wrong

Tuning alone still lost two shots: a close dead-on shot and an overhead drop.
Two plausible explanations were measured and **both were wrong** — vertical
movement turned out to be *faster* than horizontal (no tilt to establish
first), and tilt was nowhere near motor-limited (even 65° uses only 2.3 of the
10 available thrust per rotor).

**Actual problem.** The position loop is proportional, so speed depends on how
far you *aim*, not how far you want to go:

| aim | displacement after 0.375 s |
|---|---|
| 0.6 m | 0.181 m |
| 1.0 m | 0.280 m |
| 3.0 m | **0.473 m** |

`DroneAgility` assumed a flat-out charge and reported 0.469 m for *every*
aim. So the planner chose the cheapest 0.6 m dodge — correct for the KPIs —
believing it was fast enough, when it delivered barely a third of that.

**Changes.**

- `predict_path` now models the real control law in closed form: a
  second-order step response, limited by acceleration early (tilt limit) and
  by command later (the loop easing off). Matches measurement within 24 mm and
  reproduces the real ~13% overshoot.
- `escape_distances` gained longer options (2.5 m, 4.0 m) so the planner can
  aim further when short of time. Cost still prefers short hops when there is
  time for one, so the KPIs are unaffected.
- Accel→tilt conversion uses exact `arctan(a/g)` instead of the small-angle
  `a/g`, which under-commanded by a third at high tilt.
- max tilt 35° → 55°, `attitude_gains` kp 10 → 20.

**Outcome.** Dodge 0.5 m in **0.386 s**; reliable evasion to **20 m/s**.

---

## Round 3 — dodging as late as safely possible

**Problem.** The planner is greedy per step: it asks only "where should I be
heading right now", so the instant a threat made home unsafe *anywhere in the
3 s horizon*, it left. Measured against a 6 m/s threat, it committed **1.97 s
before impact for a dodge needing 0.50 s** — about 1.5 s per shot parked
off-station for no reason. The waste grows as threats get slower, so it hurt
most in Phase 1, the gentle case.

**Change.** Home is now also accepted while there is still time to dodge
later: `time_to_closest_approach > commit_margin x dodge_time`. Guarded so it
only applies before committing (a dodge in progress is seen through, never
reversed) and only while the drone is actually home. `commit_margin = 0`
disables it entirely.

**Choosing the margin.** Swept over the full scenario. Waiting longer trades
Home Stabilization against Kinematic Efficiency — a late dodge must aim
further to move fast enough, so it overshoots more on the way back:

| margin | hits | arc | stabilised |
|---|---|---|---|
| 0.0 (always dodge) | 0/10 | 15.55 m | 58.9% |
| 1.5 | 0/10 | 23.54 m | 69.5% |
| **2.5** | **0/10** | **15.46 m** | **69.9%** |
| 3.5 | 0/10 | 15.62 m | 63.7% |
| 5.0 | 0/10 | 15.55 m | 58.9% |

2.5 beats always-dodging on *every* metric rather than trading. At 5.0 the
deadline is never reached and behaviour returns exactly to the old baseline,
which is the check that the mechanism degrades cleanly.

**Outcome.** At 6 m/s: stabilisation **58.9% → 69.9%**, distance flown
slightly *down*, survival unchanged. At 16 and 20 m/s the numbers are
identical to before — fast threats leave no slack to defer, so the rule
correctly does nothing.

---

## Two bugs found while tuning

- **Best-effort plans never locked.** The hold test required full clearance,
  but best-effort plans exist precisely because nothing reaches it — so the
  planner re-planned every step. Per-step cost **7.6 ms → 0.118 ms**, now
  inside the 2 ms simulation-step budget.
- **Sub-sample blindness.** At 0.1 s sampling a 40 m/s threat jumps 4 m
  between samples and could pass through the drone unseen. Closest approach is
  now solved analytically *between* samples.

---

## Round 4 — planning inside the timing budget

**Problem.** Adding fault supervision made the cost visible: a Phase 3 run
logged **235 budget overruns, worst 44 ms**, against a 2 ms physics step. This
is the "Trajectory Optimization Latency" risk from the design review, measured
rather than predicted. The cause was shape, not algorithm — a replan weighs
~110 candidates against every live threat, and doing that one numpy call at a
time is dominated by per-call overhead.

**Change.** Score in bulk instead of looping: `predict_paths` builds every
candidate trajectory at once, `min_separation_batch` closes every candidate
against a threat at once, and `_score_all` combines them. The single-target
versions now delegate to the batch ones, so there is one implementation rather
than two that could drift.

**Outcome.**

| | worst plan | overruns |
|---|---|---|
| Phase 1 | 21.1 ms → **1.97 ms** | 3 → **0** |
| Phase 2 | — → **2.28 ms** | — → **0** |
| Phase 3 | 44.1 ms → **24.3 ms** | 235 → **3** |

Verified bit-identical to the loop version — zero difference across
min-separation, path prediction, and all 110 candidates of a real scoring
call. This was a speed change only, not a behaviour change.

**And the measurement itself was wrong.** The budget check used wall-clock
time, which cannot tell "the planner is slow" from "the machine is busy": with
the viewer attached, the renderer preempting the thread made a ~2 ms plan
measure **170 ms**. It now uses CPU time, so the number means the same thing
on a loaded laptop as an idle one. A blocked planner is no longer mistaken for
an expensive one — there is a test for exactly that.

---

## Round 5 — the Home Stabilization metric was measuring the wrong thing

The design review defines Home Stabilization as *"the total percentage of
runtime the drone maintains positioning inside the defined boundary envelope"*.
That is binary, and binary metrics saturate. Under sustained attack the drone
is almost never inside a 0.2 m envelope, so the score collapses toward zero and
stops distinguishing "hovering just outside" from "flung across the arena" —
there is no credit for getting most of the way home.

Worse, it ranks the wrong system first:

| Phase 2 | in envelope | hits |
|---|---|---|
| planner | 31.1% | **0** |
| no evasion | **49.6%** | 4 |

Standing still and taking four hits scores *better* than dodging all ten,
because a drone that never leaves home never leaves the envelope. Phase 1 is
the same story more quietly — 69.9% vs 66.5% for a system that took seven hits.

**Change.** Report **mean distance from home** (time-weighted) and **peak
distance** alongside the original percentage. Both are continuous, so every
metre of getting back counts, and neither can be gamed by refusing to move.

The committed definition is kept rather than replaced: swapping a metric
because it flatters the result is not analysis. It is reported next to the one
that actually discriminates, and this is the justification.

**Outcome.** The new measures separate the systems cleanly, in the right
direction, on every scenario:

| | mean off home | peak |
|---|---|---|
| Phase 1, planner | **0.22 m** | **1.47 m** |
| Phase 1, no evasion | 0.54 m | 4.30 m |
| Phase 2, planner | **0.52 m** | **1.60 m** |
| Phase 2, no evasion | 1.47 m | 8.51 m |

Peak turns out to be the sharpest discriminator of the three — it is the "did
you ever get flung across the arena" number, and a hit is what produces one.

---

## Round 6 — the emergency burst, built and rejected

The design review proposes a *"proximity-based emergency burst"*: when
something is about to hit, bypass the optimiser and fire a maximum-effort
impulse straight off the threat's track. It was implemented and measured.

**It never helped.** Eighteen threshold combinations, every one worse than
leaving it off:

| burst config | Phase 3 survived | Phase 3 distance |
|---|---|---|
| **off** | **43.5 s** | **82.5 m** |
| best (t<0.20 s, miss<0.45 m, aim 2 m) | 42.9 s | 83.7 m |
| t<0.40 s, miss<0.70 m, aim 5 m | 41.7 s | 119.0 m |
| worst (t<0.40 s, miss<0.70 m, aim 2 m) | 28.5 s | 45.4 m |

The pattern is the finding: **the tightest trigger scored best precisely
because it almost never fired.** Every step toward firing more made things
worse, down to 34% worse survival at the extreme. Phase 1 told the same story
in distance flown — 15.5 m off, up to 24.2 m on.

Two reasons, both predictable in hindsight:

- **Its one trick was already there.** The burst's insight is "aim far so the
  position loop stays saturated", but Round 2 had already added long options
  to `escape_distances` for exactly that reason, and scoring picks them when
  time is short. The burst offered nothing the planner could not already do.
- **It is blind to every threat but one.** That is what "bypasses
  optimization" means, and it is fine against a single sphere. Against a
  coordinated volley it dives away from one shot and into the next, while the
  scored path weighs all of them at once. Phase 3 suffered most, which is
  exactly where the volleys are.

**Kept in the code, disabled by default** (`PlannerConfig.burst_enabled`), with
tests pinning both the mechanism and the default. It is a mitigation the
approved design named, so the measurement is the deliverable — deleting it
would leave the design document claiming something untested, and shipping it
enabled would trade 15% of Phase 3 survival for a slide.

---

## KPI outcomes

Phase 1 and 2: 10 shots each. Phase 3 runs until the drone is hit.

| | survival | distance flown | mean off home | peak | in envelope |
|---|---|---|---|---|---|
| Phase 1, no evasion | 3/10 | 47.96 m | 0.54 m | 4.30 m | 66.5% |
| **Phase 1, planner** | **10/10** | **15.46 m** | **0.22 m** | **1.47 m** | 69.9% |
| Phase 2, no evasion | 6/10 | 32.49 m | 1.47 m | 8.51 m | 49.6% |
| **Phase 2, planner** | **10/10** | **13.86 m** | **0.52 m** | **1.60 m** | 31.1% |
| **Phase 3, planner** | **43.5 s survived** | 82.52 m | 1.21 m | 3.62 m | 8.3% |

The tuning improved survival, distance and closeness-to-home together rather
than trading between them. Most of a baseline run's distance is *involuntary*
travel from being knocked around; the planner's is deliberate, minimal dodging.

Phase 3 is the clearest case for the new metric: 8.3% "stabilised" reads like
a system falling apart, while a mean of 1.21 m and a peak of 3.62 m describe
what actually happened — tight dodges and immediate returns, under continuous
attack from escalating volleys, for 43 seconds.

Overall: survivable threat speed roughly **doubled** (~10 → 20 m/s) while
distance flown fell by **68%** and mean distance from home by **59%**.

---

## Gotcha for future work

**`DroneAgility` describes the controller as tuned.** Change `xy_gains`,
`attitude_gains` or `max_tilt_rad` and its constants must be re-measured — a
stale model makes the planner commit to dodges the drone cannot finish, which
is exactly the failure that cost two shots in Round 2. The measured values are
recorded in `src/planner/agility.py` and asserted in `tests/test_agility.py`.
