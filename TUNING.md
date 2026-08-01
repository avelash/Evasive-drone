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

## Two bugs found while tuning

- **Best-effort plans never locked.** The hold test required full clearance,
  but best-effort plans exist precisely because nothing reaches it — so the
  planner re-planned every step. Per-step cost **7.6 ms → 0.118 ms**, now
  inside the 2 ms simulation-step budget.
- **Sub-sample blindness.** At 0.1 s sampling a 40 m/s threat jumps 4 m
  between samples and could pass through the drone unseen. Closest approach is
  now solved analytically *between* samples.

---

## KPI outcomes

Phase 1 scenario, 10 shots (4 dead-on, 3 grazing, 3 decoys):

| | hits | distance flown | stabilised |
|---|---|---|---|
| no evasion, 6 m/s | 7/10 | 54.6 m | 59.5% |
| planner, 6 m/s | **0/10** | **17.9 m** | 56.0% |
| planner, 16 m/s | **0/10** | 19.2 m | 61.6% |
| planner, 20 m/s | **0/10** | **18.6 m** | **63.6%** |
| planner, 25 m/s | 3/10 | 24.7 m | 60.7% |

The tuning improved all three KPIs together rather than trading between them.
Most of the baseline's 54.6 m is *involuntary* travel from being knocked
around; the planner's ~19 m is deliberate, minimal dodging.

---

## Gotcha for future work

**`DroneAgility` describes the controller as tuned.** Change `xy_gains`,
`attitude_gains` or `max_tilt_rad` and its constants must be re-measured — a
stale model makes the planner commit to dodges the drone cannot finish, which
is exactly the failure that cost two shots in Round 2. The measured values are
recorded in `src/planner/agility.py` and asserted in `tests/test_agility.py`.
