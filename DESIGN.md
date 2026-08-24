# Evasive Drone — Design Document

Course 20973, Workshop in Autonomous Systems Simulation.

A quadcopter holds a fixed home coordinate, detects incoming projectiles,
predicts their paths, dodges the ones that threaten it, and returns. This
document covers the architecture, the scenarios, the measurements, and the
decisions that did not survive contact with the data.

Implementation history is in [TUNING.md](TUNING.md), self-evaluation in
[SELF_EVALUATION.md](SELF_EVALUATION.md), install and run instructions in
[README.md](README.md). The original design review presented at mid-semester
is in [docs/](docs/).

---

## 1. Requirements

**Functional**

| | |
|---|---|
| **Detection** | Poll simulation state every physics step and monitor the trajectory of external objects. |
| **Evasion** | Determine whether a predicted trajectory is a threat, and if so perform a minimal evasive manoeuvre. |
| **Retention** | Maintain a stable fixed home coordinate and return there after any disturbance. |

**Technical**

- Python 3.11 with native MuJoCo bindings and NumPy.
- The see-think-act cycle must fit a hard timing budget matching the
  simulation step rate (2 ms).
- Newtonian kinematics for trajectory projection; escape computed as a
  perpendicular displacement from the threat's path.

---

## 2. Architecture

The chosen design is **Tracker & Planner** — predictive rather than reactive.
The alternative considered was a reactive subsumption stack (priority layers
with an arbitrator), rejected because it chatters: the moment a threat leaves
the sensor window, evasion releases and control returns to "go home", which
can drive the drone back into danger. It also has no temporal awareness, so
dodging one sphere can move into the path of another.

```
  MuJoCo (qpos / qvel)
          |
          v
  [ State ]        DroneState, ThreatState -- decouples everything
          |        below from the simulator
          v
  [ Tracker ]      projects each threat forward:
          |        p(t) = p0 + v0*t + 0.5*g*t^2
          v
  [ Planner ]      generates candidate escape positions,
          |        scores every one against every threat,
          |        picks the cheapest that clears them
          v
  [ Supervisor ]   fault isolation: nothing above the
          |        controller may break flight
          v
  [ Controller ]   cascaded PID: position -> attitude
          |
          v
  [ Mixer ]        thrust + roll/pitch/yaw -> 4 motor commands
```

### Layer responsibilities

**State** (`src/common/state.py`) converts MuJoCo's flat arrays into
`DroneState` and `ThreatState`. Because the layers above depend on these
rather than on MuJoCo, the entire control and planning stack is testable
without a simulator — which is why the suite runs in under a second. Only the
5 kill-geometry tests load the model, and those check the kill radius against
the airframe declared in the MJCF, so reading it from there is the point.

**Tracker** (`src/threats/tracker.py`) projects each threat over a 3 s
horizon. Threats are unpowered and drag is not modelled, so this is *exact*
rather than estimated — the payoff of the idealised-radar decision. The
tracker deliberately knows nothing about the drone: "where will this go" has
one objective answer, independent of who is asking.

**Planner** (`src/planner/`) is candidate generation plus scoring. Scoring is
the invariant: it already evaluates every candidate against *every* threat, so
one sphere and twenty use identical code. Only candidate generation grows for
harder scenarios. Three pieces:

- `geometry.py` — closest approach and escape directions, pure functions.
- `agility.py` — a calibrated model of how fast the drone can actually reach a
  given target. This is what stops the planner promising dodges it cannot
  deliver.
- `planner.py` — generation, scoring, selection, plan locking.

**Supervisor** (`src/supervisor.py`) ranks the layers by trust: the controller
always runs and its output is checked; the planner may raise, stall or return
nonsense and is isolated; a constant hover command is the floor. Losing
evasion is survivable, losing flight is not.

**Controller** (`src/pid/`) is a cascaded PID — an outer position loop
producing a desired tilt, an inner attitude loop achieving it, plus altitude
and heading. One generic `PIDController` is reused for all six axes.

### Sequence, one physics step

```
  read qpos/qvel        ->  DroneState, ThreatState
  tracker.predict_all   ->  {threat_id: PredictedPath}
  planner.plan          ->  EscapePlan | None   (None = go home)
  controller.set_target ->  position setpoint
  controller.compute    ->  RotorCommand
  mixer                 ->  d.ctrl[0..3]
  mj_step               ->  physics advances 2 ms
```

---

## 3. Key design decisions

### 3.1 Compare two moving bodies, never a body against a point

`PredictedPath.times` is relative — "seconds from now" — so the same array
means different absolute moments on different steps. Two consequences shape
the whole planner:

**Scoring predicts the drone's path too.** Judging a candidate as a static
position ignores that the drone takes ~0.8 s to get there: it could fly
*through* a threat en route and still score as safe. Both trajectories are
sampled at the same times and compared element-wise.

**Decisions are stored; predictions never are.** A plan holds a target
position, and its validity is re-derived from the current instant on every
evaluation. Comparing mismatched horizons is therefore structurally
impossible.

*Known limit:* a 3 s horizon cannot see a threat reaching the escape point at
4 s. Dodges take ~1 s, so the margin is comfortable, but it is an assumption
rather than a guarantee.

### 3.2 Sub-sample accuracy

The tracker samples 30 points over 3 s — one every 0.104 s. Taking the minimum
over those samples assumes the threat does not move far between them, which
fails exactly when it matters most:

| threat speed | naive sampled minimum | true closest approach |
|---|---|---|
| 6 m/s | 0.21 m | 0.00 m |
| 25 m/s | 0.83 m | 0.00 m |
| 40 m/s | **1.86 m** | 0.00 m |

At 40 m/s a dead-on shot appears to miss by 1.86 m — a comfortable clearance —
and the planner would take no action at all. **The error grows with speed, so
the fastest threats were the most invisible.** Closest approach is now solved
analytically between samples: each consecutive pair is treated as a segment
and minimised in closed form.

### 3.3 Minimal displacement, and when to abandon it

Escape direction is taken perpendicular to the threat's track, which is the
minimum-displacement escape by construction — any other direction needs more
travel for the same clearance. Selection then takes the *cheapest* candidate
that clears the threats, cost being distance from home. Both KPIs are encoded
directly in the scoring rather than pursued separately.

When nothing clears them, the planner takes the reachable option with the most
clearance rather than giving up: a glancing blow beats a direct hit, and this
is what stops fast Phase 3 threats degrading evasion to nothing.

### 3.4 Deferring the commitment

The planner is greedy per step — it answers "where should I be heading right
now", with no way to represent "wait, then dodge". Measured against a 6 m/s
threat it committed **1.97 s before impact for a dodge needing 0.50 s**,
parking off-station for no reason.

Home is now also accepted while there is still time to dodge later. The margin
is the dial between two KPIs pulling in opposite directions: waiting keeps the
drone home, but spends the buffer that protects survival if a prediction is
wrong. Swept across the full scenario, 2.5× the required dodge time beat
always-dodging on *every* metric rather than trading between them.

### 3.5 Plan locking

Once committed, a plan is held while the threat set is unchanged and it has
not degraded. Two reasons: the drone has a 0.06 s dead time before it moves at
all, so re-deciding mid-dodge wastes the only budget it has; and constant
re-targeting is precisely the chattering that disqualified the subsumption
alternative.

---

## 4. Simulation scenarios

| | Phase 1 | Phase 2 | Phase 3 |
|---|---|---|---|
| shots | 10 | 10 | unbounded |
| timing | sequential, waits for home | fixed clock, overlapping | escalating volleys |
| aiming | home, with grazes and decoys | + CUTOFF and LEAD | all four, coordinated |
| ends | after 10 shots | after 10 shots | on first hit |

**Aiming modes.** `HOME` and `DRONE` are naive — they only know where
something is now. `CUTOFF` aims at the midpoint between drone and home,
attacking the space it must fly back through. `LEAD` is a classic intercept,
projecting the drone forward by the shot's flight time.

The distinction is not academic. Against a non-evading baseline, the naive
"aim at the drone" shots **missed** a drone that was already moving, while
CUTOFF and LEAD both landed. In Phase 3, LEAD is the shot that lands the
killing hit in every run.

**Phase 3 escalation is volley-driven, not time-driven.** Difficulty is a
function of volleys *survived*, so the drone earns each step up. Volleys grow
from 2 shots to 5, speed climbs from 7 m/s without limit, and intervals
shorten below the shots' own flight times so there is never a quiet moment to
recover in. Within a volley, shots start staggered — arriving one after
another — and converge on simultaneous at full intensity, with complementary
aims so one covers where the drone is, another the way home, another where it
is heading.

Escalation is deliberately **unbounded**. Volley size and interval have
physical floors, but speed keeps rising, which is what guarantees the run
terminates and Time Survived always has a value.

---

## 5. Performance metrics

| KPI | Definition |
|---|---|
| **Time Survived** | Simulation runtime before the first kill (Phase 3). |
| **Home Stabilization** | Time inside the home envelope, plus **mean and peak distance from home**. |
| **Kinematic Efficiency** | Integrated arc length of the drone's actual path. |

### What counts as a kill

Anything closer than **0.45 m, centre to centre**, is a kill. That is not a
mujoco contact: it is the rotor-disc radius — the rotors sit at (±0.3, ±0.3),
so the discs reach 0.424 m out. The drone is scored as though they were real
spinning rotors, because a sphere inside one has gone through a propeller, and
a quadrotor that loses a propeller is down.

The rotors are `<site>` elements, so they are drawn but never collide. The only
geometry that does collide is a 0.1 m hub and two 0.02 m arms reaching 0.3 m
along x and y. A kill can therefore look like a miss on screen, with visible
air between the sphere and the frame. So every kill logs the actual distance,
and whether the airframe was really touched:

```
*** HIT by shot 60 (v22 lead) at 0.44m -- bubble entry, 0.20m clear of the frame ***
*** HIT by shot 1 (slow opener -> home) at 0.44m -- airframe contact, 0.02m into the frame ***
```

### Why Home Stabilization gained two more measures

The originally committed definition — percentage of runtime inside a fixed
envelope — is binary, and binary metrics saturate. Under sustained attack the
drone is almost never inside a 0.2 m envelope, so the score collapses toward
zero and stops distinguishing "hovering just outside" from "flung across the
arena".

Worse, it ranks the wrong system first:

| Phase 2 | in envelope | hits |
|---|---|---|
| planner | 31.1% | **0** |
| no evasion | **49.6%** | 4 |

Standing still and taking four hits scores *better* than dodging all ten,
because a drone that never leaves home never leaves the envelope. Mean and
peak distance are continuous, cannot be gamed by refusing to move, and
separate the systems by 2.5–3× in the correct direction. The original
percentage is still reported — swapping a metric because it flatters the
result is not analysis.

### Results

| | survival | distance flown | mean off home | peak | in envelope |
|---|---|---|---|---|---|
| Phase 1, no evasion | 3/10 | 47.96 m | 0.54 m | 4.30 m | 66.5% |
| **Phase 1** | **10/10** | **15.46 m** | **0.22 m** | **1.47 m** | 69.9% |
| Phase 2, no evasion | 6/10 | 32.49 m | 1.47 m | 8.51 m | 49.6% |
| **Phase 2** | **10/10** | **13.86 m** | **0.52 m** | **1.60 m** | 31.1% |
| **Phase 3** | **43.5 s** | 82.52 m | 1.21 m | 3.62 m | 8.3% |

Most of a baseline run's distance is *involuntary* — the drone being knocked
around. The planner's is deliberate, minimal dodging.

Phase 3 is the clearest case for the added measures: 8.3% "stabilised" reads
like a system falling apart, while a mean of 1.21 m and a peak of 3.62 m
describe what actually happened — tight dodges and immediate returns, under
continuous attack, for 43 seconds.

---

## 5b. Autonomy: reproducible runs, unscripted behaviour

Every result above is reproducible — the same command gives the same numbers
every time. That is worth being precise about, because reproducibility could
be mistaken for a scripted demonstration.

**The determinism is in the scenario, not the drone.** Threat patterns are
generated from a seed, so the same seed replays the same attack. The drone is
given no scenario data whatsoever: it receives only threat positions and
velocities read from the physics engine. It has no notion of how many shots
are coming, from where, at what speed, or that "phases" exist at all.

**The scenarios are reactive, so there is no fixed script to tune against.**
Phase 2 and Phase 3 aim at the drone's *live* position — `CUTOFF` targets the
midpoint of its actual route home, `LEAD` projects where it is actually
heading. Both depend on choices the drone made moments earlier, so the threat
pattern is a function of the drone's own behaviour.

**Measured across seven unseen threat patterns.** `--seed random` generates
bearings, distances, heights, speeds and volley composition the drone has
never encountered:

| seed | survived | volleys cleared | shots faced | mean off home | faults |
|---|---|---|---|---|---|
| 7 | 43.5 s | 37 | 125 | 1.21 m | none |
| 1 | 31.9 s | 22 | 61 | 0.95 m | none |
| 2 | 39.3 s | 31 | 95 | 1.16 m | none |
| 3 | 41.7 s | 34 | 110 | 1.15 m | none |
| 42 | 30.6 s | 21 | 56 | 0.76 m | none |
| 99 | 40.5 s | 32 | 101 | 1.08 m | none |
| 1234 | 26.3 s | 17 | 44 | 0.77 m | none |

Mean 36.3 s, range 26.3–43.5 s, standard deviation 6.1 s, and **no faults in
any run**. The spread is the difficulty of the draw, not instability: an early
volley that happens to arrive from three converging bearings is simply a
harder problem than one that does not.

What this does *not* claim is that the drone survives anything. It is hit in
every Phase 3 run by construction, and reliable evasion degrades above roughly
20 m/s. The claim is narrower and testable: its behaviour is derived from what
it observes, not from the scenario it happens to be in.

---

## 6. Challenges, and what happened to them

### Trajectory optimisation latency — real, and fixed

Predicted in the design review, and it materialised: a Phase 3 run logged
**235 budget overruns, worst 44 ms**, against a 2 ms physics step. The cause
was shape rather than algorithm — a replan weighs ~110 candidates against every
live threat, and one NumPy call per pair is dominated by call overhead.
Scoring is now batched.

| | worst plan | overruns |
|---|---|---|
| Phase 1 | 21.1 ms → **1.97 ms** | 3 → **0** |
| Phase 2 | → **2.28 ms** | **0** |
| Phase 3 | 44.1 ms → **24.3 ms** | 235 → **3** |

Verified bit-identical to the previous implementation: a speed change only.

*The measurement was also wrong.* The budget check used wall-clock time, which
cannot separate "the planner is slow" from "the machine is busy" — with the
viewer attached, renderer preemption made a ~2 ms plan measure **170 ms**. It
now uses CPU time.

### Planner freezes — mitigated by isolation

The `try/finally` fallback from the design review is implemented, and
generalised into the supervisor. Exceptions in tracker or planner fall back to
holding home; exceptions in the controller fall back to a constant hover
command; non-finite states and motor values are rejected before they spread.
On any exit path the motors are left holding stable hover.

Verified by fault injection: with the planner raising on **every call for 3500
consecutive steps**, the drone held station at z = 3.000, 0.000 m from home.

*Honest scope:* this catches exceptions, bad values and budget overruns. A true
infinite loop in-process would need a watchdog thread, which is not
implemented — the planner has no unbounded loops by construction (fixed
candidate count, fixed sample count), so hangs are structurally excluded rather
than defended against.

### Proximity emergency burst — built, measured, rejected

The design review proposed bypassing the optimiser for a maximum-effort
impulse when a threat gets close. It was implemented and swept over 18
threshold combinations. **Every one was worse than leaving it off**: Phase 3
survival 43.5 s off, 42.9 s at best, 28.5 s at worst.

The shape of the result is the finding — the tightest trigger scored best
precisely because it almost never fired. Two reasons: the burst's one idea
(aim far so the position loop stays saturated) was already in the planner,
which aims further when short of time; and a burst is blind to every threat
but the one it flees, so in a coordinated volley it dives away from one sphere
and into the next.

It is kept in the code, disabled by default, with tests pinning the mechanism
and the default. Deleting it would leave this document claiming an untested
mitigation.

---

## 7. Self-evaluation

Development process, challenges and lessons learned are in
[SELF_EVALUATION.md](SELF_EVALUATION.md).
