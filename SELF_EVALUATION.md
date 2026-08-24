# Self-Evaluation and Reflective Analysis

Evasive Drone — Course 20973, Workshop in Autonomous Systems Simulation.

---

## Development process

The project was built in layers, each one verified before the next was
started, because every layer depended on the one below being trustworthy:

1. **Hover** — a single-axis altitude PID, to prove the physics and the
   control loop worked at all.
2. **Lateral flight** — cascaded position/attitude control, which is what
   makes any manoeuvre possible.
3. **Yaw** — added after impacts revealed the drone could not recover from
   being spun.
4. **Threats** — a recyclable sphere pool and ballistic aiming, so there was
   something to detect.
5. **Tracker** — Newtonian trajectory prediction.
6. **Planner** — candidate generation and scoring.
7. **Supervision** — fault isolation, once there was enough machinery to fail.

Two practices did most of the work. **Every layer was decoupled from MuJoCo**,
so 121 tests run in under a second without a simulator, only the 5 checking
kill geometry needing the model — which is what made five rounds of tuning
affordable rather than tedious. And **every claim was measured**: gains were
chosen by timing step responses, the deferral margin by sweeping it across the
full scenario, the emergency burst by sweeping 18 threshold combinations.
Nothing was kept because it seemed reasonable.

The full record of what changed and why is in [TUNING.md](TUNING.md).

---

## What worked

**The architectural bet paid off.** The planner was designed so that scoring
evaluates every candidate against *every* threat, even when only one existed.
When Phase 2 introduced overlapping threats, the planner required **no changes
at all** — multi-threat worked on first contact. The cost of that decision was
a slightly more general scoring loop; the payoff was an entire phase of the
project arriving for free.

**Testing without the simulator.** Making `DroneState` and `ThreatState` plain
data, rather than passing MuJoCo objects around, meant control and planning
logic could be tested by constructing inputs directly. A test suite that runs
in 0.5 s gets run constantly; one that takes a minute does not.

**Measuring instead of assuming.** Twice, the obvious explanation was wrong and
measurement said so: vertical movement turned out to be *faster* than
horizontal, not slower, and the tilt limit turned out never to be the
constraint — even 65° of tilt uses only 2.3 of the 10 available thrust per
rotor.

---

## What went wrong, and how it was caught

Three of the most consequential bugs were found by **review questions**, not by
tests:

**Candidates were scored as static positions.** The planner asked "if I were
standing at this point, would the threat come close?" — ignoring that the
drone takes ~0.8 s to *get* there. A target could be perfectly safe to stand
at while the route to it passed straight through the threat. Found by asking
how predictions taken at different timesteps line up with each other.

**The agility model assumed a flat-out charge.** The position loop is
proportional, so it eases off as it approaches its target: aiming 0.6 m away
produces 0.181 m of displacement in 0.375 s, while aiming 3.0 m away produces
0.473 m. The model reported 0.469 m for *both*. The planner therefore chose
cheap 0.6 m dodges — correct for the efficiency KPI — believing they were as
fast as large ones, when they delivered a third of the movement.

**The Home Stabilization metric ranked the failing system first.** Measuring
the percentage of time inside a fixed envelope, a drone that never leaves home
scores perfectly — including while being hit. In Phase 2, not evading scored
49.6% with four hits; evading everything scored 31.1% with none.

**The common thread:** all three were *plausible*, and all three produced
numbers that looked reasonable. The tests passed throughout, because the code
was correctly doing what it had been written to do. What it had been written
to do was wrong. Tests verify implementation against intent; they cannot
verify intent — that took someone asking why the numbers looked the way they
did.

---

## Lessons learned

**A metric that cannot be gamed is worth more than one that is easy to
define.** "Percentage of time inside a radius" is simple to state and simple
to compute, and it rewarded standing still and being destroyed. Mean and peak
distance from home are barely harder and cannot be won by refusing to move.

**Instrumentation needs its own scrutiny.** The supervisor's timing budget was
measured in wall-clock time, so when the viewer's renderer preempted the
control thread, a 2 ms planning call was reported as taking **170 ms**. The
instrumentation found a real problem (235 genuine overruns) and then invented
a fake one. Switching to CPU time fixed it.

**A negative result is still a result.** The emergency burst was a mitigation
named in the approved design. It was implemented, swept over 18 configurations,
and every one was worse than leaving it off. It is kept in the codebase,
disabled, with tests — because deleting it would leave the design document
claiming something untested, and enabling it would have traded 15% of Phase 3
survival for a feature that looked good on a slide.

**Optimising one objective can undermine another in a way the metrics do not
show.** Minimum-displacement dodging is optimal for Kinematic Efficiency and
makes the drone *predictable*: it goes exactly where the geometry says it
must. LEAD shots — aimed at where the drone will be — exploit this, and are
what land the killing hit in every Phase 3 run. Both KPIs are satisfied; the
tension between them is only visible in the failure log.

---

## What I would do differently

**Measure the plant before modelling it.** The agility model was written from
an assumption about how the controller behaves, and was not checked against
the controller until a scenario failed. A single step-response measurement
beforehand would have caught it immediately — and that model is what the
planner's every decision rests on.

**Tune once, deliberately, rather than five times reactively.** Each round
fixed what the previous one exposed. That worked, but a systematic
characterisation of the drone's envelope up front would have reached the same
place with less rework.

---

## Known limitations

- The 3 s prediction horizon cannot see threats arriving later than that.
  Dodges take ~1 s, so the margin is comfortable, but it is an assumption.
- Minimal dodging is predictable, and LEAD shots exploit it.
- Phase 3 replans still exceed the per-step timing budget occasionally — 3
  steps out of 21,766, most likely first-call warmup.
- `escape_direction` uses the nearest sampled point rather than the true
  perpendicular foot, so seed directions can be a few degrees off. Low impact,
  since candidates are scored afterwards and the compass ring covers the rest.
- A true infinite loop in the planner would need a watchdog thread, which is
  not implemented. The planner has no unbounded loops by construction, so
  hangs are structurally excluded rather than defended against.
