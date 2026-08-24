# Evasive Drone

A MuJoCo simulation of a quadcopter that detects incoming projectiles,
predicts their trajectories, dodges them, and returns to a fixed home
coordinate — built for **Course 20973, Workshop in Autonomous Systems
Simulation**.

Design rationale, measurements and the reasoning behind each decision are in
[DESIGN.md](DESIGN.md); the tuning history is in [TUNING.md](TUNING.md); the
reflective analysis in [SELF_EVALUATION.md](SELF_EVALUATION.md). A slide-form
operating guide is in [OPERATING_GUIDE.pdf](OPERATING_GUIDE.pdf), and the
mid-semester design review in [docs/](docs/).

---

## How this project was built

This project was written in collaboration with an AI assistant (Claude), and
it is worth being precise about who did what, because the split is not the
obvious one.

**The assistant wrote the code and ran the tests.** Nearly every line in
`src/` was typed by it, along with the 121 tests and the benchmark scripts
behind every number in these documents.

**I owned the design, the review and the direction.** The architecture was
chosen before any of this code existed — the Tracker/Planner pipeline was
selected over a reactive subsumption alternative in the design review, and
that decision shaped everything built afterwards. During implementation my job
was to decide what to build, to say when a structure was wrong, and to keep
asking why until the answers held up.

That last part turned out to matter more than I expected. Several of the most
significant fixes in this repository exist because a review question exposed
something the assistant had gotten wrong or had not considered:

| What I asked | What it turned out to be |
|---|---|
| *"the drone was spinning clockwise because of the hit"* | No yaw authority at all — the motors' gear vectors had a zero torque term, so an impact spun the drone indefinitely, and because roll/pitch are measured in world axes while the mixer torques the body frame, a spinning drone steered in the wrong direction and never recovered. Fixing it halved impact recovery time (7.8 s → 3.8 s). |
| *"the drone moves very slow, how can we make it faster?"* | The position loop was under-driving: a typical 0.6 m dodge asked for 7° of tilt out of 15° available. Chasing this became a five-round tuning effort that roughly doubled survivable threat speed. |
| *"if the plan was set at t=0 looking 3 s ahead, the tracker input is different at the next step — do we only compare matching times?"* | A genuine design flaw. Candidates were being scored as static positions, ignoring that the drone takes ~0.8 s to arrive — so it could fly *through* a threat en route to a target that scored as safe. Scoring now compares two moving trajectories sample-by-sample. |
| *"is the planner considering staying home as an option?"* | It was not deferring at all: it committed 1.97 s before an impact that needed 0.50 s of dodging, parking off-station for no reason. The fix gained 11 points of Home Stabilization at no cost to anything else. |
| *"there is no maximum intensity, is there?"* | Correct — Phase 3's escalation was capped, so a sufficiently good drone would have survived forever and the run would never have produced a Time Survived value. |
| *"Phase 3 waits for the drone to re-stabilise; it shouldn't"* | There was idle time between every volley — 3.5 s early, still 1.4 s at peak — which the drone used to fly home and rest. Phase 3 had been a series of separate Phase 1 problems rather than sustained pressure. |
| *"the drone is getting hit but that doesn't stop the simulation"* | Two bugs: hits were only registered when the sphere later landed, which inflated the Time Survived KPI; and the viewer loop ignored the end of the scenario entirely. |
| *"time off home is near impossible to score in Phase 3 — change it to average distance?"* | The committed metric was worse than saturated: in Phase 2 it ranked *not evading* (49.6%, four hits) above evading everything (31.1%, zero hits). |

The scenarios are mine too. The CUTOFF and LEAD aiming modes — shots aimed at
the space between the drone and home, and at where the drone will be rather
than where it is — came from asking what would actually be hard to dodge.
Both proved to be the most dangerous shot types in the simulation: LEAD is
what finally lands the killing hit in every Phase 3 run.

So the honest summary is that the assistant was a fast and knowledgeable pair
of hands, and the engineering judgement — what to build, whether it was
right, and whether the numbers meant what they appeared to — stayed with me.
Nothing here was accepted because it ran without errors.

---

## Requirements

- **Python 3.11**
- [MuJoCo](https://mujoco.readthedocs.io/) 3.x and NumPy
- `pytest` for the test suite

MuJoCo's interactive viewer must run on the main thread on macOS, which is why
it ships a `mjpython` launcher. Headless runs do not need it.

## Install

```bash
git clone https://github.com/avelash/Evasive-drone.git
cd Evasive-drone
python3.11 -m pip install -e ".[dev]"
```

That installs `mujoco`, `numpy` and `pytest`, and puts `src/` on the import
path so `common`, `pid`, `planner`, `threats` and `scenarios` are importable.

Check it worked:

```bash
pytest
```

Expect **121 passed**, in well under a second. Every test builds its own
inputs and needs no simulator, apart from the 5 in `test_impact.py`, which
check the kill radius against the airframe geometry in the MJCF.

## Run

Watch a scenario (opens the MuJoCo viewer):

```bash
mjpython run_sim.py --phase 1
```

Get the numbers without a window, in a fraction of the time:

```bash
python3.11 run_sim.py --phase 1 --headless
```

Measure what the planner is actually buying, by running the same scenario with
detection but no evasion:

```bash
python3.11 run_sim.py --phase 2 --headless --no-evasion
```

| flag | meaning |
|---|---|
| `--phase {1,2,3}` | scenario to run (default 2) |
| `--headless` | no window, no real-time pacing |
| `--no-evasion` | detection only — the baseline the KPIs are measured against |
| `--ramp N` | Phase 3: volleys to reach full intensity (default 40) |
| `--seed N` \| `random` | Phase 3: threat pattern. `random` gives an unseen one each run |
| `--fly-on S` | Phase 3: after the kill, keep simulating S seconds to see whether the killing shot actually touches the airframe. Diagnostic — the KPI is unaffected |

`--help` explains each phase.

## The three scenarios

**Phase 1 — sequential.** Ten shots, one at a time, each waiting for the drone
to settle back home. Four dead-on, three grazing, three decoys aimed to miss.
Evasion tested as one clean problem at a time.

**Phase 2 — overlapping.** Ten shots on a clock, whether or not the drone has
recovered, so it is routinely dodging one threat while the next is inbound.
Several aim at where the drone is *going*: `CUTOFF` blocks the route home,
`LEAD` leads the target.

**Phase 3 — escalating saturation.** Volleys generated on demand, growing in
size, speed and coordination with every volley survived. There is no time
limit and no maximum intensity: the run ends when the drone is finally hit,
and how long that takes is the Time Survived KPI.

```bash
python3.11 run_sim.py --phase 3 --headless --seed random
```

Runs are reproducible because the *scenario* is seeded, not because the drone
follows a script — it is given no scenario data at all, only threat positions
and velocities. `--seed random` produces a threat pattern it has never seen;
across seven such patterns it cleared 17–37 escalating volleys and faced
44–125 shots with no faults in any run. The chosen seed is printed, so any run
can be replayed exactly.

## Results

| | survival | distance flown | mean off home | peak |
|---|---|---|---|---|
| Phase 1, no evasion | 3/10 | 47.96 m | 0.54 m | 4.30 m |
| **Phase 1** | **10/10** | **15.46 m** | **0.22 m** | **1.47 m** |
| Phase 2, no evasion | 6/10 | 32.49 m | 1.47 m | 8.51 m |
| **Phase 2** | **10/10** | **13.86 m** | **0.52 m** | **1.60 m** |
| **Phase 3** | **43.5 s survived** | 82.52 m | 1.21 m | 3.62 m |

## Layout

```
run_sim.py                  scenario runner and KPI reporting
evasive_drone_simulation.xml  MJCF: arena, drone, 20-sphere threat pool
src/
  common/state.py           DroneState / ThreatState, read from MuJoCo
  pid/gains.py              generic PID, reused for all six axes
  pid/mixer.py              thrust + roll/pitch/yaw -> four motor commands
  pid/hover_controller.py   cascaded position -> attitude control
  threats/tracker.py        Newtonian trajectory prediction
  threats/launcher.py       ballistic aiming, threat pool recycling
  planner/geometry.py       closest approach, escape directions
  planner/agility.py        how fast the drone can actually get somewhere
  planner/planner.py        candidate generation and scoring
  supervisor.py             fault isolation around the control loop
  scenarios.py              Phase 1/2 shot lists, Phase 3 director
tests/                      121 tests; only test_impact.py loads the model
```
