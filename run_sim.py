"""Run a threat scenario with the full see-think-act loop.

The tracker predicts, the planner decides, the hover controller executes.

    mjpython run_sim.py                       # watch phase 2 (default)
    mjpython run_sim.py --phase 1             # watch phase 1
    python3.11 run_sim.py --phase 1 --headless          # KPIs, no window
    python3.11 run_sim.py --headless --no-evasion       # baseline KPIs

The viewer needs mjpython (macOS requires the GUI on the main thread);
headless runs have no window, so plain python is fine.

Phase 1 is sequential: each shot waits for the drone to settle back home, so
evasion is tested one clean problem at a time.

Phase 2 runs to a clock instead. Shots overlap, and several aim at where the
drone is *going* -- CUTOFF blocks the route home, LEAD leads the target -- so
the drone is routinely dodging one threat while another is already inbound.

Phase 3 escalates without end: volleys grow, speed up and tighten until the
drone is finally hit. There is no time limit, because how long it lasts is
the Time Survived KPI.

--no-evasion leaves detection running but never dodges, which is the baseline
the KPI numbers are measured against.
"""

import argparse
import contextlib
import time

import mujoco
import mujoco.viewer
import numpy as np

import scenarios
from common.state import DroneState, ThreatState
from pid.hover_controller import HoverController, HoverControllerConfig
from planner.planner import EvasionPlanner
from supervisor import FlightSupervisor
from threats.impact import StrikeClassifier
from threats.launcher import ThreatLauncher
from threats.tracker import ObjectTracker

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--phase", type=int, choices=(1, 2, 3), default=2,
                    help="1 = sequential, 2 = timed and overlapping, "
                         "3 = escalating saturation until hit (default: 2)")
parser.add_argument("--no-evasion", action="store_true",
                    help="detection only: measure the baseline the planner is beating")
parser.add_argument("--headless", action="store_true",
                    help="no window, no real-time pacing: results in under a second")
parser.add_argument("--ramp", type=int, default=40,
                    help="phase 3 only: volleys to reach full intensity (default: 40)")
parser.add_argument("--fly-on", type=float, default=0.0, metavar="SECONDS",
                    help="phase 3 only: after the kill, keep simulating this long "
                         "instead of stopping, so the killing shot's true clearance "
                         "can be measured. Diagnostic; does not affect the KPI")
parser.add_argument("--seed", default="7",
                    help="phase 3 only: threat-pattern seed, or 'random' for a fresh "
                         "one every run (the chosen seed is printed, so any run can "
                         "be reproduced)")
args = parser.parse_args()

# A random seed makes every run a threat pattern the drone has never seen:
# different bearings, distances, heights, speeds and volley composition. The
# drone is given no scenario data at all -- it only ever sees threat positions
# and velocities -- so this is the check that it is reacting rather than
# following a script it was tuned against.
if str(args.seed).lower() == "random":
    SEED = int(np.random.SeedSequence().entropy % 100000)
    RANDOM_SEED = True
else:
    SEED = int(args.seed)
    RANDOM_SEED = False

PHASE = args.phase
# Phase 3 stops the instant the kill radius breaks, which is before the shot
# has finished its pass -- so its clearance reading is the trigger instant and
# nothing more. --fly-on keeps the clock running to settle the question.
FLY_ON = max(0.0, args.fly_on)
EVASION_ENABLED = not args.no_evasion
HEADLESS = args.headless
HOME = np.array([0.0, 0.0, 3.0])

SHOTS = {1: scenarios.PHASE_1, 2: scenarios.PHASE_2}.get(PHASE, [])
SHOT_COUNT = len(SHOTS)
director = (
    scenarios.Phase3Director(scenarios.Phase3Config(ramp_volleys=args.ramp, seed=SEED))
    if PHASE == 3 else None
)
# Phase 3 ends only when the drone is hit, so this is a safety net against a
# headless run that somehow never resolves -- not a time limit on the score.
HEADLESS_STEP_LIMIT = 1_000_000 if PHASE == 3 else 200_000

# --- "Settled at home" test (Phase 1 gates each launch on this) ---
HOME_TOLERANCE = 0.20  # metres
SPEED_TOLERANCE = 0.20  # m/s
SPIN_TOLERANCE = 0.20  # rad/s
SETTLE_DWELL = 1.0  # must stay settled this long before the next shot

# --- What counts as a kill ---
# Scored on centre-to-centre range, not on mujoco contact. 0.45m is the rotor
# disc: the rotors sit at (+/-0.3, +/-0.3), 0.424m out, plus their 0.03m
# marker. A sphere with its centre inside that disc has gone through a
# propeller, and a quadrotor that loses a propeller is down -- so it is a kill
# even though the rotors are <site> elements that never collide.
#
# The consequence is that a kill is not always a visible collision. The
# airframe that does collide is a 0.1m hub and two 0.02m arms reaching 0.3m
# along x and y, so at 0.44m a shot down an arm axis is overlapping the frame
# while one at the hub is still 0.19m clear of it. StrikeClassifier reports
# which of the two happened, so the log never claims contact the render does
# not show.
KILL_RADIUS = 0.45  # metres, centre to centre

m = mujoco.MjModel.from_xml_path("evasive_drone_simulation.xml")
d = mujoco.MjData(m)
d.qpos[0:3] = HOME  # start at home rather than falling into position
mujoco.mj_forward(m, d)

DRONE_MASS = m.body("drone").mass[0]
controller = HoverController(HoverControllerConfig(target=HOME, drone_mass=DRONE_MASS))
THREAT_POOL = 20  # Phase 3 keeps far more in the air at once than 1 or 2
THREAT_BODIES = [f"threat_{i}" for i in range(THREAT_POOL)]
launcher = ThreatLauncher(m, THREAT_BODIES)
classifier = StrikeClassifier(m, "drone", THREAT_BODIES)
tracker = ObjectTracker(horizon_seconds=3.0, samples=30)
planner = EvasionPlanner()
# Everything above the controller is fault-isolated: a planner that raises,
# stalls or returns nonsense costs evasion, never flight.
supervisor = FlightSupervisor(
    controller=controller, planner=planner, tracker=tracker,
    home=HOME, drone_mass=DRONE_MASS,
)


def is_settled(state: DroneState) -> bool:
    """Back home, not drifting, and not spinning."""
    return (
        np.linalg.norm(state.position - HOME) < HOME_TOLERANCE
        and np.linalg.norm(state.velocity) < SPEED_TOLERANCE
        and abs(state.yaw_rate) < SPIN_TOLERANCE
    )


# Headless runs skip the window entirely and drop the real-time pacing, so a
# scenario finishes in well under a second instead of playing out live. Same
# physics, same decisions, same KPIs -- just nothing to watch. That is what
# makes sweeps and regression checks practical.
viewer_context = (
    contextlib.nullcontext(None) if HEADLESS else mujoco.viewer.launch_passive(m, d)
)

with viewer_context as viewer:
    if viewer is not None:
        # Frame the camera on home, looking slightly down from a front-left
        # three-quarter angle -- close enough to read the dodge, wide enough
        # to see threats arrive.
        viewer.cam.lookat[:] = HOME
        viewer.cam.distance = 16.0
        viewer.cam.azimuth = 140.0
        viewer.cam.elevation = -15.0

    step = 0
    fired = 0
    settled_since = None
    in_flight = {}  # pool index -> shot number
    closest = {}  # shot number -> closest approach so far
    labels = {}  # shot number -> label (phase 3 generates these on the fly)
    struck = set()  # shots scored as kills, recorded the moment the radius breaks
    strikes = {}  # shot number -> Strike: contact, or bubble entry only
    results = []
    reported = False

    def verdict_for(shot_no: int) -> str:
        """How a resolved shot reads in the summary."""
        if shot_no not in struck:
            return "evaded"
        return f"HIT ({strikes[shot_no].kind})"

    # --- KPI accumulators ---
    arc_length = 0.0  # Kinematic Efficiency: total distance flown
    time_away = 0.0  # Home Stabilization: seconds outside the home envelope
    # Time inside the envelope is the metric the design review commits to, but
    # it is binary: under sustained attack the drone is almost never inside it,
    # so the score saturates near zero and stops distinguishing "hovering just
    # outside" from "flung across the arena". Mean distance is continuous, so
    # every metre of getting back toward home still counts for something.
    distance_integral = 0.0
    furthest_from_home = 0.0
    previous_position = HOME.copy()

    description = {
        1: f"{SHOT_COUNT} shots, sequential",
        2: f"{SHOT_COUNT} shots, timed / overlapping",
        3: (f"escalating volleys ({args.ramp} to full intensity), runs until hit"
            f"  [seed {SEED}{', random' if RANDOM_SEED else ''}]"),
    }[PHASE]
    print(f"=== Phase {PHASE}: {description} ===")

    # Once the scenario is over it is over, window or not. With a viewer the
    # run lingers a few seconds so the aftermath is visible instead of the
    # window vanishing the instant the drone is clipped.
    LINGER_AFTER_END = 3.0
    finish_at = None

    def still_running() -> bool:
        if viewer is not None and not viewer.is_running():
            return False
        if finish_at is not None:
            return sim_time < finish_at
        return step < HEADLESS_STEP_LIMIT

    try:
        while still_running():
            step_start = time.time()
            sim_time = step * m.opt.timestep

            state = DroneState.from_mujoco(d)

            # --- think and act, under supervision ---
            active = {
                i: ThreatState.from_mujoco(d, *launcher.addresses[i])
                for i in launcher.active_indices()
            }
            d.ctrl[:] = supervisor.step(
                state, active, dt=m.opt.timestep, evade=EVASION_ENABLED
            ).as_array()
            mujoco.mj_step(m, d)
            if viewer is not None:
                viewer.sync()

            # --- KPIs ---
            arc_length += float(np.linalg.norm(d.qpos[0:3] - previous_position))
            previous_position = np.array(d.qpos[0:3])
            offset = float(np.linalg.norm(state.position - HOME))
            if offset > HOME_TOLERANCE:
                time_away += m.opt.timestep
            distance_integral += offset * m.opt.timestep
            furthest_from_home = max(furthest_from_home, offset)

            # --- track every shot in flight ---
            # A hit registers the moment contact happens, not later when the
            # sphere finally lands and gets recycled -- otherwise the run would
            # keep firing volleys at a drone that has already been struck.
            for index, shot_no in list(in_flight.items()):
                threat = ThreatState.from_mujoco(d, *launcher.addresses[index])
                gap = float(np.linalg.norm(threat.position - state.position))
                closest[shot_no] = min(closest[shot_no], gap)
                if shot_no in struck:
                    # Already scored, but keep measuring while it finishes its
                    # pass: the kill fires on the first sample inside the
                    # radius, which is not yet the closest the airframe comes.
                    # A shot can register as a clean bubble entry and go on to
                    # hit the frame two centimetres later.
                    strike = classifier.classify(d, index)
                    if strike.separation < strikes[shot_no].separation:
                        upgraded = strike.contact and not strikes[shot_no].contact
                        strikes[shot_no] = strike
                        if upgraded:
                            print(f"[{sim_time:6.2f}s]     shot {shot_no} goes on "
                                  f"to strike the frame: {strike.description}")
                elif gap < KILL_RADIUS:
                    struck.add(shot_no)
                    strikes[shot_no] = classifier.classify(d, index)
                    print(f"[{sim_time:6.2f}s] *** HIT by shot {shot_no} "
                          f"({labels.get(shot_no, '?')}) at {gap:.2f}m "
                          f"-- {strikes[shot_no].description} ***")
            for index in launcher.park_spent(d):
                if index in in_flight:
                    shot_no = in_flight.pop(index)
                    gap = closest[shot_no]
                    verdict = verdict_for(shot_no)
                    results.append((shot_no, gap, verdict))
                    # Stay quiet once the summary has printed: the run is over and
                    # these are just leftovers finishing their arc.
                    if verdict == "evaded" and not reported:
                        print(f"[{sim_time:6.2f}s] shot {shot_no} spent -- closest "
                              f"{gap:.2f}m -> evaded")

            if is_settled(state):
                if settled_since is None:
                    settled_since = sim_time
            else:
                settled_since = None

            # --- launch policy ---
            #   phase 1: wait for the drone to settle back home
            #   phase 2: run to a fixed clock, overlapping
            #   phase 3: escalating volleys generated on the fly
            # Nothing new is launched once the scenario has ended.
            due = []
            if reported:
                pass
            elif director is not None:
                due = director.due(sim_time, state, HOME)
            elif fired < SHOT_COUNT:
                shot = SHOTS[fired]
                if shot.fire_at is not None:
                    ready = sim_time >= shot.fire_at
                else:
                    ready = (
                        not in_flight
                        and settled_since is not None
                        and sim_time - settled_since >= SETTLE_DWELL
                    )
                if ready:
                    due = [shot]

            for shot in due:
                index = launcher.launch(
                    d,
                    start=shot.spawn_point(),
                    target=scenarios.aim_point(shot, state, HOME),
                    speed=shot.speed,
                )
                if index is None:
                    continue  # pool exhausted; skip rather than fail
                fired += 1
                in_flight[index] = fired
                closest[fired] = np.inf
                labels[fired] = shot.label
                settled_since = None
                if director is None:
                    print(f"[{sim_time:6.2f}s] shot {fired}/{SHOT_COUNT}: {shot.label} "
                          f"({shot.speed:.0f} m/s, {len(in_flight)} in flight)")
            if due and director is not None:
                print(f"[{sim_time:6.2f}s] volley of {len(due)} at "
                      f"{due[0].speed:.0f}-{max(s.speed for s in due):.0f} m/s "
                      f"({len(in_flight)} in flight)")

            # --- finish ---
            if PHASE == 3:
                # Time Survived, straight from the KPI definition: the run ends at
                # the first collision and nowhere else.
                done = bool(struck)
            else:
                done = len(results) == SHOT_COUNT

            if not reported and done:
                # Fold in anything still airborne, so the summary is not missing
                # the shots that were mid-flight when the run ended.
                for index, shot_no in in_flight.items():
                    results.append((shot_no, closest[shot_no],
                                    verdict_for(shot_no) if shot_no in struck
                                    else "in flight"))
                hits = len(struck)
                mode = "evasion ON" if EVASION_ENABLED else "baseline (no evasion)"
                print(f"\n=== Phase {PHASE} complete -- {mode} ===")
                if PHASE == 3:
                    print(f"  TIME SURVIVED   : {sim_time:.2f} s")
                    killer = next(iter(strikes))  # phase 3 ends on the first kill
                    kill = strikes[killer]
                    # Nothing follows the shot through, because the run stops
                    # here -- so say so rather than implying it stayed clear.
                    if kill.contact or FLY_ON:
                        note = ""
                    else:
                        note = "  (the run stops here, unflown)"
                    print(f"  ended by        : shot {killer} "
                          f"({labels.get(killer, '?')}) -- {kill.description}{note}")
                    print(f"  threat seed     : {SEED}"
                          f"{'  (random)' if RANDOM_SEED else ''}")
                    print(f"  shots faced     : {fired}, of which {len(results)} resolved")
                    print(f"  volleys survived: {director.volleys_fired}  "
                          f"(intensity {100 * director.progress:.0f}% of the ramp)")
                else:
                    breakdown = ""
                    if hits:
                        contacts = sum(1 for s in strikes.values() if s.contact)
                        breakdown = (f" ({contacts} airframe contact, "
                                     f"{hits - contacts} bubble entry)")
                    print(f"  survival        : {len(results) - hits}/{len(results)} evaded, "
                          f"{hits} hits{breakdown}")
                print(f"  distance flown  : {arc_length:.2f} m       (lower is better)")
                print(f"  mean off home   : {distance_integral / max(sim_time, 1e-9):.2f} m "
                      f"(peak {furthest_from_home:.2f} m)   (lower is better)")
                print(f"  time in envelope: {100.0 * (1.0 - time_away / sim_time):.1f}% "
                      f"({time_away:.2f} s outside of {sim_time:.2f} s)")
                if PHASE == 3:
                    near = sorted(results, key=lambda r: r[1])[:5]
                    print("  closest calls   :")
                    for n, gap, verdict in near:
                        print(f"    shot {n:3d}: {labels.get(n, '?'):16s} {gap:5.2f}m  {verdict}")
                else:
                    for n, gap, verdict in sorted(results):
                        print(f"    shot {n:2d}: {labels.get(n, '?'):24s} {gap:5.2f}m  {verdict}")
                reported = True
                # Headless stops here; with a window, linger so the aftermath is
                # visible rather than the viewer disappearing on impact.
                linger = LINGER_AFTER_END if viewer is not None else 0.0
                finish_at = sim_time + max(linger, FLY_ON)

            step += 1

            # Pace to wall-clock only when someone is watching; headless runs go
            # as fast as the CPU allows.
            if viewer is not None:
                remaining = m.opt.timestep - (time.time() - step_start)
                if remaining > 0:
                    time.sleep(remaining)

        if FLY_ON and PHASE == 3 and strikes:
            # Printed after the summary because that is when the answer exists.
            resolved = strikes[next(iter(strikes))]
            outcome = (f"went on to strike the frame, {abs(resolved.separation):.2f}m in"
                       if resolved.contact else
                       f"never touched the frame -- closest the airframe came "
                       f"was {resolved.separation:.2f}m")
            print(f"  flown on {FLY_ON:.1f}s   : {outcome}")
    finally:
        # Whatever happened above -- exception, closed window, end of run --
        # leave the motors holding a stable hover rather than whatever value
        # was last written. Nothing here can fail: the hover command is a
        # constant computed at startup.
        d.ctrl[:] = supervisor.hover_command.as_array()
        print(f"\n  system health   : {supervisor.health.summary()}")
        if supervisor.health.last_error:
            print(f"  last fault      : {supervisor.health.last_error}")
        print(f"  worst plan time : {1000 * supervisor.health.worst_plan_seconds:.2f} ms "
              f"(CPU time, budget {1000 * supervisor.config.plan_budget_seconds:.0f} ms)")

