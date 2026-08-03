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
from threats.launcher import ThreatLauncher
from threats.tracker import ObjectTracker

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--phase", type=int, choices=(1, 2), default=2,
                    help="1 = sequential, 2 = timed and overlapping (default: 2)")
parser.add_argument("--no-evasion", action="store_true",
                    help="detection only: measure the baseline the planner is beating")
parser.add_argument("--headless", action="store_true",
                    help="no window, no real-time pacing: results in under a second")
args = parser.parse_args()

PHASE = args.phase
EVASION_ENABLED = not args.no_evasion
HEADLESS = args.headless
HEADLESS_STEP_LIMIT = 200_000  # ~400s of simulated time; a stuck run cannot hang
HOME = np.array([0.0, 0.0, 3.0])

SHOTS = scenarios.PHASE_1 if PHASE == 1 else scenarios.PHASE_2
SHOT_COUNT = len(SHOTS)

# --- "Settled at home" test (Phase 1 gates each launch on this) ---
HOME_TOLERANCE = 0.20  # metres
SPEED_TOLERANCE = 0.20  # m/s
SPIN_TOLERANCE = 0.20  # rad/s
SETTLE_DWELL = 1.0  # must stay settled this long before the next shot
HIT_DISTANCE = 0.45  # closer than this counts as a collision

m = mujoco.MjModel.from_xml_path("evasive_drone_simulation.xml")
d = mujoco.MjData(m)
d.qpos[0:3] = HOME  # start at home rather than falling into position
mujoco.mj_forward(m, d)

DRONE_MASS = m.body("drone").mass[0]
controller = HoverController(HoverControllerConfig(target=HOME, drone_mass=DRONE_MASS))
launcher = ThreatLauncher(m, [f"threat_{i}" for i in range(10)])
tracker = ObjectTracker(horizon_seconds=3.0, samples=30)
planner = EvasionPlanner()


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
    results = []
    reported = False

    # --- KPI accumulators ---
    arc_length = 0.0  # Kinematic Efficiency: total distance flown
    time_away = 0.0  # Home Stabilization: seconds outside the home envelope
    previous_position = HOME.copy()

    print(f"=== Phase {PHASE}: {SHOT_COUNT} shots, "
          f"{'timed / overlapping' if PHASE == 2 else 'sequential'} ===")

    # With a viewer the user decides when to stop; headless, the scenario
    # ends when every shot has been resolved (with a cap so a stuck run
    # cannot spin forever).
    def still_running() -> bool:
        if viewer is not None:
            return viewer.is_running()
        return not reported and step < HEADLESS_STEP_LIMIT

    while still_running():
        step_start = time.time()
        sim_time = step * m.opt.timestep

        state = DroneState.from_mujoco(d)

        # --- think ---
        active = {
            i: ThreatState.from_mujoco(d, *launcher.addresses[i])
            for i in launcher.active_indices()
        }
        if EVASION_ENABLED:
            plan = planner.plan(state, tracker.predict_all(active), HOME)
            controller.set_target(plan.target if plan is not None else HOME)

        # --- act ---
        d.ctrl[:] = controller.compute(state, dt=m.opt.timestep).as_array()
        mujoco.mj_step(m, d)
        if viewer is not None:
            viewer.sync()

        # --- KPIs ---
        arc_length += float(np.linalg.norm(d.qpos[0:3] - previous_position))
        previous_position = np.array(d.qpos[0:3])
        if np.linalg.norm(state.position - HOME) > HOME_TOLERANCE:
            time_away += m.opt.timestep

        # --- track every shot in flight ---
        for index, shot_no in list(in_flight.items()):
            threat = ThreatState.from_mujoco(d, *launcher.addresses[index])
            gap = float(np.linalg.norm(threat.position - state.position))
            closest[shot_no] = min(closest[shot_no], gap)
        for index in launcher.park_spent(d):
            if index in in_flight:
                shot_no = in_flight.pop(index)
                gap = closest[shot_no]
                verdict = "HIT" if gap < HIT_DISTANCE else "evaded"
                results.append((shot_no, gap, verdict))
                print(f"[{sim_time:6.2f}s] shot {shot_no} spent -- closest "
                      f"{gap:.2f}m -> {verdict}")

        if is_settled(state):
            if settled_since is None:
                settled_since = sim_time
        else:
            settled_since = None

        # --- launch policy: Phase 2 runs to the clock, Phase 1 waits ---
        if fired < SHOT_COUNT:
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
                index = launcher.launch(
                    d,
                    start=shot.spawn_point(),
                    target=scenarios.aim_point(shot, state, HOME),
                    speed=shot.speed,
                )
                if index is not None:
                    fired += 1
                    in_flight[index] = fired
                    closest[fired] = np.inf
                    settled_since = None
                    print(f"[{sim_time:6.2f}s] shot {fired}/{SHOT_COUNT}: {shot.label} "
                          f"({shot.speed:.0f} m/s, {len(in_flight)} in flight)")

        # --- report once everything has landed ---
        if not reported and len(results) == SHOT_COUNT:
            hits = sum(1 for _, _, v in results if v == "HIT")
            mode = "evasion ON" if EVASION_ENABLED else "baseline (no evasion)"
            print(f"\n=== Phase {PHASE} complete -- {mode} ===")
            print(f"  survival        : {len(results) - hits}/{len(results)} evaded, {hits} hits")
            print(f"  distance flown  : {arc_length:.2f} m       (lower is better)")
            print(f"  time off home   : {time_away:.2f} s of {sim_time:.2f}s "
                  f"({100.0 * (1.0 - time_away / sim_time):.1f}% stabilised)")
            for n, gap, verdict in sorted(results):
                print(f"    shot {n:2d}: {SHOTS[n - 1].label:24s} {gap:5.2f}m  {verdict}")
            reported = True

        step += 1

        # Pace to wall-clock only when someone is watching; headless runs go
        # as fast as the CPU allows.
        if viewer is not None:
            remaining = m.opt.timestep - (time.time() - step_start)
            if remaining > 0:
                time.sleep(remaining)
