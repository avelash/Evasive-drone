"""Phase 1 scenario: sequential threats, one at a time, waiting for home.

Per the design review: 10 spheres, 7 aimed to collide and 3 deliberate
decoys, fired strictly one at a time -- the next shot only launches once the
drone has recovered and settled back at its home coordinate.

Full see-think-act loop: the tracker predicts, the planner decides, the
hover controller executes. Set EVASION_ENABLED = False for a baseline run
with detection only, to measure what the planner is actually buying.
"""

import time

import mujoco
import mujoco.viewer
import numpy as np

from common.state import DroneState, ThreatState
from pid.hover_controller import HoverController, HoverControllerConfig
from planner.planner import EvasionPlanner
from threats.launcher import ThreatLauncher
from threats.tracker import ObjectTracker

# --- Scenario ---
EVASION_ENABLED = True
HOME = np.array([0.0, 0.0, 3.0])
THREAT_COUNT = 10
DECOY_SHOTS = {2, 5, 8}  # 3 non-colliding, so 7 aimed to hit
SPAWN_RADIUS = 12.0
THREAT_SPEED = 16.0  # Phase 1 is the gentle one; later phases raise this
MISS_OFFSET = np.array([0.0, 3.0, 1.0])

# --- "Settled at home" test, used to gate the next launch ---
HOME_TOLERANCE = 0.20  # metres
SPEED_TOLERANCE = 0.20  # m/s
SPIN_TOLERANCE = 0.20  # rad/s
SETTLE_DWELL = 1.0  # must stay settled this long before the next shot
HIT_DISTANCE = 0.45  # closer than this counts as a collision

rng = np.random.default_rng(seed=1)

m = mujoco.MjModel.from_xml_path("evasive_drone_simulation.xml")
d = mujoco.MjData(m)
d.qpos[0:3] = HOME  # start at home rather than falling into position
mujoco.mj_forward(m, d)

DRONE_MASS = m.body("drone").mass[0]
controller = HoverController(HoverControllerConfig(target=HOME, drone_mass=DRONE_MASS))
launcher = ThreatLauncher(m, [f"threat_{i}" for i in range(THREAT_COUNT)])
tracker = ObjectTracker(horizon_seconds=3.0, samples=30)
planner = EvasionPlanner()


def is_settled(state: DroneState) -> bool:
    """Back home, not drifting, and not spinning."""
    return (
        np.linalg.norm(state.position - HOME) < HOME_TOLERANCE
        and np.linalg.norm(state.velocity) < SPEED_TOLERANCE
        and abs(state.yaw_rate) < SPIN_TOLERANCE
    )


def spawn_point() -> np.ndarray:
    """A random point on a circle around home, at roughly drone height."""
    angle = rng.uniform(0.0, 2.0 * np.pi)
    return np.array(
        [
            SPAWN_RADIUS * np.cos(angle),
            SPAWN_RADIUS * np.sin(angle),
            HOME[2] + rng.uniform(-1.0, 2.0),
        ]
    )


with mujoco.viewer.launch_passive(m, d) as viewer:
    step = 0
    shots_fired = 0
    settled_since = None
    in_flight = None  # pool index of the single active shot
    closest_approach = np.inf
    results = []
    reported = False

    # --- KPI accumulators ---
    arc_length = 0.0  # Kinematic Efficiency: total distance flown
    time_away = 0.0  # Home Stabilization: seconds outside the home envelope
    previous_position = HOME.copy()

    while viewer.is_running():
        step_start = time.time()
        sim_time = step * m.opt.timestep

        state = DroneState.from_mujoco(d)

        # --- think: what does the tracker see, and what should we do? ---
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
        viewer.sync()

        # --- KPIs ---
        arc_length += float(np.linalg.norm(d.qpos[0:3] - previous_position))
        previous_position = np.array(d.qpos[0:3])
        if np.linalg.norm(state.position - HOME) > HOME_TOLERANCE:
            time_away += m.opt.timestep

        # --- track the shot in flight ---
        if in_flight is not None:
            threat = ThreatState.from_mujoco(d, *launcher.addresses[in_flight])
            closest_approach = min(
                closest_approach, float(np.linalg.norm(threat.position - state.position))
            )
            if in_flight in launcher.park_spent(d):
                verdict = "HIT" if closest_approach < HIT_DISTANCE else "evaded"
                results.append((len(results) + 1, closest_approach, verdict))
                print(f"[{sim_time:6.2f}s] shot {len(results)} spent -- closest "
                      f"{closest_approach:.2f}m -> {verdict}")
                in_flight = None

        # --- track how long the drone has been settled ---
        if is_settled(state):
            if settled_since is None:
                settled_since = sim_time
        else:
            settled_since = None

        # --- fire the next shot once home is held ---
        ready = (
            in_flight is None
            and settled_since is not None
            and sim_time - settled_since >= SETTLE_DWELL
        )
        if ready and shots_fired < THREAT_COUNT:
            is_decoy = shots_fired in DECOY_SHOTS
            index = launcher.launch(
                d,
                start=spawn_point(),
                target=HOME,
                speed=THREAT_SPEED,
                miss_offset=MISS_OFFSET if is_decoy else None,
            )
            if index is not None:
                kind = "DECOY (aimed to miss)" if is_decoy else "AIMED AT DRONE"
                print(f"[{sim_time:6.2f}s] launching shot {shots_fired + 1}/{THREAT_COUNT} -- {kind}")
                shots_fired += 1
                in_flight = index
                closest_approach = np.inf
                settled_since = None
        elif ready and shots_fired == THREAT_COUNT and not reported:
            hits = sum(1 for _, _, v in results if v == "HIT")
            mode = "evasion ON" if EVASION_ENABLED else "baseline (no evasion)"
            print(f"\n=== scenario complete -- {mode} ===")
            print(f"  shots speed      : {THREAT_SPEED:.2f} m/s")
            print(f"  survival        : {len(results) - hits}/{len(results)} evaded, {hits} hits")
            print(f"  distance flown  : {arc_length:.2f} m       (lower is better)")
            print(f"  time off home   : {time_away:.2f} s of {sim_time:.2f}s "
                  f"({100.0 * (1.0 - time_away / sim_time):.1f}% stabilised)")
            for n, dist, verdict in results:
                print(f"    shot {n:2d}: closest {dist:5.2f}m  {verdict}")
            reported = True

        step += 1

        remaining = m.opt.timestep - (time.time() - step_start)
        if remaining > 0:
            time.sleep(remaining)
