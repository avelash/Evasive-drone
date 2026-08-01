"""Phase 1 scenario: sequential threats, one at a time, waiting for home.

Per the design review: 10 spheres, 7 aimed to collide and 3 deliberate
decoys, fired strictly one at a time -- the next shot only launches once the
drone has recovered and settled back at its home coordinate.

Full see-think-act loop: the tracker predicts, the planner decides, the
hover controller executes. Set EVASION_ENABLED = False for a baseline run
with detection only, to measure what the planner is actually buying.
"""

import math
import time
from dataclasses import dataclass, field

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
THREAT_SPEED = 20.0  # Phase 1 is the gentle one; later phases raise this

# --- "Settled at home" test, used to gate the next launch ---
HOME_TOLERANCE = 0.20  # metres
SPEED_TOLERANCE = 0.20  # m/s
SPIN_TOLERANCE = 0.20  # rad/s
SETTLE_DWELL = 1.0  # must stay settled this long before the next shot
HIT_DISTANCE = 0.45  # closer than this counts as a collision


@dataclass(frozen=True)
class Shot:
    """One scripted threat: where it comes from and what it is aimed at.

    Written out explicitly rather than randomised so every run exercises the
    same mix and results are comparable between runs.
    """

    label: str
    bearing_deg: float  # compass direction the shot comes FROM
    distance: float  # how far out it spawns
    height: float  # spawn height above the floor
    aim_offset: np.ndarray = field(default_factory=lambda: np.zeros(3))


# 4 dead-on, 3 grazing nicks, 3 clean decoys -- the design review's
# "7 colliding, 3 non-colliding" split, with the collisions varied between
# centre-mass hits and near misses so evasion is not one repeated problem.
NICK = np.array([0.0, 0.35, 0.0])  # just inside HIT_DISTANCE: a graze
MISS = np.array([0.0, 3.0, 1.0])  # comfortably wide: should be ignored

# Spawn distance is capped by the containment walls at +/-15m: a shot placed
# outside them starts beyond the arena and is retired before it ever flies.
MAX_SPAWN_DISTANCE = 14.0

SHOTS = [
    Shot("close, dead-on", bearing_deg=0, distance=6.0, height=3.0),
    Shot("far, dead-on", bearing_deg=140, distance=14.0, height=3.5),
    Shot("decoy, wide", bearing_deg=250, distance=12.0, height=3.0, aim_offset=MISS),
    Shot("OVERHEAD drop", bearing_deg=0, distance=0.0, height=11.0),
    Shot("close, nick", bearing_deg=310, distance=6.0, height=2.5, aim_offset=NICK),
    Shot("decoy, wide", bearing_deg=45, distance=13.0, height=4.0, aim_offset=MISS),
    Shot("far, nick", bearing_deg=200, distance=14.0, height=3.0, aim_offset=NICK),
    Shot("low, dead-on", bearing_deg=90, distance=10.0, height=1.5),
    Shot("decoy, wide", bearing_deg=160, distance=9.0, height=3.0, aim_offset=MISS),
    Shot("high, nick", bearing_deg=20, distance=13.0, height=6.0, aim_offset=NICK),
]
THREAT_COUNT = len(SHOTS)

assert all(s.distance <= MAX_SPAWN_DISTANCE for s in SHOTS), "spawn outside the arena walls"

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


def spawn_point(shot: Shot) -> np.ndarray:
    """Where this shot starts, from its bearing/distance/height."""
    angle = math.radians(shot.bearing_deg)
    return np.array(
        [
            shot.distance * math.cos(angle),
            shot.distance * math.sin(angle),
            shot.height,
        ]
    )


with mujoco.viewer.launch_passive(m, d) as viewer:
    # Frame the camera on home, looking slightly down from a front-left
    # three-quarter angle -- close enough to read the dodge, wide enough to
    # see threats arrive.
    viewer.cam.lookat[:] = HOME
    viewer.cam.distance = 16.0
    viewer.cam.azimuth = 140.0
    viewer.cam.elevation = -15.0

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
            shot = SHOTS[shots_fired]
            index = launcher.launch(
                d,
                start=spawn_point(shot),
                target=HOME,
                speed=THREAT_SPEED,
                miss_offset=shot.aim_offset if shot.aim_offset.any() else None,
            )
            if index is not None:
                print(f"[{sim_time:6.2f}s] shot {shots_fired + 1}/{THREAT_COUNT}: "
                      f"{shot.label} ({shot.distance:.0f}m out, {shot.height:.1f}m up)")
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
                print(f"    shot {n:2d}: {SHOTS[n - 1].label:16s} closest {dist:5.2f}m  {verdict}")
            reported = True

        step += 1

        remaining = m.opt.timestep - (time.time() - step_start)
        if remaining > 0:
            time.sleep(remaining)
