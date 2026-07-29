import time
from dataclasses import dataclass

import mujoco
import mujoco.viewer
import numpy as np

from common.state import DroneState
from pid.hover_controller import HoverController, HoverControllerConfig


@dataclass(frozen=True)
class Waypoint:
    """A place to fly to, and how long to sit there once arrived.

    hold_seconds=0 means "touch it and move on" -- the drone advances as
    soon as it gets within ARRIVE_TOLERANCE, without stopping to settle.
    """

    position: np.ndarray
    hold_seconds: float


# How close (metres) counts as "arrived".
ARRIVE_TOLERANCE = 0.25

ROUTE = [
    Waypoint(np.array([2.0, 2.0, 1.0]), hold_seconds=3.0),   # hover
    Waypoint(np.array([-2.0, 2.0, 1.5]), hold_seconds=0.0),  # touch and go
    Waypoint(np.array([-3.0, -2.0, 2.5]), hold_seconds=3.0),  # hover
    Waypoint(np.array([0.0, -3.0, 1.0]), hold_seconds=0.0),  # touch and go
    Waypoint(np.array([3.0, -1.0, 3.0]), hold_seconds=2.0),  # hover
    Waypoint(np.array([1.0, 1.0, 4.0]), hold_seconds=0.0),   # touch and go
    Waypoint(np.array([0.0, 0.0, 1.0]), hold_seconds=5.0),   # home
]

m = mujoco.MjModel.from_xml_path("evasive_drone_simulation.xml")
d = mujoco.MjData(m)

# --- Physical constants ---
DRONE_MASS = m.body("drone").mass[0]  # read from the XML's geom masses, not duplicated by hand

controller = HoverController(HoverControllerConfig(target=ROUTE[0].position, drone_mass=DRONE_MASS))

with mujoco.viewer.launch_passive(m, d) as viewer:
    step = 0
    leg = 0
    hold_remaining = 0.0
    arrived = False

    while viewer.is_running():
        step_start = time.time()

        state = DroneState.from_mujoco(d)
        d.ctrl[:] = controller.compute(state, dt=m.opt.timestep).as_array()
        mujoco.mj_step(m, d)
        viewer.sync()

        # --- waypoint bookkeeping ---
        if leg < len(ROUTE):
            if not arrived and controller.at_target(state, ARRIVE_TOLERANCE):
                arrived = True
                hold_remaining = ROUTE[leg].hold_seconds
                print(f"reached waypoint {leg + 1}/{len(ROUTE)} {ROUTE[leg].position} "
                      f"(hold {hold_remaining:.1f}s)")

            if arrived:
                hold_remaining -= m.opt.timestep
                if hold_remaining <= 0.0:
                    leg += 1
                    arrived = False
                    if leg < len(ROUTE):
                        controller.set_target(ROUTE[leg].position)
                        print(f"--> heading to waypoint {leg + 1}/{len(ROUTE)} {ROUTE[leg].position}")
                    else:
                        print("route complete, holding final position")

        if step % 200 == 0:
            print(f"x: {d.qpos[0]:6.3f}  y: {d.qpos[1]:6.3f}  z: {d.qpos[2]:6.3f}  "
                  f"target: {controller.target}")
        step += 1

        # mj_step advances sim time by m.opt.timestep; without this sleep the
        # loop runs as fast as the CPU allows and finishes in a fraction of a
        # real second, so nothing appears to move in the viewer.
        remaining = m.opt.timestep - (time.time() - step_start)
        if remaining > 0:
            time.sleep(remaining)
