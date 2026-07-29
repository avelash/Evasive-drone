import time

import mujoco
import mujoco.viewer
import numpy as np

from common.state import DroneState
from pid.hover_controller import HoverController, HoverControllerConfig

m = mujoco.MjModel.from_xml_path("evasive_drone_simulation.xml")
d = mujoco.MjData(m)

# --- Hover target ---
HOME = np.array([0.0, 0.0, 1.0])

# --- Physical constants ---
DRONE_MASS = m.body("drone").mass[0]  # read from the XML's geom masses, not duplicated by hand

controller = HoverController(HoverControllerConfig(target=HOME, drone_mass=DRONE_MASS))

with mujoco.viewer.launch_passive(m, d) as viewer:
    step = 0
    while viewer.is_running():
        step_start = time.time()

        state = DroneState.from_mujoco(d)
        d.ctrl[:] = controller.compute(state, dt=m.opt.timestep).as_array()
        mujoco.mj_step(m, d)
        viewer.sync()
        if step % 200 == 0:
            print(f"z: {d.qpos[2]:.3f}  ctrl: {d.ctrl}")
        step += 1

        # mj_step advances sim time by m.opt.timestep; without this sleep the
        # loop runs as fast as the CPU allows and finishes in a fraction of a
        # real second, so nothing appears to move in the viewer.
        remaining = m.opt.timestep - (time.time() - step_start)
        if remaining > 0:
            time.sleep(remaining)
