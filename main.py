import mujoco
import mujoco.viewer
import time
from actionLayer import DroneCommands

model = mujoco.MjModel.from_xml_path("./models/simulation_space_V1.xml")
data  = mujoco.MjData(model)
drone = DroneCommands(model, data)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        step_start = time.time()
        t = data.time

        if t < 3.0:
            drone.takeoff(1.5)
        elif t < 6.0:
            drone.hover()
        elif t < 10.0:
            drone.move_to(2.0, 0.0, 1.5)
        elif t < 14.0:
            drone.move_to(2.0, 2.0, 1.5)
        elif t < 18.0:
            drone.move_to(0.0, 0.0, 1.5)
        else:
            drone.land()

        mujoco.mj_step(model, data)
        viewer.sync()

        sleep = model.opt.timestep - (time.time() - step_start)
        if sleep > 0:
            time.sleep(sleep)