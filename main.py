import mujoco
import mujoco.viewer
import time
import numpy as np
from actionLayer import DroneCommands

model = mujoco.MjModel.from_xml_path("./models/simulation_space_V1.xml")
data  = mujoco.MjData(model)
drone = DroneCommands(model, data)

drone_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "drone")
ball_id  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "threat_ball")
ball_jnt  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "projectile_root")
ball_qadr = model.jnt_qposadr[ball_jnt]
ball_vadr = model.jnt_dofadr[ball_jnt]

BALL_SPAWN = np.array([10.0, 0.0, 1.5])  # same height as drone
BALL_SPEED = 15.0
FIRE_TIME  = 7.0
ball_fired = False

schedule = [
    (0.0,  "takeoff"),
    (4.0,  "hover"),
    (7.0, "move_right"),
    (11.0,  "move_forward"),
    (14.0, "move_backward"),
    (19.0, "move_left"),
    (23.0, "move_up"),
    (27.0, "move_down"),
    (31.0, "land"),
]

NUDGE_DIST   = 2.0
NUDGE_LABELS = {"move_forward", "move_backward",
                "move_right",   "move_left",
                "move_up",      "move_down"}

schedule_idx = 0
nudge_done   = False
last_print   = -1.0

print(f"[t=0.0s]  ▶  takeoff")
print(f"  ball fires at t={FIRE_TIME}s  speed={BALL_SPEED} m/s")

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.distance  = 15.0
    viewer.cam.azimuth   = 180.0
    viewer.cam.elevation = -25.0
    viewer.cam.lookat[:] = [0, 0, 1.5]

    while viewer.is_running():
        step_start = time.time()
        t = data.time

        # ── Ball ─────────────────────────────────────────────────
        if not ball_fired:
            if t < FIRE_TIME:
                data.qpos[ball_qadr:ball_qadr + 3]     = BALL_SPAWN
                data.qpos[ball_qadr + 3]               = 1.0
                data.qpos[ball_qadr + 4:ball_qadr + 7] = 0.0
                data.qvel[ball_vadr:ball_vadr + 6]     = 0.0
            else:
                # Target is 6.0m away along the X-axis, at the exact same height.
                # To counteract gravity (9.81 m/s^2) over that distance at 15 m/s total speed:
                v_x = -14.959   # Slightly reduced horizontal speed
                v_y = 0.0       # No side-to-side movement needed
                v_z = 3.0    # Upward speed to fight gravity
                
                # Apply the specific 3D velocity vector
                data.qvel[ball_vadr:ball_vadr + 3] = np.array([v_x, v_y, v_z])
                
                ball_fired = True
                print(f"\n[t={t:.2f}s]  ▶  BALL FIRED with hardcoded gravity compensation!")

        # ── Schedule ─────────────────────────────────────────────
        while (schedule_idx < len(schedule) - 1 and
               t >= schedule[schedule_idx + 1][0]):
            schedule_idx += 1
            nudge_done = False
            print(f"\n[t={t:.1f}s]  ▶  {schedule[schedule_idx][1]}")

        label = schedule[schedule_idx][1]

        # ── Drone actions ─────────────────────────────────────────
        if label == "takeoff":
            drone.takeoff(1.5)
        elif label == "hover":
            drone.hover()
        elif label == "land":
            drone.land()
        elif label in NUDGE_LABELS:
            if not nudge_done:
                sp = drone._pos_sp.copy()
                if   label == "move_forward":  sp[0] += NUDGE_DIST
                elif label == "move_backward": sp[0] -= NUDGE_DIST
                elif label == "move_right":    sp[1] += NUDGE_DIST
                elif label == "move_left":     sp[1] -= NUDGE_DIST
                elif label == "move_up":       sp[2] += NUDGE_DIST
                elif label == "move_down":     sp[2]  = max(0.4, sp[2] - NUDGE_DIST)
                drone._pos_sp = sp
                nudge_done = True
            drone.move_to(drone._pos_sp[0], drone._pos_sp[1], drone._pos_sp[2])

        # ── Print every second ────────────────────────────────────
        if int(t) > int(last_print):
            last_print = t
            pos      = drone._position()
            ball_pos = data.xpos[ball_id]
            dist     = np.linalg.norm(ball_pos - pos)
            print(f"  t={t:.1f}  drone={np.round(pos,2)}  ball={np.round(ball_pos,2)}  dist={dist:.2f}m")

        mujoco.mj_step(model, data)
        viewer.sync()

        sleep = model.opt.timestep - (time.time() - step_start)
        if sleep > 0:
            time.sleep(sleep)