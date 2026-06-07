"""
actionLayer.py
==============
DroneCommands — action layer for the evasive drone simulation.
Call one method per simulation step from your main loop.

Rotor layout (arms along world axes):
    rotor_fr  pos=(+0.3,  0,   0.05)  thruster_fr  index 0  CW
    rotor_bl  pos=(-0.3,  0,   0.05)  thruster_bl  index 1  CW
    rotor_fl  pos=( 0,  +0.3,  0.05)  thruster_fl  index 2  CCW
    rotor_br  pos=( 0,  -0.3,  0.05)  thruster_br  index 3  CCW

Actions:
    drone.takeoff(height)    climb to height metres
    drone.hover()            hold current position
    drone.move_to(x, y, z)  fly to world position
    drone.land()             descend and cut motors
"""

import numpy as np
import mujoco


# ─────────────────────────────────────────────────────────────────
#  Physical constants  — MASS must match sum of all mass= in XML
#  hub=0.3 + arm1=0.05 + arm2=0.05 = 0.4 kg
# ─────────────────────────────────────────────────────────────────

MASS       = 0.4      # kg  — matches model.body_subtreemass
GRAVITY    = 9.81
ARM        = 0.3      # metres, centre → rotor
YAW_K      = 0.1      # drag/thrust ratio for yaw torque

MOTOR_MIN  = 0.0
MOTOR_MAX  = 10.0

# Position (outer) PD  [x, y, z]
KP_POS = np.array([2.0, 2.0, 4.0])
KD_POS = np.array([1.5, 1.5, 2.5])

# Attitude (inner) PD  [roll, pitch, yaw]
KP_ATT = np.array([3.5, 3.5, 2.0])
KD_ATT = np.array([1.0, 1.0, 0.5])

MAX_TILT    = np.radians(20)
LAND_HEIGHT = 0.15
LAND_SPEED  = 0.8    # m/s descent rate


# ─────────────────────────────────────────────────────────────────
#  Mixer  —  A maps motor forces → wrench [T, roll, pitch, yaw]
#            pinv(A) maps desired wrench → motor forces
# ─────────────────────────────────────────────────────────────────

def _build_mixer(L=ARM, k=YAW_K):
    #        fr    bl    fl    br
    A = np.array([
        [1,    1,    1,    1   ],   # total thrust
        [0,    0,   +L,   -L  ],   # tau_roll
        [-L,  +L,   0,    0   ],   # tau_pitch
        [+k,  +k,   -k,  -k  ],   # tau_yaw
    ])
    return np.linalg.pinv(A)


_MIXER = _build_mixer()


def _allocate(thrust, tau_roll, tau_pitch, tau_yaw):
    forces = _MIXER @ np.array([thrust, tau_roll, tau_pitch, tau_yaw])
    return np.clip(forces, MOTOR_MIN, MOTOR_MAX)


# ─────────────────────────────────────────────────────────────────
#  Rotation helpers
# ─────────────────────────────────────────────────────────────────

def _euler_zyx(R):
    pitch = -np.arcsin(np.clip(R[2, 0], -1.0, 1.0))
    roll  =  np.arctan2(R[2, 1], R[2, 2])
    yaw   =  np.arctan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw


# ─────────────────────────────────────────────────────────────────
#  DroneCommands
# ─────────────────────────────────────────────────────────────────

class DroneCommands:

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data  = data

        self._drone_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "drone"
        )
        self._act = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
            for n in ("thruster_fr", "thruster_bl", "thruster_fl", "thruster_br")
        ]

        # Populate xpos/xmat before any control runs
        mujoco.mj_forward(model, data)

        # Setpoints — latch spawn position as home
        spawn = self._position()
        self._pos_sp    = spawn.copy()
        self._yaw_sp    = 0.0
        self._home_xy   = spawn[:2].copy()  # fixed X/Y during takeoff
        self._hovering  = False

    # ── Public actions ────────────────────────────────────────────

    def takeoff(self, height: float = 1.0):
        """
        Climb to `height` metres.
        X/Y are held at spawn position — does NOT chase horizontal drift.
        """
        self._hovering = False
        self._pos_sp[0] = self._home_xy[0]
        self._pos_sp[1] = self._home_xy[1]
        self._pos_sp[2] = float(height)
        self._run()

    def hover(self):
        """
        Latch current position on first call and hold it.
        Safe to call every step.
        """
        if not self._hovering:
            self._pos_sp   = self._position().copy()
            self._hovering = True
        self._run()

    def move_to(self, x: float, y: float, z: float):
        """Fly to world position (x, y, z). Call every step."""
        self._hovering = False
        self._pos_sp   = np.array([x, y, z], dtype=float)
        self._run()
        
    def land(self):
        """Descend slowly to the ground then cut motors."""
        self._hovering = False
        pos = self._position()
        if pos[2] > LAND_HEIGHT:
            # Lower Z setpoint at fixed rate; keep X/Y setpoint unchanged
            self._pos_sp[2] = max(
                LAND_HEIGHT,
                self._pos_sp[2] - LAND_SPEED * self.model.opt.timestep
            )
            self._run()
        else:
            for idx in self._act:
                self.data.ctrl[idx] = 0.0

    # ── State readers ─────────────────────────────────────────────

    def _position(self):
        return self.data.xpos[self._drone_id].copy()

    def _velocity(self):
        return self.data.qvel[0:3].copy()

    def _omega(self):
        return self.data.qvel[3:6].copy()

    def _R(self):
        return self.data.xmat[self._drone_id].reshape(3, 3).copy()

    # ── Cascade PD ────────────────────────────────────────────────

    def _outer_loop(self):
        pos_err = self._pos_sp - self._position()
        vel_err = -self._velocity()

        acc = KP_POS * pos_err + KD_POS * vel_err

        thrust    = MASS * (GRAVITY + acc[2])
        thrust    = np.clip(thrust, 0.0, MOTOR_MAX * 4)

        # XY acceleration → desired tilt angles
        des_pitch = np.clip( acc[0] / GRAVITY, -np.tan(MAX_TILT), np.tan(MAX_TILT))
        des_roll  = np.clip(-acc[1] / GRAVITY, -np.tan(MAX_TILT), np.tan(MAX_TILT))

        return thrust, des_roll, des_pitch

    def _inner_loop(self, des_roll, des_pitch):
        R     = self._R()
        omega = self._omega()

        cur_roll, cur_pitch, cur_yaw = _euler_zyx(R)

        yaw_err = (self._yaw_sp - cur_yaw + np.pi) % (2 * np.pi) - np.pi

        tau_roll  = KP_ATT[0] * (des_roll  - cur_roll)  - KD_ATT[0] * omega[0]
        tau_pitch = KP_ATT[1] * (des_pitch - cur_pitch) - KD_ATT[1] * omega[1]
        tau_yaw   = KP_ATT[2] *  yaw_err                - KD_ATT[2] * omega[2]

        return tau_roll, tau_pitch, tau_yaw

    def _run(self):
        thrust, des_roll, des_pitch = self._outer_loop()
        tau_r, tau_p, tau_y        = self._inner_loop(des_roll, des_pitch)
        forces                     = _allocate(thrust, tau_r, tau_p, tau_y)
        for i, idx in enumerate(self._act):
            self.data.ctrl[idx] = forces[i]

    # ── Incremental movement commands ─────────────────────────────

    def move_forward(self):
        """Move setpoint +X by 0.1m."""
        self._pos_sp[0] += 0.1
        self._hovering = False
        self._run()

    def move_backward(self):
        """Move setpoint -X by 0.1m."""
        self._pos_sp[0] -= 0.1
        self._hovering = False
        self._run()

    def move_right(self):
        """Move setpoint +Y by 0.1m."""
        self._pos_sp[1] += 0.1
        self._hovering = False
        self._run()

    def move_left(self):
        """Move setpoint -Y by 0.1m."""
        self._pos_sp[1] -= 0.1
        self._hovering = False
        self._run()

    def move_up(self):
        """Move setpoint +Z by 0.1m."""
        self._pos_sp[2] += 0.1
        self._hovering = False
        self._run()

    def move_down(self):
        """Move setpoint -Z by 0.1m (floor clamped)."""
        self._pos_sp[2] = max(LAND_HEIGHT + 0.1, self._pos_sp[2] - 0.1)
        self._hovering = False
        self._run()