from __future__ import annotations

import numpy as np

PARK_POSITION = np.array([30.0, 30.0, 0.15])  # outside the arena walls, harmless


def ballistic_velocity(
    start: np.ndarray,
    target: np.ndarray,
    speed: float,
    gravity: float = 9.81,
) -> np.ndarray:
    """Launch velocity that carries a projectile from `start` to `target`.

    Straight-line aiming would undershoot, because gravity pulls the sphere
    down during the flight. So we aim high by exactly the amount it will
    fall:

        flight_time  = distance / speed
        drop         = 0.5 * gravity * flight_time^2
        velocity     = (target - start) / flight_time  +  drop compensation

    This is the standard constant-acceleration result. `speed` sets how fast
    the shot travels, which in turn sets how much lead time the drone gets.
    """
    displacement = np.asarray(target, dtype=float) - np.asarray(start, dtype=float)
    distance = float(np.linalg.norm(displacement))
    if distance == 0.0 or speed <= 0.0:
        return np.zeros(3)

    flight_time = distance / speed
    velocity = displacement / flight_time
    velocity[2] += 0.5 * gravity * flight_time
    return velocity


class ThreatLauncher:
    """Reuses a fixed pool of threat bodies defined in the MJCF.

    Spheres are never created or destroyed at runtime (mujoco models are
    static once compiled). Instead an idle sphere is teleported to a spawn
    point and given a velocity, then parked back outside the arena once it
    is spent.
    """

    def __init__(self, model, body_names: list[str], gravity: float = 9.81):
        self.model = model
        self.gravity = gravity
        self.body_names = body_names
        # Look up each body's slice into the flat qpos/qvel arrays once up front.
        self._addresses = []
        for name in body_names:
            body = model.body(name)
            joint = model.joint(body.jntadr[0])
            self._addresses.append((int(joint.qposadr[0]), int(joint.dofadr[0])))
        self._active = [False] * len(body_names)

    @property
    def addresses(self) -> list[tuple[int, int]]:
        return self._addresses

    def active_indices(self) -> list[int]:
        return [i for i, active in enumerate(self._active) if active]

    def idle_index(self) -> int | None:
        for i, active in enumerate(self._active):
            if not active:
                return i
        return None

    def _write(self, data, index: int, position: np.ndarray, velocity: np.ndarray) -> None:
        qpos_adr, qvel_adr = self._addresses[index]
        data.qpos[qpos_adr : qpos_adr + 3] = position
        data.qpos[qpos_adr + 3 : qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]  # level orientation
        data.qvel[qvel_adr : qvel_adr + 6] = 0.0
        data.qvel[qvel_adr : qvel_adr + 3] = velocity

    def launch(
        self,
        data,
        start: np.ndarray,
        target: np.ndarray,
        speed: float,
        miss_offset: np.ndarray | None = None,
    ) -> int | None:
        """Fire an idle sphere from `start` toward `target`.

        `miss_offset` shifts the aim point, which is how "non-colliding"
        threats from the scenario spec are made: same flight, deliberately
        aimed to pass by. Returns the pool index used, or None if all
        spheres are busy.
        """
        index = self.idle_index()
        if index is None:
            return None

        aim_point = np.asarray(target, dtype=float)
        if miss_offset is not None:
            aim_point = aim_point + np.asarray(miss_offset, dtype=float)

        velocity = ballistic_velocity(start, aim_point, speed, self.gravity)
        self._write(data, index, np.asarray(start, dtype=float), velocity)
        self._active[index] = True
        return index

    def park(self, data, index: int) -> None:
        """Retire a spent sphere back outside the arena."""
        offset = np.array([2.0 * index, 0.0, 0.0])
        self._write(data, index, PARK_POSITION + offset, np.zeros(3))
        self._active[index] = False

    def park_spent(self, data, floor_z: float = 0.2, arena_limit: float = 15.0) -> list[int]:
        """Park any active sphere that has hit the ground or left the arena.

        Keeps the pool recycling so a long scenario is not limited to the
        number of bodies declared in the MJCF.
        """
        parked = []
        for index in self.active_indices():
            qpos_adr, _ = self._addresses[index]
            position = data.qpos[qpos_adr : qpos_adr + 3]
            out_of_bounds = (
                position[2] <= floor_z
                or abs(position[0]) > arena_limit
                or abs(position[1]) > arena_limit
            )
            if out_of_bounds:
                self.park(data, index)
                parked.append(index)
        return parked
