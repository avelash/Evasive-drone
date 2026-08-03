"""Scripted threat scenarios from the design review.

Phase 1 is sequential: one shot at a time, each waiting for the drone to
settle back home. Phase 2 removes that courtesy -- shots run to a clock, so
they overlap, and several aim at where the drone is going rather than where
it sits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from common.state import DroneState


class Aim(Enum):
    """What a shot is aimed at.

    HOME and DRONE are the naive options -- they only know where something is
    now. CUTOFF and LEAD both use the fact that a dodging drone is a *moving*
    target with a known destination, which is what makes them harder.
    """

    HOME = "home"  # the fixed home coordinate
    DRONE = "drone"  # wherever the drone is right now
    CUTOFF = "cutoff"  # between the drone and home: blocks the way back
    LEAD = "lead"  # where the drone will be when the shot arrives


@dataclass(frozen=True)
class Shot:
    """One scripted threat."""

    label: str
    bearing_deg: float  # compass direction the shot comes FROM
    distance: float  # how far out it spawns (must stay inside the walls)
    height: float  # spawn height above the floor
    speed: float
    aim: Aim = Aim.HOME
    aim_offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    fire_at: float | None = None  # seconds; None means "when the drone settles"

    def spawn_point(self) -> np.ndarray:
        angle = math.radians(self.bearing_deg)
        return np.array([
            self.distance * math.cos(angle),
            self.distance * math.sin(angle),
            self.height,
        ])


# Spawn distance is capped by the containment walls at +/-15m: a shot placed
# outside them starts beyond the arena and is retired before it ever flies.
MAX_SPAWN_DISTANCE = 14.0

MISS = np.array([0.0, 3.0, 1.0])  # comfortably wide: should be ignored
NICK = np.array([0.0, 0.35, 0.0])  # just inside the hit radius: a graze


def aim_point(shot: Shot, state: DroneState, home: np.ndarray) -> np.ndarray:
    """Where this shot should be aimed, given the live drone state."""
    start = shot.spawn_point()

    if shot.aim is Aim.HOME:
        target = np.asarray(home, dtype=float)
    elif shot.aim is Aim.DRONE:
        target = state.position.copy()
    elif shot.aim is Aim.CUTOFF:
        # Halfway along the drone's route home -- it is not aimed at the drone
        # at all, it is aimed at the space the drone is about to fly through.
        target = 0.5 * (state.position + np.asarray(home, dtype=float))
    elif shot.aim is Aim.LEAD:
        # Classic intercept: guess the flight time, project the drone forward
        # by that long, then re-solve once now that the aim point has moved.
        target = state.position.copy()
        for _ in range(2):
            flight = float(np.linalg.norm(target - start)) / shot.speed
            target = state.position + state.velocity * flight
    else:  # pragma: no cover - enum is exhaustive
        raise ValueError(f"unhandled aim mode: {shot.aim}")

    return target + shot.aim_offset


# --- Phase 1: sequential, each shot waits for the drone to settle at home ---
# 4 dead-on, 3 grazing nicks, 3 clean decoys: the design review's 7/3 split,
# with the collisions varied so evasion is not one repeated problem.
PHASE_1_SPEED = 6.0

PHASE_1 = [
    Shot("close, dead-on", 0, 6.0, 3.0, PHASE_1_SPEED),
    Shot("far, dead-on", 140, 14.0, 3.5, PHASE_1_SPEED),
    Shot("decoy, wide", 250, 12.0, 3.0, PHASE_1_SPEED, aim_offset=MISS),
    Shot("OVERHEAD drop", 0, 0.0, 11.0, PHASE_1_SPEED),
    Shot("close, nick", 310, 6.0, 2.5, PHASE_1_SPEED, aim_offset=NICK),
    Shot("decoy, wide", 45, 13.0, 4.0, PHASE_1_SPEED, aim_offset=MISS),
    Shot("far, nick", 200, 14.0, 3.0, PHASE_1_SPEED, aim_offset=NICK),
    Shot("low, dead-on", 90, 10.0, 1.5, PHASE_1_SPEED),
    Shot("decoy, wide", 160, 9.0, 3.0, PHASE_1_SPEED, aim_offset=MISS),
    Shot("high, nick", 20, 13.0, 6.0, PHASE_1_SPEED, aim_offset=NICK),
]


# --- Phase 2: timed, overlapping, and aimed at a moving target ---
# Shots fire on the clock whether or not the drone has recovered, so it is
# routinely dodging one threat while the next is already inbound. Flight times
# here run ~0.5-2s, so the 1.5s spacing guarantees overlap.
PHASE_2 = [
    Shot("slow opener -> home", 0, 12.0, 3.0, 6.0, Aim.HOME, fire_at=1.0),
    Shot("fast -> drone", 120, 12.0, 3.5, 14.0, Aim.DRONE, fire_at=2.5),
    Shot("CUTOFF the way home", 240, 10.0, 3.0, 10.0, Aim.CUTOFF, fire_at=4.0),
    Shot("decoy, wide", 60, 13.0, 4.0, 12.0, Aim.HOME, aim_offset=MISS, fire_at=5.2),
    Shot("LEAD, where he is going", 180, 12.0, 3.0, 12.0, Aim.LEAD, fire_at=6.2),
    Shot("very fast -> drone", 300, 11.0, 3.0, 18.0, Aim.DRONE, fire_at=7.4),
    Shot("decoy, wide", 30, 12.0, 2.5, 9.0, Aim.HOME, aim_offset=MISS, fire_at=8.6),
    Shot("slow CUTOFF", 210, 10.0, 3.5, 8.0, Aim.CUTOFF, fire_at=9.6),
    Shot("fastest -> home", 90, 13.0, 3.0, 20.0, Aim.HOME, fire_at=11.0),
    Shot("LEAD again", 330, 12.0, 4.0, 14.0, Aim.LEAD, fire_at=12.2),
]

for _shot in (*PHASE_1, *PHASE_2):
    assert _shot.distance <= MAX_SPAWN_DISTANCE, f"{_shot.label} spawns outside the arena"
