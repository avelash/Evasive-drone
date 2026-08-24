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
NICK = np.array([0.0, 0.35, 0.0])  # just inside the kill radius: a graze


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


# --- Phase 3: escalating saturation run ---
#
# Not a fixed list: each volley is harder than the one before it, so the run
# finds the breaking point rather than testing a pre-guessed one. It opens
# with a couple of slow shots arriving one after another and builds toward
# large coordinated volleys landing together, ending the moment something
# connects -- which is exactly the Time Survived KPI.


@dataclass(frozen=True)
class Phase3Config:
    # Volleys until full intensity. Escalation counts *volleys survived*, not
    # seconds elapsed: the drone earns each step up by surviving the last one,
    # so a run that stalls does not quietly get harder, and a run that clears
    # volleys quickly is not held back by the clock. Once the ramp is done
    # intensity stays at maximum until something finally lands.
    ramp_volleys: int = 40
    # Speed at the first volley and at the end of the ramp -- and it keeps
    # climbing past the second value at the same rate, since that is what
    # guarantees the run terminates.
    speed_range: tuple[float, float] = (7.0, 26.0)
    volley_range: tuple[int, int] = (2, 5)  # shots per volley
    max_volley_size: int = 8  # never outrun the sphere pool
    # Intervals are deliberately shorter than the shots' own flight times
    # (~1.9s slow, ~0.45s fast), so the next volley is already inbound before
    # the last one lands. Leave a gap and the drone simply flies home and
    # waits out the quiet, which makes the run a series of separate Phase 1
    # problems instead of sustained pressure.
    interval_range: tuple[float, float] = (1.7, 0.45)
    # Spacing *within* a volley: early shots arrive one after another, and by
    # full escalation they land together.
    stagger_range: tuple[float, float] = (0.55, 0.0)
    spawn_distance: tuple[float, float] = (9.0, 14.0)
    height_range: tuple[float, float] = (1.5, 6.5)
    seed: int = 7


class Phase3Director:
    """Generates escalating volleys on demand.

    A volley is deliberately not N independent shots: past the first, they are
    spread around the drone and given complementary aims, so one covers where
    it is, another the way home, another where it is heading. Individually
    dodgeable shots that together leave nowhere good to go are the point --
    "working in unison" is what makes saturation different from just "more".
    """

    def __init__(self, config: Phase3Config | None = None):
        self.config = config or Phase3Config()
        self._rng = np.random.default_rng(self.config.seed)
        self._next_volley_at = 2.0
        self._volley_number = 0
        self._pending: list[tuple[float, Shot]] = []  # staggered shots awaiting release

    @property
    def volleys_fired(self) -> int:
        return self._volley_number

    @property
    def progress(self) -> float:
        """Escalation so far. 1.0 at the end of the ramp, and it keeps going.

        Deliberately unbounded: if intensity plateaued, a good enough drone
        would survive forever and the run would never end. Speed climbing
        without limit guarantees that something eventually gets through, so
        Time Survived always has a value.
        """
        ramp = max(self.config.ramp_volleys - 1, 1)
        return max((self._volley_number - 1) / ramp, 0.0)

    @property
    def shape_progress(self) -> float:
        """Escalation of the things that have physical limits, capped at 1.

        Volley size cannot exceed the sphere pool, intervals cannot go
        negative, and stagger bottoms out at simultaneous. Only speed is free
        to keep rising.
        """
        return min(self.progress, 1.0)

    def _lerp(self, span: tuple[float, float], progress: float) -> float:
        return span[0] + (span[1] - span[0]) * progress

    def due(self, elapsed: float, state: DroneState, home: np.ndarray) -> list[Shot]:
        """Shots to launch right now (empty most steps).

        Never stops on its own: the caller ends the run when the drone is
        finally hit.
        """
        # Release anything from an earlier volley whose stagger has elapsed.
        ready = [shot for at, shot in self._pending if at <= elapsed]
        self._pending = [(at, shot) for at, shot in self._pending if at > elapsed]

        if elapsed < self._next_volley_at:
            return ready

        self._volley_number += 1
        shape = self.shape_progress

        # Speed alone escalates without limit, so the run is guaranteed to end.
        speed = self._lerp(self.config.speed_range, self.progress)
        low, high = self.config.volley_range
        size = min(int(round(self._lerp((float(low), float(high)), shape))),
                   self.config.max_volley_size)
        stagger = self._lerp(self.config.stagger_range, shape)
        self._next_volley_at = elapsed + self._lerp(self.config.interval_range, shape)

        # Spread the volley around the drone rather than clustering it, so the
        # shots threaten genuinely different escape directions.
        base_bearing = float(self._rng.uniform(0.0, 360.0))
        spread = 360.0 / max(size, 1)

        for i in range(size):
            aim = self._aim_for(i)
            shot = Shot(
                label=f"v{self._volley_number} {aim.value}",
                bearing_deg=(base_bearing + i * spread + self._rng.uniform(-20.0, 20.0)) % 360.0,
                distance=float(self._rng.uniform(*self.config.spawn_distance)),
                height=float(self._rng.uniform(*self.config.height_range)),
                # Vary speed within the volley so they do not all land together.
                speed=max(4.0, speed * float(self._rng.uniform(0.85, 1.15))),
                aim=aim,
            )
            if i == 0 or stagger <= 0.0:
                ready.append(shot)
            else:
                # Aim is resolved at release, not now, so a staggered shot
                # still tracks wherever the drone has moved to by then.
                self._pending.append((elapsed + i * stagger, shot))
        return ready

    @staticmethod
    def _aim_for(index: int) -> Aim:
        """Complementary roles, in the order they start to matter.

        The first shot simply attacks. The second closes the route home, so
        retreating is punished. The third leads the target, punishing a
        predictable dodge. Beyond that they repeat, from new angles.
        """
        return (Aim.DRONE, Aim.CUTOFF, Aim.LEAD, Aim.HOME, Aim.DRONE)[index % 5]
