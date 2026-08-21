"""Decides where the drone should be, given what the tracker predicts.

Structure is "generate candidates, score them all, pick the cheapest safe
one". Scoring is the part that never changes as scenarios get harder --
it already evaluates every candidate against every threat, so dodging one
sphere and dodging twenty use identical code. Only candidate generation
grows richer for later phases.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from common.state import DroneState
from planner.agility import DroneAgility
from planner.geometry import (
    closest_approach_between,
    closest_approach_to_point,
    escape_direction,
    min_separation_batch,
)
from threats.tracker import PredictedPath


# How much a held plan's clearance may decay before it is reconsidered.
PLAN_DECAY_TOLERANCE = 0.85


def _ring(count: int = 8) -> list[np.ndarray]:
    """Evenly spaced horizontal directions, plus straight up and down.

    Horizontal first because it is the cheapest way to move: climbing fights
    gravity and descending runs out of room near the floor.
    """
    angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    directions = [np.array([np.cos(a), np.sin(a), 0.0]) for a in angles]
    directions.append(np.array([0.0, 0.0, 1.0]))
    directions.append(np.array([0.0, 0.0, -1.0]))
    return directions


_RING_DIRECTIONS = _ring()


@dataclass(frozen=True)
class Candidate:
    """A place the drone could go, and how it scored.

    There is deliberately no separate "can the drone make it in time" flag:
    safety is measured along the drone's *agility-limited* predicted path, so
    a dodge the drone is too slow to complete already scores as unsafe. One
    mechanism instead of two overlapping ones.
    """

    position: np.ndarray
    safety: float  # metres of clearance from the nearest threat
    cost: float  # metres from home -- what the KPIs penalise


@dataclass(frozen=True)
class EscapePlan:
    """A committed decision: go here, because of these threats.

    Holds a *decision*, never a prediction. Predictions are re-derived from
    the current instant on every evaluation, so there is never a stale
    horizon to accidentally compare against a fresh one.
    """

    target: np.ndarray
    safety: float
    threat_ids: frozenset[int] = field(default_factory=frozenset)


@dataclass(frozen=True)
class PlannerConfig:
    safety_radius: float = 0.9  # clearance we try to achieve, metres
    danger_radius: float = 0.9  # closer than this and we must act
    # Short hops are cheap but slow (the position loop eases off near its
    # target), so the long options exist for threats that arrive too fast for
    # a gentle sidestep. Cost still prefers the shortest one that works, so
    # the big dodges are only chosen when nothing smaller clears in time.
    escape_distances: tuple[float, ...] = (0.6, 1.0, 1.5, 2.5, 4.0)
    # How much slack to keep before committing to a dodge, as a multiple of
    # the time the dodge itself needs. A threat that will not arrive for far
    # longer than it takes to step aside is not worth leaving home for yet:
    # the drone would only sit off-station waiting for it, losing Home
    # Stabilization for nothing. Higher is more cautious (1.0 commits with no
    # slack at all, 0 disables deferral and always dodges immediately).
    #
    # 2.5 measured best across the Phase 1 scenario: +11 points of Home
    # Stabilization with no cost to survival or distance flown. Waiting even
    # longer starts to hurt Kinematic Efficiency, because a late dodge has to
    # aim further to move fast enough, and overshoots more on the way back.
    commit_margin: float = 2.5

    # --- proximity emergency burst (measured, and off by default) ---
    # The idea: when something is about to hit, stop deliberating and go flat
    # out, straight off the threat's track. It was implemented and swept over
    # 18 threshold combinations, and *every one* was worse than leaving it off
    # -- Phase 3 survival 43.5s off versus 42.9s at best and 28.5s at worst.
    #
    # Two reasons, both visible in the sweep. The normal search already aims
    # further when it is short of time (that is what the long escape_distances
    # are for), so the burst's one trick is not new. And a burst is blind to
    # every threat but the one it is fleeing, which in a coordinated volley
    # means it can dive straight into the next sphere -- the scored path
    # weighs all of them and does not. Tellingly, the tightest trigger scored
    # best precisely because it almost never fired.
    #
    # Kept, disabled, because it is a mitigation the design review proposed:
    # the measurement is the result, not the absence of the feature.
    burst_enabled: bool = False
    burst_time: float = 0.40  # seconds to impact
    burst_miss: float = 0.70  # predicted clearance, metres
    burst_distance: float = 5.0  # aim far: a distant target keeps the tilt maxed


class EvasionPlanner:
    """Turns predicted threat paths into a target position for the controller."""

    def __init__(self, config: PlannerConfig | None = None, agility: DroneAgility | None = None):
        self.config = config or PlannerConfig()
        self.agility = agility or DroneAgility()
        self._plan: EscapePlan | None = None
        self._bursting = False

    @property
    def current_plan(self) -> EscapePlan | None:
        return self._plan

    def reset(self) -> None:
        self._plan = None
        self._bursting = False

    def plan(
        self,
        state: DroneState,
        paths: dict[int, PredictedPath],
        home: np.ndarray,
    ) -> EscapePlan | None:
        """Where should the drone be right now?

        Returns None when home is safe -- the drone goes back, which is what
        keeps time-away-from-home (and therefore the Home Stabilization KPI)
        small. Otherwise returns the cheapest position that clears the
        threats.
        """
        home = np.asarray(home, dtype=float)

        if not paths:
            self._plan = None
            return None

        times = next(iter(paths.values())).times

        # Emergency override, checked before anything else. When something is
        # about to connect there is no time to weigh options, and the normal
        # search is optimising for KPIs that are about to stop mattering.
        burst = self._emergency_escape(state, paths, times, home)
        if burst is not None:
            if not self._bursting or self._plan is None:
                self._plan = burst  # commit once, then see it through
                self._bursting = True
            return self._plan
        self._bursting = False

        # Going home is always checked first, every step. The moment home is
        # safe again the plan is dropped, even mid-dodge -- lingering at an
        # escape point once the threat has passed is pure Home Stabilization
        # KPI loss for no survival benefit.
        home_candidate = self._score(home, state, paths, times, home)
        if home_candidate.safety >= self.config.danger_radius:
            self._plan = None
            return None

        # Home is unsafe eventually -- but "eventually" may be a long way off.
        # Leaving now would only park the drone off-station waiting, so stay
        # until the dodge can no longer be deferred. Only applies before a
        # plan is committed; once moving, the drone sees it through.
        if self._plan is None and self._can_defer(home_candidate, state, paths, times, home):
            return None

        # Otherwise hold the existing plan while the threat set is unchanged
        # and it still scores safe. Re-deciding mid-dodge would waste the
        # drone's 0.13s of dead time, and constant re-targeting is the
        # chattering the design review rejected in the subsumption
        # alternative.
        if self._plan is not None:
            if self._plan.threat_ids == frozenset(paths):
                held = self._score(self._plan.target, state, paths, times, home)
                # Keep it while it is still doing its job. Testing against the
                # safety radius alone would abandon every best-effort plan the
                # instant it was made -- those are chosen precisely because
                # nothing reaches full clearance -- and re-deciding each step
                # both wastes the dead time and blows the timing budget.
                good_enough = held.safety >= self.config.safety_radius
                not_degraded = held.safety >= self._plan.safety * PLAN_DECAY_TOLERANCE
                if good_enough or not_degraded:
                    return self._plan
        self._plan = None

        candidates = [home_candidate]
        candidates.extend(
            self._score_all(self._generate_targets(state, paths, home),
                            state, paths, times, home)
        )

        chosen = self._choose(candidates)
        self._plan = EscapePlan(
            target=chosen.position,
            safety=chosen.safety,
            threat_ids=frozenset(paths),
        )
        return self._plan

    def _emergency_escape(
        self,
        state: DroneState,
        paths: dict[int, PredictedPath],
        times: np.ndarray,
        home: np.ndarray,
    ) -> EscapePlan | None:
        """Flat-out dodge when something is about to hit, or None.

        Deliberately not a search. The normal path picks the *cheapest* safe
        option, and cheap means a short hop -- which the proportional position
        loop executes slowly, because it eases off as it nears its target.
        That trade is right when there is time and wrong when there is not.

        So this aims deliberately far: a distant target keeps the controller
        commanding maximum tilt for the whole dodge instead of backing off
        early. Direction is straight off the incoming track, which is the
        shortest way out of its path.
        """
        if not self.config.burst_enabled:
            return None

        # The threat that arrives soonest, among those that will actually be
        # close. Sorting by time rather than distance matters: a nearer miss
        # that lands later is the less urgent problem.
        soonest = None
        for path in paths.values():
            miss, when = closest_approach_to_point(path, state.position)
            if miss <= self.config.burst_miss and 0.0 <= when <= self.config.burst_time:
                if soonest is None or when < soonest[0]:
                    soonest = (when, path)

        if soonest is None:
            return None

        _, path = soonest
        direction = escape_direction(path, state.position)
        target = state.position + direction * self.config.burst_distance
        return EscapePlan(
            target=target,
            safety=self._score(target, state, paths, times, home).safety,
            threat_ids=frozenset(paths),
        )

    def _can_defer(
        self,
        home_candidate: Candidate,
        state: DroneState,
        paths: dict[int, PredictedPath],
        times: np.ndarray,
        home: np.ndarray,
    ) -> bool:
        """Is there still time to stay put and dodge later?

        Compares how long until the soonest threat actually reaches us against
        how long a dodge would take, keeping `commit_margin` times that as
        slack. The margin is the dial between the two KPIs pulling in opposite
        directions: waiting keeps Home Stabilization high, but spends the
        buffer that protects survival if a prediction turns out wrong.
        """
        if self.config.commit_margin <= 0.0:
            return False

        # A dodge is only deferrable if the drone is actually home to defer at.
        if float(np.linalg.norm(state.position - home)) > self.config.safety_radius:
            return False

        drone_path = self.agility.predict_path(state.position, home, times)
        needed = self.agility.time_to_travel(self.config.safety_radius)
        deadline = needed * self.config.commit_margin

        for path in paths.values():
            _, time_of_closest = closest_approach_between(drone_path, path.positions, times)
            if time_of_closest <= deadline:
                return False
        return True

    def _generate_targets(
        self,
        state: DroneState,
        paths: dict[int, PredictedPath],
        home: np.ndarray,
    ) -> list[np.ndarray]:
        """Places worth considering.

        Two sources. Per-threat escape directions are the cheap, precise
        answer for a single threat -- minimum displacement, straight off the
        track. But with several threats they are not enough: the escape from
        one can point directly into another, so if those were the only
        options every candidate could be bad. The compass ring fills that in
        with directions no single threat suggested.

        Adding directions here is how later phases get harder without
        scoring or selection changing at all.
        """
        directions = [escape_direction(path, state.position) for path in paths.values()]
        directions.extend(_RING_DIRECTIONS)

        targets = []
        for direction in directions:
            for distance in self.config.escape_distances:
                # From where the drone is now, and from home -- stepping
                # aside from home is usually cheaper once it has drifted.
                targets.append(state.position + direction * distance)
                targets.append(home + direction * distance)
        return targets

    def _score(
        self,
        target: np.ndarray,
        state: DroneState,
        paths: dict[int, PredictedPath],
        times: np.ndarray,
        home: np.ndarray,
    ) -> Candidate:
        """Rate one candidate against every threat."""
        return self._score_all([target], state, paths, times, home)[0]

    def _score_all(
        self,
        targets: list[np.ndarray],
        state: DroneState,
        paths: dict[int, PredictedPath],
        times: np.ndarray,
        home: np.ndarray,
    ) -> list[Candidate]:
        """Rate every candidate against every threat, in one pass.

        Safety compares the drone's *predicted path* to each threat's, sample
        by sample at matched times -- so a target that is safe to stand at but
        dangerous to travel to scores badly, as it should.

        Done in bulk rather than per candidate: a replan weighs ~100 options
        against every live threat, and one numpy call per pair is dominated by
        call overhead, which is what pushed replans past the per-step timing
        budget.
        """
        if not targets:
            return []

        stacked = np.asarray(targets, dtype=float)  # (C, 3)
        drone_paths = self.agility.predict_paths(state.position, stacked, times)  # (C, T, 3)

        safety = np.full(len(stacked), np.inf)
        for path in paths.values():
            separations = drone_paths - path.positions[np.newaxis, :, :]
            safety = np.minimum(safety, min_separation_batch(separations, times))

        costs = np.linalg.norm(stacked - np.asarray(home, dtype=float), axis=1)
        return [
            Candidate(position=stacked[i], safety=float(safety[i]), cost=float(costs[i]))
            for i in range(len(stacked))
        ]

    def _choose(self, candidates: list[Candidate]) -> Candidate:
        """Cheapest candidate that clears the threats; else best effort."""
        safe = [c for c in candidates if c.safety >= self.config.safety_radius]
        if safe:
            return min(safe, key=lambda c: c.cost)

        # Nothing fully clears the threat. Staying put would mean accepting a
        # direct hit, so take whatever buys the most clearance -- a glancing
        # blow beats a hit, and this is what stops fast Phase 3 threats
        # degrading evasion to nothing at all.
        return max(candidates, key=lambda c: c.safety)
