from __future__ import annotations

from dataclasses import dataclass

import mujoco

# Bounds the distance search. The drone's widest colliding geom reaches 0.32m
# and a threat sphere adds 0.15m, so nothing the scorer cares about is further
# out than this; anything beyond is reported as "at least this far apart".
SEARCH_RADIUS = 2.0


@dataclass(frozen=True)
class Strike:
    """What a scored kill actually was, geometrically.

    `separation` is surface to surface between the threat sphere and the
    nearest part of the airframe: zero is a graze, negative is how deep the
    two interpenetrate.
    """

    kind: str  # "contact" or "bubble"
    separation: float  # metres

    @property
    def contact(self) -> bool:
        return self.kind == "contact"

    @property
    def description(self) -> str:
        if self.contact:
            return f"airframe contact, {abs(self.separation):.2f}m into the frame"
        return f"bubble entry, {self.separation:.2f}m clear of the frame"


class StrikeClassifier:
    """Tells an airframe collision apart from a bare kill-radius trigger.

    Kills are scored on centre-to-centre range (KILL_RADIUS in run_sim.py),
    which is a proximity fuze rather than a collision: it fires when a sphere
    enters the rotor disc, and the rotor disc is drawn with <site> elements
    that never collide with anything. The airframe that does collide is a
    small hub plus two thin arms, so surfaces meet anywhere between 0.25m and
    0.47m depending on the approach angle -- which means one centre-to-centre
    number cannot say whether a kill was a collision. At 0.44m a shot down an
    arm axis is already 0.03m into the frame, while one coming at the hub is
    still 0.19m clear of it.

    So rather than guess, measure. A negative separation is the same test
    mujoco's own collision detector applies, so it is a contact the physics
    has already responded to; a positive one is a propeller strike that the
    render legitimately shows as a near miss.
    """

    def __init__(self, model, drone_body: str, threat_bodies: list[str]):
        self.model = model
        # Geom ids are contiguous within a body, so a start address and a
        # count is the whole story. Threat bodies carry exactly one sphere.
        drone = model.body(drone_body)
        start = int(drone.geomadr[0])
        self._drone_geoms = list(range(start, start + int(drone.geomnum[0])))
        self._threat_geoms = [int(model.body(name).geomadr[0]) for name in threat_bodies]

    def separation(self, data, index: int) -> float:
        """Smallest gap between threat `index` and the airframe, in metres.

        Needs `data` to be current -- call it after mj_step or mj_forward,
        since it reads the geom poses those write.
        """
        threat_geom = self._threat_geoms[index]
        return min(
            mujoco.mj_geomDistance(self.model, data, geom, threat_geom, SEARCH_RADIUS, None)
            for geom in self._drone_geoms
        )

    def classify(self, data, index: int) -> Strike:
        """Whether threat `index` is touching the airframe, and by how much."""
        gap = self.separation(data, index)
        return Strike(kind="contact" if gap <= 0.0 else "bubble", separation=gap)
