from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RotorCommand:
    """Per-rotor thrust in the fr/bl/fl/br site order used by evasive_drone_simulation.xml."""

    fr: float
    bl: float
    fl: float
    br: float

    def as_array(self) -> np.ndarray:
        return np.array([self.fr, self.bl, self.fl, self.br])


class QuadXMixer:
    """Splits total thrust plus roll/pitch/yaw torque commands across the 4 rotors.

    Roll and pitch come from geometry: rotors are offset from the body center
    (see the site positions in evasive_drone_simulation.xml), so unequal
    thrust creates a real torque (force x lever arm). Roll coefficients follow
    the sign of each rotor's y offset, pitch coefficients the sign of -x.

    Yaw is different -- it comes from the propellers' reaction torque, not
    from any lever arm. The CW pair (fr/bl) twists the frame one way and the
    CCW pair (fl/br) the other, so yaw coefficients follow spin direction.
    That is why yaw needed the gear vector in the MJCF to be non-zero, while
    roll/pitch did not.

        rotor  roll  pitch  yaw
        fr      -1     -1    +1
        bl      +1     +1    +1
        fl      +1     -1    -1
        br      -1     +1    -1

    Each column sums to zero, so any pure rotation command leaves total lift
    untouched -- thrust and the three rotation axes are independent.
    """

    _ROLL_COEFF = {"fr": -1.0, "bl": 1.0, "fl": 1.0, "br": -1.0}
    _PITCH_COEFF = {"fr": -1.0, "bl": 1.0, "fl": -1.0, "br": 1.0}
    _YAW_COEFF = {"fr": 1.0, "bl": 1.0, "fl": -1.0, "br": -1.0}

    def __init__(self, ctrl_min: float = 0.0, ctrl_max: float = 10.0):
        self.ctrl_min = ctrl_min
        self.ctrl_max = ctrl_max

    def mix(
        self,
        total_thrust: float,
        roll_cmd: float = 0.0,
        pitch_cmd: float = 0.0,
        yaw_cmd: float = 0.0,
    ) -> RotorCommand:
        base = total_thrust / 4.0
        values = {}
        for rotor in ("fr", "bl", "fl", "br"):
            raw = (
                base
                + self._ROLL_COEFF[rotor] * roll_cmd
                + self._PITCH_COEFF[rotor] * pitch_cmd
                + self._YAW_COEFF[rotor] * yaw_cmd
            )
            values[rotor] = float(np.clip(raw, self.ctrl_min, self.ctrl_max))
        return RotorCommand(**values)
