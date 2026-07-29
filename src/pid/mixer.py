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
    """Splits a total thrust command plus roll/pitch torque commands across the 4 rotors.

    Rotors are offset from the body center (see the site positions in
    evasive_drone_simulation.xml), so unequal thrust across them creates a
    real torque (force x lever arm) even though every motor only pushes
    straight up. These are the resulting per-rotor +/-1 coefficients,
    derived from those site positions, for how much each rotor's thrust
    should change per unit of roll/pitch command:

        rotor  roll  pitch
        fr      -1     -1
        bl      +1     +1
        fl      +1     -1
        br      -1     +1
    """

    _ROLL_COEFF = {"fr": -1.0, "bl": 1.0, "fl": 1.0, "br": -1.0}
    _PITCH_COEFF = {"fr": -1.0, "bl": 1.0, "fl": -1.0, "br": 1.0}

    def __init__(self, ctrl_min: float = 0.0, ctrl_max: float = 10.0):
        self.ctrl_min = ctrl_min
        self.ctrl_max = ctrl_max

    def mix(self, total_thrust: float, roll_cmd: float = 0.0, pitch_cmd: float = 0.0) -> RotorCommand:
        base = total_thrust / 4.0
        values = {}
        for rotor in ("fr", "bl", "fl", "br"):
            raw = base + self._ROLL_COEFF[rotor] * roll_cmd + self._PITCH_COEFF[rotor] * pitch_cmd
            values[rotor] = float(np.clip(raw, self.ctrl_min, self.ctrl_max))
        return RotorCommand(**values)
