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
    """Distributes a total thrust command evenly across the 4 rotors.

    Attitude control isn't modeled yet (the actuators only apply linear
    thrust, see evasive_drone_simulation.xml), so this is an even split
    clamped to ctrlrange rather than a full torque/thrust mix.
    """

    def __init__(self, ctrl_min: float = 0.0, ctrl_max: float = 10.0):
        self.ctrl_min = ctrl_min
        self.ctrl_max = ctrl_max

    def mix(self, total_thrust: float) -> RotorCommand:
        per_rotor = float(np.clip(total_thrust / 4.0, self.ctrl_min, self.ctrl_max))
        return RotorCommand(fr=per_rotor, bl=per_rotor, fl=per_rotor, br=per_rotor)
