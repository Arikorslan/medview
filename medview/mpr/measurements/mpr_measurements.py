"""MPR measurement primitives (patient-space)."""
from dataclasses import dataclass, field
import numpy as np

@dataclass
class Measurement:
    kind: str
    points_patient: list[np.ndarray] = field(default_factory=list)
    value: float = 0.0
    unit: str = "mm"
