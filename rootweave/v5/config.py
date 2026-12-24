"""Explicit, immutable parameters for one foreground reconstruction."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReconstructionConfig:
    """All distances are millimeters. Spacing follows the array's I, J, K axes."""

    sample_spacing_ijk_mm: tuple[float, float, float]
    persistence_mm: float = 2.5
    min_arm_mm: float = 2.0
    min_fragment_voxels: int = 8
    particles: int = 32
    seed: int = 5003
    continuation_margin: float = 0.09
    detached_min_mm: float = 10.0

    def __post_init__(self) -> None:
        spacing = tuple(float(v) for v in self.sample_spacing_ijk_mm)
        if len(spacing) != 3 or any(not math.isfinite(v) or v <= 0 for v in spacing):
            raise ValueError("Provide three positive finite voxel pitches in IJK order.")
        object.__setattr__(self, "sample_spacing_ijk_mm", spacing)
        for field in ("persistence_mm", "min_arm_mm", "continuation_margin", "detached_min_mm"):
            value = getattr(self, field)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field} must be finite and nonnegative.")
        for field, minimum in (("particles", 1), ("min_fragment_voxels", 2), ("seed", 0)):
            value = getattr(self, field)
            if type(value) is not int or value < minimum:
                raise ValueError(f"Invalid integer for {field}.")
        if self.seed > 2**31 - 1:
            raise ValueError("Seed must fit a nonnegative 32-bit signed integer.")

    @property
    def xyz_scale(self) -> tuple[float, float, float]:
        """Convert the acquisition convention from IJK to right, forward, up."""
        i, j, k = self.sample_spacing_ijk_mm
        return i, k, -j

    @property
    def smoothing_limit(self) -> np.ndarray:
        """Keep smoothed points inside their voxels and preserve calibrated limits."""
        return np.minimum([0.193, 0.099, 0.193], np.abs(self.xyz_scale) * 0.499)
