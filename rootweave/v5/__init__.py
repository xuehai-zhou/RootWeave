"""Reconstruct a branching skeleton from a NIfTI mask or foreground voxels."""

from dataclasses import asdict
from pathlib import Path
from typing import Optional, Union

import numpy as np

from .config import ReconstructionConfig
from .crown import locate
from .engine import infer
from .graph import xyz
from .mask import read_mask
from .quality import apply_quality_checks

__all__ = ["ReconstructionConfig", "reconstruct", "reconstruct_mask"]


def _validate_indices(array: np.ndarray) -> None:
    if array.dtype.kind not in "iu" or array.min() < 0 or array.max() > np.iinfo(np.int32).max - 3:
        raise ValueError("Voxel coordinates must be nonnegative integers within the index range.")


def reconstruct(
    ijk: np.ndarray,
    crown_ijk: Optional[np.ndarray] = None,
    config: Optional[ReconstructionConfig] = None,
) -> dict:
    """Trace unique foreground voxels in physical space and calculate coverage.

    Pass config by keyword when omitting the foreground crown. The input order
    is normalized to IJK scan order for deterministic tie breaks. Indices in
    the result refer to the sorted foreground. The input is never modified.
    """
    if config is None:
        raise ValueError("Provide a ReconstructionConfig with the foreground voxel spacing.")
    points = np.asarray(ijk)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("Supply an N by 3 array with at least two foreground voxels.")
    _validate_indices(points)
    points = np.ascontiguousarray(points[np.lexsort(points.T[::-1])], dtype=np.int32)
    if np.any((points[1:] == points[:-1]).all(axis=1)):
        raise ValueError("Duplicate foreground coordinates are not supported.")
    if crown_ijk is None:
        detection = asdict(locate(points, config))
        crown = np.asarray(detection.pop("voxel"))
    else:
        detection = {"method": "provided"}
        crown = np.asarray(crown_ijk)
        if crown.shape != (3,):
            raise ValueError("The crown must have three IJK coordinates.")
        _validate_indices(crown)
    if not np.any((points == crown).all(axis=1)):
        raise ValueError("The crown must be a foreground voxel.")
    raw = infer(points, crown.astype(np.int32), config)
    raw["meta"].update(crown_ijk=crown.tolist(), crown_detection=detection)
    return apply_quality_checks(raw, xyz(points, config), config.detached_min_mm)


def reconstruct_mask(
    mask: Union[str, Path],
    *,
    crown_ijk: Optional[np.ndarray] = None,
    spacing: Optional[tuple[float, float, float]] = None,
    seed: int = 5003,
) -> dict:
    """Reconstruct one 3D NIfTI mask. The crown is at the low-J end of the scan."""
    points, config, source = read_mask(Path(mask), spacing, seed)
    result = reconstruct(points, crown_ijk, config)
    result["meta"]["spacing_source"] = source
    return result
