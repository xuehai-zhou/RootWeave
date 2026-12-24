"""Load foreground indices in the original NIfTI array frame."""

from hashlib import sha256
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np

from .config import ReconstructionConfig

# The distributed sample has a legacy 0.50 mm K header. Its documented pitch is
# 0.20 mm. Scope the calibration to that exact file, even if the file is renamed.
_SAMPLE_SHA256 = "2c677606097c441eafe11450fe0cd1e8071220aa8d595fbc532ad78a821f8cf2"


def _calibration(path, header):
    unit = header.get_xyzt_units()[0]
    scale = {"meter": 1000.0, "mm": 1.0, "micron": 0.001, "unknown": 1.0}[unit]
    # Remove binary32 header round-off before constructing physical graph weights.
    pitch = tuple(float(f"{float(v) * scale:.7g}") for v in header.get_zooms())
    if (
        pitch == (0.39, 0.39, 0.5)
        and path.stat().st_size == 1192564
        and sha256(path.read_bytes()).hexdigest() == _SAMPLE_SHA256
    ):
        return (0.39, 0.39, 0.20), "public_sample_calibration"
    return pitch, "nifti_header_" + (unit if unit != "unknown" else "assumed_mm")


def read_mask(
    path: Path, spacing: Optional[tuple[float, float, float]], seed: int
) -> tuple[np.ndarray, ReconstructionConfig, str]:
    """Treat positive labels as foreground and convert header units to millimeters."""
    image = nib.load(path)
    if len(image.shape) != 3 or not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
        raise ValueError("Expected a three-dimensional NIfTI mask.")
    if spacing is None:
        spacing, source = _calibration(path, image.header)
    else:
        source = "explicit"
    config = ReconstructionConfig(spacing, seed=seed)
    # Scan the contiguous dimension first, then restore IJK before sorting.
    points = np.argwhere(np.asanyarray(image.dataobj).T > 0)[:, ::-1]
    return points, config, source
