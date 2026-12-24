"""Mask-only reconstruction and optional overrides on public and synthetic inputs."""

import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from rootweave.v5 import ReconstructionConfig, crown, reconstruct, reconstruct_mask
from rootweave.v5.cli import main

SAMPLE = Path(__file__).resolve().parents[1] / "samples/B2T3G16S3.nii.gz"
CONFIG = ReconstructionConfig((0.39, 0.39, 0.20))
LINE = np.array([[3, j, 4] for j in range(3, 21)])


def test_only_mask_cli(tmp_path):
    source = tmp_path / "renamed.nii.gz"
    shutil.copyfile(SAMPLE, source)
    assert main([str(source)]) == 0
    output = tmp_path / "renamed.rootweave.json"
    original = output.read_bytes()
    report = json.loads(original)
    meta = report["meta"]
    assert meta["crown_ijk"] == [263, 150, 487]
    assert meta["crown_detection"]["method"] == "surface"
    assert meta["spacing_source"] == "public_sample_calibration"
    assert meta["parameters"]["sample_spacing_ijk_mm"] == [0.39, 0.39, 0.20]
    assert len(report["branches"]) == 33
    assert [r["within"] for r in report["postprocess"]["coverage"]] == [35555, 73928, 87290]
    with pytest.raises(SystemExit) as exc:
        main([str(source)])
    assert exc.value.code == 2
    assert original == output.read_bytes()
    assert source.read_bytes() == SAMPLE.read_bytes()


def write_line(path, unit="mm", scale=1):
    data = np.zeros((7, 22, 8), np.uint8)
    data[tuple(LINE.T)] = 7
    image = nib.Nifti1Image(data, np.eye(4))
    image.header.set_zooms(np.array([0.39, 0.39, 0.5]) * scale)
    image.header.set_xyzt_units(unit)
    nib.save(image, path)


@pytest.mark.parametrize(
    "unit,scale", [("mm", 1), ("meter", 0.001), ("micron", 1000), ("unknown", 1)]
)
def test_header_units_and_no_shared_calibration(tmp_path, unit, scale):
    path = tmp_path / SAMPLE.name
    write_line(path, unit, scale)
    result = reconstruct_mask(path)
    meta = result["meta"]
    assert meta["parameters"]["sample_spacing_ijk_mm"] == (0.39, 0.39, 0.50)
    assert meta["spacing_source"] == "nifti_header_" + ("assumed_mm" if unit == "unknown" else unit)
    assert meta["crown_ijk"] == LINE[0].tolist()


def test_manual_override_skips_detector(tmp_path, monkeypatch):
    path = tmp_path / "root.nii"
    write_line(path)

    def unused(*args):
        pytest.fail("Manual coordinates must bypass crown detection.")

    monkeypatch.setattr("rootweave.v5.locate", unused)
    result = reconstruct_mask(path, crown_ijk=LINE[-1], spacing=(0.39, 0.39, 0.2), seed=5063)
    meta = result["meta"]
    assert meta["crown_detection"] == {"method": "provided"}
    assert meta["spacing_source"] == "explicit"
    assert meta["crown_ijk"] == LINE[-1].tolist()
    assert meta["parameters"]["seed"] == 5063
    assert meta["parameters"]["sample_spacing_ijk_mm"] == CONFIG.sample_spacing_ijk_mm


def test_component_selection_and_input_order():
    points = np.vstack([LINE, [[4, 0, 0], [4, 1, 0]]])
    result = reconstruct(points, config=CONFIG)
    assert result == reconstruct(points[::-1], config=CONFIG)
    assert result["meta"]["crown_ijk"] == LINE[0].tolist()
    assert result["branches"] == reconstruct(points, LINE[0], CONFIG)["branches"]
    with pytest.raises(ValueError, match="connected"):
        reconstruct([[0, 0, 0], [5, 5, 5]], config=CONFIG)


def test_short_component():
    result = reconstruct(LINE[:3], config=CONFIG)
    assert result["meta"]["crown_ijk"] == LINE[0].tolist()
    assert result["meta"]["crown_detection"]["method"] == "short_component_cap"


def test_half_voxel_projection_uses_physical_pitch():
    # The first two voxels share one normalized grid cell near its low edge.
    points = np.array([[0, 0, 453], [0, 0, 454], [900, 0, 453]])
    position = crown._project_centroid(points, points[0], np.array(CONFIG.sample_spacing_ijk_mm))
    assert position.tolist() == [0, 0, 454]


@pytest.mark.parametrize("candidate", [[3, 1, 4], [24, 3, 4]])
def test_invalid_or_remote_surface_uses_connected_cap(monkeypatch, candidate):
    points = np.vstack([LINE, [[24, 3, 4]]])
    monkeypatch.setattr(crown, "_project_centroid", lambda *args: np.array(candidate))
    detection = crown.locate(points, CONFIG)
    assert detection.method == "bounded_local_cap"
    assert detection.voxel == tuple(LINE[0])


@pytest.mark.parametrize("shape", [(3, 3, 3), (3, 3, 3, 2)])
def test_invalid_mask(tmp_path, shape):
    path = tmp_path / "bad.nii"
    nib.save(nib.Nifti1Image(np.zeros(shape, np.uint8), np.eye(4)), path)
    with pytest.raises(ValueError, match="foreground|three-dimensional"):
        reconstruct_mask(path)
