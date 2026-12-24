"""Public tests use synthetic foreground and the original public specimen only."""

import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np
import pytest

from rootweave.v5 import ReconstructionConfig, reconstruct
from rootweave.v5.cli import main
from rootweave.v5.geometry import bins
from rootweave.v5.graph import xyz
from rootweave.v5.quality import discarded_components

CONFIG = ReconstructionConfig((0.39, 0.39, 0.20))
LINE = np.array([[3, j, 4] for j in range(18)])
SAMPLE = Path(__file__).resolve().parents[1] / "samples/B2T3G16S3.nii.gz"


@pytest.mark.parametrize("spacing", [(0, 1, 1), (1, 2), (1, float("nan"), 1), (1, 1, -0.5)])
def test_invalid_spacing(spacing):
    with pytest.raises(ValueError, match="voxel pitches"):
        ReconstructionConfig(spacing)


def test_physical_orientation_and_immutable_settings():
    assert np.allclose(xyz(np.array([1, 2, 3]), CONFIG), [0.39, 0.60, -0.78])
    with pytest.raises(FrozenInstanceError):
        CONFIG.seed = 8
    assert replace(CONFIG, seed=5063).seed == 5063 and CONFIG.seed == 5003


@pytest.mark.parametrize(
    ("points", "crown", "message"),
    [
        ([], [0, 0, 0], "at least two"),
        (LINE, [1, 2, 3], "foreground voxel"),
        (LINE, [3, 0], "three IJK"),
        (LINE.astype(float), LINE[0], "integers"),
        (np.vstack([LINE, LINE[0]]), LINE[0], "Duplicate"),
        ([[0, 0, 0], [4, 4, 4]], [0, 0, 0], "connect"),
    ],
)
def test_bad_inputs(points, crown, message):
    with pytest.raises(ValueError, match=message):
        reconstruct(points, crown, CONFIG)


def test_component_length_threshold():
    def path(name, order, length):
        return dict(id=name, order=order, path=[[0, 0, 0], [length, 0, 0]])

    branches = [
        path("R1", 1, 1),
        path("R2", 2, 2),
        path("F1.1", 0, 9.999),
        path("F2.1", 0, 10),
        path("F3.1", 0, 2),
        path("F3.2", 0, 9),
    ]
    assert discarded_components(branches, 10) == {"F1."}


def test_distance_to_segment_boundaries_and_degenerate_lines():
    lines = [np.array([[0.0, 0.0, 0.0], [8.0, 0.0, 0.0]]), np.zeros((2, 3))]
    points = np.array(
        [[4, 0.5, 0], [4, 1, 0], [4, 2, 0], [4, 2.0001, 0], [9, 0, 0], [12, 0, 0]], float
    )
    assert bins(points, lines).tolist() == [0, 1, 2, 3, 1, 3]
    assert np.all(bins(points, []) == 3)


def test_unordered_input_and_detached_noise():
    detached = LINE + np.array([20, 0, 0])
    foreground = np.vstack([LINE, detached])
    original = foreground.copy()
    result = reconstruct(foreground, LINE[0], CONFIG)
    assert result == reconstruct(foreground[::-1], LINE[0], CONFIG)
    assert np.array_equal(foreground, original)
    assert [b["id"] for b in result["branches"]] == ["R1"]
    assert result["postprocess"]["removed_component_ids"] == ["F1."]
    for item in result["postprocess"]["coverage"]:
        assert item["within"] == 18 and item["total"] == 36


def test_cli_rejects_existing_output(tmp_path):
    target = tmp_path / "result.json"
    target.write_text("keep")
    with pytest.raises(SystemExit) as exc:
        main(
            [
                str(SAMPLE),
                "--crown",
                "263",
                "150",
                "487",
                "--spacing",
                ".39",
                ".39",
                ".20",
                "-o",
                str(target),
            ]
        )
    assert exc.value.code == 2 and target.read_text() == "keep"


def test_public_example(tmp_path):
    target = tmp_path / "example.json"
    main(
        [
            str(SAMPLE),
            "--crown",
            "263",
            "150",
            "487",
            "--spacing",
            ".39",
            ".39",
            ".20",
            "-o",
            str(target),
        ]
    )
    report = json.loads(target.read_text())
    paths = {b["id"]: b for b in report["branches"]}
    assert len(paths) == 33 and sum(b["order"] > 0 for b in paths.values()) == 27
    assert paths["R1"]["voxel_ijk"][0] == [263, 150, 487]
    for b in paths.values():
        if b["order"] > 1:
            parent = paths[b["parent"]]
            assert parent["order"] + 1 == b["order"]
            assert parent["path"][b["attach_idx"]] == b["path"][0]
        else:
            assert b["parent"] is None
    counts = report["postprocess"]["coverage"]
    assert [r["within"] for r in counts] == [35555, 73928, 87290]
    assert all(r["total"] == 89644 for r in counts)
