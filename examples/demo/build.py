"""Build the standalone homepage-style v3 example from the published mask and endpoints."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from rootweave import PipelineConfig, run

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SAMPLE = "B2T3G16S3"
UNITS = 288


def pack(points: np.ndarray, paths: list[np.ndarray], metadata: list[dict]) -> str:
    """Encode one display copy at 1/288 mm resolution. Keep measurements in full precision."""
    vertices = np.vstack(paths)
    indices = cKDTree(vertices).query(points)[1]
    labels = np.repeat(np.arange(len(paths), dtype=np.uint8), [len(p) for p in paths])[indices]

    def encode(a: np.ndarray) -> str:
        # Match the portrait camera frame used on the author's research homepage.
        frame = a[:, [0, 2, 1]] * [1, -1, 1] - [107, 112, 98]
        q = np.rint(frame * UNITS)
        if not np.isfinite(q).all() or np.max(np.abs(q)) > 32767:
            raise ValueError("Coordinates outside the public sample display range.")
        return base64.b64encode(q.astype("<i2").tobytes()).decode("ascii")

    payload = {
        "sample": SAMPLE,
        "units": UNITS,
        "points": encode(points),
        "labels": base64.b64encode(labels.tobytes()).decode("ascii"),
        "paths": [encode(p) for p in paths],
        "metadata": metadata,
    }
    return json.dumps(payload, separators=(",", ":"), allow_nan=False)


def build_sample() -> str:
    """Use only the v3 implementation and the two public endpoint indices."""
    source = ROOT / "samples" / f"{SAMPLE}.nii.gz"
    endpoints = ROOT / "endpoints" / f"{SAMPLE}_endpoints.json"
    if not endpoints.is_file():
        raise FileNotFoundError(endpoints)
    # The published example was saved with 2.0. The v3 library default is 1.2.
    result = run(
        str(source),
        config=PipelineConfig(arrival_factor=2.0),
        endpoints_path=str(endpoints),
        visualize=False,
    )
    physical = result["norm_params"].to_original
    points = physical(result["all_points"])
    paths = [physical(result["main_path"].path_points)]
    branches = result["classified_branches"]
    lookup = {b.label: i for i, b in enumerate(branches, 1)}
    meta = [{"name": "Taproot", "order": 1, "parent": None}]
    for b in branches:
        paths.append(physical(np.asarray(b.path)))
        parent = 0 if b.parent_label is None else lookup[b.parent_label]
        meta.append({"name": f"Branch {b.label}", "order": int(b.order), "parent": parent})
    for record, curve in zip(meta, paths):
        record["length"] = round(float(np.linalg.norm(np.diff(curve, axis=0), axis=1).sum()), 2)
    return pack(points, paths, meta)


def render(payload: str, target: Path) -> None:
    """Inline the data, renderer and styles to support local use without a server."""
    page = (HERE / "index.html.in").read_text(encoding="utf-8")
    for marker, source in (("STYLE", "viewer.css"), ("SCRIPT", "viewer.js")):
        page = page.replace("{{" + marker + "}}", (HERE / source).read_text(encoding="utf-8"))
    target.write_text(page.replace("{{SAMPLE}}", payload), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/demo/RootWeave-v3.html")
    args = parser.parse_args()
    render(build_sample(), args.output)
