"""Component-level filtering and geometric coverage of the original foreground."""

import math
from collections import defaultdict

import numpy as np

from .geometry import RADII, bins


def component_key(branch: dict) -> str:
    """Use the component prefix, since node IDs are local to each tree."""
    if branch["order"]:
        return "R"
    return branch["id"].split(".", 1)[0] + "."


def discarded_components(branches: list[dict], minimum_mm: float) -> set[str]:
    """Sum the disjoint edges of each detached tree and keep exact threshold ties."""
    lengths = defaultdict(list)
    for branch in branches:
        if branch["order"] == 0:
            edges = np.diff(np.asarray(branch["path"]), axis=0)
            lengths[component_key(branch)].append(math.fsum(np.linalg.norm(edges, axis=1)))
    return {key for key, parts in lengths.items() if math.fsum(parts) < minimum_mm}


def apply_quality_checks(result: dict, points: np.ndarray, minimum_mm: float) -> dict:
    """Build a new report. All input points remain in the coverage denominator."""
    removed = discarded_components(result["branches"], minimum_mm)
    kept = [b for b in result["branches"] if component_key(b) not in removed]
    components = [c for c in result["components"] if c["component"] not in removed]
    removed_voxels = sum(
        c["voxel_count"] for c in result["components"] if c["component"] in removed
    )
    meta = result["meta"].copy()
    meta["fragments_traced"] -= len(removed)
    meta["detached_voxels_in_untraced_components"] += removed_voxels
    distances = bins(points, [np.asarray(b["path"]) for b in kept])
    coverage = [
        {"radius_mm": radius, "within": int(np.count_nonzero(distances <= i)), "total": len(points)}
        for i, radius in enumerate(RADII)
    ]
    return {
        "schema_version": "5.0",
        "meta": meta,
        "branches": kept,
        "components": components,
        "postprocess": {
            "removed_component_ids": sorted(removed),
            "removed_path_ids": [
                b["id"] for b in result["branches"] if component_key(b) in removed
            ],
            "removed_mask_component_voxels": removed_voxels,
            "coverage": coverage,
        },
    }
