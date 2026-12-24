"""Automatic taproot endpoint detection on a binary voxel mask.

This detector starts from the biological prior that the crown is at the
top of the root system: the minimum-y skeleton voxel, or the small cluster
around it. From that crown cluster it enumerates graph paths to terminal
roots and scores each candidate by how trunk-like it is.

The implementation intentionally mirrors the rest of ``rootweave``:
phase 4 tracks roots by repeatedly following local structure, while this
module does the same thing on a pruned skeleton graph.  Candidate main-root
paths are the graph traces from the crown to each terminal endpoint. At
branchpoints, the chosen continuation is compared with all other outgoing
branches by thickness, gravity/downward alignment, tangent continuity, and
short lookahead mass. Lateral-branch count is kept as supporting evidence,
but a secondary root with many tertiaries should no longer beat a thicker,
more vertical taproot continuation. After the top surface endpoint is found,
it is snapped back toward the local crown cross-section center so the phase-1
taproot path starts from the middle of the 3D top chunk rather than from an
arbitrary surface voxel.
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.ndimage import (
    convolve,
    distance_transform_edt,
)
from scipy.ndimage import (
    label as cc_label,
)
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

Voxel = Tuple[int, int, int]

DEFAULT_SCORE_WEIGHTS = {
    "trunk_dominance": 2.5,
    "thickness": 2.0,
    "gravity_alignment": 1.8,
    "y_span": 1.2,
    "path_length": 1.0,
    "pca_alignment": 1.0,
    "centrality": 0.8,
    "lateral_support": 0.6,
    "early_lateral_drift": 1.5,
    "curvature_penalty": 1.0,
    "thicker_offpath_branch_penalty": 3.0,
}


@dataclass
class AutoEndpointResult:
    """Crown and tip voxel coordinates plus diagnostic info.

    ``crown_xyz`` / ``tip_xyz`` are the endpoints returned to the pipeline.
    When ``extend_to_surface=True`` these are mask-surface voxels reached by
    walking outward along y from the selected skeleton endpoints. The crown
    may then be snapped to the local top-chunk center; the pre-snap surface
    coordinate and raw skeleton endpoints are preserved for diagnostics.
    """

    crown_xyz: np.ndarray
    tip_xyz: np.ndarray
    score: float
    path_voxels: int
    path_geodesic_len: float
    y_span: float
    n_endpoints: int
    n_ranked_candidates: int
    skeleton_voxels: int
    crown_skel_xyz: Optional[np.ndarray] = None
    tip_skel_xyz: Optional[np.ndarray] = None
    crown_surface_xyz: Optional[np.ndarray] = None
    crown_extension_voxels: int = 0
    tip_extension_voxels: int = 0
    crown_snap_shift: float = 0.0
    crown_snap_search_radius: float = 0.0
    crown_snap_points: int = 0
    crown_snap_success: bool = False
    top_cluster_voxels: int = 0
    lateral_connection_count: int = 0
    lateral_branchpoint_count: int = 0
    lateral_terminal_count: int = 0
    lateral_total_geodesic_len: float = 0.0
    thin_lateral_support_score: float = 0.0
    trunk_dominance_score: float = 0.0
    thicker_offpath_penalty: float = 0.0
    branch_switch_penalty: float = 0.0
    trajectory_memory_score: float = 0.0
    downwardness: float = 0.0
    initial_downwardness: float = 0.0
    ranked_candidates: List[Dict] = field(default_factory=list)


def detect_taproot_endpoints(
    mask: np.ndarray,
    spur_prune_len: int = 3,
    min_shared_prefix: float = 8.0,
    extend_to_surface: bool = True,
    surface_max_steps: int = 60,
    surface_max_xz_gap: float = 3.0,
    snap_crown_to_center: bool = True,
    crown_snap_search_k: float = 3.0,
    crown_snap_max_radius: float = 18.0,
    gravity_decay: float = 3.0,
    late_gravity_floor: float = 0.25,
    trajectory_window: int = 18,
    score_weights: Optional[Dict[str, float]] = None,
) -> AutoEndpointResult:
    """Return the crown and tip voxel coordinates of the best taproot path.

    Parameters
    ----------
    mask : (X, Y, Z) bool array
        Binary root mask.  The y axis is assumed to grow from top to bottom.
    spur_prune_len : int
        Number of skeleton spur-pruning iterations.
    min_shared_prefix : float
        Kept for API compatibility with the earlier detector.  It is used
        both for shared-prefix diagnostics and as the minimum useful lateral
        length scale when counting attached off-path components.
    extend_to_surface : bool
        If True, extend the selected skeleton endpoints along y to the
        observed mask surface before returning them.
    surface_max_steps : int
        Maximum y-slice extension steps in either direction.
    surface_max_xz_gap : float
        Maximum single-step xz drift allowed during surface extension.
    snap_crown_to_center : bool
        If True, recenter the top/crown endpoint on the local taproot chunk
        after surface extension.  This uses the selected taproot direction
        and a Phase-4-style cross-sectional centroid snap.
    crown_snap_search_k : float
        Local snap search radius multiplier relative to the skeleton
        distance-transform radius at the crown.
    crown_snap_max_radius : float
        Upper bound, in voxels, for the crown snap search radius.
    gravity_decay : float
        Exponential decay rate for the gravity cue along a candidate path.
        Larger values make the detector trust learned trajectory sooner.
    late_gravity_floor : float
        Minimum relative gravity weight after the path is established.
    trajectory_window : int
        Number of previously tracked voxels used to estimate the learned
        local trajectory direction with PCA/tangent continuity.
    score_weights : dict, optional
        Top-level candidate score weights. Missing keys fall back to
        ``DEFAULT_SCORE_WEIGHTS``.
    """
    mask = np.asarray(mask).astype(bool)
    if mask.ndim != 3:
        raise ValueError(f"Expected a 3D mask, got shape {mask.shape}")
    if not mask.any():
        raise ValueError("Cannot detect endpoints from an empty mask")

    main_mask, _ = _largest_component(mask)
    dt = distance_transform_edt(main_mask).astype(np.float32)

    skel_raw = skeletonize(main_mask).astype(bool)
    skel = _prune_short_spurs(skel_raw, spur_prune_len)
    if not skel.any():
        # Over-pruning can erase tiny roots. Fall back to the raw skeleton
        # rather than forcing the whole endpoint picker to fail.
        skel = skel_raw
    if not skel.any():
        raise RuntimeError("Skeletonization produced no voxels")

    neighbors, degree = _build_graph(skel)
    crown, top_cluster = _choose_top_cluster_crown(skel, dt, neighbors)
    if crown is None:
        raise RuntimeError("No crown voxel found in skeleton")

    endpoints = [v for v, deg in degree.items() if deg <= 1 and v not in top_cluster and v != crown]
    if not endpoints:
        endpoints = [v for v in degree if v != crown]

    dist, prev = _dijkstra(crown, neighbors)
    centerline = _make_centerline(main_mask)

    ranked, best_path = _score_candidate_paths(
        crown=crown,
        endpoints=endpoints,
        prev=prev,
        dist=dist,
        dt=dt,
        degree=degree,
        neighbors=neighbors,
        centerline=centerline,
        min_shared_prefix=min_shared_prefix,
        gravity_decay=gravity_decay,
        late_gravity_floor=late_gravity_floor,
        trajectory_window=trajectory_window,
        score_weights=_resolve_score_weights(score_weights),
    )
    if not best_path:
        best_path = _fallback_longest_downward_path(crown, dist, prev)
        if not best_path:
            raise RuntimeError("No valid crown-to-endpoint paths found")
        ranked = [_fallback_candidate_summary(best_path, dist)]

    best = next((r for r in ranked if r.get("selected_as_taproot")), ranked[0])
    tip = tuple(int(v) for v in best["endpoint_xyz"])

    crown_skel = np.asarray(crown, dtype=np.int64)
    tip_skel = np.asarray(tip, dtype=np.int64)

    if extend_to_surface:
        crown_ext = _extend_along_y_to_surface(
            main_mask,
            crown_skel,
            direction=-1,
            max_steps=surface_max_steps,
            max_xz_gap=surface_max_xz_gap,
        )
        tip_ext = _extend_along_y_to_surface(
            main_mask,
            tip_skel,
            direction=+1,
            max_steps=surface_max_steps,
            max_xz_gap=surface_max_xz_gap,
        )
    else:
        crown_ext = crown_skel
        tip_ext = tip_skel

    crown_surface = np.asarray(crown_ext, dtype=np.float64)
    crown_snap_info = {
        "shift": 0.0,
        "search_radius": 0.0,
        "points": 0,
        "success": False,
    }
    if snap_crown_to_center:
        crown_ext, crown_snap_info = _snap_crown_to_top_chunk_center(
            mask=main_mask,
            surface_voxel=crown_surface,
            crown_skel=crown_skel,
            taproot_path=best_path,
            dt=dt,
            search_k=crown_snap_search_k,
            max_radius=crown_snap_max_radius,
        )

    return AutoEndpointResult(
        crown_xyz=crown_ext,
        tip_xyz=tip_ext,
        score=float(best["score"]),
        path_voxels=int(best["path_voxels"]),
        path_geodesic_len=float(best["path_geodesic_len"]),
        y_span=float(best["y_span"]),
        n_endpoints=int(len(endpoints)),
        n_ranked_candidates=int(len(ranked)),
        skeleton_voxels=int(skel.sum()),
        crown_skel_xyz=crown_skel,
        tip_skel_xyz=tip_skel,
        crown_surface_xyz=crown_surface,
        crown_extension_voxels=int(abs(crown_skel[1] - crown_surface[1])),
        tip_extension_voxels=int(abs(tip_skel[1] - tip_ext[1])),
        crown_snap_shift=float(crown_snap_info["shift"]),
        crown_snap_search_radius=float(crown_snap_info["search_radius"]),
        crown_snap_points=int(crown_snap_info["points"]),
        crown_snap_success=bool(crown_snap_info["success"]),
        top_cluster_voxels=int(len(top_cluster)),
        lateral_connection_count=int(best.get("lateral_connection_count", 0)),
        lateral_branchpoint_count=int(best.get("lateral_branchpoint_count", 0)),
        lateral_terminal_count=int(best.get("lateral_terminal_count", 0)),
        lateral_total_geodesic_len=float(best.get("lateral_total_geodesic_len", 0.0)),
        thin_lateral_support_score=float(best.get("thin_lateral_support_score", 0.0)),
        trunk_dominance_score=float(best.get("trunk_dominance_score", 0.0)),
        thicker_offpath_penalty=float(best.get("thicker_offpath_penalty", 0.0)),
        branch_switch_penalty=float(best.get("branch_switch_penalty", 0.0)),
        trajectory_memory_score=float(best.get("trajectory_memory_score", 0.0)),
        downwardness=float(best.get("downwardness", 0.0)),
        initial_downwardness=float(best.get("initial_downwardness", 0.0)),
        ranked_candidates=ranked,
    )


# ---------------------------------------------------------------------------
# Skeleton graph construction
# ---------------------------------------------------------------------------


def _largest_component(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    structure = np.ones((3, 3, 3), dtype=np.int8)
    labels, n_labels = cc_label(mask, structure=structure)
    if n_labels == 0:
        return mask.astype(bool), 0
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes)), int(n_labels)


def _prune_short_spurs(skel: np.ndarray, n_iter: int) -> np.ndarray:
    if n_iter <= 0:
        return skel.astype(bool)
    out = skel.astype(bool).copy()
    kernel = np.ones((3, 3, 3), dtype=np.int32)
    kernel[1, 1, 1] = 0
    for _ in range(n_iter):
        n_nb = convolve(out.astype(np.int32), kernel, mode="constant", cval=0)
        endpoints = out & (n_nb == 1)
        if not endpoints.any():
            break
        out &= ~endpoints
    return out


def _build_graph(
    skel: np.ndarray,
) -> Tuple[Dict[Voxel, List[Tuple[Voxel, float]]], Dict[Voxel, int]]:
    coords = [tuple(int(v) for v in c) for c in np.argwhere(skel)]
    coord_set = set(coords)
    offsets = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]

    neighbors: Dict[Voxel, List[Tuple[Voxel, float]]] = {}
    degree: Dict[Voxel, int] = {}
    for c in coords:
        nb = []
        for dx, dy, dz in offsets:
            nt = (c[0] + dx, c[1] + dy, c[2] + dz)
            if nt in coord_set:
                nb.append((nt, float(math.sqrt(dx * dx + dy * dy + dz * dz))))
        neighbors[c] = nb
        degree[c] = len(nb)
    return neighbors, degree


def _choose_top_cluster_crown(
    skel: np.ndarray,
    dt: np.ndarray,
    neighbors: Dict[Voxel, List[Tuple[Voxel, float]]],
) -> Tuple[Optional[Voxel], Set[Voxel]]:
    """Choose the crown from the connected skeleton cluster near min y."""
    coords = np.argwhere(skel)
    if len(coords) == 0:
        return None, set()

    min_y = int(coords[:, 1].min())
    skel_radii = dt[coords[:, 0], coords[:, 1], coords[:, 2]]
    radius_hint = float(np.percentile(skel_radii, 75)) if len(skel_radii) else 1.0
    top_band_depth = int(np.clip(math.ceil(radius_hint * 1.5), 2, 12))

    band_nodes = {tuple(int(v) for v in c) for c in coords if int(c[1]) <= min_y + top_band_depth}
    min_y_nodes = {v for v in band_nodes if v[1] == min_y}
    if not band_nodes:
        return None, set()

    components: List[Set[Voxel]] = []
    unseen = set(band_nodes)
    while unseen:
        seed = unseen.pop()
        comp = {seed}
        queue = deque([seed])
        while queue:
            cur = queue.popleft()
            for nb, _ in neighbors.get(cur, []):
                if nb not in unseen:
                    continue
                unseen.remove(nb)
                comp.add(nb)
                queue.append(nb)
        components.append(comp)

    def component_score(comp: Set[Voxel]) -> Tuple[int, int, float, int]:
        n_min_y = sum(1 for v in comp if v in min_y_nodes)
        radius_sum = sum(float(dt[v]) for v in comp)
        return (1 if n_min_y else 0, n_min_y, radius_sum, len(comp))

    selected = max(components, key=component_score)
    selected_min_y = min(v[1] for v in selected)
    crown_candidates = [v for v in selected if v[1] == selected_min_y]

    arr = np.asarray(list(selected), dtype=np.float32)
    centroid_xz = arr[:, [0, 2]].mean(axis=0)

    def crown_score(v: Voxel) -> Tuple[float, float]:
        xz = np.asarray([v[0], v[2]], dtype=np.float32)
        xz_dist = float(np.linalg.norm(xz - centroid_xz))
        return (float(dt[v]), -xz_dist)

    crown = max(crown_candidates, key=crown_score)
    return crown, selected


def _dijkstra(
    start: Voxel,
    neighbors: Dict[Voxel, List[Tuple[Voxel, float]]],
    allowed: Optional[Set[Voxel]] = None,
) -> Tuple[Dict[Voxel, float], Dict[Voxel, Optional[Voxel]]]:
    dist: Dict[Voxel, float] = {start: 0.0}
    prev: Dict[Voxel, Optional[Voxel]] = {start: None}
    heap = [(0.0, start)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v, length in neighbors.get(u, []):
            if allowed is not None and v not in allowed:
                continue
            nd = d + length
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))
    return dist, prev


def _trace_path(
    start: Voxel,
    end: Voxel,
    prev: Dict[Voxel, Optional[Voxel]],
) -> List[Voxel]:
    out = [end]
    cur: Optional[Voxel] = end
    while cur != start:
        cur = prev.get(cur)
        if cur is None:
            return []
        out.append(cur)
    out.reverse()
    return out


# ---------------------------------------------------------------------------
# Candidate scoring
# ---------------------------------------------------------------------------


def _score_candidate_paths(
    crown: Voxel,
    endpoints: Sequence[Voxel],
    prev: Dict[Voxel, Optional[Voxel]],
    dist: Dict[Voxel, float],
    dt: np.ndarray,
    degree: Dict[Voxel, int],
    neighbors: Dict[Voxel, List[Tuple[Voxel, float]]],
    centerline: Dict[int, Tuple[float, float, float, float]],
    min_shared_prefix: float,
    gravity_decay: float,
    late_gravity_floor: float,
    trajectory_window: int,
    score_weights: Dict[str, float],
) -> Tuple[List[Dict], List[Voxel]]:
    """Score crown-to-endpoint paths by trunk-likelihood.

    The important term is ``trunk_dominance_score``: at each branchpoint, the
    candidate's chosen continuation is compared with every other outgoing
    branch using local thickness, downward lookahead, tangent continuity, and
    short-range component mass. This prevents a heavily branched secondary
    from winning just because it carries many tertiaries.
    """
    endpoint_paths: List[Tuple[Voxel, List[Voxel], np.ndarray]] = []
    for ep in endpoints:
        if ep not in dist:
            continue
        path = _trace_path(crown, ep, prev)
        if len(path) >= 2:
            endpoint_paths.append((ep, path, _path_geodesic_prefix_lengths(path)))

    downward = [item for item in endpoint_paths if max(v[1] for v in item[1]) > crown[1]]
    if downward:
        endpoint_paths = downward

    raw: List[Dict] = []
    min_lateral_len = max(2.0, float(min_shared_prefix) * 0.5)
    for ep, path, prefix_lengths in endpoint_paths:
        path_arr = np.asarray(path, dtype=np.int64)
        radii = dt[path_arr[:, 0], path_arr[:, 1], path_arr[:, 2]]
        path_len = float(prefix_lengths[-1]) if len(prefix_lengths) else 0.0

        shared_prefixes: List[float] = []
        supported_endpoints = 0
        for _other_ep, other_path, _ in endpoint_paths:
            shared = _common_prefix_length(path, other_path, prefix_lengths)
            shared_prefixes.append(shared)
            if shared >= min_shared_prefix:
                supported_endpoints += 1

        lateral = _lateral_connection_metrics(
            path=path,
            neighbors=neighbors,
            degree=degree,
            dt=dt,
            min_lateral_geodesic_len=min_lateral_len,
        )
        trunk = _trunk_dominance_metrics(
            path=path,
            neighbors=neighbors,
            dt=dt,
            gravity_decay=gravity_decay,
            late_gravity_floor=late_gravity_floor,
            trajectory_window=trajectory_window,
        )
        path_set = set(path)
        branchpoints = sum(
            1 for v in path if any(nb not in path_set for nb, _ in neighbors.get(v, []))
        )
        y_span = max(0.0, float(max(v[1] for v in path) - crown[1]))

        raw.append(
            {
                "endpoint_xyz": list(ep),
                "path_voxels": int(len(path)),
                "path_geodesic_len": path_len,
                "y_span": y_span,
                "endpoint_support_count": int(supported_endpoints),
                "mean_shared_prefix": float(np.mean(shared_prefixes)) if shared_prefixes else 0.0,
                "branchpoint_count": int(branchpoints),
                "mean_radius": float(np.mean(radii)),
                "p75_radius": float(np.percentile(radii, 75)),
                "p90_radius": float(np.percentile(radii, 90)),
                "min_radius_after_crown": _min_radius_after_prefix(radii),
                "radius_stability": _radius_stability_score(radii),
                "centeredness": _centeredness_score(path, centerline),
                "terminal_centeredness": _terminal_centeredness_score(path, centerline),
                "curvature_penalty": _curvature_penalty(path),
                "early_lateral_drift": _early_lateral_drift(path),
                "downwardness": _downwardness_score(path),
                "initial_downwardness": _initial_downwardness_score(path),
                "trajectory_memory_score": _trajectory_memory_score(
                    path,
                    window=trajectory_window,
                    gravity_decay=gravity_decay,
                    late_gravity_floor=late_gravity_floor,
                ),
                "pca_linearity": _pca_linearity_score(path),
                **lateral,
                **trunk,
                "_path": path,
            }
        )

    if not raw:
        return [], []

    metrics = {
        "endpoint_support_count": np.asarray(
            [r["endpoint_support_count"] for r in raw], dtype=np.float32
        ),
        "mean_shared_prefix": np.asarray([r["mean_shared_prefix"] for r in raw], dtype=np.float32),
        "branchpoint_count": np.asarray([r["branchpoint_count"] for r in raw], dtype=np.float32),
        "p75_radius": np.asarray([r["p75_radius"] for r in raw], dtype=np.float32),
        "p90_radius": np.asarray([r["p90_radius"] for r in raw], dtype=np.float32),
        "min_radius_after_crown": np.asarray(
            [r["min_radius_after_crown"] for r in raw], dtype=np.float32
        ),
        "centeredness": np.asarray([r["centeredness"] for r in raw], dtype=np.float32),
        "terminal_centeredness": np.asarray(
            [r["terminal_centeredness"] for r in raw], dtype=np.float32
        ),
        "y_span": np.asarray([r["y_span"] for r in raw], dtype=np.float32),
        "path_geodesic_len": np.asarray([r["path_geodesic_len"] for r in raw], dtype=np.float32),
        "curvature_penalty": np.asarray([r["curvature_penalty"] for r in raw], dtype=np.float32),
        "early_lateral_drift": np.asarray(
            [r["early_lateral_drift"] for r in raw], dtype=np.float32
        ),
        "downwardness": np.asarray([r["downwardness"] for r in raw], dtype=np.float32),
        "trajectory_memory_score": np.asarray(
            [r["trajectory_memory_score"] for r in raw], dtype=np.float32
        ),
        "thin_lateral_support_score": np.asarray(
            [r["thin_lateral_support_score"] for r in raw], dtype=np.float32
        ),
    }

    norm = {
        "endpoint_support": _minmax_norm(metrics["endpoint_support_count"], True),
        "shared_prefix": _minmax_norm(metrics["mean_shared_prefix"], True),
        "branchpoints": _minmax_norm(metrics["branchpoint_count"], True),
        "p75_radius": _minmax_norm(metrics["p75_radius"], True),
        "radius": _minmax_norm(metrics["p90_radius"], True),
        "min_radius": _minmax_norm(metrics["min_radius_after_crown"], True),
        "centeredness": _minmax_norm(metrics["centeredness"], True),
        "terminal_centeredness": _minmax_norm(metrics["terminal_centeredness"], True),
        "y_span": _minmax_norm(metrics["y_span"], True),
        "length": _minmax_norm(metrics["path_geodesic_len"], True),
        "smoothness": _minmax_norm(metrics["curvature_penalty"], False),
        "low_early_drift": _minmax_norm(metrics["early_lateral_drift"], False),
        "early_lateral_drift": _minmax_norm(metrics["early_lateral_drift"], True),
        "curvature_penalty": _minmax_norm(metrics["curvature_penalty"], True),
        "downwardness": _minmax_norm(metrics["downwardness"], True),
        "trajectory_memory": _minmax_norm(metrics["trajectory_memory_score"], True),
        "thin_lateral_support": _minmax_norm(metrics["thin_lateral_support_score"], True),
    }

    best_idx = 0
    best_score = -float("inf")
    for i, r in enumerate(raw):
        thin_lateral_support = float(norm["thin_lateral_support"][i])
        branchpoints = float(r["branchpoint_count"])
        trunk_dominance = float(r["trunk_dominance_score"])
        thickness = float(norm["radius"][i])
        gravity_alignment = float(
            0.65 * float(r["initial_downwardness"]) + 0.35 * float(norm["downwardness"][i])
        )
        pca_alignment = float(r["trajectory_memory_score"])
        centrality = float(norm["centeredness"][i])
        lateral_support = thin_lateral_support
        path_length = float(norm["length"][i])
        early_lateral_drift = float(norm["early_lateral_drift"][i])
        curvature_penalty = float(norm["curvature_penalty"][i])
        thick_penalty = float(r["thicker_offpath_penalty"])
        switch_penalty = float(r["branch_switch_penalty"])
        score = (
            score_weights["trunk_dominance"] * trunk_dominance
            + score_weights["thickness"] * thickness
            + score_weights["gravity_alignment"] * gravity_alignment
            + score_weights["y_span"] * float(norm["y_span"][i])
            + score_weights["path_length"] * path_length
            + score_weights["pca_alignment"] * pca_alignment
            + score_weights["centrality"] * centrality
            + score_weights["lateral_support"] * lateral_support
            - score_weights["early_lateral_drift"] * early_lateral_drift
            - score_weights["curvature_penalty"] * curvature_penalty
            - score_weights["thicker_offpath_branch_penalty"] * thick_penalty
        )
        r["score"] = float(score)
        r["score_terms"] = {
            "trunk_dominance": trunk_dominance,
            "thickness": thickness,
            "gravity_alignment": gravity_alignment,
            "y_span": float(norm["y_span"][i]),
            "path_length": path_length,
            "pca_alignment": pca_alignment,
            "centrality": centrality,
            "lateral_support": lateral_support,
            "early_lateral_drift": early_lateral_drift,
            "curvature_penalty": curvature_penalty,
            "thicker_offpath_branch_penalty": thick_penalty,
            "branch_switch_penalty_diagnostic": switch_penalty,
            "branchpoint_count_raw": branchpoints,
            "weights": dict(score_weights),
        }
        if score > best_score:
            best_score = score
            best_idx = i

    for i, r in enumerate(raw):
        r["selected_as_taproot"] = bool(i == best_idx)
        r["score_delta_from_best"] = float(best_score - float(r["score"]))

    ranked = sorted(
        raw,
        key=lambda r: (
            r["score"],
            r["trunk_dominance_score"],
            r["p90_radius"],
            r["y_span"],
            r["path_geodesic_len"],
        ),
        reverse=True,
    )
    best_path = raw[best_idx]["_path"]
    for r in ranked:
        r.pop("_path", None)
    return ranked, best_path


def _lateral_connection_metrics(
    path: Sequence[Voxel],
    neighbors: Dict[Voxel, List[Tuple[Voxel, float]]],
    degree: Dict[Voxel, int],
    dt: np.ndarray,
    min_lateral_geodesic_len: float,
) -> Dict:
    """Count likely lateral components attached to a candidate path.

    A thick or strongly trunk-like off-path component is not counted as
    lateral support. That situation is exactly the failure mode where a
    secondary root with many tertiaries can masquerade as the taproot.
    """
    path_set = set(path)
    seen_off_path: Set[Voxel] = set()
    connections: List[Dict] = []
    support_total = 0.0
    supported_count = 0
    thick_offpath_count = 0

    for attach_idx, attach in enumerate(path):
        tangent = _path_tangent(path, attach_idx)
        attach_radius = float(dt[attach])
        for stem, edge_len in neighbors.get(attach, []):
            if stem in path_set or stem in seen_off_path:
                continue
            comp, comp_dist = _collect_off_path_component(
                stem=stem,
                path_set=path_set,
                neighbors=neighbors,
            )
            seen_off_path.update(comp)
            if not comp:
                continue

            geodesic_len = float(edge_len + max(comp_dist.values(), default=0.0))
            terminal_count = sum(1 for v in comp if degree.get(v, 0) <= 1)
            branchpoint_count = sum(1 for v in comp if degree.get(v, 0) >= 3)
            comp_radii = np.asarray([dt[v] for v in comp], dtype=np.float32)
            comp_mean_radius = float(np.mean(comp_radii)) if len(comp_radii) else 0.0
            comp_p75_radius = float(np.percentile(comp_radii, 75)) if len(comp_radii) else 0.0
            branch_dir = _unit(
                np.asarray(stem, dtype=np.float32) - np.asarray(attach, dtype=np.float32)
            )
            lateral_angle = 1.0 - abs(float(np.dot(branch_dir, tangent)))
            downward = max(0.0, float(branch_dir[1]))
            thinness = float(np.clip(attach_radius / (comp_mean_radius + 1e-6), 0.0, 1.35))
            thinness = min(1.0, thinness)
            length_support = float(
                np.clip(geodesic_len / max(min_lateral_geodesic_len * 2.0, 1.0), 0.0, 1.0)
            )
            vertical_discount = max(0.35, 1.0 - 0.45 * downward)
            support = length_support * thinness * (0.35 + 0.65 * lateral_angle) * vertical_discount

            if geodesic_len < min_lateral_geodesic_len and len(comp) < 3:
                continue
            if comp_mean_radius > attach_radius * 1.15 and comp_p75_radius > attach_radius:
                thick_offpath_count += 1
            if support >= 0.25:
                supported_count += 1
                support_total += support

            connections.append(
                {
                    "attach_index": int(attach_idx),
                    "attach_xyz": list(attach),
                    "stem_xyz": list(stem),
                    "component_voxels": int(len(comp)),
                    "geodesic_len": geodesic_len,
                    "terminal_count": int(terminal_count),
                    "branchpoint_count": int(branchpoint_count),
                    "mean_radius": comp_mean_radius,
                    "p75_radius": comp_p75_radius,
                    "support": float(support),
                }
            )

    total_len = float(sum(c["geodesic_len"] for c in connections))
    return {
        "raw_lateral_connection_count": int(len(connections)),
        "lateral_connection_count": int(supported_count),
        "lateral_branchpoint_count": int(sum(c["branchpoint_count"] for c in connections)),
        "lateral_terminal_count": int(sum(c["terminal_count"] for c in connections)),
        "lateral_total_geodesic_len": total_len,
        "thin_lateral_support_score": float(support_total),
        "thick_offpath_component_count": int(thick_offpath_count),
        "lateral_connection_samples": connections[:20],
    }


def _collect_off_path_component(
    stem: Voxel,
    path_set: Set[Voxel],
    neighbors: Dict[Voxel, List[Tuple[Voxel, float]]],
) -> Tuple[Set[Voxel], Dict[Voxel, float]]:
    comp: Set[Voxel] = set()
    dist: Dict[Voxel, float] = {stem: 0.0}
    heap = [(0.0, stem)]
    while heap:
        d, cur = heapq.heappop(heap)
        if cur in comp:
            continue
        if cur in path_set:
            continue
        comp.add(cur)
        for nb, edge_len in neighbors.get(cur, []):
            if nb in path_set:
                continue
            nd = d + edge_len
            if nd < dist.get(nb, float("inf")):
                dist[nb] = nd
                heapq.heappush(heap, (nd, nb))
    return comp, {v: dist[v] for v in comp}


def _trunk_dominance_metrics(
    path: Sequence[Voxel],
    neighbors: Dict[Voxel, List[Tuple[Voxel, float]]],
    dt: np.ndarray,
    gravity_decay: float,
    late_gravity_floor: float,
    trajectory_window: int,
) -> Dict:
    """Evaluate whether a path follows the dominant branchpoint continuation."""
    if len(path) < 3:
        return {
            "trunk_dominance_score": 1.0,
            "thicker_offpath_penalty": 0.0,
            "branch_switch_penalty": 0.0,
            "branch_decision_count": 0,
            "branch_decision_samples": [],
        }

    path_set = set(path)
    dominance_vals: List[float] = []
    switch_penalties: List[float] = []
    thick_penalties: List[float] = []
    samples: List[Dict] = []

    for i in range(1, len(path) - 1):
        node = path[i]
        prev_node = path[i - 1]
        chosen = path[i + 1]
        outgoing = [nb for nb, _ in neighbors.get(node, []) if nb != prev_node]
        alternatives = [nb for nb in outgoing if nb != chosen and nb not in path_set]
        if not alternatives:
            continue

        progress = float(i / max(len(path) - 1, 1))
        incoming_dir = _incoming_tangent(path, i)
        learned_dir = _history_pca_tangent(path, i, window=trajectory_window)
        branch_features = [
            _branch_continuation_feature(
                origin=node,
                stem=chosen,
                neighbors=neighbors,
                dt=dt,
                incoming_dir=incoming_dir,
                learned_dir=learned_dir,
                progress=progress,
                gravity_decay=gravity_decay,
                late_gravity_floor=late_gravity_floor,
            )
        ]
        branch_features[0]["stem_xyz"] = list(chosen)
        branch_features[0]["is_chosen"] = True

        for alt in alternatives:
            feat = _branch_continuation_feature(
                origin=node,
                stem=alt,
                neighbors=neighbors,
                dt=dt,
                incoming_dir=incoming_dir,
                learned_dir=learned_dir,
                progress=progress,
                gravity_decay=gravity_decay,
                late_gravity_floor=late_gravity_floor,
            )
            feat["stem_xyz"] = list(alt)
            feat["is_chosen"] = False
            branch_features.append(feat)

        chosen_feat = branch_features[0]
        best_feat = max(branch_features, key=lambda f: f["continuation_score"])
        best_score = float(best_feat["continuation_score"])
        chosen_score = float(chosen_feat["continuation_score"])
        dominance = chosen_score / (best_score + 1e-6)
        dominance_vals.append(float(np.clip(dominance, 0.0, 1.0)))
        switch_penalties.append(
            float(np.clip((best_score - chosen_score) / (best_score + 1e-6), 0.0, 2.0))
        )

        chosen_radius = max(float(chosen_feat["p75_radius"]), 1e-6)
        alt_radius = max(float(f["p75_radius"]) for f in branch_features[1:])
        thick_penalties.append(
            float(np.clip((alt_radius - 1.10 * chosen_radius) / chosen_radius, 0.0, 2.0))
        )

        if len(samples) < 20:
            samples.append(
                {
                    "node_index": int(i),
                    "node_xyz": list(node),
                    "chosen_score": chosen_score,
                    "best_score": best_score,
                    "chosen_stem_xyz": list(chosen),
                    "best_stem_xyz": list(best_feat["stem_xyz"]),
                    "chosen_p75_radius": float(chosen_feat["p75_radius"]),
                    "best_p75_radius": float(best_feat["p75_radius"]),
                    "progress": progress,
                    "gravity_weight": float(chosen_feat["gravity_weight"]),
                    "memory_weight": float(chosen_feat["memory_weight"]),
                    "chosen_history_alignment": float(chosen_feat["history_alignment"]),
                    "dominance": float(np.clip(dominance, 0.0, 1.0)),
                }
            )

    if not dominance_vals:
        return {
            "trunk_dominance_score": 1.0,
            "thicker_offpath_penalty": 0.0,
            "branch_switch_penalty": 0.0,
            "branch_decision_count": 0,
            "branch_decision_samples": [],
        }

    return {
        # A single early wrong turn into a secondary should not be diluted
        # by many later correct decisions along that secondary.
        "trunk_dominance_score": float(min(dominance_vals)),
        "thicker_offpath_penalty": float(max(thick_penalties)),
        "branch_switch_penalty": float(max(switch_penalties)),
        "branch_decision_count": int(len(dominance_vals)),
        "branch_decision_samples": samples,
    }


def _branch_continuation_feature(
    origin: Voxel,
    stem: Voxel,
    neighbors: Dict[Voxel, List[Tuple[Voxel, float]]],
    dt: np.ndarray,
    incoming_dir: np.ndarray,
    learned_dir: np.ndarray,
    progress: float,
    gravity_decay: float,
    late_gravity_floor: float,
    lookahead_geodesic: float = 36.0,
    max_nodes: int = 220,
) -> Dict:
    comp, comp_dist = _collect_bounded_component(
        stem=stem,
        blocked={origin},
        neighbors=neighbors,
        cutoff=lookahead_geodesic,
        max_nodes=max_nodes,
    )
    if not comp:
        comp = {stem}
        comp_dist = {stem: 0.0}

    pts = np.asarray(list(comp), dtype=np.float32)
    radii = np.asarray([dt[v] for v in comp], dtype=np.float32)
    origin_radius = max(float(dt[origin]), 1e-6)
    mean_radius = float(np.mean(radii)) if len(radii) else 0.0
    p75_radius = float(np.percentile(radii, 75)) if len(radii) else 0.0
    radius_ratio = p75_radius / origin_radius

    origin_arr = np.asarray(origin, dtype=np.float32)
    stem_dir = _unit(np.asarray(stem, dtype=np.float32) - origin_arr)
    max_dist = max(float(v) for v in comp_dist.values()) if comp_dist else 0.0
    max_y_gain = max(0.0, float(np.max(pts[:, 1]) - origin_arr[1]))
    lookahead_downward = float(np.clip(max_y_gain / max(max_dist, 1.0), 0.0, 1.0))
    step_downward = max(0.0, float(stem_dir[1]))
    tangent_alignment = max(0.0, float(np.dot(stem_dir, incoming_dir)))
    history_alignment = max(0.0, float(np.dot(stem_dir, learned_dir)))
    mass_score = float(np.log1p(len(comp)) / np.log1p(max_nodes))
    linearity = _pca_linearity_score(list(comp))
    gravity_weight = _adaptive_gravity_weight(
        progress,
        decay=gravity_decay,
        floor=late_gravity_floor,
    )
    memory_weight = 0.85 + (1.0 - gravity_weight)

    continuation_score = (
        1.75 * radius_ratio
        + gravity_weight * (1.25 * lookahead_downward + 0.75 * step_downward)
        + memory_weight * (0.95 * tangent_alignment + 0.85 * history_alignment + 0.20 * linearity)
        + 0.35 * mass_score
    )
    return {
        "continuation_score": float(continuation_score),
        "mean_radius": mean_radius,
        "p75_radius": p75_radius,
        "radius_ratio": float(radius_ratio),
        "lookahead_downward": lookahead_downward,
        "step_downward": step_downward,
        "tangent_alignment": tangent_alignment,
        "history_alignment": history_alignment,
        "gravity_weight": float(gravity_weight),
        "memory_weight": float(memory_weight),
        "linearity": float(linearity),
        "mass_score": mass_score,
        "component_voxels": int(len(comp)),
        "lookahead_geodesic_len": float(max_dist),
    }


def _collect_bounded_component(
    stem: Voxel,
    blocked: Set[Voxel],
    neighbors: Dict[Voxel, List[Tuple[Voxel, float]]],
    cutoff: float,
    max_nodes: int,
) -> Tuple[Set[Voxel], Dict[Voxel, float]]:
    comp: Set[Voxel] = set()
    dist: Dict[Voxel, float] = {stem: 0.0}
    heap = [(0.0, stem)]
    while heap and len(comp) < max_nodes:
        d, cur = heapq.heappop(heap)
        if d > cutoff:
            continue
        if cur in comp or cur in blocked:
            continue
        comp.add(cur)
        for nb, edge_len in neighbors.get(cur, []):
            if nb in blocked:
                continue
            nd = d + edge_len
            if nd <= cutoff and nd < dist.get(nb, float("inf")):
                dist[nb] = nd
                heapq.heappush(heap, (nd, nb))
    return comp, {v: dist[v] for v in comp}


def _fallback_longest_downward_path(
    crown: Voxel,
    dist: Dict[Voxel, float],
    prev: Dict[Voxel, Optional[Voxel]],
) -> List[Voxel]:
    candidates = [v for v in dist if v != crown]
    if not candidates:
        return []
    endpoint = max(candidates, key=lambda v: (v[1] - crown[1], dist[v]))
    return _trace_path(crown, endpoint, prev)


def _fallback_candidate_summary(path: Sequence[Voxel], dist: Dict[Voxel, float]) -> Dict:
    endpoint = path[-1]
    start = path[0]
    path_len = float(dist.get(endpoint, len(path) - 1))
    return {
        "endpoint_xyz": list(endpoint),
        "path_voxels": int(len(path)),
        "path_geodesic_len": path_len,
        "y_span": float(max(v[1] for v in path) - start[1]),
        "score": 0.0,
        "selected_as_taproot": True,
        "lateral_connection_count": 0,
        "lateral_branchpoint_count": 0,
        "lateral_terminal_count": 0,
        "lateral_total_geodesic_len": 0.0,
        "thin_lateral_support_score": 0.0,
        "trunk_dominance_score": 1.0,
        "thicker_offpath_penalty": 0.0,
        "branch_switch_penalty": 0.0,
    }


# ---------------------------------------------------------------------------
# Path geometry helpers
# ---------------------------------------------------------------------------


def _path_geodesic_prefix_lengths(path: Sequence[Voxel]) -> np.ndarray:
    if not path:
        return np.zeros((0,), dtype=np.float32)
    lengths = np.zeros((len(path),), dtype=np.float32)
    for i in range(1, len(path)):
        a = np.asarray(path[i - 1], dtype=np.float32)
        b = np.asarray(path[i], dtype=np.float32)
        lengths[i] = lengths[i - 1] + float(np.linalg.norm(b - a))
    return lengths


def _common_prefix_length(
    a: Sequence[Voxel],
    b: Sequence[Voxel],
    a_prefix_lengths: np.ndarray,
) -> float:
    n = min(len(a), len(b))
    last = 0
    for i in range(n):
        if a[i] != b[i]:
            break
        last = i
    if len(a_prefix_lengths) == 0:
        return 0.0
    return float(a_prefix_lengths[last])


def _unit(vec: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(vec))
    if n < 1e-8:
        return np.zeros(3, dtype=np.float32)
    return np.asarray(vec, dtype=np.float32) / n


def _path_tangent(path: Sequence[Voxel], idx: int, window: int = 3) -> np.ndarray:
    if len(path) < 2:
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)
    lo = max(0, idx - window)
    hi = min(len(path) - 1, idx + window)
    if hi == lo:
        hi = min(len(path) - 1, lo + 1)
    return _unit(np.asarray(path[hi], dtype=np.float32) - np.asarray(path[lo], dtype=np.float32))


def _incoming_tangent(path: Sequence[Voxel], idx: int, window: int = 4) -> np.ndarray:
    if idx <= 0:
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)
    lo = max(0, idx - window)
    return _unit(np.asarray(path[idx], dtype=np.float32) - np.asarray(path[lo], dtype=np.float32))


def _history_pca_tangent(
    path: Sequence[Voxel],
    idx: int,
    window: int = 18,
) -> np.ndarray:
    """Estimate the direction learned from the already-tracked path prefix."""
    if idx <= 1 or len(path) < 3:
        return _incoming_tangent(path, idx)

    lo = max(0, idx - max(3, int(window)))
    arr = np.asarray(path[lo : idx + 1], dtype=np.float32)
    if len(arr) < 3:
        return _incoming_tangent(path, idx)

    centered = arr - arr.mean(axis=0, keepdims=True)
    try:
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return _incoming_tangent(path, idx)

    learned = _unit(vh[0])
    incoming = _incoming_tangent(path, idx)
    if float(np.dot(learned, incoming)) < 0.0:
        learned = -learned
    return learned


def _adaptive_gravity_weight(
    progress: float,
    decay: float,
    floor: float,
) -> float:
    """High near the crown, then decays so curved-root trajectory can lead."""
    p = float(np.clip(progress, 0.0, 1.0))
    d = max(float(decay), 0.0)
    f = float(np.clip(floor, 0.0, 1.0))
    return float(f + (1.0 - f) * math.exp(-d * p))


def _trajectory_memory_score(
    path: Sequence[Voxel],
    window: int,
    gravity_decay: float,
    late_gravity_floor: float,
) -> float:
    """Score how well each later step follows the path prefix's PCA tangent."""
    if len(path) < 4:
        return 1.0

    arr = np.asarray(path, dtype=np.float32)
    vals: List[float] = []
    weights: List[float] = []
    for i in range(2, len(arr) - 1):
        step = _unit(arr[i + 1] - arr[i])
        if float(np.linalg.norm(step)) < 1e-8:
            continue
        learned = _history_pca_tangent(path, i, window=window)
        alignment = max(0.0, float(np.dot(step, learned)))
        progress = float(i / max(len(arr) - 1, 1))
        gravity_w = _adaptive_gravity_weight(
            progress,
            decay=gravity_decay,
            floor=late_gravity_floor,
        )
        memory_w = 0.35 + (1.0 - gravity_w)
        vals.append(alignment)
        weights.append(memory_w)

    if not vals:
        return 1.0
    return float(np.average(np.asarray(vals), weights=np.asarray(weights)))


def _min_radius_after_prefix(radii: np.ndarray, prefix_fraction: float = 0.08) -> float:
    if len(radii) == 0:
        return 0.0
    start = min(len(radii) - 1, max(3, int(round(len(radii) * prefix_fraction))))
    return float(np.percentile(radii[start:], 10))


def _radius_stability_score(radii: np.ndarray) -> float:
    if len(radii) < 3:
        return 1.0
    mean = float(np.mean(radii))
    if mean < 1e-8:
        return 0.0
    cv = float(np.std(radii) / mean)
    return float(1.0 / (1.0 + cv))


def _initial_downwardness_score(path: Sequence[Voxel], n_prefix: int = 30) -> float:
    if len(path) < 2:
        return 0.0
    prefix = path[: min(len(path), n_prefix)]
    arr = np.asarray(prefix, dtype=np.float32)
    diffs = arr[1:] - arr[:-1]
    travel = float(np.sum(np.linalg.norm(diffs, axis=1)))
    if travel < 1e-6:
        return 0.0
    return float(np.clip((arr[-1, 1] - arr[0, 1]) / travel, 0.0, 1.0))


def _pca_linearity_score(path: Sequence[Voxel]) -> float:
    if len(path) < 3:
        return 1.0
    arr = np.asarray(path, dtype=np.float32)
    centered = arr - arr.mean(axis=0, keepdims=True)
    try:
        singular_values = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
    except np.linalg.LinAlgError:
        return 0.0
    power = singular_values * singular_values
    total = float(np.sum(power))
    if total < 1e-8:
        return 0.0
    return float(np.clip(power[0] / total, 0.0, 1.0))


def _make_centerline(mask: np.ndarray) -> Dict[int, Tuple[float, float, float, float]]:
    coords = np.argwhere(mask)
    out: Dict[int, Tuple[float, float, float, float]] = {}
    for y in np.unique(coords[:, 1]):
        yz = coords[coords[:, 1] == y]
        x = yz[:, 0].astype(np.float32)
        z = yz[:, 2].astype(np.float32)
        out[int(y)] = (
            float(x.mean()),
            float(z.mean()),
            float(max(x.std(), 1.0)),
            float(max(z.std(), 1.0)),
        )
    return out


def _centeredness_score(
    path: Sequence[Voxel],
    centerline: Dict[int, Tuple[float, float, float, float]],
) -> float:
    if not path:
        return 0.0
    vals = []
    for x, y, z in path:
        if y not in centerline:
            continue
        cx, cz, sx, sz = centerline[y]
        vals.append(math.sqrt(((x - cx) / sx) ** 2 + ((z - cz) / sz) ** 2))
    if not vals:
        return 0.0
    return float(1.0 / (1.0 + float(np.mean(vals))))


def _terminal_centeredness_score(
    path: Sequence[Voxel],
    centerline: Dict[int, Tuple[float, float, float, float]],
    tail_fraction: float = 0.35,
) -> float:
    if not path:
        return 0.0
    n_tail = max(8, int(round(len(path) * tail_fraction)))
    return _centeredness_score(path[-min(len(path), n_tail) :], centerline)


def _curvature_penalty(path: Sequence[Voxel]) -> float:
    if len(path) < 4:
        return 0.0
    turns = []
    arr = np.asarray(path, dtype=np.float32)
    for i in range(1, len(arr) - 1):
        a = arr[i] - arr[i - 1]
        b = arr[i + 1] - arr[i]
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-6 or nb < 1e-6:
            continue
        cosang = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
        turns.append(1.0 - cosang)
    return float(np.mean(turns)) if turns else 0.0


def _early_lateral_drift(path: Sequence[Voxel], n_prefix: int = 25) -> float:
    if len(path) < 2:
        return 0.0
    arr = np.asarray(path[: min(len(path), n_prefix)], dtype=np.float32)
    start = arr[0]
    rel = arr - start
    horizontal = np.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2)
    downward = np.maximum(rel[:, 1], 0.0)
    return float(np.max(horizontal / np.maximum(downward, 1.0)))


def _downwardness_score(path: Sequence[Voxel]) -> float:
    if len(path) < 2:
        return 0.0
    arr = np.asarray(path, dtype=np.float32)
    dy = np.diff(arr[:, 1])
    travel = float(np.sum(np.abs(dy)))
    if travel < 1e-6:
        return 0.0
    return float(np.clip((arr[-1, 1] - arr[0, 1]) / travel, 0.0, 1.0))


def _minmax_norm(values: np.ndarray, higher_is_better: bool = True) -> np.ndarray:
    values = values.astype(np.float32)
    lo = float(np.min(values))
    hi = float(np.max(values))
    if hi - lo < 1e-8:
        out = np.ones_like(values, dtype=np.float32)
    else:
        out = (values - lo) / (hi - lo)
    return out if higher_is_better else 1.0 - out


def _resolve_score_weights(score_weights: Optional[Dict[str, float]]) -> Dict[str, float]:
    out = dict(DEFAULT_SCORE_WEIGHTS)
    if score_weights:
        for key, value in score_weights.items():
            if key in out and value is not None:
                out[key] = float(value)
    return out


# ---------------------------------------------------------------------------
# Crown/top snapping
# ---------------------------------------------------------------------------


def _snap_crown_to_top_chunk_center(
    mask: np.ndarray,
    surface_voxel: np.ndarray,
    crown_skel: np.ndarray,
    taproot_path: Sequence[Voxel],
    dt: np.ndarray,
    search_k: float,
    max_radius: float,
) -> Tuple[np.ndarray, Dict]:
    """Recenter the top endpoint on the local taproot cross-section.

    ``_extend_along_y_to_surface`` deliberately reaches the top surface,
    but it has to return an actual mask voxel. On a thick top cap, that can
    leave the endpoint on one edge of the crown. This mirrors Phase 4's
    seed snap: estimate the local taproot direction, collect the nearest
    connected top chunk, slice perpendicular to that direction, cluster the
    slice, and move to the slice centroid.
    """
    surface = np.asarray(surface_voxel, dtype=np.float64)
    shape = np.asarray(mask.shape, dtype=np.float64)
    if surface.shape != (3,) or not np.all(np.isfinite(surface)):
        return np.asarray(surface_voxel, dtype=np.float64), _snap_info(False)

    cs = tuple(int(v) for v in np.asarray(crown_skel, dtype=np.int64))
    if all(0 <= cs[i] < mask.shape[i] for i in range(3)):
        radius_hint = float(dt[cs])
    else:
        radius_hint = 1.0
    if not np.isfinite(radius_hint) or radius_hint <= 0:
        radius_hint = 1.0

    max_radius = max(4.0, float(max_radius))
    search_r = float(np.clip(radius_hint * max(float(search_k), 0.5), 4.0, max_radius))
    plane_half = float(np.clip(radius_hint * 0.75, 1.25, max(2.0, search_r * 0.45)))
    cluster_eps = float(np.clip(radius_hint * 0.85, 1.5, max(2.0, search_r * 0.55)))

    axis = _path_tangent(taproot_path, 0, window=max(3, int(round(search_r))))
    if float(np.linalg.norm(axis)) < 1e-8:
        axis = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if float(axis[1]) < 0.0:
        axis = -axis
    axis64 = _unit(axis).astype(np.float64)

    pos = surface.copy()
    total_points = 0
    success = False
    for iteration in range(2):
        local_r = search_r * (1.0 if iteration == 0 else 1.5)
        component_pts = _nearest_local_mask_component(mask, pos, local_r)
        centered, n_points = _cross_section_centroid_snap(
            center=pos,
            direction=axis64,
            component_pts=component_pts,
            plane_half_width=plane_half,
            cluster_eps=cluster_eps,
        )
        total_points = max(total_points, n_points)
        if centered is None:
            break
        pos = np.clip(centered, 0.0, shape - 1.0)
        success = True

    if not success:
        return surface, _snap_info(
            False,
            shift=0.0,
            search_radius=search_r,
            points=total_points,
        )

    return pos, _snap_info(
        True,
        shift=float(np.linalg.norm(pos - surface)),
        search_radius=search_r,
        points=total_points,
    )


def _snap_info(
    success: bool,
    shift: float = 0.0,
    search_radius: float = 0.0,
    points: int = 0,
) -> Dict:
    return {
        "success": bool(success),
        "shift": float(shift),
        "search_radius": float(search_radius),
        "points": int(points),
    }


def _nearest_local_mask_component(
    mask: np.ndarray,
    center: np.ndarray,
    radius: float,
) -> np.ndarray:
    """Return mask voxels from the connected component nearest ``center``."""
    center = np.asarray(center, dtype=np.float64)
    r = float(max(radius, 1.0))
    lo = np.floor(center - r).astype(int)
    hi = np.ceil(center + r).astype(int) + 1
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, np.asarray(mask.shape, dtype=int))
    if np.any(hi <= lo):
        return np.empty((0, 3), dtype=np.float64)

    local = mask[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
    coords_local = np.argwhere(local)
    if len(coords_local) == 0:
        return np.empty((0, 3), dtype=np.float64)

    coords_abs = coords_local + lo[None, :]
    dist2 = np.sum((coords_abs.astype(np.float64) - center[None, :]) ** 2, axis=1)
    keep = dist2 <= r * r
    if not np.any(keep):
        return np.empty((0, 3), dtype=np.float64)

    filtered = np.zeros_like(local, dtype=bool)
    kept_local = coords_local[keep]
    filtered[kept_local[:, 0], kept_local[:, 1], kept_local[:, 2]] = True
    labels, n_labels = cc_label(filtered, structure=np.ones((3, 3, 3), dtype=np.int8))
    if n_labels == 0:
        return np.empty((0, 3), dtype=np.float64)

    kept_abs = coords_abs[keep]
    kept_dist2 = dist2[keep]
    kept_labels = labels[kept_local[:, 0], kept_local[:, 1], kept_local[:, 2]]
    nearest_label = int(kept_labels[int(np.argmin(kept_dist2))])
    if nearest_label <= 0:
        return np.empty((0, 3), dtype=np.float64)
    return kept_abs[kept_labels == nearest_label].astype(np.float64)


def _cross_section_centroid_snap(
    center: np.ndarray,
    direction: np.ndarray,
    component_pts: np.ndarray,
    plane_half_width: float,
    cluster_eps: float,
) -> Tuple[Optional[np.ndarray], int]:
    if component_pts is None or len(component_pts) == 0:
        return None, 0

    d = _unit(np.asarray(direction, dtype=np.float32)).astype(np.float64)
    if float(np.linalg.norm(d)) < 1e-8:
        d = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    offsets = component_pts - center[None, :]
    along = offsets @ d
    plane_mask = np.abs(along) <= float(plane_half_width)
    plane_pts = component_pts[plane_mask]
    if len(plane_pts) < 2:
        order = np.argsort(np.abs(along))
        plane_pts = component_pts[order[: max(2, min(len(component_pts), 8))]]
    if len(plane_pts) == 0:
        return None, 0

    filtered = _nearest_projected_cluster(
        pts=plane_pts,
        center=center,
        direction=d,
        eps=cluster_eps,
    )
    if filtered is None or len(filtered) == 0:
        filtered = plane_pts

    offsets = filtered - center[None, :]
    along = offsets @ d
    perp_offsets = offsets - along[:, None] * d[None, :]
    return center + perp_offsets.mean(axis=0), int(len(filtered))


def _nearest_projected_cluster(
    pts: np.ndarray,
    center: np.ndarray,
    direction: np.ndarray,
    eps: float,
) -> Optional[np.ndarray]:
    """Phase-4-style nearest cluster in the plane perpendicular to direction."""
    if pts is None or len(pts) < 4:
        return pts

    u, v = _plane_basis(direction)
    offsets = pts - center[None, :]
    proj = np.column_stack([offsets @ u, offsets @ v])
    tree = cKDTree(proj)
    labels = np.full(len(pts), -1, dtype=np.int32)
    label_id = 0
    eps = float(max(eps, 1.0))

    for seed in range(len(pts)):
        if labels[seed] != -1:
            continue
        stack = [seed]
        labels[seed] = label_id
        while stack:
            cur = stack.pop()
            for nb in tree.query_ball_point(proj[cur], eps):
                nb = int(nb)
                if labels[nb] == -1:
                    labels[nb] = label_id
                    stack.append(nb)
        label_id += 1

    if label_id <= 1:
        return pts

    origin_dist = np.linalg.norm(proj, axis=1)
    best_label = min(
        range(label_id),
        key=lambda lab: (
            float(np.min(origin_dist[labels == lab])),
            -int(np.sum(labels == lab)),
        ),
    )
    return pts[labels == best_label]


def _plane_basis(direction: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    d = _unit(np.asarray(direction, dtype=np.float32)).astype(np.float64)
    if float(np.linalg.norm(d)) < 1e-8:
        d = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    ref = np.array([1.0, 0.0, 0.0]) if abs(float(d[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(d, ref)
    un = float(np.linalg.norm(u))
    if un < 1e-8:
        ref = np.array([0.0, 0.0, 1.0])
        u = np.cross(d, ref)
        un = float(np.linalg.norm(u))
    u = u / max(un, 1e-8)
    v = np.cross(d, u)
    vn = float(np.linalg.norm(v))
    return u, v / max(vn, 1e-8)


# ---------------------------------------------------------------------------
# Surface extension
# ---------------------------------------------------------------------------


def _extend_along_y_to_surface(
    mask: np.ndarray,
    start_voxel: np.ndarray,
    direction: int,
    max_steps: int,
    max_xz_gap: float,
) -> np.ndarray:
    """Walk along y from a skeleton endpoint to the mask surface."""
    sx, sy, sz = int(start_voxel[0]), int(start_voxel[1]), int(start_voxel[2])
    start = (sx, sy, sz)
    shape = mask.shape

    if not (0 <= sx < shape[0] and 0 <= sy < shape[1] and 0 <= sz < shape[2]):
        return np.asarray(start, dtype=np.int64)
    if not mask[start]:
        return np.asarray(start, dtype=np.int64)

    if direction == -1:
        y_limit = max(0, sy - max_steps)

        def in_range(ny: int) -> bool:
            return y_limit <= ny <= sy

        def prefer(v: Voxel) -> int:
            return -v[1]

    else:
        y_limit = min(shape[1] - 1, sy + max_steps)

        def in_range(ny: int) -> bool:
            return sy <= ny <= y_limit

        def prefer(v: Voxel) -> int:
            return v[1]

    max_gap_sq = float(max_xz_gap) * float(max_xz_gap)
    visited = {start}
    queue = deque([start])
    best = start
    while queue:
        vox = queue.popleft()
        if prefer(vox) > prefer(best):
            best = vox

        x, y, z = vox
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    nx, ny, nz = x + dx, y + dy, z + dz
                    if not (0 <= nx < shape[0] and 0 <= nz < shape[2]):
                        continue
                    if not in_range(ny):
                        continue
                    nb = (nx, ny, nz)
                    if nb in visited or not mask[nb]:
                        continue
                    if (dx * dx + dz * dz) > max_gap_sq:
                        continue
                    visited.add(nb)
                    queue.append(nb)

    return np.asarray(best, dtype=np.int64)
