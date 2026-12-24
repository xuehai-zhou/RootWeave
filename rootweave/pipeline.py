"""Pipeline orchestration for RootWeave.

Phases
------
1. Load point cloud (io.load_point_cloud_with_grid) and choose phase-1
   endpoints automatically via the lateral-connection graph detector
   (auto_endpoints.detect_taproot_endpoints), with optional fallback to
   the interactive picker.
2. Taproot centerline (phase1_main_path.extract_main_path).
3. Main root volume + R(t) profile (phase2_main_volume.extract_main_volume).
4. Shrinking-shell tip seed detection (phase3_tip_seeds.detect_tip_seeds).
5. Inward-only tracking from each seed
   (phase4_inward_tracking.grow_inward_from_seeds).
6. Post-process (length filter, deduplication).
7. Classify + merge: each "lateral"-stopped branch is classified at
   its attachment point as REDUNDANT / SPLIT-EXTENSION /
   SIBLING-SECONDARY / TERTIARY, and split artifacts are merged into
   their parents (phase5_classify_merge.classify_and_merge).
8. Save in original physical coordinates (io.save_results).
"""

import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from scipy.spatial import KDTree

from . import io, viz
from .auto_endpoints import AutoEndpointResult, detect_taproot_endpoints
from .config import PipelineConfig
from .phase1_main_path import MainPathResult, extract_main_path
from .phase2_main_volume import extract_main_volume
from .phase3_tip_seeds import detect_tip_seeds
from .phase4_inward_tracking import BranchPath as BranchPath
from .phase4_inward_tracking import grow_inward_from_seeds
from .phase5_classify_merge import ClassifiedBranch as ClassifiedBranch
from .phase5_classify_merge import classify_and_merge


def run(
    input_path: str,
    config: Optional[PipelineConfig] = None,
    output_path: Optional[str] = None,
    endpoints_path: Optional[str] = None,
    visualize: bool = True,
) -> dict:
    """Execute the full RootWeave pipeline."""
    config = config or PipelineConfig()
    timings = {}
    t0 = time.time()

    # --- Load ---
    auto_size = config.auto_endpoint_voxel_size or config.voxel_size
    pcd, points, norm_params, voxel_grid = io.load_point_cloud_with_grid(
        input_path,
        voxel_size=config.voxel_size,
        nifti_threshold=config.nifti_threshold,
        build_voxel_grid=config.auto_endpoints,
        voxelization_size=auto_size,
    )
    if visualize:
        viz.show_point_cloud(pcd, title=input_path)

    # --- Pick endpoints ---
    t_ep = time.time()
    start_pt, end_pt, auto_info = _select_endpoints(
        pcd=pcd,
        points=points,
        input_path=input_path,
        endpoints_path=endpoints_path,
        config=config,
        voxel_grid=voxel_grid,
    )
    timings["phase1_endpoints"] = time.time() - t_ep

    # --- Phase 1: Taproot path ---
    t1 = time.time()
    main_path: MainPathResult = extract_main_path(pcd, start_pt, end_pt, config)
    timings["phase1_main_path"] = time.time() - t1
    if visualize:
        viz.show_path_on_cloud(pcd, main_path.path_points)

    # --- Phase 2: Main root volume + R(t) profile ---
    t2 = time.time()
    volume = extract_main_volume(
        points,
        main_path.path_points,
        main_path.avg_distance,
        config,
    )
    timings["phase2_main_volume"] = time.time() - t2
    if visualize:
        viz.show_main_root(pcd, volume.main_root_points)

    # --- Phase 3: Shrinking-shell tip seed detection ---
    t3 = time.time()
    sweep = detect_tip_seeds(
        points=points,
        main_root_mask=volume.main_root_mask,
        path_points=main_path.path_points,
        radii=volume.radii,
        avg_distance=main_path.avg_distance,
        config=config,
    )
    timings["phase3_tip_seeds"] = time.time() - t3

    if visualize and sweep.seeds:
        _visualize_seeds(points, main_path.path_points, volume.main_root_points, sweep)

    # --- Phase 4: Inward-only tracking ---
    t4 = time.time()
    branch_paths = grow_inward_from_seeds(
        all_points=points,
        seeds=sweep.seeds,
        avg_distance=main_path.avg_distance,
        path_points=main_path.path_points,
        radii=volume.radii,
        tangents=volume.tangents,
        config=config,
    )

    # Post-growth filter: discard too-short paths
    before = len(branch_paths)
    branch_paths = [bp for bp in branch_paths if len(bp.path) >= config.min_branch_path_length]
    if before > len(branch_paths):
        print(
            f"Length filter: {before} -> {len(branch_paths)} "
            f"(removed {before - len(branch_paths)} short paths)"
        )

    # Deduplicate overlapping paths (re-tracked regions)
    before_dd = len(branch_paths)
    branch_paths = _deduplicate_paths(branch_paths, main_path.avg_distance, config)
    if before_dd > len(branch_paths):
        print(
            f"Dedup: {before_dd} -> {len(branch_paths)} "
            f"(removed {before_dd - len(branch_paths)} overlapping paths)"
        )

    timings["phase4_inward_tracking"] = time.time() - t4

    # --- Phase 5: Classify each lateral-stopped branch at its attachment
    # point and merge split artifacts into their parents.  Produces a
    # flat list of ClassifiedBranch with explicit order + parent_label
    # (the root-order tree: secondaries, tertiaries, …).
    t5 = time.time()
    classified_branches = classify_and_merge(branch_paths, config)
    timings["phase5_classify_merge"] = time.time() - t5

    # In-pipeline preview: render the MERGED paths (one per root, already
    # classified into orders internally but drawn here in distinct colors
    # per branch WITHOUT separating by order).  Surrounding-point indices
    # aren't tracked through classify_and_merge, so pass empty lists.
    if visualize and classified_branches:
        drawable = [cb for cb in classified_branches if len(cb.path) >= 2]
        viz.show_branch_paths(
            points,
            [cb.path for cb in drawable],
            [[] for _ in drawable],
            taproot_path=main_path.path_points,
        )

    timings["total"] = time.time() - t0
    _print_timings(timings)

    # --- Save (in original physical coordinates) ---
    result = {
        "all_points": points,
        "main_path": main_path,
        "main_root_points": volume.main_root_points,
        "radii": volume.radii,
        "shell_sweep": sweep,
        "branch_paths": branch_paths,
        "classified_branches": classified_branches,
        "config": config,
        "norm_params": norm_params,
        "timings": timings,
        "auto_endpoints": auto_info,
        "version": "rootweave",
    }
    if output_path:
        io.save_results(
            output_path,
            points,
            volume.main_root_points,
            branch_paths,
            norm_params,
            config,
            taproot_path=main_path.path_points,
            classified_branches=classified_branches,
            auto_endpoints=auto_info,
        )

    return result


def run_phase1_only(
    input_path: str,
    config: Optional[PipelineConfig] = None,
    endpoints_path: Optional[str] = None,
    visualize: bool = True,
) -> MainPathResult:
    """Phase 1 only — useful for debugging the taproot extraction."""
    config = config or PipelineConfig()

    auto_size = config.auto_endpoint_voxel_size or config.voxel_size
    pcd, points, norm_params, voxel_grid = io.load_point_cloud_with_grid(
        input_path,
        voxel_size=config.voxel_size,
        nifti_threshold=config.nifti_threshold,
        build_voxel_grid=config.auto_endpoints,
        voxelization_size=auto_size,
    )
    if visualize:
        viz.show_point_cloud(pcd, title=input_path)

    start_pt, end_pt, _ = _select_endpoints(
        pcd=pcd,
        points=points,
        input_path=input_path,
        endpoints_path=endpoints_path,
        config=config,
        voxel_grid=voxel_grid,
    )

    main_path = extract_main_path(pcd, start_pt, end_pt, config)
    if visualize:
        viz.show_path_on_cloud(pcd, main_path.path_points)
    return main_path


# ---------------------------------------------------------------------------
# Endpoint selection
# ---------------------------------------------------------------------------


def _select_endpoints(
    pcd,
    points: np.ndarray,
    input_path: str,
    endpoints_path: Optional[str],
    config: PipelineConfig,
    voxel_grid,
) -> Tuple[np.ndarray, np.ndarray, Optional[dict]]:
    """Resolve phase-1 (start, end) points.

    Resolution order:
      1. ``endpoints_path`` if it exists on disk.
      2. ``./endpoints/<stem>_endpoints.json`` if no explicit path was
         provided and the default cache exists on disk.
      3. ``config.auto_endpoints`` → run the lateral-connection graph
         detector on the binary voxel grid.  The chosen voxel coordinates
         are mapped through the load-time transform and snapped to the
         nearest downsampled cloud point.
      4. Interactive Open3D picker. Newly selected endpoints are saved to
         ``endpoints_path`` when provided, otherwise to the default cache.

    Returns ``(start_pt, end_pt, auto_info_or_None)``.  ``auto_info`` is a
    JSON-serializable dict of anchor diagnostics when auto-detect ran,
    otherwise None.
    """
    sample_name = Path(input_path).name
    stem = sample_name
    while Path(stem).suffix:
        stem = Path(stem).stem
    ep_dir = Path("endpoints")
    default_ep_path = str(ep_dir / f"{stem}_endpoints.json")

    explicit_ep_path = Path(endpoints_path) if endpoints_path else None

    if explicit_ep_path is not None and explicit_ep_path.exists():
        start_pt, end_pt = io.load_endpoints(str(explicit_ep_path), points)
        print(f"Loaded endpoints from {endpoints_path}")
        return start_pt, end_pt, None

    if (
        explicit_ep_path is None
        and not config.ignore_saved_endpoints
        and Path(default_ep_path).exists()
    ):
        start_pt, end_pt = io.load_endpoints(default_ep_path, points)
        print(f"Loaded endpoints from {default_ep_path}")
        return start_pt, end_pt, None

    if config.auto_endpoints and voxel_grid is not None:
        try:
            start_pt, end_pt, auto_info = _auto_select_endpoints(
                voxel_grid=voxel_grid,
                points=points,
                config=config,
            )
        except Exception as exc:
            print(
                f"Auto endpoint detection failed ({type(exc).__name__}: {exc}); "
                "falling back to interactive picker."
            )
            start_pt, end_pt = io.pick_endpoints(pcd)
            auto_info = None
        ep_dir.mkdir(exist_ok=True)
        ep_save = endpoints_path or default_ep_path
        _save_endpoints_for(points, start_pt, end_pt, ep_save)
        return start_pt, end_pt, auto_info

    start_pt, end_pt = io.pick_endpoints(pcd)
    ep_dir.mkdir(exist_ok=True)
    ep_save = endpoints_path or default_ep_path
    _save_endpoints_for(points, start_pt, end_pt, ep_save)
    return start_pt, end_pt, None


def _save_endpoints_for(
    points: np.ndarray,
    start_pt: np.ndarray,
    end_pt: np.ndarray,
    ep_save: str,
) -> None:
    tree_tmp = KDTree(points)
    _, si = tree_tmp.query(start_pt)
    _, ei = tree_tmp.query(end_pt)
    Path(ep_save).parent.mkdir(parents=True, exist_ok=True)
    io.save_endpoints(ep_save, (int(si), int(ei)))
    print(f"Saved endpoints to {ep_save}")


def _auto_select_endpoints(
    voxel_grid,
    points: np.ndarray,
    config: PipelineConfig,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Run auto endpoint detection and snap its output to cloud points."""
    result: AutoEndpointResult = detect_taproot_endpoints(
        voxel_grid.mask,
        spur_prune_len=config.auto_endpoint_spur_prune_len,
        min_shared_prefix=config.auto_endpoint_min_shared_prefix,
        extend_to_surface=config.auto_endpoint_extend_to_surface,
        surface_max_steps=config.auto_endpoint_surface_max_steps,
        surface_max_xz_gap=config.auto_endpoint_surface_max_xz_gap,
        snap_crown_to_center=config.auto_endpoint_snap_crown_to_center,
        crown_snap_search_k=config.auto_endpoint_crown_snap_search_k,
        crown_snap_max_radius=config.auto_endpoint_crown_snap_max_radius,
        gravity_decay=config.auto_endpoint_gravity_decay,
        late_gravity_floor=config.auto_endpoint_late_gravity_floor,
        trajectory_window=config.auto_endpoint_trajectory_window,
        score_weights={
            "trunk_dominance": config.auto_endpoint_score_trunk_dominance_w,
            "thickness": config.auto_endpoint_score_thickness_w,
            "gravity_alignment": config.auto_endpoint_score_gravity_alignment_w,
            "y_span": config.auto_endpoint_score_y_span_w,
            "path_length": config.auto_endpoint_score_path_length_w,
            "pca_alignment": config.auto_endpoint_score_pca_alignment_w,
            "centrality": config.auto_endpoint_score_centrality_w,
            "lateral_support": config.auto_endpoint_score_lateral_support_w,
            "early_lateral_drift": config.auto_endpoint_score_early_lateral_drift_w,
            "curvature_penalty": config.auto_endpoint_score_curvature_penalty_w,
            "thicker_offpath_branch_penalty": (
                config.auto_endpoint_score_thicker_offpath_branch_penalty_w
            ),
        },
    )
    crown_norm = voxel_grid.voxel_to_norm(result.crown_xyz.astype(np.float64))
    tip_norm = voxel_grid.voxel_to_norm(result.tip_xyz.astype(np.float64))

    tree_tmp = KDTree(points)
    _, si = tree_tmp.query(crown_norm)
    _, ei = tree_tmp.query(tip_norm)
    start_pt = points[int(si)]
    end_pt = points[int(ei)]
    print(
        f"Auto endpoints (lateral graph): crown={result.crown_xyz.tolist()}, "
        f"tip={result.tip_xyz.tolist()}, score={result.score:.3f}, "
        f"y_span={result.y_span:.1f}, laterals={result.lateral_connection_count}, "
        f"trunk={result.trunk_dominance_score:.2f}, "
        f"crown_snap={result.crown_snap_shift:.2f} vox, "
        f"candidates={result.n_ranked_candidates}"
    )

    auto_info = {
        "version": "lateral-connection-adaptive-gravity",
        "crown_voxel_xyz": result.crown_xyz.tolist(),
        "tip_voxel_xyz": result.tip_xyz.tolist(),
        "crown_skel_voxel_xyz": (
            result.crown_skel_xyz.tolist() if result.crown_skel_xyz is not None else None
        ),
        "tip_skel_voxel_xyz": (
            result.tip_skel_xyz.tolist() if result.tip_skel_xyz is not None else None
        ),
        "crown_surface_voxel_xyz": (
            result.crown_surface_xyz.tolist() if result.crown_surface_xyz is not None else None
        ),
        "crown_norm_xyz": crown_norm.tolist(),
        "tip_norm_xyz": tip_norm.tolist(),
        "crown_cloud_index": int(si),
        "tip_cloud_index": int(ei),
        "score": float(result.score),
        "path_voxels": int(result.path_voxels),
        "path_geodesic_len": float(result.path_geodesic_len),
        "y_span": float(result.y_span),
        "n_endpoints": int(result.n_endpoints),
        "n_ranked_candidates": int(result.n_ranked_candidates),
        "skeleton_voxels": int(result.skeleton_voxels),
        "top_cluster_voxels": int(result.top_cluster_voxels),
        "crown_extension_voxels": int(result.crown_extension_voxels),
        "tip_extension_voxels": int(result.tip_extension_voxels),
        "crown_snap_shift_voxels": float(result.crown_snap_shift),
        "crown_snap_search_radius": float(result.crown_snap_search_radius),
        "crown_snap_points": int(result.crown_snap_points),
        "crown_snap_success": bool(result.crown_snap_success),
        "gravity_decay": float(config.auto_endpoint_gravity_decay),
        "late_gravity_floor": float(config.auto_endpoint_late_gravity_floor),
        "trajectory_window": int(config.auto_endpoint_trajectory_window),
        "score_weights": {
            "trunk_dominance": float(config.auto_endpoint_score_trunk_dominance_w),
            "thickness": float(config.auto_endpoint_score_thickness_w),
            "gravity_alignment": float(config.auto_endpoint_score_gravity_alignment_w),
            "y_span": float(config.auto_endpoint_score_y_span_w),
            "path_length": float(config.auto_endpoint_score_path_length_w),
            "pca_alignment": float(config.auto_endpoint_score_pca_alignment_w),
            "centrality": float(config.auto_endpoint_score_centrality_w),
            "lateral_support": float(config.auto_endpoint_score_lateral_support_w),
            "early_lateral_drift": float(config.auto_endpoint_score_early_lateral_drift_w),
            "curvature_penalty": float(config.auto_endpoint_score_curvature_penalty_w),
            "thicker_offpath_branch_penalty": float(
                config.auto_endpoint_score_thicker_offpath_branch_penalty_w
            ),
        },
        "lateral_connection_count": int(result.lateral_connection_count),
        "lateral_branchpoint_count": int(result.lateral_branchpoint_count),
        "lateral_terminal_count": int(result.lateral_terminal_count),
        "lateral_total_geodesic_len": float(result.lateral_total_geodesic_len),
        "thin_lateral_support_score": float(result.thin_lateral_support_score),
        "trunk_dominance_score": float(result.trunk_dominance_score),
        "thicker_offpath_penalty": float(result.thicker_offpath_penalty),
        "branch_switch_penalty": float(result.branch_switch_penalty),
        "trajectory_memory_score": float(result.trajectory_memory_score),
        "downwardness": float(result.downwardness),
        "initial_downwardness": float(result.initial_downwardness),
        "ranked_candidates": result.ranked_candidates[:20],
    }
    return start_pt, end_pt, auto_info


# ---------------------------------------------------------------------------
# Post-processing helpers
# ---------------------------------------------------------------------------


def _deduplicate_paths(branch_paths, avg_distance, config):
    """Remove duplicate paths (near-identical overlapping tracks).

    Two paths overlap if a large fraction of one path's nodes are close
    to any node of the other path. When overlap is detected, keep the
    longer path.
    """
    if len(branch_paths) <= 1:
        return branch_paths

    proximity = avg_distance * config.overlap_proximity_k
    overlap_threshold = config.overlap_threshold
    n = len(branch_paths)

    indexed = sorted(enumerate(branch_paths), key=lambda x: len(x[1].path), reverse=True)
    keep = [True] * n

    for i in range(len(indexed)):
        oi = indexed[i][0]
        if not keep[oi]:
            continue
        pi = np.array(indexed[i][1].path)
        tree_i = KDTree(pi)

        for j in range(i + 1, len(indexed)):
            oj = indexed[j][0]
            if not keep[oj]:
                continue
            pj = np.array(indexed[j][1].path)
            dists, _ = tree_i.query(pj)
            frac = float(np.mean(dists < proximity))
            if frac >= overlap_threshold:
                keep[oj] = False

    return [bp for bp, k in zip(branch_paths, keep) if k]


def _print_timings(timings: dict) -> None:
    print("\n--- Timings ---")
    for k, v in timings.items():
        print(f"  {k}: {v:.2f}s")


def _visualize_seeds(points, path_points, main_root_points, sweep):
    """Quick visualization: show each seed as a blue sphere on top of the cloud."""
    try:
        import open3d as o3d
    except ImportError:
        return

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.paint_uniform_color([0.7, 0.7, 0.7])

    main = o3d.geometry.PointCloud()
    main.points = o3d.utility.Vector3dVector(main_root_points)
    main.paint_uniform_color([1.0, 0.2, 0.2])

    # Taproot path as a line set
    n = len(path_points)
    path_ls = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(path_points),
        lines=o3d.utility.Vector2iVector([[i, i + 1] for i in range(n - 1)]),
    )
    path_ls.colors = o3d.utility.Vector3dVector([[0.1, 0.1, 0.1]] * (n - 1))

    geoms = [cloud, main, path_ls]
    for seed in sweep.seeds:
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.012)
        sphere.translate(seed.seed_point - np.asarray(sphere.get_center()))
        sphere.paint_uniform_color([0.2, 0.6, 1.0])
        geoms.append(sphere)

        # Arrow for initial inward direction
        arrow_end = seed.seed_point + seed.initial_direction * 0.05
        arrow_ls = o3d.geometry.LineSet(
            points=o3d.utility.Vector3dVector([seed.seed_point, arrow_end]),
            lines=o3d.utility.Vector2iVector([[0, 1]]),
        )
        arrow_ls.colors = o3d.utility.Vector3dVector([[0.1, 0.4, 1.0]])
        geoms.append(arrow_ls)

    o3d.visualization.draw_geometries(geoms, window_name=f"Tip seeds: {len(sweep.seeds)}")
