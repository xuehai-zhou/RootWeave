"""Automatic crown localization on the foreground mask.

The frozen preprocessing pipeline kept its first point fixed during centering
and subsequent rerouting. Reproduce the entrance and first cloud centroid
directly, without running the legacy centerline tracker or reading a result file.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from .. import auto_endpoints as graph
from ._stem import select
from .config import ReconstructionConfig


@dataclass(frozen=True)
class Crown:
    """Foreground coordinates in the original zero-based array frame."""

    voxel: tuple[int, int, int]
    entrance: tuple[int, int, int]
    surface: tuple[int, int, int]
    method: str
    stem_changed: bool


def _component(points: np.ndarray) -> np.ndarray:
    """Return the largest 26-connected component, breaking ties in IJK order."""
    pairs = cKDTree(points).query_pairs(1.001, p=np.inf, output_type="ndarray")
    adj = csr_matrix((np.ones(len(pairs), np.uint8), pairs.T), shape=(len(points),) * 2)
    _, components = connected_components(adj, directed=False)
    return points[components == np.bincount(components).argmax()]


def _prune(skeleton: np.ndarray) -> np.ndarray:
    """Remove degree-one tips simultaneously per pass. Keep tiny skeletons intact."""
    nodes = np.argwhere(skeleton)
    for _ in range(3):
        degree = cKDTree(nodes).query_ball_point(nodes, 1.001, p=np.inf, return_length=True) - 1
        nodes = nodes[degree != 1]
        if not len(nodes):
            return skeleton
    pruned = np.zeros_like(skeleton)
    pruned[tuple(nodes.T)] = True
    return pruned


def _radii(mask: np.ndarray, foreground: np.ndarray, skeleton: np.ndarray) -> np.ndarray:
    """Voxel-space clearance at skeleton sites used by the original stem scorer."""
    # A closest background voxel shares a face with the foreground.
    steps = np.vstack((np.eye(3, dtype=int), -np.eye(3, dtype=int)))
    shell = (foreground[:, None, :] + steps).reshape(-1, 3)
    outside = shell[~mask[tuple(shell.T)]]
    sites = np.argwhere(skeleton)
    dt = np.zeros(mask.shape, np.float32)
    dt[tuple(sites.T)] = cKDTree(outside).query(sites)[0]
    return dt


def _guide(mask, entrance, cluster, neighbors, degree, radii):
    """Estimate approach direction for the crown cross-section only."""
    ends = [v for v, d in degree.items() if d <= 1 and v not in cluster and v != entrance]
    if not ends:
        ends = [v for v in degree if v != entrance]
    if not ends:
        return [entrance]
    dist, prev = graph._dijkstra(entrance, neighbors)
    _, path = graph._score_candidate_paths(
        crown=entrance,
        endpoints=ends,
        prev=prev,
        dist=dist,
        dt=radii,
        degree=degree,
        neighbors=neighbors,
        centerline=graph._make_centerline(mask),
        min_shared_prefix=8.0,
        gravity_decay=2.0,
        late_gravity_floor=0.25,
        trajectory_window=18,
        score_weights={
            **graph.DEFAULT_SCORE_WEIGHTS,
            "gravity_alignment": 1.6,
            "pca_alignment": 1.6,
        },
    )
    return path or graph._fallback_longest_downward_path(entrance, dist, prev) or [entrance]


def _project_centroid(ijk, center_ijk, spacing):
    """Reproduce the pinned v4.3 start using the original 0.003 normalized grid."""
    # Match the original scanner's float32 conversion before the rigid rotation.
    pitch = spacing.astype(np.float32)
    raw = (ijk.astype(np.float32) * pitch).astype(float)
    rotation = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(np.pi / 2), 1.0], [0.0, -1.0, np.cos(np.pi / 2)]]
    )
    world = raw @ rotation.T
    center = world.mean(axis=0)
    scale = 2.0 / np.ptp(world, axis=0).max()
    cloud = (world - center) * scale
    lower = cloud.min(axis=0) - 0.0015
    bins = np.floor((cloud - lower) / 0.003).astype(int)
    keys = np.ravel_multi_index(bins.T, bins.max(0) + 1)
    _, index, count = np.unique(keys, return_inverse=True, return_counts=True)
    index = index.ravel()
    means = np.column_stack([np.bincount(index, weights=column) / count for column in cloud.T])
    query = (rotation @ (center_ijk * pitch.astype(float)) - center) * scale
    closest = means[np.argmin(np.sum((means - query) ** 2, axis=1))]
    point = closest / scale + center
    # Map back using the calibrated pitch. Float32 rounding can flip half-voxel ties.
    return np.rint(point[[0, 2, 1]] * [1, -1, 1] / spacing).astype(int)


def _local_cap(ijk, anchor, spacing):
    """Ascend within the connected 2.5 mm cylinder around the chosen entrance."""
    horizontal = spacing * [1, 0, 1]
    eligible = ijk[
        (ijk[:, 1] <= anchor[1]) & (np.linalg.norm((ijk - anchor) * horizontal, axis=1) <= 2.5)
    ]
    low = eligible.min(0)
    volume = np.zeros(eligible.max(0) - low + 1, bool)
    volume[tuple((eligible - low).T)] = True
    groups, _ = label(volume, np.ones((3, 3, 3)))
    tube = eligible[groups[tuple((eligible - low).T)] == groups[tuple(anchor - low)]]
    cap = tube[tube[:, 1] == tube[:, 1].min()]
    return cap[np.argmin(np.linalg.norm((cap - cap.mean(axis=0)) * spacing, axis=1))]


def _voxel(v):
    return tuple(int(coord) for coord in v)


def locate(ijk: np.ndarray, config: ReconstructionConfig) -> Crown:
    """Find a foreground crown from validated, lexicographically sorted IJK."""
    spacing = np.array(config.sample_spacing_ijk_mm)
    # Preserve the original padded coordinate frame for deterministic top-cluster ties.
    offset = ijk.min(0).astype(np.int64) - 3
    local = ijk - offset
    foreground = _component(local)
    if len(foreground) < 2:
        raise ValueError("Automatic detection requires a connected root component.")
    mask = np.zeros(local.max(0) + 4, bool)
    mask[tuple(foreground.T)] = True
    skel = _prune(skeletonize(mask).astype(bool))
    if np.count_nonzero(skel) < 2:
        high = foreground[np.argmin(foreground[:, 1])] + offset
        cap = _local_cap(ijk, high, spacing)
        return Crown(_voxel(cap), _voxel(high), _voxel(high), "short_component_cap", False)
    radii = _radii(mask, foreground, skel)
    neighbors, degree = graph._build_graph(skel)
    initial, cluster = graph._choose_top_cluster_crown(skel, radii, neighbors)
    entrance, cluster, stem_changed = select(
        mask, neighbors, initial, cluster, spacing.astype(np.float32).astype(float)
    )
    path = _guide(mask, entrance, cluster, neighbors, degree, radii)
    anchor = np.asarray(entrance)
    top = graph._extend_along_y_to_surface(mask, anchor, direction=-1, max_steps=60, max_xz_gap=3.0)
    snapped, _ = graph._snap_crown_to_top_chunk_center(mask, top, anchor, path, radii, 3.0, 18.0)
    anchor = anchor + offset
    candidate = _project_centroid(ijk, snapped + offset, spacing)
    drift = np.linalg.norm((anchor - candidate) * spacing * [1, 0, 1])
    valid = bool(np.any((ijk == candidate).all(1)))
    bounded = drift > 4.0 or not valid
    crown = _local_cap(ijk, anchor, spacing) if bounded else candidate
    return Crown(
        _voxel(crown),
        _voxel(anchor),
        _voxel(candidate),
        "bounded_local_cap" if bounded else "surface",
        stem_changed,
    )
