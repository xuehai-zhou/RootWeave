"""Physical coordinates, adjacency and distance to background voxels."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from .config import ReconstructionConfig


def xyz(a: np.ndarray, config: ReconstructionConfig) -> np.ndarray:
    """Convert voxel indices into physical XYZ for the declared acquisition orientation."""
    return a[..., [0, 2, 1]] * config.xyz_scale


def network(ijk: np.ndarray, config: ReconstructionConfig):
    """Build physical and medial graphs over the same 26-neighbor edges."""
    pos = xyz(ijk, config)
    a, b = cKDTree(ijk).query_pairs(1.001, p=np.inf, output_type="ndarray").T
    length = np.linalg.norm(pos[a] - pos[b], axis=1)
    adjacency = csr_matrix((length, (a, b)), shape=(len(pos), len(pos)))
    graph = (adjacency + adjacency.T).tocsr()
    graph.sort_indices()
    # The closest background voxel must have at least one foreground face neighbor.
    shell = ijk[np.diff(graph.indptr) < 26]
    delta = np.vstack((np.eye(3, dtype=int), -np.eye(3, dtype=int)))
    dims = ijk.max(0) + 3
    keys = np.ravel_multi_index((shell[:, None, :] + delta + 1).reshape(-1, 3).T, dims)
    outside = np.setdiff1d(keys, np.ravel_multi_index((ijk + 1).T, dims))
    clearance = cKDTree(xyz(np.column_stack(np.unravel_index(outside, dims)) - 1, config)).query(
        pos
    )[0]
    medial = graph.copy()
    r = clearance[graph.indices]
    mean = 0.5 * (np.repeat(clearance, np.diff(graph.indptr)) + r)
    medial.data *= 1 + 1.6 / (0.18 + mean)
    return pos, graph, medial, clearance
