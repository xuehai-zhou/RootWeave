"""Exact distances from foreground points to piecewise-linear skeletons."""

import numpy as np
from numba import njit

RADII = (0.5, 1.0, 2.0)


# A median-split bounding-volume hierarchy. Leaves contain at most 12 finite segments.
def _build_tree(lines):
    starts = np.vstack([x[:-1] for x in lines])
    ends = np.vstack([x[1:] for x in lines])
    center = (starts + ends) * 0.5
    bounds = []
    indices = []
    ids = []

    def split(q):
        i = len(indices)
        indices.append(None)
        lo = np.minimum(starts[q].min(0), ends[q].min(0))
        hi = np.maximum(starts[q].max(0), ends[q].max(0))
        bounds.append(np.r_[lo, hi])
        if len(q) <= 12:
            start = len(ids)
            ids.extend(q)
            indices[i] = [-1, start, len(ids)]
        else:
            m = len(q) // 2
            sorted_q = q[np.argpartition(center[q, int(np.argmax(hi - lo))], m)]
            indices[i] = [0, split(sorted_q[:m]), split(sorted_q[m:])]
        return i

    split(np.arange(len(starts)))
    ab = ends[ids] - starts[ids]
    return (
        np.ascontiguousarray(starts[ids]),
        np.ascontiguousarray(ab),
        np.einsum("ij,ij->i", ab, ab),
        np.asarray(bounds),
        np.asarray(indices, dtype=np.int32),
    )


@njit(cache=True)
def _box_distance_sq(x, y, z, b):
    dx = max(b[0] - x, x - b[3], 0.0)
    dy = max(b[1] - y, y - b[4], 0.0)
    dz = max(b[2] - z, z - b[5], 0.0)
    return dx * dx + dy * dy + dz * dz


@njit(cache=True)
def _minimum_sq(points, starts, deltas, length_sq, bounds, index, limit):
    result = np.empty(len(points))
    stack = np.empty(64, np.int32)
    for n in range(len(points)):
        x, y, z = points[n, 0], points[n, 1], points[n, 2]
        best = limit
        stack[0] = 0
        count = 1
        while count > 0:
            count -= 1
            p = stack[count]
            if _box_distance_sq(x, y, z, bounds[p]) >= best:
                continue
            start = index[p, 1]
            end = index[p, 2]
            if index[p, 0] == -1:
                for k in range(start, end):
                    a = x - starts[k, 0]
                    b = y - starts[k, 1]
                    c = z - starts[k, 2]
                    u = deltas[k, 0]
                    v = deltas[k, 1]
                    w = deltas[k, 2]
                    t = (
                        min(1.0, max(0.0, (a * u + b * v + c * w) / length_sq[k]))
                        if length_sq[k] > 0
                        else 0.0
                    )
                    d = (a - u * t) ** 2 + (b - v * t) ** 2 + (c - w * t) ** 2
                    if d < best:
                        best = d
            else:
                q = _box_distance_sq(x, y, z, bounds[start])
                r = _box_distance_sq(x, y, z, bounds[end])
                if q < r:
                    start, end = end, start
                    q, r = r, q
                if q < best:
                    stack[count] = start
                    count += 1
                if r < best:
                    stack[count] = end
                    count += 1
        result[n] = best
    return result


def bins(points: np.ndarray, lines: list[np.ndarray]) -> np.ndarray:
    """Return the first covering radius index or len(RADII) if out of range."""
    if not len(lines):
        return np.full(len(points), len(RADII), np.uint8)
    # The cap exceeds the largest radius, preserving exact membership at all cutoffs.
    distance_sq = _minimum_sq(
        np.ascontiguousarray(points), *_build_tree(lines), RADII[-1] ** 2 + 0.01
    )
    return np.searchsorted(np.square(RADII) + 1e-12, distance_sq, side="left").astype(np.uint8)
