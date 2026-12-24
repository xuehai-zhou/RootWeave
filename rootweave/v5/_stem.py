"""Conservative upper-axis selection in physical units, with the legacy start as a control."""

import numpy as np
from scipy.spatial import cKDTree


def select(mask, neighbors, old, top_cluster, spacing):
    """Compare separated upper stems by cap height, thickness and persistence."""
    spacing = np.asarray(spacing, float)
    horiz = spacing[[0, 2]]
    first = int(np.flatnonzero(mask.any(axis=(0, 2)))[0])
    end = first + int(np.ceil(20 / spacing[1])) + 1
    fg = np.argwhere(mask[:, :end])
    planar = fg[:, [0, 2]] * horiz
    tree = cKDTree(planar)
    n = max(4, int(round(6 / spacing[1])))
    area = horiz.prod()

    def score(p):
        center = np.asarray(p)[[0, 2]] * horiz
        indices = tree.query_ball_point(center, 2.5)
        j = fg[indices, 1]
        dist = np.linalg.norm(planar[indices] - center, axis=1)
        # Follow the cap to the uppermost contiguous occupied local section.
        inner = j[dist <= 1.75]
        planes = set(map(int, inner))
        start = p[1]
        while start - 1 in planes:
            start -= 1
        sizes = np.bincount(j, weights=(dist <= 2.1) * area, minlength=start + n)[start : start + n]
        rad = np.sqrt(sizes / np.pi).clip(max=1.8)
        persist = float(np.mean(rad >= 0.60))
        robust = 0.55 * np.median(rad) + 0.45 * np.quantile(rad, 0.25)
        height = float((start - first) * spacing[1])
        value = robust * (0.4 + 0.6 * persist) * np.exp(-height / 10)
        return dict(
            score=round(float(value), 6),
            persistence=round(persist, 4),
            cap_offset_mm=round(height, 3),
        )

    base = score(old)
    # Consider the strongest competing stalk end or local high point.
    candidates = [
        p
        for p in neighbors
        if (p[1] - first) * spacing[1] <= 13
        and (len(neighbors[p]) <= 1 or all(q[1] >= p[1] for q, _ in neighbors[p]))
    ]
    best, winner = min(
        ((score(p), p) for p in candidates if p != old),
        default=(base, old),
        key=lambda item: (-item[0]["score"], item[1]),
    )

    def gap(a, b):
        return float(np.linalg.norm((np.asarray(a)[[0, 2]] - np.asarray(b)[[0, 2]]) * horiz))

    shift = gap(winner, old)
    # Do not override a plausible tilted stem for a marginally broader neighbor.
    replace = (
        shift > 4
        and best["persistence"] >= 0.73
        and best["score"] >= 0.6
        and best["score"] > 1.65 * base["score"] + 0.12
        and best["cap_offset_mm"] <= 9
    )
    if not replace:
        return old, top_cluster, False
    return (
        winner,
        {q for q in neighbors if gap(q, winner) <= 2.5 and abs(q[1] - winner[1]) * spacing[1] <= 2},
        True,
    )
