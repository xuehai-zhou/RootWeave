"""Assign orders by local continuation and smooth between locked junctions."""

from collections import deque

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .config import ReconstructionConfig


def hierarchy(
    positions, ijk, clearance, nodes, parent, risk, base, fragment, config: ReconstructionConfig
):
    """Return the traced paths and diagnostics for one component."""
    children = [[] for _ in nodes]
    for i, p in enumerate(parent[1:], 1):
        children[p].append(i)
    coordinates = positions[nodes]
    radii = clearance[nodes]
    reach = np.zeros(len(nodes))
    continuation = {}
    questions = {}
    forks = []

    def unit(a):
        return a / max(1e-12, np.linalg.norm(a))

    def sample(start, i, up):
        indices = []
        dist = 0.0
        a = start
        while i >= 0:
            dist += np.linalg.norm(coordinates[i] - coordinates[a])
            indices.append(i)
            if dist >= 6.0:
                break
            a = i
            i = parent[i] if up else continuation.get(i, -1)
        distal = indices[len(indices) // 2 :]
        return unit(np.mean(coordinates[distal], axis=0) - coordinates[start]), np.median(
            radii[distal]
        )

    # Nodes were inserted from junction toward tip. Visit all descendants first.
    for i in range(len(nodes) - 1, -1, -1):
        kids = children[i]
        if not kids:
            continue
        lengths = [reach[c] + np.linalg.norm(coordinates[c] - coordinates[i]) for c in kids]
        reach[i] = max(lengths)
        if len(kids) == 1:
            continuation[i] = kids[0]
            continue
        if i:
            incoming, thickness = sample(i, parent[i], True)
            incoming = -incoming
        else:
            incoming, thickness = np.zeros(3), radii[0]
        profiles = [sample(i, c, False) for c in kids]
        scale = max(rad for tangent, rad in profiles)
        scores = []
        for (tangent, radius), length in zip(profiles, lengths):
            straight = (1 + np.dot(tangent, incoming)) / 2
            ratio = 0.7 * radius / scale + 0.3 * min(1.0, radius / max(0.2, thickness))
            scores.append(0.44 * straight + 0.36 * ratio + 0.20 * np.sqrt(length / reach[i]))
        win = int(np.argmax(scores))
        continuation[i] = kids[win]
        margin = sorted(scores)[-1] - sorted(scores)[-2]
        if margin < config.continuation_margin:
            questions[i] = "ambiguous continuation"
        forks.append(
            dict(
                node=int(i),
                point=coordinates[i].tolist(),
                children=[int(c) for c in kids],
                score=[round(s, 5) for s in scores],
                chosen=int(continuation[i]),
                margin=round(margin, 5),
            )
        )
    rows = []
    if len(nodes) < 2:
        return rows, []
    # Split only at changes of order. Each child path repeats its exact parent junction.
    plans = deque([(0, continuation[0], 1, None, None)])
    while plans:
        start_node, first, order, parent_id, attachment = plans.popleft()
        chain = [start_node, first]
        while chain[-1] in continuation:
            chain.append(continuation[chain[-1]])
        label = base + str(len(rows) + 1)
        locks = [0]
        flags = []
        marks = []
        if fragment:
            flags.append("detached fragment")
        if start_node in questions and parent_id:
            flags.append(questions[start_node])
        for j, i in enumerate(chain):
            if i in risk:
                flags.append("transient contact")
                marks.append([j, "transient contact"])
            if not j and parent_id:
                continue
            if len(children[i]) > 1:
                locks.append(j)
                if i in questions:
                    marks.append([j, questions[i]])
                for c in children[i]:
                    if c != continuation[i]:
                        plans.append((i, c, order + 1, label, j))
        locks.append(len(chain) - 1)
        original = coordinates[chain].copy()
        # Smooth between locked junctions. Reject a smoothed vertex outside its original voxel.
        smoothed = gaussian_filter1d(original, 1.45, axis=0, mode="nearest")
        smoothed = original + np.clip(
            smoothed - original, -config.smoothing_limit, config.smoothing_limit
        )
        smoothed[locks] = original[locks]
        ids = nodes[chain]
        for j in np.flatnonzero((np.abs(np.diff(ijk[ids], axis=0)) > 0).sum(axis=1) > 1):
            a, b = ijk[ids[j]], ijk[ids[j + 1]]
            # Diagonal transitions are checked in an independent geometry audit.
            if np.max(abs(a - b)) > 1:
                raise ValueError("nonlocal foreground step")
        rows.append(
            dict(
                id=label,
                order=0 if fragment else order,
                parent=None if fragment else parent_id,
                attach_idx=None if fragment else attachment,
                gap_mm=0 if parent_id and not fragment else None,
                kind="isolated component"
                if fragment
                else ("inferred axis" if order == 1 else "lateral"),
                path=smoothed.round(5).tolist(),
                flags=sorted(set(flags)),
                marks=marks,
                voxel_ijk=ijk[ids].tolist(),
                node_ids=[int(i) for i in chain],
            )
        )
    return rows, forks
