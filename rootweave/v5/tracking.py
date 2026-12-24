"""Geodesic persistence, seeded particle tracking and path assembly."""

import numpy as np
from numba import njit
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .config import ReconstructionConfig


@njit(cache=True)
def _representative(parent_set, i):
    while i != parent_set[i]:
        parent_set[i] = parent_set[parent_set[i]]
        i = parent_set[i]
    return i


@njit(cache=True)
def shrink_boundary(indptr, indices, geodesic, descending):
    # Upper excursion sets. Ties use the earlier peak index. Zero-length bars are omitted.
    parent_set = np.full(len(geodesic), -1, np.int64)
    bars = []
    for v in descending:
        parent_set[v] = v
        for u in indices[indptr[v] : indptr[v + 1]]:
            if parent_set[u] < 0:
                continue
            a = _representative(parent_set, v)
            b = _representative(parent_set, u)
            if a == b:
                continue
            if geodesic[a] < geodesic[b] or (geodesic[a] == geodesic[b] and a > b):
                a, b = b, a
            parent_set[b] = a
            if geodesic[b] > geodesic[v] + 1e-8:
                bars.append((b, v, a))
    return bars, _representative(parent_set, descending[0])


@njit(cache=True)
def track_inward(
    positions,
    clearance,
    geodesic,
    potential,
    indptr,
    indices,
    weight,
    tip,
    origin,
    particle_count,
    seed,
):
    """Sequential Monte Carlo with a downhill proposal, regular resampling and path ancestry."""
    np.random.seed(seed)
    # Displacement, direction and radius histories follow the resampled ancestor.
    capacity = 256
    history = np.empty((capacity, particle_count), np.int32)
    parents = np.empty((capacity, particle_count), np.int32)
    here = np.full(particle_count, tip, np.int32)
    tangents = np.zeros((particle_count, 3))
    radii = np.full(particle_count, clearance[tip])
    losses = np.zeros(particle_count)
    stage = np.zeros(particle_count)
    score = np.empty(26)
    options = np.empty(26, np.int32)
    history[0] = here
    step = 0
    resamples = 0
    while True:
        step += 1
        if step >= capacity:
            history = np.vstack((history, np.empty_like(history)))
            parents = np.vstack((parents, np.empty_like(parents)))
            capacity *= 2
        done = True
        for particle in range(particle_count):
            i = here[particle]
            if i == origin:
                continue
            done = False
            k = 0
            best = 1e12
            for q in range(indptr[i], indptr[i + 1]):
                j = indices[q]
                if potential[i] - potential[j] < 1e-7:
                    continue
                dx = positions[j, 0] - positions[i, 0]
                dy = positions[j, 1] - positions[i, 1]
                dz = positions[j, 2] - positions[i, 2]
                step_length = (dx * dx + dy * dy + dz * dz) ** 0.5
                cosine = (
                    dx * tangents[particle, 0]
                    + dy * tangents[particle, 1]
                    + dz * tangents[particle, 2]
                ) / step_length
                excess = max(0.0, (weight[q] + potential[j] - potential[i]) / weight[q])
                loss = step_length * (
                    3.7 * excess
                    + 1.18 * (1.0 - cosine)
                    + 0.28 * abs(clearance[j] - radii[particle]) / (radii[particle] + 0.2)
                    + 0.24 / (0.2 + clearance[j])
                    + 0.65 * max(0.0, (geodesic[j] - geodesic[i]) / step_length)
                )
                score[k] = loss / step_length
                options[k] = j
                if score[k] < best:
                    best = score[k]
                k += 1
            if k == 0:
                raise RuntimeError("A particle reached a foreground point without a downhill step.")
            total = 0.0
            for m in range(k):
                total += np.exp((best - score[m]) * 4.0)
            draw = np.random.random() * total
            pick = k - 1
            for m in range(k):
                draw -= np.exp((best - score[m]) * 4.0)
                if draw <= 0:
                    pick = m
                    break
            j = options[pick]
            step_length = np.sqrt(np.sum((positions[i] - positions[j]) ** 2))
            direction = (
                0.75 * tangents[particle] + 0.25 * (positions[j] - positions[i]) / step_length
            )
            tangents[particle] = direction / np.sqrt(np.sum(direction * direction))
            radii[particle] = 0.8 * radii[particle] + 0.2 * clearance[j]
            losses[particle] += step_length * score[pick]
            stage[particle] += step_length * (score[pick] - 0.24 / (0.2 + clearance[j]))
            here[particle] = j
        if done:
            step -= 1
            break
        if step % 6 == 0:
            w = np.exp(-2.1 * (stage - stage.min()))
            acc = w.cumsum()
            offset = np.random.random()
            ids = np.searchsorted(
                acc, (np.arange(particle_count) + offset) * (acc[-1] / particle_count)
            )
            ids[0] = np.argmin(losses)
            parents[step] = ids
            here = here[ids]
            tangents = tangents[ids]
            radii = radii[ids]
            losses = losses[ids]
            stage[:] = 0.0
            resamples += 1
        else:
            parents[step] = np.arange(particle_count)
        history[step] = here
    # Carry the least-cost sampled ancestry to the assembler.
    particle = np.argmin(losses)
    route = np.empty(step + 1, np.int32)
    for s in range(step, 0, -1):
        route[s] = history[s, particle]
        particle = parents[s, particle]
    route[0] = tip
    return route[: np.argmax(route == origin) + 1], resamples


def cumulative_length(points):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def trace_component(
    ijk, positions, graph, medial, clearance, origin, config: ReconstructionConfig, fragment=False
):
    """Track all candidates before assigning any branch order."""
    geodesic = dijkstra(graph, indices=origin)
    potential = dijkstra(medial, indices=origin)
    bars, peak = shrink_boundary(
        graph.indptr, graph.indices, geodesic, np.argsort(-geodesic, kind="stable")
    )
    bars.append((peak, origin, -1))
    bars.sort(key=lambda bar: (geodesic[bar[1]] - geodesic[bar[0]], bar[0]))
    records = []
    paths = []
    for tip, saddle, elder in bars:
        life = geodesic[tip] - geodesic[saddle]
        ev = dict(
            tip=int(tip),
            merge=int(saddle) if elder >= 0 else None,
            elder=int(elder) if elder >= 0 else None,
            birth_mm=round(geodesic[tip], 5),
            extent_mm=round(life, 5),
            state="below threshold",
        )
        records.append(ev)
        if life < config.persistence_mm and (elder >= 0 or fragment):
            continue
        route, resample_count = track_inward(
            positions,
            clearance,
            geodesic,
            potential,
            medial.indptr,
            medial.indices,
            medial.data,
            int(tip),
            int(origin),
            config.particles,
            config.seed + int(tip),
        )
        if route[0] != tip or route[-1] != origin or np.any(np.diff(potential[route]) >= 0):
            raise RuntimeError("Invalid inward trajectory or non-decreasing potential.")
        ev.update(resamples=int(resample_count), state="tracked")
        paths.append((ev, route))
    # Sample every trajectory before assembling any shared path. No designated primary.
    # Node IDs are distinct from voxel IDs to permit coincident tracks at brief contacts.
    nodes = [int(origin)]
    parent = [-1]
    risk = set()
    contacts = []
    for ev, route in paths:
        line = positions[route]
        length = cumulative_length(line)
        node_voxels = np.asarray(nodes)
        dist, match = cKDTree(positions[node_voxels]).query(line)
        matched = node_voxels[match]
        # Join only at an identical voxel or one foreground edge, with a sustained
        # shared proximal corridor. The test looks ahead along the full trajectory.
        close = np.max(np.abs(ijk[route] - ijk[matched]), axis=1) <= 1
        valid = np.flatnonzero(
            close & ((potential[matched] < potential[route] - 1e-7) | (matched == route))
        )
        join = len(route) - 1
        skipped = []
        for a in valid:
            b = min(len(route) - 1, np.searchsorted(length, length[a] + 2.8))
            tol = np.clip(clearance[route[a : b + 1]] * 0.80, 0.58, 1.45)
            if np.mean(dist[a : b + 1] <= tol) >= 0.83 and dist[b] <= tol[-1]:
                join = int(a)
                break
            if dist[a] < 1e-7:
                skipped.append(int(a))
        anchor = int(match[join])
        if len(nodes) == 1:
            join = len(route) - 1
            anchor = 0
        selected = route[: join + int(route[join] != nodes[anchor])]
        if not len(selected) or (length[join] < config.min_arm_mm and len(nodes) > 1):
            ev["state"] = "short overlap"
            continue
        ev.update(state="retained", attachment_voxel=nodes[anchor], short_contact=bool(skipped))
        if skipped:
            contacts.append(int(route[skipped[0]]))
        for a in selected[::-1]:
            parent.append(anchor)
            nodes.append(int(a))
            anchor = len(nodes) - 1
            if skipped and int(a) == int(route[skipped[0]]):
                risk.add(anchor)
        ev["end_node"] = anchor
    return np.asarray(nodes), np.asarray(parent), risk, records, contacts
