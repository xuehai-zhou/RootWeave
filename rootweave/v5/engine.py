"""Reconstruct the crown component and trace other components independently."""

from dataclasses import asdict

import numpy as np
from scipy.sparse.csgraph import connected_components, dijkstra

from .config import ReconstructionConfig
from .graph import network, xyz
from .hierarchy import hierarchy
from .tracking import trace_component


def infer(ijk: np.ndarray, crown: np.ndarray, config: ReconstructionConfig) -> dict:
    """Trace a validated foreground and return raw connected and detached paths."""
    crown_index = np.flatnonzero((ijk == crown).all(1)).item()
    positions, graph, weighted, clearance = network(ijk, config)
    component_count, component_ids = connected_components(graph)
    main = component_ids[crown_index]
    if np.count_nonzero(component_ids == main) < 2:
        raise ValueError("The crown must connect to at least one other foreground voxel.")
    sizes = np.bincount(component_ids)
    rows = []
    audit = []
    detached = 0
    for component in [main] + [
        i for i in np.argsort(-sizes) if i != main and sizes[i] >= config.min_fragment_voxels
    ]:
        members = np.flatnonzero(component_ids == component)
        local = graph[members][:, members]
        medial = weighted[members][:, members]
        is_detached = component != main
        if is_detached:
            origin = int(np.argmax(dijkstra(local, indices=0)))
            detached += 1
        else:
            origin = int(np.searchsorted(members, crown_index))
        nodes, parents, risk, records, contacts = trace_component(
            ijk[members],
            positions[members],
            local,
            medial,
            clearance[members],
            origin,
            config,
            is_detached,
        )
        base = "F" + str(detached) + "." if is_detached else "R"
        paths, forks = hierarchy(
            positions[members],
            ijk[members],
            clearance[members],
            nodes,
            parents,
            risk,
            base,
            is_detached,
            config,
        )
        rows.extend(paths)
        for ev in records:
            for field in ("tip", "merge", "elder", "attachment_voxel"):
                if ev.get(field) is not None:
                    ev[field] = int(members[ev[field]])
        audit.append(
            dict(
                component=base,
                voxel_count=len(members),
                origin=int(members[origin]),
                events=records,
                forks=forks,
                contacts=[int(members[i]) for i in contacts],
                branches=len(paths),
            )
        )
    meta = dict(
        crown_xyz_mm=positions[crown_index].tolist(),
        components=int(component_count),
        main_voxels=int(sizes[main]),
        detached_voxels=int(len(ijk) - sizes[main]),
        fragments_traced=sum(t["branches"] > 0 for t in audit[1:]),
        detached_voxels_in_untraced_components=int(
            len(ijk) - sum(t["voxel_count"] for t in audit if t["branches"])
        ),
        ambiguous_forks=int(
            sum(e["margin"] < config.continuation_margin for e in audit[0]["forks"])
        ),
        contacts=len(audit[0]["contacts"]),
        parameters=asdict(config),
    )
    if not rows or rows[0]["order"] == 0:
        raise ValueError("No rooted trajectory was retained.")
    if rows[0]["id"] != "R1" or not np.allclose(xyz(crown, config), rows[0]["path"][0]):
        raise RuntimeError("The first rooted path must start at the supplied crown.")
    return dict(meta=meta, branches=rows, components=audit)
