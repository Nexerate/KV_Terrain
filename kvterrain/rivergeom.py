"""
kvterrain.rivergeom
===================

Small geometry helpers on the traced river network, shared by `riverbed` and
`thalweg`. They live apart from `riverbed` so a module that needs only these
does not depend on the whole downhill profile (the exporter's stage cache keys
a stage by the source of every module it can reach).
"""

from __future__ import annotations

import numpy as np

# The runtime's carved strip reaches this far past the modelled half-width, in
# cells (a diagonal sample's half-diagonal).
MASK_EDGE_DIAGONAL_CELLS = 0.70711


def _topological_order(segments: list) -> tuple[list, int]:
    """Upstream-first order over downstream links. Segments caught in a cycle are
    appended in id order afterwards; the count is returned so it gets reported."""
    by_id = {s.seg_id: s for s in segments}
    indeg = {s.seg_id: 0 for s in segments}
    for s in segments:
        if s.downstream is not None and s.downstream in indeg:
            indeg[s.downstream] += 1
    ready = [sid for sid in sorted(indeg) if indeg[sid] == 0]
    order: list = []
    head = 0
    while head < len(ready):
        sid = ready[head]
        head += 1
        order.append(sid)
        d = by_id[sid].downstream
        if d is not None and d in indeg:
            indeg[d] -= 1
            if indeg[d] == 0:
                ready.append(d)
    placed = set(order)
    cyclic = [s.seg_id for s in segments if s.seg_id not in placed]
    return order + cyclic, len(cyclic)



def _vertex_normals(xy: np.ndarray) -> np.ndarray:
    """Unit normals from the chord spanning each vertex's two neighbours."""
    p = np.asarray(xy, dtype=np.float64)
    n = p.shape[0]
    out = np.empty_like(p)
    if n == 0:
        return out
    if n == 1:
        out[0] = (0.0, 1.0)
        return out
    a = np.maximum(np.arange(n) - 1, 0)
    b = np.minimum(np.arange(n) + 1, n - 1)
    t = p[b] - p[a]
    length = np.hypot(t[:, 0], t[:, 1])
    good = length > 1e-9
    t[good] /= length[good, None]
    t[~good] = (1.0, 0.0)
    out[:, 0] = -t[:, 1]
    out[:, 1] = t[:, 0]
    return out
