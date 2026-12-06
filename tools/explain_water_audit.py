"""
Explain an export's water audit: why river walks leave their corridor, and what
the unexplained depressions are. Reads only the export, so it costs seconds, not
an export.

    python tools/explain_water_audit.py exports/norefjell-base-ground [--out DIR] [--pictures 24]

Writes `explain.json` (counts by cause plus every finding with its numbers) and,
with --pictures, one PNG crop per finding for the worst ones, into DIR
(default: <export>/audit_explained).

Rivers: each walk the audit flagged `leaves_corridor` is traced again with the
audit's own rule, recording the path. The exit is the last water sample on it and
the land sample after. The walk is then continued past the corridor to see where
the water would actually go: back into the river further down (a short cut over
low land beside the channel), into another river or lake, or into a pit.

Depressions: every candidate the audit counts (not only the listed ones), by
what the spill crosses (river, lake, land, map edge) and whether river samples
lie inside.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kvterrain import exports, hierarchy as H, rivernet, wateraudit  # noqa: E402

DRY, LAKE, RIVER, OCEAN = 0, 1, 2, 3
NEIGHBOURS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
CONTINUE_STEPS = 2000


def read_rivers_bin(path: str) -> tuple[list, float, float]:
    segs = []
    with open(path, "rb") as fh:
        (magic, _v, _epsg, ox, oy, _stride, nseg, _nv, _r) = struct.unpack(
            "<8sIIddfIII", fh.read(48))
        if magic != rivernet.BIN_MAGIC:
            raise ValueError(f"bad magic {magic!r}")
        for _ in range(nseg):
            (sid, strekn, _vatn, order, down, _q, width, _node) = struct.unpack(
                "<IqqHiffI", fh.read(38))
            (nup,) = struct.unpack("<H", fh.read(2))
            up = list(np.frombuffer(fh.read(4 * nup), dtype="<u4"))
            for _f in range(2):
                (n,) = struct.unpack("<B", fh.read(1))
                fh.read(n)
            (nsp,) = struct.unpack("<H", fh.read(2))
            spans = [struct.unpack("<IIH", fh.read(10)) for _ in range(nsp)]
            fh.read(16)
            (nv,) = struct.unpack("<I", fh.read(4))
            v = np.frombuffer(fh.read(16 * nv), dtype="<f4").reshape(nv, 4)
            segs.append(SimpleNamespace(
                seg_id=int(sid), strekn_lnr=None if strekn < 0 else int(strekn),
                order=int(order), downstream=None if down < 0 else int(down),
                upstream=[int(u) for u in up], width_m=float(width),
                lake_spans=spans,
                xy=np.stack([v[:, 0] + ox, v[:, 1] + oy], 1).astype(np.float64),
                level=v[:, 3].astype(np.float64), n=int(nv)))
    return segs, ox, oy


class Grid:
    def __init__(self, exp: exports.Export, ox: float, oy: float):
        self.exp = exp
        self.codes = exp.read_level_u16("height", 0)
        self.SY, self.SX = self.codes.shape
        hmin, hmax = exp.height_range
        self.q = (hmax - hmin) / 65535.0
        self.h = exp.read_heights(0)
        self.surf = exp.read_surface(0)
        self.cls, self.lake_id = exp.read_water_id(0)
        self.sp = float(exp.manifest["leaf_spacing_m"])
        self.plan = SimpleNamespace(origin_x=ox, origin_y=oy, spacing_m=self.sp,
                                    samples_x=self.SX, samples_y=self.SY)

    def rc(self, cell: int) -> tuple[int, int]:
        return divmod(int(cell), self.SX)

    def xy(self, cell: int) -> list:
        r, c = self.rc(cell)
        return [round(self.plan.origin_x + c * self.sp, 1),
                round(self.plan.origin_y + (self.SY - 1 - r) * self.sp, 1)]

    def world_rc(self, xy: np.ndarray) -> np.ndarray:
        r, c = rivernet.world_to_grid(self.plan, xy[:, 0], xy[:, 1])
        return np.stack([r, c], 1)


# --------------------------------------------------------------------------- #
# Rivers                                                                       #
# --------------------------------------------------------------------------- #

def _step(g: Grid, cur: int, nodes, labels, leaf_max: int):
    """One step of the audit's walk (`wateraudit._walk_rivers`). Returns
    (next_cell, steps it counts as) or (None, 'pit' | 'flat_stall')."""
    codes = g.codes
    r, c = g.rc(cur)
    h = float(codes[r, c])
    best, best_drop = -1, 0.0
    for dr, dc in NEIGHBOURS:
        rr, cc = r + dr, c + dc
        if not (0 <= rr < g.SY and 0 <= cc < g.SX):
            continue
        d = h - float(codes[rr, cc])
        if d <= 0:
            continue
        if dr and dc:
            d /= np.sqrt(2.0)
        if d > best_drop:
            best_drop, best = d, rr * g.SX + cc
    if best >= 0:
        return best, 1
    l = int(labels[r, c])
    if 1 <= l <= leaf_max and nodes["floor_code"][l] == h and nodes["spill_code"][l] > h:
        return None, "pit"
    # Cross the flat to the nearest sample with a lower neighbour, as the audit does.
    seen = {cur}
    queue = [cur]
    read = 0
    while read < len(queue) and len(queue) < wateraudit.FLAT_SEARCH_CELLS:
        j = queue[read]
        read += 1
        rj, cj = g.rc(j)
        for dr, dc in NEIGHBOURS:
            rr, cc = rj + dr, cj + dc
            if not (0 <= rr < g.SY and 0 <= cc < g.SX):
                continue
            if codes[rr, cc] < h:
                return j, len(queue)
            k = rr * g.SX + cc
            if codes[rr, cc] == h and k not in seen:
                seen.add(k)
                queue.append(k)
    return None, "flat_stall"


def _vertex_geometry(g: Grid, seg, cell: int) -> dict:
    """Where `cell` lies against the segment: nearest vertex, distance, and whether
    it is across the channel from that vertex or ahead of / behind it."""
    vrc = g.world_rc(seg.xy)
    r, c = g.rc(cell)
    d = np.hypot(vrc[:, 0] - r, vrc[:, 1] - c)
    k = int(np.argmin(d))
    a, b = max(k - 1, 0), min(k + 1, seg.n - 1)
    t = vrc[b] - vrc[a]
    tn = float(np.hypot(*t)) or 1.0
    off = np.array([r, c], dtype=np.float64) - vrc[k]
    along = float(off @ t) / tn
    across = abs(float(off[0] * t[1] - off[1] * t[0])) / tn
    near_lake = any(a0 - 3 <= k <= b0 + 3 for a0, b0, _ in seg.lake_spans)
    where = ("start" if k <= 2 else "end" if k >= seg.n - 3 else
             "lake_band" if near_lake else "mid")
    return {"vertex": k, "vertex_of": seg.n, "where": where,
            "dist_samples": round(float(d[k]), 2),
            "along_samples": round(along, 2), "across_samples": round(across, 2),
            "direction": "across" if abs(along) <= across else
                         ("ahead" if along > 0 else "behind"),
            "vertex_level_m": round(float(seg.level[k]), 3)}


def _chain(segs_by_id: dict, sid: int, hops: int = 8) -> set:
    out, s = {sid}, segs_by_id.get(sid)
    for _ in range(hops):
        if s is None or s.downstream is None:
            break
        out.add(s.downstream)
        s = segs_by_id.get(s.downstream)
    return out


def explain_rivers(g: Grid, segs: list, audit: dict, nodes, labels, leaf_max) -> dict:
    from scipy.ndimage import binary_dilation

    wet = g.cls != DRY
    corridor = binary_dilation(wet, structure=np.ones((3, 3), bool))
    near_lake = binary_dilation(g.cls == LAKE, structure=np.ones((3, 3), bool),
                                iterations=2)
    by_id = {s.seg_id: s for s in segs}
    # Which segment owns a wet sample: nearest vertex of any segment, for rejoins.
    from scipy.spatial import cKDTree
    all_rc = np.concatenate([g.world_rc(s.xy) for s in segs])
    all_sid = np.concatenate([np.full(s.n, s.seg_id) for s in segs])
    tree = cKDTree(all_rc)

    rows = []
    mismatched = 0
    for f in audit["rivers"]:
        if f["status"] != "leaves_corridor":
            continue
        s = by_id.get(f["segment_id"])
        if s is None:
            continue
        ri, ci = rivernet._nearest_idx(g.plan, s.xy)
        in_lake = np.zeros(s.n, dtype=bool)
        for a, b, _ in s.lake_spans:
            in_lake[a:b + 1] = True
        open_idx = np.flatnonzero(~in_lake)
        if open_idx.size < 2:
            continue
        cur = int(ri[open_idx[0]]) * g.SX + int(ci[open_idx[0]])
        er, ec = int(ri[-1]), int(ci[-1])
        path = [cur]
        stop = None
        steps = 0
        while True:
            r, c = g.rc(cur)
            if abs(r - er) <= 1 and abs(c - ec) <= 1:
                break
            if near_lake[r, c] or r in (0, g.SY - 1) or c in (0, g.SX - 1):
                break
            if steps >= 3 * s.n + 10:
                break
            if not corridor[r, c]:
                stop = cur
                break
            nxt, n = _step(g, cur, nodes, labels, leaf_max)
            if nxt is None:
                break
            cur = nxt
            steps += n
            path.append(cur)
        if stop is None or g.xy(stop) != [round(v, 1) for v in f["xy"]]:
            mismatched += 1
            if stop is None:
                continue
        # The exit: last wet sample on the path, and the land sample after it.
        wet_i = [i for i, p in enumerate(path) if wet[g.rc(p)]]
        if not wet_i:
            exit_wet, first_land = None, path[0]
        else:
            k = wet_i[-1]
            exit_wet, first_land = path[k], path[min(k + 1, len(path) - 1)]
        rec = {"segment_id": s.seg_id, "order": s.order, "stop_xy": g.xy(stop),
               "steps_before_exit": len(path) - 1,
               "starts_on_land": not wet[g.rc(path[0])]}
        lr, lc = g.rc(first_land)
        rec["land_xy"] = g.xy(first_land)
        rec["land_m"] = round(float(g.h[lr, lc]), 3)
        geo = _vertex_geometry(g, s, first_land)
        rec.update(geo)
        rec["land_below_vertex_level_m"] = round(geo["vertex_level_m"] - float(g.h[lr, lc]), 3)
        if exit_wet is not None:
            wr, wc = g.rc(exit_wet)
            gw, sw = float(g.h[wr, wc]), float(g.surf[wr, wc])
            rec["exit_class"] = {LAKE: "lake", RIVER: "river", OCEAN: "ocean"}[int(g.cls[wr, wc])]
            rec["exit_ground_m"] = round(gw, 3)
            rec["exit_surface_m"] = None if not np.isfinite(sw) else round(sw, 3)
            if not np.isfinite(sw):
                rec["exit_sample"] = "no_surface"
            elif gw > sw + 2 * g.q:
                rec["exit_sample"] = "bank_above_level"
            elif gw < sw - 2 * g.q - 0.05:
                rec["exit_sample"] = "below_level"
            else:
                rec["exit_sample"] = "at_level"
            rec["land_below_exit_surface_m"] = (None if not np.isfinite(sw)
                                                else round(sw - float(g.h[lr, lc]), 3))
        # Past the corridor: where does the water go?
        cur, n, fate = stop, 0, "still_going"
        after = []
        own = _chain(by_id, s.seg_id)
        while n < CONTINUE_STEPS:
            r, c = g.rc(cur)
            if wet[r, c]:
                _, j = tree.query([r, c])
                sid = int(all_sid[j])
                fate = ("rejoins_own_river" if sid in own else
                        "reaches_lake" if g.cls[r, c] == LAKE else "reaches_other_river")
                break
            if r in (0, g.SY - 1) or c in (0, g.SX - 1):
                fate = "map_edge"
                break
            nxt, why = _step(g, cur, nodes, labels, leaf_max)
            if nxt is None:
                fate = why
                break
            cur = nxt
            n += 1
            after.append(cur)
        rec["after_exit"] = fate
        rec["after_exit_steps"] = n
        rec["after_exit_xy"] = g.xy(cur)
        if fate == "pit":
            l = int(labels.ravel()[cur])
            rec["pit_depth_m"] = round(float(nodes["spill_m"][l] - nodes["floor_m"][l]), 3)
        rec["_path"] = (path, after)
        rows.append(rec)
    return {"rows": rows, "retrace_mismatched": mismatched}


# --------------------------------------------------------------------------- #
# Depressions                                                                  #
# --------------------------------------------------------------------------- #

def explain_depressions(g: Grid, nodes, labels, header) -> dict:
    hier = SimpleNamespace(nodes=nodes, node_count=int(nodes.shape[0]),
                           height_min=g.exp.height_range[0],
                           height_max=g.exp.height_range[1],
                           samples_x=g.SX, samples_y=g.SY)
    hier.cell_xy = lambda plan, cell: H.Hierarchy.cell_xy(hier, plan, cell)
    tin, tout = H.subtree_intervals(nodes)
    rows, total, joins = wateraudit.unexplained_depressions(
        g.plan, hier, tin, tout, limit=10 ** 9)
    # Samples of each node's subtree: sort samples by their leaf's tin.
    lab = labels.ravel().astype(np.int64)
    key = tin[lab]
    order = np.argsort(key, kind="stable")
    key_sorted = key[order]
    cls = g.cls.ravel()
    for rec in rows:
        v = rec["node_id"]
        lo, hi = np.searchsorted(key_sorted, [tin[v], tout[v]])
        cells = order[lo:hi]
        rec["river_samples"] = int((cls[cells] == RIVER).sum())
        rec["lake_samples"] = int((cls[cells] == LAKE).sum())
        sc = int(nodes["spill_cell"][v])
        r, c = g.rc(sc)
        win = g.cls[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2]
        if r in (0, g.SY - 1) or c in (0, g.SX - 1):
            over = "map_edge"
        elif (win == RIVER).any():
            over = "river"
        elif (win == LAKE).any():
            over = "lake"
        else:
            over = "land"
        rec["spill_over"] = over
        fr, fc = g.rc(int(nodes["floor_cell"][v]))
        rec["floor_class"] = ["dry", "lake", "river", "ocean"][int(g.cls[fr, fc])]
        sw = float(g.surf[r, c]) if np.isfinite(g.surf[r, c]) else None
        rec["surface_at_spill_m"] = None if sw is None else round(sw, 3)
        rec["kind"] = (
            "river_dams_land" if over == "river" and rec["floor_class"] == "dry"
            else "river_runs_into_it" if rec["river_samples"]
            else "spills_over_land" if over == "land"
            else over)
    return {"rows": rows, "total": total, "joins_lake": joins}


# --------------------------------------------------------------------------- #
# Report                                                                       #
# --------------------------------------------------------------------------- #

def _count(rows: list, key: str) -> dict:
    out: dict = {}
    for r in rows:
        out[str(r.get(key))] = out.get(str(r.get(key)), 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def _pct(vals) -> dict:
    a = np.asarray([v for v in vals if v is not None], dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    p = np.percentile(a, [10, 50, 90])
    return {"n": int(a.size), "p10": round(p[0], 3), "median": round(p[1], 3),
            "p90": round(p[2], 3), "max": round(float(a.max()), 3)}


def _picture(g: Grid, path_cells, marks, centre: int, out: str, half: int = 40):
    from PIL import Image

    r0, c0 = g.rc(centre)
    rs, re = max(r0 - half, 0), min(r0 + half + 1, g.SY)
    cs, ce = max(c0 - half, 0), min(c0 + half + 1, g.SX)
    h = g.h[rs:re, cs:ce].astype(np.float64)
    lo, hi = np.percentile(h, [2, 98])
    grey = np.clip((h - lo) / max(hi - lo, 1e-3), 0, 1)
    img = np.stack([grey * 200 + 30] * 3, -1)
    cl = g.cls[rs:re, cs:ce]
    img[cl == RIVER] = img[cl == RIVER] * 0.4 + np.array([40, 120, 255]) * 0.6
    img[cl == LAKE] = img[cl == LAKE] * 0.4 + np.array([20, 60, 200]) * 0.6
    for p in path_cells:
        r, c = g.rc(p)
        if rs <= r < re and cs <= c < ce:
            img[r - rs, c - cs] = [255, 0, 255]
    for p, colour in marks:
        r, c = g.rc(p)
        if rs <= r < re and cs <= c < ce:
            img[r - rs, c - cs] = colour
    Image.fromarray(img.astype(np.uint8)).resize(
        ((ce - cs) * 6, (re - rs) * 6), Image.NEAREST).save(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--out")
    ap.add_argument("--pictures", type=int, default=0)
    a = ap.parse_args()

    exp = exports.load(a.export)
    out = a.out or os.path.join(exp.root, "audit_explained")
    os.makedirs(out, exist_ok=True)
    audit = json.load(open(os.path.join(exp.root, wateraudit.AUDIT_FILE)))
    segs, ox, oy = read_rivers_bin(
        os.path.join(exp.root, exp.manifest["water_vector"]["rivers"]["file"]))
    g = Grid(exp, ox, oy)
    header, nodes = H.read_hierarchy_bin(os.path.join(exp.root, "hierarchy.bin"))
    labels = exp.read_level("labels", 0)
    leaf_max = int(header["leaf_count"])

    riv = explain_rivers(g, segs, audit, nodes, labels, leaf_max)
    dep = explain_depressions(g, nodes, labels, header)
    rr, dr = riv["rows"], dep["rows"]
    # Which exits end in an unexplained depression.
    dep_nodes = {d["node_id"] for d in dr}
    tin, tout = H.subtree_intervals(nodes)
    for r in rr:
        if r["after_exit"] != "pit":
            continue
        x, y = r["after_exit_xy"]
        cell = int(round((oy + (g.SY - 1) * g.sp - y) / g.sp)) * g.SX + int(round((x - ox) / g.sp))
        t = tin[int(labels.ravel()[cell])]
        r["pit_in_unexplained_depression"] = any(
            tin[v] <= t < tout[v] for v in dep_nodes)

    summary = {
        "export": exp.root,
        "audit_summary": audit["summary"],
        "rivers": {
            "leaves_corridor": len(rr),
            "retrace_mismatched": riv["retrace_mismatched"],
            "starts_on_land": sum(r["starts_on_land"] for r in rr),
            "exit_sample": _count(rr, "exit_sample"),
            "exit_class": _count(rr, "exit_class"),
            "where_on_segment": _count(rr, "where"),
            "direction_from_vertex": _count(rr, "direction"),
            "after_exit": _count(rr, "after_exit"),
            "pit_in_unexplained_depression": sum(bool(r.get("pit_in_unexplained_depression")) for r in rr),
            "land_below_exit_surface_m": _pct(r.get("land_below_exit_surface_m") for r in rr),
            "land_below_vertex_level_m": _pct(r["land_below_vertex_level_m"] for r in rr),
            "after_exit_steps_when_rejoining": _pct(
                r["after_exit_steps"] for r in rr if r["after_exit"] == "rejoins_own_river"),
            "by_order": _count(rr, "order"),
        },
        "depressions": {
            "total": dep["total"], "joining_a_lake": dep["joins_lake"],
            "kind": _count(dr, "kind"),
            "spill_over": _count(dr, "spill_over"),
            "floor_class": _count(dr, "floor_class"),
            "depth_m_by_kind": {k: _pct(d["depth_m"] for d in dr if d["kind"] == k)
                                for k in _count(dr, "kind")},
            "area_m2_by_kind": {k: _pct(d["area_m2"] for d in dr if d["kind"] == k)
                                for k in _count(dr, "kind")},
        },
    }
    paths = {id(r): r.pop("_path") for r in rr}
    doc = {"summary": summary, "rivers": rr, "depressions": dr}
    with open(os.path.join(out, "explain.json"), "w") as fh:
        json.dump(doc, fh, indent=1)
    print(json.dumps(summary, indent=1))

    if a.pictures:
        worst = sorted(rr, key=lambda r: -(r.get("land_below_exit_surface_m") or 0))
        for i, r in enumerate(worst[:a.pictures]):
            x, y = r["land_xy"]
            cell = int(round((oy + (g.SY - 1) * g.sp - y) / g.sp)) * g.SX + int(round((x - ox) / g.sp))
            path, after = paths[id(r)]
            _picture(g, path, [(p, [0, 255, 255]) for p in after] + [(cell, [255, 255, 0])],
                     cell,
                     os.path.join(out, f"river_{i:02d}_seg{r['segment_id']}.png"))
        for i, d in enumerate(dr[:a.pictures]):
            v = d["node_id"]
            _picture(g, [], [(int(nodes["floor_cell"][v]), [255, 255, 0]),
                             (int(nodes["spill_cell"][v]), [255, 0, 0])],
                     int(nodes["floor_cell"][v]),
                     os.path.join(out, f"depression_{i:02d}_{d['kind']}.png"), half=60)


if __name__ == "__main__":
    main()
