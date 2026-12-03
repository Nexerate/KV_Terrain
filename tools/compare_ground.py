"""
Compare two exports of the same dataset, typically one with river trenches in
heights.atlas (built before base ground) and one on base ground. Prints lake
status, how far lakes stand above their spill, river pits, outflow heads, and how
many basins still need the runtime's fourth rule.

    python tools/compare_ground.py exports/norefjell exports/norefjell-base
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kvterrain import exports, hierarchy as H  # noqa: E402


def _flat(d: dict, pre: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{pre}{k}."))
        elif not isinstance(v, list):
            out[f"{pre}{k}"] = v
    return out


def _pct(a: np.ndarray) -> str:
    if a.size == 0:
        return "n=0"
    p = np.percentile(a, [50, 90, 99])
    return f"n={a.size} median={p[0]:.3f} p90={p[1]:.3f} p99={p[2]:.3f} max={a.max():.3f}"


def _lakes(exp: exports.Export) -> dict:
    lakes = json.load(open(os.path.join(exp.root, "lakes.json")))["lakes"]
    return {int(l["lake_id"]): float(l["authored_level_m"]) for l in lakes
            if l.get("authored_level_m") is not None}


def measure(root: str) -> dict:
    exp = exports.load(root)
    audit = json.load(open(os.path.join(root, "water_audit.json")))
    _, nodes = H.read_hierarchy_bin(os.path.join(root, "hierarchy.bin"))
    man = exp.manifest.get("water_surface", {})
    res = {"summary": _flat(audit["summary"]),
           "base_ground": man.get("base_ground"),
           "nodes": int(nodes.shape[0])}

    lakes = audit["lakes"]
    above = np.array([l["above_spill_m"] for l in lakes
                      if l.get("above_spill_m") is not None], dtype=np.float64)
    res["lake_level_above_spill_m"] = _pct(above)
    res["lakes_more_than_5cm_above_spill"] = int((above > 0.05).sum())

    has = (nodes["flags"] & H.FLAG_HAS_SPILL) != 0
    # Outflow heads exist only in exports written before they were removed.
    if "outflow_head_m" in nodes.dtype.names:
        head = nodes["outflow_head_m"].astype(np.float64)[has]
    else:
        head = np.zeros(int(has.sum()))
    res["heads_over_1cm"] = int((head > 0.01).sum())
    res["heads_over_10cm"] = int((head > 0.10).sum())
    res["head_m_where_positive"] = _pct(head[head > 0.01])
    res["heads_capped"] = int(((nodes["flags"] & (1 << 7)) != 0).sum())

    # The fourth rule: a node that is not an authored lake, whose bare spill
    # stands above the lowest authored lake inside it.
    labels = exp.read_level("labels", 0)
    _, lake_id = exp.read_water_id(0)
    own = H.lake_sample_levels(nodes, labels, lake_id, _lakes(exp))
    del labels, lake_id
    low = H.lowest_authored_level_below(nodes, own)
    authored = (nodes["flags"] & H.FLAG_AUTHORED_LAKE) != 0
    spill = nodes["spill_m"].astype(np.float64)
    need = has & ~authored & np.isfinite(low) & (low < spill - 0.01)
    res["fourth_rule_nodes"] = int(need.sum())
    res["fourth_rule_excess_m"] = _pct(spill[need] - low[need])
    return res


def main(a: str, b: str) -> None:
    ra, rb = measure(a), measure(b)
    na, nb = os.path.basename(a.rstrip("/")), os.path.basename(b.rstrip("/"))
    print(f"{'':48s} {na:>28s} {nb:>28s}")
    keys = list(dict.fromkeys(list(ra["summary"]) + list(rb["summary"])))
    for k in keys:
        print(f"{k:48s} {str(ra['summary'].get(k, '')):>28s} {str(rb['summary'].get(k, '')):>28s}")
    for k in ("nodes", "lakes_more_than_5cm_above_spill", "heads_over_1cm",
              "heads_over_10cm", "heads_capped", "fourth_rule_nodes"):
        print(f"{k:48s} {ra[k]:>28} {rb[k]:>28}")
    for k in ("lake_level_above_spill_m", "head_m_where_positive", "fourth_rule_excess_m"):
        print(f"{k}\n  {na}: {ra[k]}\n  {nb}: {rb[k]}")
    print(f"base_ground ({nb}): {rb['base_ground']}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
