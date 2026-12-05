"""
Draw a base-ground export the way the runtime will, and compare it with an export
that has the trenches in heights.atlas (built before base ground):

    python tools/stamp_carve.py exports/norefjell-p4-carved exports/norefjell-river-layer

Line rivers get QuadRiverScatter.compute's StampChord at level 0: a capsule per
chord, each sample takes the profile of its nearest chord, a trapezoid of bank
slope tan(30 deg) inside a half width of max(w/2, half a sample) + 0.707 samples,
and a sample the centreline crosses always takes the bed. Chords inside a lake
span are skipped: a lake's bed is base ground. The cut fades out from full at
0.5 m above the chord's water surface to none at 1 m, so banks and steps stand.
Rivers N50 maps as areas take river_area_beds.bin's depth, subtracted before the
stamp, at full flow; their vertices carry bed = level, so the stamp cuts nothing
along them.
"""

from __future__ import annotations

import os
import struct
import sys

import numpy as np
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kvterrain import exports, rivernet  # noqa: E402

HALF_WIDTH_FLOOR = 0.5      # samples
TOUCH_REACH = 0.70711       # samples


def read_rivers(root: str):
    """(segments, widths): per segment a (n, 4) array of x, y (metres from the
    origin), bed, surface, and the lake-span mask; per segment the visual widths."""
    segs = []
    with open(os.path.join(root, rivernet.RIVERS_BIN_FILE), "rb") as fh:
        head = struct.unpack("<8sIIddfIII", fh.read(48))
        if head[0] != rivernet.BIN_MAGIC:
            raise ValueError("not a rivers.bin v2")
        for _ in range(head[6]):
            fh.read(38)
            (nup,) = struct.unpack("<H", fh.read(2))
            fh.read(4 * nup)
            for _s in range(2):
                (ln,) = struct.unpack("<B", fh.read(1))
                fh.read(ln)
            (nspan,) = struct.unpack("<H", fh.read(2))
            spans = [struct.unpack("<IIH", fh.read(10)) for _ in range(nspan)]
            fh.read(16)
            (n,) = struct.unpack("<I", fh.read(4))
            v = np.frombuffer(fh.read(16 * n), dtype="<f4").reshape(n, 4).astype(np.float64)
            in_lake = np.zeros(n, dtype=bool)
            for a, b, _lid in spans:
                in_lake[a:b + 1] = True
            segs.append((v, in_lake))
    widths = []
    path = os.path.join(root, rivernet.RIVER_WIDTHS_FILE)
    with open(path, "rb") as fh:
        _magic, _ver, nseg, _nv = struct.unpack("<8sIII", fh.read(20))
        for _ in range(nseg):
            _sid, n = struct.unpack("<II", fh.read(8))
            widths.append(np.frombuffer(fh.read(4 * n), dtype="<f4").astype(np.float64))
    return segs, widths


@njit(cache=True)
def _stamp(near, target, surf, chords, pass_):
    SY, SX = near.shape
    for k in range(chords.shape[0]):
        ax, ay, az, aw, ra, bx, by, bz, bw, rb = chords[k]
        abx, aby = bx - ax, by - ay
        ab2 = abx * abx + aby * aby
        reach = max(max(ra, rb), 0.70711)
        x0 = max(int(np.ceil(min(ax, bx) - reach)), 0)
        y0 = max(int(np.ceil(min(ay, by) - reach)), 0)
        x1 = min(int(np.floor(max(ax, bx) + reach)), SX - 1)
        y1 = min(int(np.floor(max(ay, by) + reach)), SY - 1)
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                t = 0.0
                if ab2 > 1e-12:
                    t = ((x - ax) * abx + (y - ay) * aby) / ab2
                    t = min(max(t, 0.0), 1.0)
                dx = ax + abx * t - x
                dy = ay + aby * t - y
                d = np.sqrt(dx * dx + dy * dy)
                half = ra + (rb - ra) * t
                crossed = abs(dx) <= 0.5 and abs(dy) <= 0.5
                if d > half and not crossed:
                    continue
                if pass_ == 0:
                    if d < near[y, x]:
                        near[y, x] = d
                    continue
                if d > near[y, x] + 1.0 / 32.0:
                    continue
                surface = aw + (bw - aw) * t
                cut = max(surface - (az + (bz - az) * t), 0.0)
                if cut <= 0.0:
                    continue
                bed = surface - cut
                # Bank slope in samples per sample: heights here are in samples too.
                bottom = max(half - cut / 0.5773502691896257, 0.0)
                bank = cut / max(half - bottom, 1e-3)
                tg = bed if d > half else bed + max(d - bottom, 0.0) * bank
                if tg < target[y, x]:
                    target[y, x] = tg
                    surf[y, x] = surface


def stamp(shape, origin_top_row_y: float, spacing: float, segs, widths) -> np.ndarray:
    """(target, surface) per sample in metres: the trench and the water surface of
    the chord that cut it, +inf where no chord reaches."""
    rows = []
    for (v, in_lake), w in zip(segs, widths):
        if v.shape[0] < 2:
            continue
        keep = ~(in_lake[:-1] | in_lake[1:])
        if not keep.any():
            continue
        col = v[:, 0] / spacing
        row = (origin_top_row_y - v[:, 1]) / spacing
        r = np.maximum(0.5 * w / spacing, HALF_WIDTH_FLOOR) + TOUCH_REACH
        z = v[:, 2] / spacing
        s = v[:, 3] / spacing
        a = np.stack([col[:-1], row[:-1], z[:-1], s[:-1], r[:-1],
                      col[1:], row[1:], z[1:], s[1:], r[1:]], axis=1)[keep]
        rows.append(a)
    chords = np.concatenate(rows) if rows else np.zeros((0, 10))
    near = np.full(shape, np.inf, dtype=np.float32)
    target = np.full(shape, np.inf, dtype=np.float32)
    surf = np.full(shape, np.inf, dtype=np.float32)
    _stamp(near, target, surf, chords, 0)
    _stamp(near, target, surf, chords, 1)
    del near
    target *= spacing
    surf *= spacing
    return target, surf


def _pct(a: np.ndarray) -> str:
    if a.size == 0:
        return "n=0"
    p = np.percentile(a, [5, 50, 95])
    return f"n={a.size} p5={p[0]:.3f} median={p[1]:.3f} p95={p[2]:.3f}"


WALL_FULL_M = 0.5
WALL_NONE_M = 1.0


def measure(carved_root: str, base_root: str) -> dict:
    carved_exp, base_exp = exports.load(carved_root), exports.load(base_root)
    spacing = float(base_exp.manifest["leaf_spacing_m"])
    base = base_exp.read_heights(0)
    SY, SX = base.shape
    # rivers.bin's y is metres north of the origin, the grid's south edge.
    top = (SY - 1) * spacing
    segs, widths = read_rivers(base_root)
    # The runtime subtracts the area bed before the stamp.
    area, _ = base_exp.read_area_beds()
    in_area = np.isfinite(area)
    ground = np.where(in_area, base - area, base)
    del area
    target, surf = stamp(base.shape, top, spacing, segs, widths)
    above = ground - surf
    del surf
    cover = np.clip((WALL_NONE_M - above) / (WALL_NONE_M - WALL_FULL_M), 0.0, 1.0)
    del above
    cut = np.where(np.isfinite(target), cover * np.maximum(ground - target, 0.0), 0.0)
    del target, cover
    stamp_cut = base - (ground - cut)
    del cut, ground
    carved = carved_exp.read_heights(0)
    exporter_cut = np.maximum(base - carved, 0.0)
    del carved
    cls, _ = base_exp.read_water_id(0)
    off_lake = cls != 1
    del cls
    either = ((stamp_cut > 0.01) | (exporter_cut > 0.01)) & off_lake
    both = (stamp_cut > 0.01) & (exporter_cut > 0.01) & off_lake
    only_exp = (exporter_cut > 0.01) & (stamp_cut <= 0.01) & off_lake
    only_stamp = (stamp_cut > 0.01) & (exporter_cut <= 0.01) & off_lake
    diff = (stamp_cut - exporter_cut)[either]
    area_diff = np.abs(stamp_cut - exporter_cut)[either & in_area]
    line_diff = np.abs(stamp_cut - exporter_cut)[either & ~in_area]
    return {
        "abs_difference_area_rivers_m": _pct(area_diff),
        "abs_difference_line_rivers_m": _pct(line_diff),
        "samples_cut_by_either": int(either.sum()),
        "cut_by_both": int(both.sum()),
        "cut_by_exporter_only": int(only_exp.sum()),
        "cut_by_stamp_only": int(only_stamp.sum()),
        "stamp_minus_exporter_cut_m": _pct(diff),
        "abs_difference_m": _pct(np.abs(diff)),
        "exporter_cut_where_stamp_missed_m": _pct(exporter_cut[only_exp]),
        "stamp_cut_where_exporter_did_not_m": _pct(stamp_cut[only_stamp]),
        "exporter_cut_where_both_m": _pct(exporter_cut[both]),
        "stamp_cut_where_both_m": _pct(stamp_cut[both]),
    }


if __name__ == "__main__":
    for k, v in measure(sys.argv[1], sys.argv[2]).items():
        print(f"{k:40s} {v}")
