"""
The bed of every river N50 maps as an area, written beside rivers.bin.

Base ground fills an area river to its water level, as it does every river. The
runtime lowers it again by this file's depth times the flow factor of the
segment that owns each sample, so a drained area river fills in like a drained
line river. The owner is the segment of the nearest rivers.bin vertex inside
the area.

Layout (little endian):
  header  <8sIIIIIffIf  magic "KVRAREA1", version, block_size, blocks_x,
                        blocks_y, sample_count, spacing_m, depth_step_m,
                        block_count, reach_m
  block   <ii           block column from the west edge, block row from the
                        south edge, then block_size**2 u32 samples, row by row
                        from the block's south-west corner
  sample  0 outside an area river, else (seg_id + 1) << DEPTH_BITS | depth code,
          depth = code * depth_step_m below base ground

Leaf sample (i, j), counted east and north from the export's south-west origin,
lies at (i * spacing_m, j * spacing_m) in rivers.bin's origin-relative metres.
reach_m is the farthest any sample lies from a vertex of its segment.
"""

import os
import struct

import numpy as np

AREA_BEDS_FILE = "river_area_beds.bin"
MAGIC = b"KVRAREA1"
VERSION = 1
BLOCK = 16
DEPTH_BITS = 12
DEPTH_MAX_CODE = (1 << DEPTH_BITS) - 1
MAX_SEGMENT_ID = (1 << (32 - DEPTH_BITS)) - 2
MIN_DEPTH_STEP_M = 0.01
HEADER = "<8sIIIIIffIf"


def area_vertex_mask(plan, seg, area_idx: np.ndarray) -> np.ndarray:
    """Which of a segment's vertices sit on an area-river sample."""
    from . import rivernet

    if seg.xy.shape[0] == 0 or area_idx.size == 0:
        return np.zeros(seg.xy.shape[0], dtype=bool)
    r, c = rivernet._nearest_idx(plan, seg.xy)
    flat = r * plan.samples_x + c
    pos = np.minimum(np.searchsorted(area_idx, flat), area_idx.size - 1)
    return area_idx[pos] == flat


def assign_segments(plan, segments: list, area_idx: np.ndarray) -> tuple[np.ndarray, float]:
    """The seg_id owning each area sample, and the farthest any sample lies from
    its owner's vertex, in metres. -1 where no vertex lies inside any area."""
    from scipy.spatial import cKDTree

    owners = np.full(area_idx.size, -1, dtype=np.int64)
    if area_idx.size == 0:
        return owners, 0.0
    pts, ids = [], []
    for seg in segments:
        inside = area_vertex_mask(plan, seg, area_idx)
        if inside.any():
            pts.append(seg.xy[inside])
            ids.append(np.full(int(inside.sum()), int(seg.seg_id), dtype=np.int64))
    if not pts:
        return owners, 0.0
    tree = cKDTree(np.concatenate(pts))
    dist, nearest = tree.query(sample_xy(plan, area_idx))
    owners[:] = np.concatenate(ids)[nearest]
    return owners, float(dist.max())


def sample_xy(plan, flat_idx: np.ndarray) -> np.ndarray:
    """World (UTM metres) of leaf samples given by flat north-up index."""
    r, c = np.divmod(np.asarray(flat_idx, dtype=np.int64), plan.samples_x)
    return np.stack([plan.origin_x + c * plan.spacing_m,
                     plan.origin_y + (plan.samples_y - 1 - r) * plan.spacing_m], axis=1)


def pack_samples(depth: np.ndarray, owners: np.ndarray, step: float) -> np.ndarray:
    """u32 per sample; 0 where there is no depth or no owner."""
    code = np.clip(np.rint(depth / step), 0, DEPTH_MAX_CODE).astype(np.uint32)
    keep = (code > 0) & (owners >= 0)
    out = np.zeros(depth.shape, dtype="<u4")
    out[keep] = ((owners[keep].astype(np.uint32) + 1) << DEPTH_BITS) | code[keep]
    return out


def write_area_beds_bin(plan, area_idx: np.ndarray, depth: np.ndarray,
                        owners: np.ndarray, reach_m: float, path: str) -> dict:
    if owners.size and int(owners.max()) > MAX_SEGMENT_ID:
        raise ValueError(f"seg_id {int(owners.max())} does not fit in "
                         f"{32 - DEPTH_BITS} bits")
    depth_max = float(depth.max()) if depth.size else 0.0
    step = max(MIN_DEPTH_STEP_M, depth_max / DEPTH_MAX_CODE)
    packed = pack_samples(depth, owners, step)
    keep = packed != 0
    r, i = np.divmod(area_idx[keep].astype(np.int64), plan.samples_x)
    j = plan.samples_y - 1 - r
    values = packed[keep]

    blocks_x = -(-plan.samples_x // BLOCK)
    blocks_y = -(-plan.samples_y // BLOCK)
    key = (j // BLOCK) * blocks_x + (i // BLOCK)
    order = np.argsort(key, kind="stable")
    key, i, j, values = key[order], i[order], j[order], values[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]]) if key.size else np.zeros(0, int)
    ends = np.r_[starts[1:], key.size]

    with open(path, "wb") as fh:
        fh.write(struct.pack(HEADER, MAGIC, VERSION, BLOCK, blocks_x, blocks_y,
                             int(values.size), float(plan.spacing_m), float(step),
                             int(starts.size), float(reach_m)))
        for s, e in zip(starts, ends):
            bx, by = int(key[s] % blocks_x), int(key[s] // blocks_x)
            block = np.zeros(BLOCK * BLOCK, dtype="<u4")
            block[(j[s:e] - by * BLOCK) * BLOCK + (i[s:e] - bx * BLOCK)] = values[s:e]
            fh.write(struct.pack("<ii", bx, by))
            fh.write(block.tobytes())
    return {
        "file": os.path.basename(path),
        "format": "kvterrain-river-area-beds/1",
        "magic": MAGIC.decode("ascii"),
        "version": VERSION,
        "byte_order": "little_endian",
        "header_layout": HEADER + " (magic, version, block_size, blocks_x, blocks_y, "
                         "sample_count, spacing_m, depth_step_m, block_count, reach_m)",
        "block_layout": "<ii (block column, block row from the south-west), then "
                        "block_size**2 u32 samples row by row from the south-west",
        "sample_encoding": f"0 outside, else (seg_id + 1) << {DEPTH_BITS} | depth code",
        "samples": int(values.size),
        "blocks": int(starts.size),
        "depth_step_m": round(step, 6),
        "reach_m": round(float(reach_m), 2),
        "bytes": os.path.getsize(path),
    }


def read_area_beds(path: str, samples_y: int, samples_x: int) -> tuple[np.ndarray, np.ndarray]:
    """Depth below base ground (NaN outside) and owning seg_id (-1 outside), as
    north-up leaf arrays."""
    with open(path, "rb") as fh:
        raw = fh.read()
    head = struct.unpack_from(HEADER, raw, 0)
    magic, version, block, _, _, _, _, step, count, _ = head
    if magic != MAGIC or version != VERSION:
        raise ValueError(f"{path}: not {MAGIC.decode()} version {VERSION}")
    depth = np.full((samples_y, samples_x), np.nan, dtype=np.float32)
    owner = np.full((samples_y, samples_x), -1, dtype=np.int64)
    off = struct.calcsize(HEADER)
    jj, ii = np.divmod(np.arange(block * block), block)
    for _ in range(count):
        bx, by = struct.unpack_from("<ii", raw, off)
        off += 8
        vals = np.frombuffer(raw, dtype="<u4", count=block * block, offset=off)
        off += 4 * block * block
        hit = vals != 0
        i = bx * block + ii[hit]
        r = samples_y - 1 - (by * block + jj[hit])
        depth[r, i] = (vals[hit] & DEPTH_MAX_CODE) * step
        owner[r, i] = (vals[hit] >> DEPTH_BITS).astype(np.int64) - 1
    return depth, owner
