"""
kvterrain.forestcontext
=======================

`forest_context.bin`: what the SR16 forest looks like around each place, for the
ground a runtime edit has moved away from what SR16 mapped.

One record per sample of a coarse grid (CELL_M apart, south-west sample on the
lattice origin), each measured over the SR16 pixels within about WINDOW_M:

    share[3]       each species' part of the forest pixels (spruce, pine,
                   deciduous), 0-255
    floor_m[3]     the elevation the species starts at; NO_FLOOR where it grows
                   from the bottom of all the land the export has
    ceiling_m[3]   the elevation the species stops at; NO_CEILING where it grows
                   to the top of all the land the export has
    cover_pct      mean crown cover of the forest pixels
    height_code    mean dominant height of the forest pixels, in forest.atlas's
                   height steps
    forest_share   the part of the land under the highest ceiling that is forest,
                   0-255

A ceiling is only known where the window holds land above it that the species
does not grow on. Elsewhere the species reaches the top of the local land, and
the ceiling is the higher of that and the export-wide one. Floors mirror that,
counting only other forest below the species: open ground under a forest is a
lake, a bog or a farm. A sample with no forest in its window takes the record
of the nearest sample that has some.
"""

from __future__ import annotations

import os
import struct

import numpy as np
from scipy import ndimage

from . import core, forest, forestatlas

CONTEXT_FILE = "forest_context.bin"
MAGIC = b"KVFCTX01"
VERSION = 1
HEADER_FMT = "<8sIIIIIfdd"
HEADER_BYTES = struct.calcsize(HEADER_FMT)
RECORD = np.dtype([("floor_m", "<i2", 3), ("ceiling_m", "<i2", 3), ("share", "u1", 3),
                   ("cover_pct", "u1"), ("height_code", "u1"), ("forest_share", "u1")])
NO_FLOOR = -32768
NO_CEILING = 32767

CELL_M = 320.0
WINDOW_M = 1000.0           # the Gaussian sigma of the neighbourhood
BIN_M = 20.0                # elevation bins of the histograms
CEILING_QUANTILE = 0.95
# A ceiling is known when at least this part of the window's land lies above it
# without the species.
LAND_ABOVE_MIN = 0.02
# A species needs this part of the window's forest for its own ceiling to count.
SPECIES_MIN_SHARE = 0.01

SPECIES = tuple(forestatlas.SPECIES)        # (1, 2, 3)


def _ceilings(species_hist: np.ndarray, land_hist: np.ndarray, bin0_m: float):
    """(ceiling in metres, known) per sample: the top of the bin holding the
    CEILING_QUANTILE of the species' elevations, and whether land without the
    species lies above it.
    `species_hist` and `land_hist` are (..., bins)."""
    total = species_hist.sum(axis=-1, keepdims=True)
    cum = np.cumsum(species_hist, axis=-1)
    idx = (cum < CEILING_QUANTILE * total).sum(axis=-1)
    idx = np.minimum(idx, species_hist.shape[-1] - 1)
    other_cum = np.cumsum(land_hist - species_hist, axis=-1)
    other_above = other_cum[..., -1] - np.take_along_axis(other_cum, idx[..., None], axis=-1)[..., 0]
    known = other_above >= LAND_ABOVE_MIN * land_hist.sum(axis=-1)
    return bin0_m + (idx + 1) * BIN_M, known


def _limits(kinds: np.ndarray, land: np.ndarray, share: np.ndarray, bin0_m: float,
            none: int) -> tuple:
    """Each species' ceiling per sample from `kinds` (3, ny, nx, bins) and `land`
    (ny, nx, bins): its own where known, else the higher of the local and the
    export-wide one, or `none` where the export has no land above the species.
    Also the export-wide ceilings themselves."""
    ceiling, known = _ceilings(kinds, land[None], bin0_m)
    wide, wide_known = _ceilings(kinds.sum(axis=(1, 2)), land.sum(axis=(0, 1))[None], bin0_m)
    for k in range(len(SPECIES)):
        counted = share[k] >= SPECIES_MIN_SHARE
        if wide_known[k]:
            local = np.where(counted, ceiling[k], -np.inf)
            ceiling[k] = np.where(counted & known[k], ceiling[k], np.maximum(local, wide[k]))
        else:
            ceiling[k] = np.where(counted & known[k], ceiling[k], none)
    return ceiling, np.where(wide_known, wide, none)


def build(plan: core.GridPlan, heights: np.ndarray, sr16: dict, block: dict) -> tuple:
    """The (ny, nx) RECORD array, north row first, for `plan`'s region from the
    dataset's raw `heights` lattice, its SR16 layers and its `forest` block, and
    the same measures over the whole export: {"share", "floor_m", "ceiling_m"}.
    The export-wide ones say what grows at an elevation no species near a place
    reaches."""
    x0, y0 = block["origin_utm"]
    px = float(block["pixel_m"])
    species = sr16["species"]
    rows, cols = species.shape
    sp = plan.spacing_m
    SY, SX = heights.shape
    nx = int(np.ceil((SX - 1) * sp / CELL_M)) + 1
    ny = int(np.ceil((SY - 1) * sp / CELL_M)) + 1

    # Each SR16 pixel: its elevation from the lattice and the context sample nearest it.
    xs = x0 + (np.arange(cols) + 0.5) * px
    ys = y0 - (np.arange(rows) + 0.5) * px
    hc = np.rint((xs - plan.origin_x) / sp).astype(np.int64)
    hr = SY - 1 - np.rint((ys - plan.origin_y) / sp).astype(np.int64)
    ok_c, ok_r = (hc >= 0) & (hc < SX), (hr >= 0) & (hr < SY)
    elev = np.full((rows, cols), np.nan, np.float32)
    elev[np.ix_(ok_r, ok_c)] = heights[np.ix_(hr[ok_r], hc[ok_c])]
    cc = np.rint((xs - plan.origin_x) / CELL_M).astype(np.int64)
    cr = ny - 1 - np.rint((ys - plan.origin_y) / CELL_M).astype(np.int64)
    cell = cr[:, None] * nx + cc[None, :]
    inside = (((cr >= 0) & (cr < ny))[:, None] & ((cc >= 0) & (cc < nx))[None, :]
              & np.isfinite(elev))

    bin0 = float(np.floor(np.nanmin(elev[inside]) / BIN_M) * BIN_M)
    bins = int((np.nanmax(elev[inside]) - bin0) // BIN_M) + 1
    b = np.zeros((rows, cols), np.int64)
    b[inside] = ((elev[inside] - bin0) // BIN_M).astype(np.int64)
    key = cell * bins + b

    def hist(mask, weights=None):
        h = np.bincount(key[mask], weights=None if weights is None else weights[mask],
                        minlength=ny * nx * bins).reshape(ny, nx, bins).astype(np.float64)
        return ndimage.gaussian_filter(h, (WINDOW_M / CELL_M, WINDOW_M / CELL_M, 0),
                                       mode="nearest")

    land = hist(inside)
    kinds = np.stack([hist(inside & (species == k)) for k in SPECIES])   # (3, ny, nx, bins)
    has_height = inside & (sr16["dominant_height_dm"] != forest.NODATA)
    has_cover = inside & (sr16["crown_cover_pct"] != forest.NODATA)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_height = (hist(has_height, sr16["dominant_height_dm"].astype(np.float64)).sum(-1)
                       / hist(has_height).sum(-1))
        mean_cover = (hist(has_cover, sr16["crown_cover_pct"].astype(np.float64)).sum(-1)
                      / hist(has_cover).sum(-1))

    counts = kinds.sum(axis=-1)                       # (3, ny, nx)
    forest_n = counts.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(forest_n > 0, counts / forest_n, 0.0)

    ceiling, wide_ceiling = _limits(kinds, land, share, bin0, NO_CEILING)
    # A floor is the ceiling of the same histograms turned upside down.
    top = bin0 + bins * BIN_M
    # Below a species only other forest counts: open ground under a forest is a
    # lake, a bog or a farm, not the species' lower limit.
    forest_hist = kinds.sum(axis=0)
    floor, wide_floor = _limits(kinds[..., ::-1], forest_hist[..., ::-1], share, -top,
                                -NO_FLOOR)
    floor, wide_floor = -floor, -wide_floor
    total = counts.sum(axis=(1, 2))
    summary = {"share": [float(v) for v in total / max(total.sum(), 1e-12)],
               "floor_m": [int(v) for v in wide_floor],
               "ceiling_m": [int(v) for v in wide_ceiling]}

    # The land any species can grow on: between the lowest floor and the highest ceiling.
    edges = bin0 + np.arange(bins) * BIN_M
    habitat = ((edges + BIN_M > floor.min(axis=0)[..., None])
               & (edges < ceiling.max(axis=0)[..., None]))
    land_within = (land * habitat).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        forest_share = np.where(land_within > 0, forest_n / land_within, 0.0)

    out = np.zeros((ny, nx), RECORD)
    out["share"] = np.moveaxis(np.rint(share * 255), 0, -1)
    out["floor_m"] = np.moveaxis(np.clip(np.rint(floor), NO_FLOOR, NO_CEILING), 0, -1)
    out["ceiling_m"] = np.moveaxis(np.clip(np.rint(ceiling), NO_FLOOR, NO_CEILING), 0, -1)
    out["cover_pct"] = np.clip(np.rint(np.nan_to_num(mean_cover)), 0, 100)
    out["height_code"] = np.clip(np.rint(np.nan_to_num(mean_height)
                                         / forestatlas.HEIGHT_DM_PER_CODE), 0, 255)
    out["forest_share"] = np.clip(np.rint(forest_share * 255), 0, 255)

    # A window with (next to) no forest says nothing; take the nearest that does.
    empty = forest_n < 1e-3 * np.maximum(land.sum(axis=-1), 1e-12)
    if empty.any() and not empty.all():
        r, c = ndimage.distance_transform_edt(empty, return_distances=False,
                                              return_indices=True)
        out = out[r, c]
    return out, summary


def write(path: str, plan: core.GridPlan, records: np.ndarray) -> None:
    ny, nx = records.shape
    with open(path, "wb") as fh:
        fh.write(struct.pack(HEADER_FMT, MAGIC, VERSION, HEADER_BYTES, nx, ny,
                             RECORD.itemsize, CELL_M, plan.origin_x, plan.origin_y))
        fh.write(np.ascontiguousarray(records).tobytes())


def read(path: str) -> dict:
    with open(path, "rb") as fh:
        magic, version, header, nx, ny, rec, cell, ox, oy = struct.unpack(
            HEADER_FMT, fh.read(HEADER_BYTES))
        if magic != MAGIC or version != VERSION or rec != RECORD.itemsize:
            raise ValueError(f"{path} is not a {MAGIC.decode()} v{VERSION} file")
        fh.seek(header)
        records = np.frombuffer(fh.read(nx * ny * rec), RECORD).reshape(ny, nx)
    return {"records": records, "cell_m": cell, "origin_utm": (ox, oy)}


def export_forest_context(plan: core.GridPlan, heights: np.ndarray, sr16: dict,
                          block: dict, out_dir: str) -> dict:
    """Write `forest_context.bin`; return the export manifest's block for it."""
    records, summary = build(plan, heights, sr16, block)
    path = os.path.join(out_dir, CONTEXT_FILE)
    write(path, plan, records)
    return {
        "file": CONTEXT_FILE,
        "magic": MAGIC.decode(), "version": VERSION,
        "byte_order": "little_endian",
        "header_bytes": HEADER_BYTES, "header_layout": HEADER_FMT,
        "header_fields": ["magic", "version", "header_bytes", "samples_x", "samples_y",
                          "record_bytes", "cell_m", "origin_x", "origin_y"],
        "record_bytes": RECORD.itemsize,
        "record_fields": [{"name": n, "dtype": str(RECORD[n].base), "offset": RECORD.fields[n][1],
                           "count": int(np.prod(RECORD[n].shape, dtype=int))}
                          for n in RECORD.names],
        "samples": [records.shape[1], records.shape[0]],
        "cell_m": CELL_M, "window_sigma_m": WINDOW_M,
        "origin_utm": [plan.origin_x, plan.origin_y],
        "row_order": "north_to_south",
        "species_order": [forestatlas.SPECIES[k] for k in SPECIES],
        "no_floor": NO_FLOOR, "no_ceiling": NO_CEILING,
        "height_dm_per_code": forestatlas.HEIGHT_DM_PER_CODE,
        "export_wide": summary,
        "bytes": os.path.getsize(path),
    }
