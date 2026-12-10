"""
kvterrain.forestatlas
=====================

`forest.atlas`: the dataset's SR16 forest layers resampled onto the export's
sample lattice, every tile of every level in the same order as `heights.atlas`.

Four bytes a sample:

    0  species       0 no forest, 1 spruce, 2 pine, 3 deciduous
    1  crown cover   percent, 0-100
    2  height        dominant height in HEIGHT_DM_PER_CODE decimetre steps
    3  stems         stems per hectare in STEMS_PER_CODE steps

SR16 is a 16 m grid, so a sample is interpolated from the pixels round it: crown
cover counts a pixel without forest as 0, so cover fades out across a forest
edge; height and stems average only the forest pixels. A sample is forest where
forest pixels hold at least half its weight, so a blurred coarse level keeps the
forest's edges, and its species is the one with the most weight. A coarse level first blurs SR16 to its own spacing, so a
sample stands for the ground it covers rather than one point in it.

Levels finer than SR16 itself would only repeat it, and they are most of the
tiles. Every level below `finest_level` (the finest whose spacing is at least
SR16's pixel) is written as empty tiles, which keeps the tile index every atlas
shares; a reader takes those levels from `finest_level`.
"""

from __future__ import annotations

import os

import numpy as np
from scipy import ndimage

from . import core, forest

FOREST_FILE = "forest.atlas"
BYTES_PER_SAMPLE = 4
HEIGHT_DM_PER_CODE = 2
STEMS_PER_CODE = 20
SPECIES = {1: "spruce", 2: "pine", 3: "deciduous"}


class Planes:
    """SR16 prepared for one level: the float planes a sample interpolates."""

    def __init__(self, layers: dict, sigma_px: float):
        species = layers["species"]
        height = layers["dominant_height_dm"].astype(np.float32)
        stems = layers["stems_per_ha"].astype(np.float32)
        cover = layers["crown_cover_pct"].astype(np.float32)
        valid = (height != forest.NODATA).astype(np.float32)

        def blur(a):
            return ndimage.gaussian_filter(a, sigma_px, mode="nearest") if sigma_px else a

        self.cover = blur(np.where(cover == forest.NODATA, 0.0, cover).astype(np.float32))
        self.kinds = [blur((species == k).astype(np.float32)) for k in SPECIES]
        self.valid = blur(valid)
        self.height = blur(np.where(valid > 0, height, 0.0).astype(np.float32))
        self.stems = blur(np.where(valid > 0, stems, 0.0).astype(np.float32))


def encode(planes: Planes, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """The (len(rows), len(cols), 4) uint8 samples at SR16 pixel coordinates
    `rows` x `cols` (pixel centres at whole numbers)."""
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    at = np.stack([rr.ravel(), cc.ravel()])

    def sample(a):
        return ndimage.map_coordinates(a, at, order=1, mode="nearest").reshape(rr.shape)

    kinds = np.stack([sample(k) for k in planes.kinds])
    weight = sample(planes.valid)
    with np.errstate(invalid="ignore", divide="ignore"):
        height = np.where(weight > 0, sample(planes.height) / weight, 0.0)
        stems = np.where(weight > 0, sample(planes.stems) / weight, 0.0)

    out = np.zeros(rr.shape + (BYTES_PER_SAMPLE,), np.uint8)
    out[..., 0] = np.where(kinds.sum(axis=0) >= 0.5, kinds.argmax(axis=0) + 1, 0)
    out[..., 1] = np.clip(np.rint(sample(planes.cover)), 0, 100)
    out[..., 2] = np.clip(np.rint(height / HEIGHT_DM_PER_CODE), 0, 255)
    out[..., 3] = np.clip(np.rint(stems / STEMS_PER_CODE), 0, 255)
    out[out[..., 0] == 0] = 0
    return out


def finest_level(plan: core.GridPlan, pixel_m: float) -> int:
    """The finest level whose sample spacing is at least SR16's pixel, or the
    coarsest level when none is."""
    lvl = 0
    while lvl < plan.num_levels - 1 and plan.spacing_m * (1 << lvl) < pixel_m:
        lvl += 1
    return lvl


def export_forest_atlas(plan: core.GridPlan, sr16: dict, block: dict,
                        out_dir: str) -> dict:
    """Write `forest.atlas` for `plan` from the dataset's SR16 layers `sr16` and
    its manifest `forest` block; return the export manifest's `forest` block."""
    from . import tilepack

    TC, TS = plan.tile_cells, plan.tile_cells + 1
    x0, y0 = block["origin_utm"]
    px = float(block["pixel_m"])
    tile_count = core.atlas_tile_count(plan.leaf_tiles_x, plan.leaf_tiles_y,
                                       plan.num_levels)
    path = os.path.join(out_dir, FOREST_FILE)
    finest = finest_level(plan, px)
    empty = bytes(core.atlas_tile_bytes(TS, BYTES_PER_SAMPLE))
    with tilepack.TileWriter(path, tile_count, core.atlas_tile_bytes(TS, BYTES_PER_SAMPLE),
                             BYTES_PER_SAMPLE) as w:
        for lvl in range(plan.num_levels):
            sp = plan.spacing_m * (1 << lvl)
            tiles_x, tiles_y = core.tiles_at_level(plan.leaf_tiles_x, plan.leaf_tiles_y, lvl)
            if lvl < finest:
                for _ in range(tiles_x * tiles_y):
                    w.write(empty)
                continue
            planes = Planes(sr16, 0.5 * sp / px if sp > px else 0.0)
            SY = tiles_y * TC + 1
            cols = (plan.origin_x + np.arange(tiles_x * TC + 1) * sp - x0) / px - 0.5
            for ty in range(tiles_y):
                r0, _, _ = core.north_up_tile_slice(SY, TC, 0, ty)
                north = plan.origin_y + (SY - 1 - r0) * sp
                band = encode(planes, (y0 - (north - np.arange(TS) * sp)) / px - 0.5, cols)
                for tx in range(tiles_x):
                    w.write(band[:, tx * TC:tx * TC + TS].tobytes())
    return {
        "atlas_file": FOREST_FILE,
        "atlas_format": core.ATLAS_FORMAT,
        "bytes": os.path.getsize(path),
        "dtype": "u8x4",
        "row_order": "north_to_south",
        "finest_level": finest,
        "encoding": {
            "species": {"byte": 0, "codes": {"0": "none", **{str(k): v for k, v in SPECIES.items()}}},
            "crown_cover_pct": {"byte": 1},
            "dominant_height_dm": {"byte": 2, "dm_per_code": HEIGHT_DM_PER_CODE},
            "stems_per_ha": {"byte": 3, "per_code": STEMS_PER_CODE},
        },
        "source": {"product": block.get("product"), "pixel_m": px,
                   "counties": block.get("counties")},
        "attribution": forest.ATTRIBUTION,
        "license": forest.LICENSE,
    }
