"""
kvterrain.crop
==============

A square of an export's dataset, processed into an export of its own, for checks
that need a real export but not a whole region (Terraform's harnesses rebuild the
depression hierarchy of the whole export once per edit they check).

The crop is cut from the dataset's raw lattice and processed like any dataset, so
every derived file (hierarchy, labels, curves, catchments, lakes, rivers) is
computed for the crop itself and agrees with its heights. Cutting the finished
export's files instead would leave them describing basins and rivers that run off
the cut. Lakes and rivers crossing the crop's edge end there, as at any map edge.

The crop keeps the export's tiling and packed height range, and is processed with
the CLI's default settings.
"""
from __future__ import annotations

import json
import os
import time
from typing import Optional

import numpy as np

from . import dataset as kvdataset, exports as kvexports


class CroppedDataset(kvdataset.Dataset):
    """A window of a dataset's lattice that `process.process_dataset` takes as a dataset."""

    def __init__(self, ds: kvdataset.Dataset, row0: int, col0: int, samples: int):
        full = ds.lattice
        sp = full.spacing_m
        lat = kvdataset.Lattice(
            epsg=full.epsg, spacing_m=sp,
            origin_x=full.origin_x + col0 * sp,
            # rows run north to south, the origin is the SW corner
            origin_y=full.origin_y + (full.samples_y - (row0 + samples)) * sp,
            samples_x=samples, samples_y=samples)
        man = dict(ds.manifest, lattice=lat.to_dict())
        super().__init__(root=ds.root, manifest=man)
        self._full = ds
        self._window = (row0, col0, samples)

    def heights(self) -> np.ndarray:
        r0, c0, n = self._window
        return np.ascontiguousarray(self._full.heights()[r0:r0 + n, c0:c0 + n])


def crop_window(exp: kvexports.Export, ds: kvdataset.Dataset, tiles: int,
                at: Optional[tuple[int, int]] = None) -> tuple[int, int, int]:
    """(row0, col0, samples) in the dataset's lattice of `tiles` x `tiles` leaf
    tiles of `exp`, whose north-west tile is `at` (tile column, tile row counted
    from the north-west), or the middle of the export."""
    lx, ly = exp.leaf_tiles
    if tiles < 1 or tiles & (tiles - 1) or tiles > min(lx, ly):
        raise ValueError(f"a crop is a power of two tiles square, at most "
                         f"{min(lx, ly)}; not {tiles}")
    tx, ty = at if at is not None else ((lx - tiles) // 2, (ly - tiles) // 2)
    if not (0 <= tx <= lx - tiles and 0 <= ty <= ly - tiles):
        raise ValueError(f"a {tiles}-tile crop at tile ({tx}, {ty}) leaves the "
                         f"{lx}x{ly}-tile export")
    tc = exp.tile_cells
    tr = exp.manifest["generator"]["transform"]
    sp = float(tr["leaf_spacing_m"])
    ex_x0, ex_y0 = (float(v) for v in tr["origin_utm"])
    ex_rows = int(tr["samples"][1])
    full = ds.lattice
    if full.spacing_m != sp:
        raise ValueError(f"the export's spacing {sp} m is not its dataset's "
                         f"{full.spacing_m} m")
    # the export's north-west sample in the dataset's lattice
    col_nw = round((ex_x0 - full.origin_x) / sp)
    row_nw = (full.samples_y - 1) - round((ex_y0 - full.origin_y) / sp) - (ex_rows - 1)
    return row_nw + ty * tc, col_nw + tx * tc, tiles * tc + 1


def crop_name(exp: kvexports.Export, tiles: int, at: Optional[tuple[int, int]]) -> str:
    lx, ly = exp.leaf_tiles
    tx, ty = at if at is not None else ((lx - tiles) // 2, (ly - tiles) // 2)
    return f"{exp.name}-crop{tiles}@{tx},{ty}"


def make_crop(exp: kvexports.Export, out_dir: str, *, tiles: int,
              at: Optional[tuple[int, int]] = None,
              dataset_root: Optional[str] = None, progress=None) -> kvexports.Export:
    """Process a `tiles`-square crop of `exp`'s dataset into `out_dir`."""
    from . import cli, process as kvprocess

    slug = exp.dataset_slug
    if not slug:
        raise ValueError(f"{exp.root} does not say which dataset it was built from")
    ds = kvdataset.load(os.path.join(dataset_root or kvdataset.DEFAULT_ROOT, slug))
    row0, col0, n = crop_window(exp, ds, tiles, at)
    crop = CroppedDataset(ds, row0, col0, n)
    hmin, hmax = exp.height_range
    defaults = cli.build_parser().parse_args(["process", "--dataset", slug, "--out", out_dir])
    started = time.time()
    kvprocess.process_dataset(
        crop, out_dir, tile_cells=exp.tile_cells,
        height_min=hmin, height_max=hmax,
        include_water=ds.has_water,
        water_opts=cli._water_opts(defaults) if ds.has_water else None,
        progress=progress)
    path = os.path.join(out_dir, kvexports.MANIFEST_NAME)
    with open(path) as f:
        man = json.load(f)
    man.setdefault("generator", {})["crop"] = {
        "of": exp.root, "tiles": tiles, "at_tile": list(at) if at else None,
        "dataset_window": {"row0": row0, "col0": col0, "samples": n},
        "seconds": round(time.time() - started, 1),
    }
    with open(path, "w") as f:
        json.dump(man, f, indent=2)
    return kvexports.load(out_dir)
