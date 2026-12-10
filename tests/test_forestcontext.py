import numpy as np
import pytest

from kvterrain import core, dataset as ds_mod, exports, forest, forestcontext, process

ND = forest.NODATA
PX = 16.0


def _plan(cells=2048, tile=512):
    # 10 240 m square of 5 m cells, south-west corner at (400000, 6700000).
    return core.GridPlan(epsg=25832, spacing_m=5.0, origin_x=400000.0, origin_y=6700000.0,
                         tile_cells=tile, leaf_tiles_x=cells // tile,
                         leaf_tiles_y=cells // tile, num_levels=2)


def _world(species_at):
    """A hillside rising west to east from 100 m to 1124 m, with SR16 over it.
    `species_at(elev, x_frac, y_frac)` gives each pixel's species (0 for none)."""
    plan = _plan()
    n = plan.samples_x
    heights = np.tile(100.0 + np.arange(n, dtype=np.float32) * 0.5, (n, 1))
    pix = int(10240 / PX)
    xs = (np.arange(pix) + 0.5) * PX
    elev = np.tile(100.0 + xs / 10.0, (pix, 1))
    yf = np.repeat(((np.arange(pix) + 0.5) / pix)[:, None], pix, axis=1)
    sp = species_at(elev, xs[None, :] / 10240.0 + 0 * yf, yf).astype(np.int16)
    forested = sp > 0
    layers = {"species": np.where(forested, sp, ND).astype(np.int16),
              "crown_cover_pct": np.where(forested, 60.0, ND).astype(np.float32),
              "dominant_height_dm": np.where(forested, 180, ND).astype(np.int16),
              "stems_per_ha": np.where(forested, 900, ND).astype(np.int16)}
    block = {"origin_utm": [400000.0, 6700000.0 + 10240.0], "pixel_m": PX}
    return plan, heights, layers, block


def _zoned(elev, xf, yf):
    # Spruce to 500 m, pine to 700 m, birch to 900 m, bare above.
    return np.select([elev < 500, elev < 700, elev < 900], [1, 2, 3], 0)


def test_grid_covers_the_region_at_320_m():
    plan, heights, layers, block = _world(_zoned)
    rec, wide = forestcontext.build(plan, heights, layers, block)
    assert rec.shape == (33, 33) and rec.dtype.itemsize == 18


def test_ceilings_follow_the_zones_where_land_lies_above():
    plan, heights, layers, block = _world(_zoned)
    rec, wide = forestcontext.build(plan, heights, layers, block)
    # Column c is at elevation 100 + 32 c. Near the spruce line (c = 12, 484 m) the
    # window holds spruce and pine with land above both.
    mid = rec[16, 12]
    assert abs(int(mid["ceiling_m"][0]) - 500) <= 40
    assert mid["share"][0] > 60 and mid["share"][1] > 60 and mid["share"][2] < 20
    # At the tree line (c = 25, 900 m) birch stops within a couple of bins of 900 m.
    top = rec[16, 25]
    assert abs(int(top["ceiling_m"][2]) - 900) <= 40
    assert top["cover_pct"] == 60 and top["height_code"] == 90
    # Floors mirror the ceilings: pine starts at 500 m, birch at 700 m, and spruce
    # grows from the bottom of the land.
    assert abs(int(mid["floor_m"][1]) - 500) <= 40
    assert abs(int(top["floor_m"][2]) - 700) <= 40
    assert mid["floor_m"][0] == forestcontext.NO_FLOOR
    assert wide["floor_m"] == [forestcontext.NO_FLOOR, 500, 700]
    assert wide["ceiling_m"] == [500, 700, 900]
    assert wide["share"] == pytest.approx([0.5, 0.25, 0.25], abs=0.01)


def test_a_species_that_reaches_the_top_of_its_land_takes_the_export_wide_ceiling():
    plan, heights, layers, block = _world(_zoned)
    rec, wide = forestcontext.build(plan, heights, layers, block)
    # Deep in the spruce (c = 2, 164 m) no land in the window is above the spruce,
    # so its ceiling is the export-wide one, about 500 m, not the local 260 m.
    low = rec[16, 2]
    assert low["share"][0] == 255
    assert abs(int(low["ceiling_m"][0]) - 500) <= 60


def test_no_ceiling_when_forest_covers_all_the_land():
    plan, heights, layers, block = _world(lambda e, x, y: np.ones_like(e))
    rec, wide = forestcontext.build(plan, heights, layers, block)
    assert (rec["ceiling_m"][..., 0] == forestcontext.NO_CEILING).all()
    assert (rec["floor_m"][..., 0] == forestcontext.NO_FLOOR).all()
    assert (rec["share"][..., 0] == 255).all() and (rec["forest_share"] >= 250).all()


def test_bare_fell_takes_the_nearest_forest_record():
    plan, heights, layers, block = _world(_zoned)
    rec, wide = forestcontext.build(plan, heights, layers, block)
    # The east edge (c = 32, 1124 m) has no forest within its window.
    far = rec[16, 32]
    assert far["share"].sum() > 0
    assert int(far["ceiling_m"].max()) < 1000


def test_forest_share_is_the_part_of_the_land_that_is_forest():
    # Forest on the southern half only, everywhere below 900 m.
    plan, heights, layers, block = _world(
        lambda e, x, y: np.where((y > 0.5) & (e < 900), 1, 0))
    rec, wide = forestcontext.build(plan, heights, layers, block)
    assert abs(int(rec[16, 8]["forest_share"]) - 128) <= 12     # on the boundary
    assert rec[30, 8]["forest_share"] > 230                     # well inside


def test_process_writes_it_and_it_reads_back(tmp_path):
    plan, heights, layers, block = _world(_zoned)
    d = ds_mod.write(str(tmp_path / "ds"), ds_mod.Lattice.from_plan(plan), heights,
                     name="t", include_water=False, request={"tile_cells": 512})
    pix = layers["species"].shape[0]
    d = ds_mod.write_forest(d, {
        "window": forest.Window(x0=block["origin_utm"][0], y0=block["origin_utm"][1],
                                cols=pix, rows=pix),
        "layers": layers, "counties": [["33", "Buskerud"]], "urls": []})
    out = str(tmp_path / "export")
    process.process_dataset(d, out)
    man = exports.load(out).manifest["forest_context"]
    assert man["samples"] == [33, 33] and man["record_bytes"] == 18
    back = forestcontext.read(f"{out}/{man['file']}")
    assert back["cell_m"] == 320.0 and back["origin_utm"] == (400000.0, 6700000.0)
    np.testing.assert_array_equal(
        back["records"], forestcontext.build(plan, heights, layers, block)[0])
    assert man["export_wide"]["ceiling_m"] == [500, 700, 900]


def test_open_ground_below_a_forest_is_not_its_floor():
    # A lake fills everything under 300 m; spruce grows from its shore to 900 m.
    plan, heights, layers, block = _world(
        lambda e, x, y: np.where((e >= 300) & (e < 900), 1, 0))
    rec, wide = forestcontext.build(plan, heights, layers, block)
    assert (rec["floor_m"][..., 0] == forestcontext.NO_FLOOR).all()
    assert wide["floor_m"][0] == forestcontext.NO_FLOOR
    assert abs(wide["ceiling_m"][0] - 900) <= 40
