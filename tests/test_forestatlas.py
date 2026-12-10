import numpy as np
import pytest

from kvterrain import core, dataset as ds_mod, exports, forest, forestatlas, process

ND = forest.NODATA
# SR16 window: 84 x 84 pixels of 16 m, its top-left corner at (399968, 6701312).
WX, WY, N = 399968.0, 6701312.0, 84
# A pine stand over pixel rows and columns 5..14: x 400048..400208,
# y 6701072..6701232.
STAND = (slice(5, 15), slice(5, 15))


def _sr16():
    layers = {"species": np.full((N, N), ND, np.int16),
              "crown_cover_pct": np.full((N, N), ND, np.float32),
              "dominant_height_dm": np.full((N, N), ND, np.int16),
              "stems_per_ha": np.full((N, N), ND, np.int16)}
    layers["species"][STAND] = 2
    layers["crown_cover_pct"][STAND] = 80
    layers["dominant_height_dm"][STAND] = 200
    layers["stems_per_ha"][STAND] = 1000
    return {"window": forest.Window(x0=WX, y0=WY, cols=N, rows=N), "layers": layers,
            "counties": [["33", "Buskerud"]], "urls": []}


def _plan():
    # 256 x 256 cells of 5 m, south-west corner at (400000, 6700000).
    return core.GridPlan(epsg=25832, spacing_m=5.0, origin_x=400000.0,
                         origin_y=6700000.0, tile_cells=64, leaf_tiles_x=4,
                         leaf_tiles_y=4, num_levels=3)


@pytest.fixture(scope="module")
def export(tmp_path_factory):
    plan = _plan()
    root = tmp_path_factory.mktemp("forest")
    d = ds_mod.write(str(root / "ds"), ds_mod.Lattice.from_plan(plan),
                     np.full((plan.samples_y, plan.samples_x), 100.0, np.float32),
                     name="t", include_water=False, request={"tile_cells": 64})
    d = ds_mod.write_forest(d, _sr16())
    out = str(root / "export")
    process.process_dataset(d, out)
    return exports.load(out)


def _level(exp, lvl):
    """The whole level `lvl` of forest.atlas, north-up, (rows, cols, 4)."""
    lx, ly = exp.leaf_tiles
    tc, ts = exp.tile_samples - 1, exp.tile_samples
    tx_n, ty_n = core.tiles_at_level(lx, ly, lvl)
    sy, sx = ty_n * tc + 1, tx_n * tc + 1
    out = np.zeros((sy, sx, 4), np.uint8)
    with exp.open_atlas("forest") as r:
        for ty in range(ty_n):
            for tx in range(tx_n):
                raw = r.read_tile_bytes(core.atlas_tile_index(lx, ly, lvl, tx, ty))
                r0, c0, _ = core.north_up_tile_slice(sy, tc, tx, ty)
                out[r0:r0 + ts, c0:c0 + ts] = np.frombuffer(raw, np.uint8).reshape(ts, ts, 4)
    return out


def _at(level, x, y, spacing=5.0):
    """The sample at UTM (x, y) of a level north-up array."""
    plan = _plan()
    r = level.shape[0] - 1 - int(round((y - plan.origin_y) / spacing))
    c = int(round((x - plan.origin_x) / spacing))
    return tuple(int(v) for v in level[r, c])


def test_manifest_names_the_forest_atlas_and_it_checks_out(export):
    assert export.manifest["atlas"]["forest_file"] == forestatlas.FOREST_FILE
    assert export.bytes_per_sample("forest") == 4
    assert export.manifest["forest"]["source"]["counties"] == [["33", "Buskerud"]]
    rep = exports.check_atlas(export)
    forest_entry = next(a for a in rep["atlases"] if a["kind"] == "forest")
    assert rep["ok"] and not forest_entry["short_reads"]


def test_leaf_samples_sit_where_the_stand_is(export):
    leaf = _level(export, 0)
    inside = (2, 80, 200 // forestatlas.HEIGHT_DM_PER_CODE,
              1000 // forestatlas.STEMS_PER_CODE)
    assert _at(leaf, 400130, 6701150) == inside
    assert _at(leaf, 400070, 6701210) == inside
    # Two pixels clear of the stand on every side: no forest.
    for x, y in [(400010, 6701150), (400240, 6701150),
                 (400130, 6701265), (400130, 6701040)]:
        assert _at(leaf, x, y) == (0, 0, 0, 0)


def test_cover_fades_across_the_edge_and_height_does_not(export):
    leaf = _level(export, 0)
    # The stand's west edge is x = 400048; a sample on it is half forest.
    edge = _at(leaf, 400050, 6701150)
    assert edge[0] == 2 and 20 < edge[1] < 80
    assert edge[2] == 100 and edge[3] == 50


def test_coarse_levels_keep_the_stand(export):
    for lvl in (1, 2):
        sp = 5.0 * (1 << lvl)
        level = _level(export, lvl)
        mid = _at(level, 400130, 6701150, sp)
        assert mid[0] == 2 and mid[1] > 40
        assert _at(level, 400640, 6700640, sp) == (0, 0, 0, 0)


def test_no_forest_atlas_without_forest(tmp_path):
    plan = _plan()
    d = ds_mod.write(str(tmp_path / "ds"), ds_mod.Lattice.from_plan(plan),
                     np.full((plan.samples_y, plan.samples_x), 100.0, np.float32),
                     name="t", include_water=False, request={"tile_cells": 64})
    process.process_dataset(d, str(tmp_path / "export"))
    exp = exports.load(str(tmp_path / "export"))
    assert exp.atlas_path("forest") is None and "forest" not in exp.manifest


def test_coarse_levels_do_not_spread_forest_past_its_edge(export):
    # Forest covers 100 of 84 x 84 SR16 pixels; no level should make it much more.
    stand_m2 = 100 * 16 * 16
    for lvl in range(3):
        sp = 5.0 * (1 << lvl)
        forest_m2 = (_level(export, lvl)[..., 0] > 0).sum() * sp * sp
        assert forest_m2 < 1.3 * stand_m2
