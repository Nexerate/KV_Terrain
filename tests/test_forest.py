import io
import zipfile

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from kvterrain import core, dataset as ds_mod, fetch as kvfetch, forest, n50

ATTRS = {"TRESLAG": ("int16", 1), "KRONEDEK": ("float32", 1),
         "OHOYDE": ("int16", 3), "TREANTALL": ("int16", 3)}


def _values(attr, rows, cols, x0, y0):
    """Values that depend only on world position, so two counties agree."""
    y = y0 - 16 * np.arange(rows)[:, None]
    x = x0 + 16 * np.arange(cols)[None, :]
    base = ((x - 400000) / 16 * 7 + (6700000 - y) / 16 * 3) % 97
    return {"TRESLAG": 1 + base % 3, "KRONEDEK": base + 0.5,
            "OHOYDE": base * 3, "TREANTALL": base * 11}[attr]


def _county_zip(code, x0, y0, cols, rows, valid, compress="deflate"):
    """A county zip like NIBIO's: one stored BigTIFF per attribute, one row per
    strip, -9999 outside `valid` (a mask over the county's own pixels)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for attr, (dtype, bands) in ATTRS.items():
            v = _values(attr, rows, cols, x0, y0)
            mem = rasterio.MemoryFile()
            with mem.open(driver="GTiff", width=cols, height=rows, count=bands,
                          dtype=dtype, crs="EPSG:25832", nodata=-9999,
                          transform=from_origin(x0, y0, 16, 16), BIGTIFF="YES",
                          COMPRESS=compress, BLOCKYSIZE=1, TILED="NO") as d:
                for b in range(1, bands + 1):
                    d.write(np.where(valid, v + (b - 1), -9999).astype(dtype), b)
            z.writestr(f"sr16_{code}_SRR{attr}.tif", mem.read())
    buf.seek(0)
    return buf


def _halves(cols, rows, west):
    m = np.zeros((rows, cols), bool)
    if west:
        m[:, :cols // 2] = True
    else:
        m[:, cols // 2:] = True
    return m


@pytest.mark.parametrize("compress", ["deflate", "none"])
def test_window_read_matches_rasterio(compress):
    fh = _county_zip("33", 400000, 6700000, 40, 30, np.ones((30, 40), bool), compress)
    r = forest.county_rasters(fh)
    oh = r["dominant_height_dm"]
    assert (oh.width, oh.height, oh.bands, oh.epsg) == (40, 30, 3, 25832)
    assert oh.origin == (400000, 6700000) and oh.pixel == (16, 16)
    assert oh.nodata == -9999
    got = oh.read_window(5, 10, 7, 12)
    want = _values("OHOYDE", 30, 40, 400000, 6700000)[5:15, 7:19]
    np.testing.assert_array_equal(got, want.astype(np.int16))


def test_window_outside_the_raster_is_nodata():
    fh = _county_zip("33", 400000, 6700000, 10, 10, np.ones((10, 10), bool))
    cover = forest.county_rasters(fh)["crown_cover_pct"]
    got = cover.read_window(-2, 5, 8, 4)
    assert got.dtype == np.float32
    assert (got[:2] == -9999).all() and (got[:, 2:] == -9999).all()
    np.testing.assert_array_equal(
        got[2:, :2], _values("KRONEDEK", 10, 10, 400000, 6700000)[0:3, 8:10])


def test_adjacent_strips_share_one_request(monkeypatch):
    monkeypatch.setattr(forest, "SPAN_BYTES", 1 << 30)
    fh = _county_zip("33", 400000, 6700000, 40, 30, np.ones((30, 40), bool))
    r = forest.county_rasters(fh)["stems_per_ha"]
    reads = []
    real = r.member.read
    r.member.read = lambda off, n: reads.append(n) or real(off, n)
    r.read_window(3, 20, 0, 40)
    assert len(reads) == 3       # strip offsets, strip counts, one span of strips


def test_window_covers_the_bbox_on_the_grid():
    w = forest.Window.covering((400010.0, 6690005.0, 400100.0, 6690090.0),
                               (399968.0, 6700016.0))
    assert (w.x0 - 399968) % 16 == 0 and (6700016 - w.y0) % 16 == 0
    assert w.x0 <= 400010 - 16 and w.x0 + 16 * w.cols >= 400100 + 16
    assert w.y0 >= 6690090 + 16 and w.y0 - 16 * w.rows <= 6690005 - 16


def test_counties_merge_into_one_window():
    # Two counties on one grid with different origins, each valid on its own half
    # of the shared area.
    a = forest.county_rasters(_county_zip("33", 400000, 6700000, 40, 30,
                                          _halves(40, 30, west=True)))
    b = forest.county_rasters(_county_zip("34", 400000 + 16 * 4, 6700000 + 16 * 2,
                                          40, 34, _halves(40, 34, west=False)))
    w = forest.Window(x0=400000 + 16 * 4, y0=6700000, cols=30, rows=20)
    merged = forest.merge([forest.read_layers(a, w), forest.read_layers(b, w)])
    want = _values("TRESLAG", 20, 30, w.x0, w.y0)
    got = merged["species"]
    # a is valid west of its column 20 (window column 16); b east of its column 20
    # (window column 20). Columns 16-19 are in neither.
    np.testing.assert_array_equal(got[:, :16], want[:, :16])
    assert (got[:, 16:20] == -9999).all()
    np.testing.assert_array_equal(got[:, 20:], want[:, 20:])
    np.testing.assert_array_equal(merged["crown_cover_pct"][:, 20:],
                                  _values("KRONEDEK", 20, 30, w.x0, w.y0)[:, 20:])


def test_off_grid_window_is_refused():
    r = forest.county_rasters(_county_zip("33", 400000, 6700000, 10, 10,
                                          np.ones((10, 10), bool)))
    with pytest.raises(ValueError, match="grid"):
        forest.read_layers(r, forest.Window(x0=400008, y0=6700000, cols=2, rows=2))


class FakeResponse:
    def __init__(self, status=200, content=b"", payload=None, headers=None):
        self.status_code, self.content = status, content
        self._payload, self.headers = payload, headers or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeNibio:
    """kart8.nibio.no for a couple of counties, served from memory."""

    def __init__(self, zips):
        self.zips = {f"https://kart8.invalid/{c}.zip": z.getvalue()
                     for c, z in zips.items()}
        self.ranges = 0

    def head(self, url, **kw):
        return FakeResponse(headers={"Content-Length": str(len(self.zips[url]))})

    def get(self, url, headers=None, **kw):
        if "codelists/area" in url:
            return FakeResponse(payload=[
                {"code": c, "type": "fylke", "name": f"County {c}",
                 "projections": [{"code": "25832"}]} for c in ("33", "34")])
        a, b = headers["Range"].split("=")[1].split("-")
        self.ranges += 1
        return FakeResponse(206, self.zips[url][int(a):int(b) + 1])

    def post(self, url, json=None, **kw):
        code = json["orderLines"][0]["areas"][0]["code"]
        return FakeResponse(payload={"files": [{
            "status": "ReadyForDownload",
            "downloadUrl": f"https://kart8.invalid/{code}.zip"}]})


def _plan():
    return core.GridPlan(epsg=25832, spacing_m=5.0, origin_x=400100.0,
                         origin_y=6699700.0, tile_cells=16, leaf_tiles_x=4,
                         leaf_tiles_y=2, num_levels=2)


def test_fetch_sr16_reads_every_county_under_the_region(monkeypatch, tmp_path):
    monkeypatch.setattr(n50, "municipalities",
                        lambda plan, session=None: [("3305", "A"), ("3401", "B")])
    nibio = FakeNibio({
        "33": _county_zip("33", 400000, 6700000, 40, 30, _halves(40, 30, west=True)),
        "34": _county_zip("34", 400000, 6700000, 40, 30, _halves(40, 30, west=False)),
    })
    plan = _plan()
    sr16 = forest.fetch_sr16(plan, session=nibio)
    w = sr16["window"]
    assert sr16["counties"] == [["33", "County 33"], ["34", "County 34"]]
    x0, y0, x1, y1 = n50.region_bbox(plan)
    assert w.x0 < x0 and w.x0 + 16 * w.cols > x1 and w.y0 > y1
    species = sr16["layers"]["species"]
    assert species.shape == (w.rows, w.cols)
    np.testing.assert_array_equal(species, _values("TRESLAG", w.rows, w.cols, w.x0, w.y0))

    # It lands in a dataset and reads back unchanged.
    d = ds_mod.write(str(tmp_path / "ds"), ds_mod.Lattice.from_plan(plan),
                     np.zeros((plan.samples_y, plan.samples_x), np.float32),
                     name="t", include_water=False, request={"tile_cells": 16})
    assert not d.has_forest and d.forest_sr16() is None
    d = ds_mod.write_forest(d, sr16)
    d = ds_mod.load(d.root)
    assert d.has_forest
    f = d.manifest["forest"]
    assert f["origin_utm"] == [w.x0, w.y0] and f["shape"] == [w.rows, w.cols]
    back = d.forest_sr16()
    assert set(back) == set(forest.LAYERS)
    np.testing.assert_array_equal(back["species"], species)


def test_fetch_forest_into_an_existing_dataset(monkeypatch, tmp_path):
    monkeypatch.setattr(n50, "municipalities",
                        lambda plan, session=None: [("3305", "A")])
    nibio = FakeNibio({"33": _county_zip("33", 400000, 6700000, 40, 30,
                                         np.ones((30, 40), bool))})
    plan = _plan()
    d = ds_mod.write(str(tmp_path / "ds"), ds_mod.Lattice.from_plan(plan),
                     np.zeros((plan.samples_y, plan.samples_x), np.float32),
                     name="t", include_water=False, request={"tile_cells": 16})
    monkeypatch.setattr(forest, "_session", lambda s=None: nibio)
    d = kvfetch.fetch_forest_into(d)
    assert d.manifest["forest"]["counties"] == [["33", "County 33"]]


def test_a_county_without_sr16_is_an_error(monkeypatch):
    monkeypatch.setattr(n50, "municipalities",
                        lambda plan, session=None: [("5501", "Tromsø")])
    with pytest.raises(RuntimeError, match="not offered"):
        forest.counties(_plan(), session=FakeNibio({}))


def test_merge_takes_each_layer_where_its_county_has_it():
    # A pixel with a height but no species must not be lost to the other county.
    nd = forest.NODATA
    a = {"species": np.array([[nd, 1]]), "dominant_height_dm": np.array([[150, 120]])}
    b = {"species": np.array([[nd, nd]]), "dominant_height_dm": np.array([[nd, nd]])}
    m = forest.merge([b, a])
    np.testing.assert_array_equal(m["species"], [[nd, 1]])
    np.testing.assert_array_equal(m["dominant_height_dm"], [[150, 120]])
