"""The stage cache reuses the front only when code, options and inputs match."""

import filecmp
import os

from kvterrain import core, process, stagecache, water
from kvterrain.fetch import synthetic_height_fetcher


def _export(out, cache, **opts):
    plan = core.plan_grid(8.30, 61.28, 8.36, 61.31, spacing_m=25.0, tile_cells=32)
    core.run_export(plan, out, fetcher=synthetic_height_fetcher, server_url="(demo)",
                    include_water=True,
                    water_opts={"fetcher": water.synthetic_water_features, **opts},
                    stage_cache=cache)


def _same_export(a, b):
    names = sorted(f for f in os.listdir(a) if f != "manifest.json")
    assert names == sorted(f for f in os.listdir(b) if f != "manifest.json")
    _, mismatch, errors = filecmp.cmpfiles(a, b, names, shallow=False)
    assert not mismatch and not errors, mismatch


def test_a_warm_run_reuses_the_front_and_writes_the_same_export(tmp_path):
    order = [k for k, _, _ in process.STAGES]
    cache_dir = str(tmp_path / "cache")
    cold = stagecache.StageCache(cache_dir, order)
    _export(str(tmp_path / "a"), cold)
    assert cold.report["front"] == "miss"
    warm = stagecache.StageCache(cache_dir, order)
    _export(str(tmp_path / "b"), warm)
    assert warm.report["front"].startswith("hit")
    _same_export(str(tmp_path / "a"), str(tmp_path / "b"))
    off = stagecache.StageCache(None, order)
    _export(str(tmp_path / "c"), off)
    _same_export(str(tmp_path / "a"), str(tmp_path / "c"))


def test_a_changed_option_or_rerun_from_misses(tmp_path):
    order = [k for k, _, _ in process.STAGES]
    cache_dir = str(tmp_path / "cache")
    _export(str(tmp_path / "a"), stagecache.StageCache(cache_dir, order))
    other = stagecache.StageCache(cache_dir, order)
    _export(str(tmp_path / "b"), other, lake_snap_px=1)
    assert other.report["front"] == "miss"
    forced = stagecache.StageCache(cache_dir, order, rerun_from="river_bed")
    _export(str(tmp_path / "c"), forced)
    assert forced.report["front"] == "rerun"
    later = stagecache.StageCache(cache_dir, order, rerun_from="river_ground")
    _export(str(tmp_path / "d"), later)
    assert later.report["front"].startswith("hit")


def test_the_code_hash_follows_imports():
    closure = stagecache.module_closure(process.FRONT_MODULES, exclude=("process",))
    assert "rivergeom" in closure and "watersurface" in closure
    # The river ground and everything after it are not the front's code.
    assert "riverbed" not in closure and "lakebed" not in closure
