"""
kvterrain.process
=================

Stage two of two: **take a fetched region and turn it into the export.**

Nothing here touches the network. Every input is either a `kvterrain.dataset` on
disk or a number you chose, and the whole stage is therefore free to re-run: this
is where lake carving, river rasterisation, level estimation, the water surface,
the class/identity raster, the polyline network and the R16 packing happen, and
it is the part you iterate on.

The export is a contract with the engine that consumes it. The water redesign
deliberately changed its contents and added products; `rivers.bin` is now version
2 with Q, hydraulic width and hierarchy attachment. The river bed is enforced downhill, lakes cut by
the map edge ramp back up to their level there, and a published lake level the
terrain contradicts is replaced, so `heights.atlas` (and what is carved from it)
differs from earlier exports. The new products beside the old ones are:
`labels.atlas`, `flowdir.atlas`, `hierarchy.bin`, `hypsometry.bin`,
`catchments.bin`, `water_audit.json`, `lake_islands.bin`, and the lake
indexes `lake_cells.bin` and `lake_samples.bin` (`kvterrain.lakeindex`). With
`downhill_river_bed`, `lake_edge_is_shore`, `lake_shore_8_connected` and
`hierarchy` remain independently switchable; the v2 river graph contract is not.

Order of operations
-------------------

The sequence below is load-bearing and the comments on each step say why. In
short: repair voids before anything reads the bed, snapshot the scan before
anything changes it, resolve every lake's level exactly once before anything
reads one, and take the river water level from the scan BEFORE base ground puts
the rivers at it. Nothing cuts a river: the export is base ground and the runtime
cuts the trench (rivers.bin `z`, river_area_beds.bin). Steps that look
reorderable are not.

This code was `core.run_export`'s second half. It moved here so that the fetch
could stop before it and a dataset could start after it — the sequence itself is
unchanged, and `core.run_export` still exists as the one-shot fetch+process path
that calls straight into `run_process`.

Progress
--------

`progress(fraction, label)`, matching `kvterrain.fetch`. Stage boundaries are
weighted by rough share of wall clock, and every stage's real duration is
reported back on the result as `stage_seconds` — which is the number to look at
when you want to know what is actually costing you a minute.
"""

from __future__ import annotations

import json
import os
import time
from typing import Callable, Optional

import numpy as np

from . import areabeds, bathymetry, core, rivernet, stagecache

Progress = Callable[[float, str], None]

# The cached front of the pipeline: its stages, and the modules its code calls
# (followed through their imports by stagecache).
FRONT_STAGES = ("rasterise", "void_repair", "shore_snap", "lake_levels",
                "river_bed", "river_surface")
FRONT_MODULES = ("water", "bathymetry", "watersurface", "rivernet", "shoreline",
                 "riverwidth", "thalweg", "riverbranch", "core")


def _front_source() -> str:
    """This module's own part of the front: the block between its markers and
    the module-level helpers it calls."""
    import inspect
    text = open(__file__, encoding="utf-8").read()
    a = text.index("# ---- the FRONT: rasterise")
    b = text.index("# ---- end of the FRONT ----")
    return "\n".join([text[a:b], inspect.getsource(_mouth_band),
                      inspect.getsource(_segment_half_widths)])

# (key, label, share of the bar). Shares are rough wall-clock weights measured on
# a 20x20 km / 5 m block; they only need to be right enough that the bar does not
# sit at 3% for a minute and then jump.
STAGES = (
    ("rasterise",      "rasterising rivers & lakes",        0.10),
    ("void_repair",    "repairing lake voids",              0.05),
    ("shore_snap",     "snapping shorelines to flat water", 0.06),
    ("lake_levels",    "resolving lake levels",             0.06),
    ("river_bed",      "tracing rivers & enforcing a downhill bed", 0.12),
    ("river_surface",  "levelling river channels",          0.12),
    ("river_ground",   "setting base ground on the rivers", 0.10),
    ("carve_lakes",    "carving lake beds",                 0.08),
    ("surface_pyramid", "building the water-surface pyramid", 0.06),
    ("water_id",       "classifying water & lake identity", 0.06),
    ("carve_ocean",    "carving the seabed",                0.04),
    ("river_network",  "sampling the river polyline network", 0.04),
    ("hierarchy",      "building the depression hierarchy", 0.04),
    ("water_audit",    "auditing water against the hierarchy", 0.05),
    ("pack",           "packing tiles & writing the atlas", 0.17),
)


class _Stages:
    """Walks STAGES, reporting a fraction and recording how long each one took."""

    def __init__(self, progress: Optional[Progress], skip: frozenset = frozenset()):
        self._progress = progress
        self.seconds: dict = {}
        self._t0 = None
        self._key = None
        active = [s for s in STAGES if s[0] not in skip]
        self._order = [s[0] for s in active]
        self._n = 0
        total = sum(s[2] for s in active) or 1.0
        self._bounds = {}
        acc = 0.0
        for key, label, share in active:
            self._bounds[key] = (acc / total, (acc + share) / total, label)
            acc += share

    def begin(self, key: str) -> None:
        self.end()
        lo, _, label = self._bounds.get(key, (0.0, 0.0, key))
        self._key, self._t0 = key, time.time()
        self._n = self._order.index(key) + 1 if key in self._order else 0
        if self._progress:
            self._progress(lo, f"[{self._n}/{len(self._order)}] {label}")

    def within(self, frac: float, note: str = "") -> None:
        """Move the bar INSIDE the current stage. A stage that runs for minutes
        with a frozen label is indistinguishable from a hang, which is exactly
        how a slow river-network pass used to read."""
        if not self._progress or self._key is None:
            return
        lo, hi, label = self._bounds.get(self._key, (0.0, 1.0, self._key))
        text = f"[{self._n}/{len(self._order)}] {label}"
        if note:
            text += f" — {note}"
        self._progress(lo + (hi - lo) * min(max(frac, 0.0), 1.0), text)

    def end(self) -> None:
        if self._key is not None:
            self.seconds[self._key] = round(time.time() - self._t0, 3)
            self._key = None

    def done(self) -> None:
        self.end()
        if self._progress:
            self._progress(1.0, "done")


def run_process(
    plan: core.GridPlan,
    heights: np.ndarray,
    out_dir: str,
    *,
    features=None,
    survey_layers: Optional[dict] = None,
    n50_layer: Optional[dict] = None,
    source_kind: str = "DTM",
    nodata_fill_m: float = 0.0,
    height_min: Optional[float] = None,
    height_max: Optional[float] = None,
    include_water: bool = False,
    water_opts: Optional[dict] = None,
    progress: Optional[Progress] = None,
    stage_cache=None,
) -> core.PackResult:
    """
    Build the export in `out_dir` from an already-fetched height lattice.

    `stage_cache` (a `stagecache.StageCache`) reuses the front of the pipeline,
    rasterise through river_surface, when its code, options and inputs are
    unchanged. None computes everything.

    `heights` is the raw assembled lattice — float32, NaN for nodata, north-up,
    shaped `(plan.samples_y, plan.samples_x)`. It is COPIED before anything else:
    the carves write in place, and the caller's array is very often a dataset's
    read-only memory map that must survive to be processed again.

    `survey_layers` is the dataset's raw NVE lake-survey layers
    (`Dataset.bathymetry_geojson`), or None when the dataset predates them — the
    lake beds are then synthetic everywhere, and the manifest says so.
    """
    from . import (water, bathymetry, watersurface, waterid, rivernet, riverbed,
                   lakebed, rivermouth, shoreline, riverwidth, thalweg,
                   riverbranch)

    if heights.shape != (plan.samples_y, plan.samples_x):
        raise ValueError(
            f"heights {heights.shape} do not match the plan's lattice "
            f"{(plan.samples_y, plan.samples_x)} — wrong tile_cells, or a dataset "
            f"and a plan that were never the same region")

    leaf = np.array(heights, dtype=np.float32, copy=True)

    skip = frozenset() if include_water else frozenset(
        k for k, _, _ in STAGES if k != "pack")
    stages = _Stages(progress, skip=skip)

    surface_levels = None
    water_id_levels = None
    water_leaf = None
    river_net = None
    water_surface = None
    water_params: dict = {}
    lake_count = 0
    carve_depth_m = 0.0
    lake_ramp_m = 0.0
    lake_min_depth_m = 0.0
    lake_slope = 0.0
    lake_bed_model = lakebed.DEFAULT_MODEL
    lake_bed_params = None
    lake_bed_report: dict = {}
    sea_bed_report: dict = {}
    mouth_params = None
    shore_params = None
    shores = None
    width_params = None
    width_report: dict = {}
    snap_params = None
    thalweg_report: dict = {}
    side_channels = False
    river_depth_model = "discharge"
    depth_by_order_compat = None
    snap_report: dict = {}
    emit_geojson = False
    hier = None
    hypso = None
    flow_dirs = None
    catchment_area = None
    catchment_report = None
    codes0 = None
    audit = None
    base_report = None
    bed_report: dict = {"enabled": False}
    build_hier = False
    ocean_level_m = 0.0

    if include_water:
        opts = dict(water_opts or {})
        front_opts = {k: v for k, v in opts.items() if k not in ("features", "fetcher")}
        # `features`/`fetcher` are fetch-stage concerns that older callers passed
        # through this dict. Accept `features` as an override, drop `fetcher`:
        # this stage never goes to the network.
        features = opts.pop("features", None) if features is None else features
        opts.pop("fetcher", None)
        if features is None:
            raise ValueError(
                "include_water=True but no water features were supplied. "
                "run_process does not fetch — pass features= (or process a "
                "dataset that has water).")

        # Lake carve: deepen inward toward a maximum REAL depth over a long ramp,
        # so how deep a lake gets is decided by how big it is.
        carve_depth_m = float(opts.pop("lake_max_depth_m", bathymetry.DEFAULT_CARVE_DEPTH_M))
        lake_slope = float(opts.pop("lake_shore_slope", bathymetry.DEFAULT_SHORE_SLOPE))
        lake_ramp_m = float(opts.pop("lake_ramp_radius_m", 0.0))
        if "lake_bevel_px" in opts:        # legacy alias -> ramp width in metres
            lake_ramp_m = max(1.0, float(opts.pop("lake_bevel_px"))) * plan.spacing_m
        lake_min_depth_m = float(opts.pop("lake_min_depth_m", bathymetry.DEFAULT_MIN_DEPTH_M))
        # The lake bed model. `terrain` (default) continues the surrounding land
        # under the water and uses NVE surveys where they exist; `ramp` is the
        # legacy 1:1 ramp to carve_depth_m above.
        lake_bed_model = str(opts.pop("lake_bed_model", lakebed.DEFAULT_MODEL))
        if lake_bed_model not in lakebed.MODELS:
            raise ValueError(f"lake_bed_model must be one of {lakebed.MODELS}, "
                             f"not {lake_bed_model!r}")
        lbp = lakebed.LakeBedParams(min_depth_m=lake_min_depth_m)
        for key, attr in (("lake_slope_ratio", "slope_ratio"),
                          ("lake_bed_curvature", "curvature"),
                          ("lake_ring_fraction", "ring_fraction"),
                          ("lake_bed_noise", "noise_amplitude"),
                          ("lake_bed_noise_wavelength_m", "noise_wavelength_m"),
                          ("lake_bed_seed", "noise_seed"),
                          ("lake_bed_max_depth_m", "max_depth_m"),
                          ("lake_surveys", "use_surveys")):
            if key in opts:
                val = opts.pop(key)
                if val is not None:
                    setattr(lbp, attr, type(getattr(lbp, attr))(val)
                            if getattr(lbp, attr) is not None else float(val))
        lake_bed_params = lbp
        mouth_params = rivermouth.MouthParams(
            enabled=bool(opts.pop("river_mouths", True)))
        shore_params = shoreline.ShoreParams(
            enabled=bool(opts.pop("lake_shoreline", True)))
        width_params = riverwidth.WidthParams(
            enabled=bool(opts.pop("river_n50_widths", True)))
        snap_params = thalweg.SnapParams(
            enabled=bool(opts.pop("river_thalweg_snap", True)))
        side_channels = bool(opts.pop("river_side_channels", True))
        if survey_layers is None:
            survey_layers = opts.pop("bathymetry", None)
        else:
            opts.pop("bathymetry", None)
        lake_snap_px = int(opts.pop("lake_snap_px", water.DEFAULT_LAKE_SNAP_PX))
        depth_scale = float(opts.pop("river_depth_scale", 1.0))
        # How deep a river channel is: from its modelled discharge (default), or
        # the legacy table by stream order.
        river_depth_model = str(opts.pop("river_depth_model", "discharge"))
        if river_depth_model not in ("discharge", "order"):
            raise ValueError("river_depth_model must be 'discharge' or 'order', "
                             f"not {river_depth_model!r}")
        bank_tol_m = float(opts.pop("river_bank_tolerance_m",
                                    bathymetry.DEFAULT_BANK_TOLERANCE_M))
        ocean_level_m = float(opts.pop("ocean_level_m", waterid.DEFAULT_OCEAN_LEVEL_M))
        vertex_stride_m = float(opts.pop("river_vertex_stride_m", plan.spacing_m))
        runoff_m_per_year = float(opts.pop(
            "river_runoff_m_per_year",
            rivernet.DEFAULT_EFFECTIVE_RUNOFF_M_PER_YEAR))
        emit_geojson = bool(opts.pop("emit_geojson", False))
        estimate_lake_levels = bool(opts.pop("estimate_lake_levels", True))
        perimeter_cap = bool(opts.pop("lake_perimeter_cap", True))
        # None switches the check off; the default is the owner's p90 + 2 m.
        max_above_shore = opts.pop("lake_level_max_above_shore_m",
                                   water.DEFAULT_LEVEL_MAX_ABOVE_SHORE_M)
        max_above_shore = None if max_above_shore is None else float(max_above_shore)
        max_below_scan = opts.pop("lake_level_max_below_scan_m",
                                  water.DEFAULT_LEVEL_MAX_BELOW_SCAN_M)
        max_below_scan = None if max_below_scan is None else float(max_below_scan)
        max_above_scan = opts.pop("lake_level_max_above_scan_m",
                                  water.DEFAULT_LEVEL_MAX_ABOVE_SCAN_M)
        max_above_scan = None if max_above_scan is None else float(max_above_scan)
        twin_scan = opts.pop("lake_level_twin_max_scan_diff_m",
                             water.DEFAULT_LEVEL_TWIN_MAX_SCAN_DIFF_M)
        twin_scan = None if twin_scan is None else float(twin_scan)
        fill_lake_holes = bool(opts.pop("fill_lake_holes", True))
        # The water redesign's first milestone. All three default ON; turning all
        # three off reproduces the pre-redesign export byte for byte.
        downhill_bed = bool(opts.pop("downhill_river_bed", True))
        lake_edge_is_shore = bool(opts.pop("lake_edge_is_shore", True))
        lake_shore_8 = bool(opts.pop("lake_shore_8_connected", True))
        build_hier = bool(opts.pop("hierarchy", True))

        # Rasterise-only keys. `include_main_rivers` is a FETCH decision and is
        # meaningless here (the hovedelv layer is either in the dataset or it
        # isn't), so it is accepted and dropped rather than treated as an error.
        raster_opts = {}
        for k in ("width_by_order", "width_scale", "all_touched_rivers"):
            if k in opts:
                raster_opts[k] = opts.pop(k)
        opts.pop("include_main_rivers", None)

        # ---- the FRONT: rasterise .. river_surface, cached (see stagecache) ----
        # Everything up to the river levels depends only on the inputs, the
        # options and the code below plus the modules it calls; a run that
        # changes none of those reuses the saved state instead of recomputing.
        def _front(leaf):
            shores = None
            stages.begin("rasterise")
            water_leaf = water.rasterize_water(
                plan, features, fill_lake_holes=fill_lake_holes, **raster_opts)
            lake_count = len(water_leaf.lake_table)

            # 1. VOID REPAIR, before anything reads the bed. Kartverket returns a void
            #    lake interior as a finite 0/sentinel rather than NaN, so an isfinite
            #    test misses it entirely. Left in place it becomes the export's
            #    height_min and the shore ring keeps a fake pit right at the waterline.
            #    The carve below hides interior voids as a side effect but cannot reach
            #    the ring outside the polygon, and does nothing for lakes with neither
            #    an NVE hoyde nor a usable shoreline. See bathymetry's module docstring.
            stages.begin("void_repair")
            leaf = bathymetry.fill_lake_surface(leaf, water_leaf.type)

            # 1a2. SNAP each lake to its own flat water surface in the DTM. The NVE
            #      outline and the LiDAR block are independent products, so a one- or
            #      two-texel ring of the lake's own water plane falls outside the
            #      polygon and would render as a raised rim tracing the true shoreline
            #      just outside the water. See snap_lakes_to_flat_water.
            stages.begin("shore_snap")
            snap_report = water.snap_lakes_to_flat_water(
                water_leaf, leaf, max_px=lake_snap_px)

            # 1b. SNAPSHOT the repaired bed before ANY carve. Two consumers need it:
            #     the lake level estimator (which must read the LiDAR water surface,
            #     not a bowl we dug) and the river water level, whose whole model is
            #     "the water sits at the lowest ground the channel has here".
            leaf_uncarved = leaf.copy()

            # 1c. RESOLVE EVERY LAKE'S LEVEL, once, before anything reads one. NVE
            #     `hoyde` VERBATIM where NVE publishes one — it is the authored level
            #     and the DTM does not get a vote on it. Only for a lake without one is
            #     a level read off the (now repaired, still uncarved) DTM inside the
            #     polygon, and that estimate is capped by the ground ringing the lake.
            #     Everything downstream — the carve, the surface raster, the river
            #     tie-in, lakes.json — goes through WaterGrid.lake_level, so they cannot
            #     drift apart.
            stages.begin("lake_levels")
            level_report = water.apply_estimated_levels(
                water_leaf, leaf_uncarved, enabled=estimate_lake_levels,
                island=water_leaf.lake_island, perimeter_cap=perimeter_cap,
                max_above_shore_m=max_above_shore, max_below_scan_m=max_below_scan,
                max_above_scan_m=max_above_scan, twin_max_scan_diff_m=twin_scan)
            lake_surf = water_leaf.lake_surface_moh()

            # 1d. THE SHORELINE: the scan decides where the water ends. Lake samples the
            #     scan puts above the level become land (or islands); only the scanned
            #     water plane gets a modelled bed. Terrain model only, and before the
            #     rivers, so everything downstream sees the lake as it will ship.
            if lake_bed_model == lakebed.MODEL_TERRAIN:
                shores = shoreline.split_shores(water_leaf, leaf_uncarved,
                                                spacing_m=plan.spacing_m,
                                                params=shore_params)
                lake_surf = water_leaf.lake_surface_moh()

            # 2. TRACE the polylines, attach modelled mean-annual discharge to the
            #    authored graph, and re-rasterise ONLY the rivers at w=f(Q). Lakes,
            #    their snapped shores, ids, levels and island mask stay untouched.
            stages.begin("river_bed")
            traced = rivernet.trace_river_network(
                plan, features, water_leaf, leaf_uncarved,
                vertex_stride_m=vertex_stride_m, progress=stages.within)
            hydrology_report = rivernet.assign_discharge_and_width(
                traced, effective_runoff_m_per_year=runoff_m_per_year,
                width_scale=raster_opts.get("width_scale", 1.0),
                depth_from_q=(river_depth_model == "discharge"))
            # 2'. The VISUAL width per vertex: N50's river areas and width classes where
            #     the dataset has them, the modelled width elsewhere (see riverwidth).
            #     The hydraulic width stays on the segment for rivers.bin.
            centres: dict = {}
            vertex_w, width_report = riverwidth.vertex_widths(
                traced.segments, n50_layer, params=width_params, centres=centres)
            for s in traced.segments:
                s.vertex_width_m = vertex_w.get(s.seg_id)
            # 2''. Each stream onto the channel the scan shows: NVE's lines are N50's,
            #      often a valley side away from the bottom (see thalweg). Everything
            #      below — raster, level, profiles, rivers.bin — follows the moved lines.
            thalweg_report = thalweg.snap_segments(
                plan, traced.segments, leaf_uncarved, water_leaf, params=snap_params,
                centres=centres)
            # 2'''. No width stamped around a line may spill past its N50 area.
            areas = riverwidth.water_areas(n50_layer) if width_params.enabled else None
            width_report["fit_to_areas"] = riverwidth.fit_to_areas(
                traced.segments, areas, margin_m=plan.spacing_m)
            # 2iv. The side channels: arms and delta mouths N50 maps that no line runs
            #      through (see riverbranch). Each is a segment of its own from here
            #      on, raster, carve and rivers.bin alike.
            width_report["side_channels"] = (riverbranch.add_side_channels(
                plan, traced, areas, water_leaf,
                width_scale=raster_opts.get("width_scale", 1.0),
                depth_from_q=(river_depth_model == "discharge"))
                if side_channels and areas is not None else {"enabled": False})
            water.rerasterize_rivers(plan, water_leaf, traced.segments,
                                     clip_water=(areas.buffer(plan.spacing_m)
                                                 if areas is not None else None))

            # 2a. THE RIVER WATER LEVEL, from the uncarved ground: the lowest ground
            #    across each channel, levelled over that channel's own width, then
            #    raised (never lowered) to a lake's surface where the two meet. This
            #    has to come BEFORE the carve, because the carve stops at the waterline
            #    this defines — otherwise the trench is cut wherever the rasterised
            #    buffer went, cliff faces included.
            stages.begin("river_surface")
            river_level = watersurface.river_surface_moh(
                plan, features, water_leaf, leaf_uncarved,
                width_by_order=raster_opts.get("width_by_order"),
                width_scale=raster_opts.get("width_scale", 1.0),
                bank_tolerance_m=bank_tol_m,
                centrelines=([s.xy for s in traced.segments]
                             if snap_params.enabled or centres else None))
            # The raise-only tie-in, and later the ground raise that keeps a lake's
            # spill at its level, act only in a river's own inlet or outlet band: a
            # river that merely passes a lake is not tied to it.
            mouth_band = _mouth_band(plan, traced.segments, water_leaf)
            lake_tie = watersurface.lake_tie_in(water_leaf, lake_surf,
                                                mouth_band=mouth_band)
            # The level as it was before any downhill enforcement. The carve's bank
            # taper measures against THIS, so lowering a level cannot switch the
            # carve off under it.
            river_surf_measured = watersurface.apply_lake_tie_in(river_level, lake_tie)
            return {"water_leaf": water_leaf, "lake_count": lake_count, "leaf": leaf, "snap_report": snap_report, "leaf_uncarved": leaf_uncarved, "level_report": level_report, "lake_surf": lake_surf, "shores": shores, "traced": traced, "hydrology_report": hydrology_report, "centres": centres, "vertex_w": vertex_w, "width_report": width_report, "thalweg_report": thalweg_report, "areas": areas, "river_level": river_level, "mouth_band": mouth_band, "lake_tie": lake_tie, "river_surf_measured": river_surf_measured}

        stages.begin("stage_cache")
        front_key = stagecache.key(
            stagecache.code_hash(FRONT_MODULES, extra=[_front_source()],
                                 exclude=("process",)),
            config={"opts": front_opts, "nodata_fill_m": nodata_fill_m,
                    "source_kind": source_kind, "plan": plan},
            inputs=[heights, features, survey_layers, n50_layer])
        cache = stage_cache or stagecache.StageCache(None, [k for k, _, _ in STAGES])
        # Arrays the front rebuilds in a second or two from what is kept are
        # not saved: each is dropped only when its rebuild matches it exactly.
        rebuild = {
            "leaf": lambda st: st["leaf_uncarved"].copy(),
            "lake_surf": lambda st: st["water_leaf"].lake_surface_moh(),
            "river_surf_measured": lambda st: watersurface.apply_lake_tie_in(
                st["river_level"], st["lake_tie"]),
            "mouth_band": lambda st: _mouth_band(plan, st["traced"].segments,
                                                 st["water_leaf"]),
        }
        front = cache.load("front", front_key, FRONT_STAGES)
        if front is None:
            front = _front(leaf)
            cache.save("front", front_key, front, rebuild=rebuild)
        else:
            stagecache.restore(front, rebuild)
        (water_leaf, lake_count, leaf, snap_report, leaf_uncarved, level_report, lake_surf, shores, traced, hydrology_report, centres, vertex_w, width_report, thalweg_report, areas, river_level, mouth_band, lake_tie, river_surf_measured) = (
            front[k] for k in ("water_leaf", "lake_count", "leaf", "snap_report", "leaf_uncarved", "level_report", "lake_surf", "shores", "traced", "hydrology_report", "centres", "vertex_w", "width_report", "thalweg_report", "areas", "river_level", "mouth_band", "lake_tie", "river_surf_measured"))
        del front
        # ---- end of the FRONT ----

        shaped_profiles = None
        river_surf = river_surf_measured

        # 2b. BASE GROUND ON THE RIVERS. Nothing is cut: the runtime cuts a line
        #     river's trench from rivers.bin and an area river's from
        #     river_area_beds.bin. On the river mask (each centreline buffered to
        #     its width, plus the N50 river areas) the ground is the river's level,
        #     lowered or lifted to it, so it holds no channel shape a dam could
        #     leave behind. Ground the scan saw more than twice the bank
        #     tolerance above the channel's measured water (a bank or cliff the
        #     mask laps onto) keeps its height.
        #     The bank ceiling the profile reads is the ground as shipped, so a
        #     second pass reads the base ground the first pass's level makes.
        stages.begin("river_ground")
        area_idx = _area_river_samples(plan, areas, water_leaf.type)
        river_mask = river_ground_mask(plan, traced.segments, water_leaf.type,
                                       area_idx)
        # The river may not stand above the lowest scan just outside its mask:
        # otherwise a steepest-descent walk steps off it there.
        outer_cap, outer_report = river_outer_ceiling(
            plan, traced.segments, river_mask, leaf_uncarved, water_leaf.type)
        bank_ground = leaf_uncarved
        passes = riverbed.BANK_PROFILE_PASSES if downhill_bed else 1
        for bank_pass in range(passes):
            if downhill_bed:
                low_level, bed_report, shaped_profiles = riverbed.downhill_river_bed(
                    plan, traced, water_leaf, leaf_uncarved, river_level,
                    depth_scale=depth_scale,
                    width_by_order=raster_opts.get("width_by_order"),
                    width_scale=raster_opts.get("width_scale", 1.0),
                    bank_ground=bank_ground,
                    starting_profiles=(shaped_profiles if bank_pass else None),
                    soften_gentle_drops=(bank_pass == passes - 1),
                    return_profiles=True, outer_ceiling=outer_cap)
                river_surf = watersurface.apply_lake_tie_in(low_level, lake_tie)
                del low_level
                bed_report["bank_profile_passes"] = int(passes)
                bed_report["outer_ceiling"] = outer_report
                # The cap is measured on the first pass, which shapes from scratch.
                if bed_report.get("outer_cap"):
                    outer_report["effect"] = bed_report["outer_cap"]
                bed_report.pop("outer_cap", None)
            leaf = leaf_uncarved.copy()
            ground_report = base_river_ground(
                leaf, plan, traced.segments, river_mask, river_surf,
                river_surf_measured, water_leaf.type, shaped_profiles,
                bank_tolerance_m=bank_tol_m)
            bank_ground = leaf
        del river_level, lake_tie, river_mask, river_surf_measured, outer_cap
        # Descent on the vertices' own samples of the ground as shipped.
        bed_report.update(riverbed.pixel_descent(plan, traced, leaf))
        # The ground the lakes continue under them: base ground, before any bed.
        lake_ground = leaf.copy()
        del leaf_uncarved, bank_ground

        # 3. Carve the lake beds. The water plane must not z-fight the
        #    LiDAR-flattened lake surface, and — since lakes can drain at runtime —
        #    the bed must also pass for ground once exposed: the `terrain` model
        #    continues the land around each lake under it, with NVE surveys where
        #    they exist (see lakebed). Safe for the solver only because the lake
        #    level is authored and pinned, the shore ring stays on the waterline and
        #    no rim is lowered — see carve_lake_beds.
        #
        #    `estimate_missing` is tied to the SAME switch that governs the surface
        #    raster. It must never be true while the raster is empty: the carve's
        #    private shore-estimate fallback is exactly how lakes without an NVE
        #    hoyde ended up as 20 m dry pits. Either both know a level, or neither
        #    touches the lake.
        stages.begin("carve_lakes")
        if lake_bed_model == lakebed.MODEL_RAMP:
            leaf = bathymetry.carve_lake_beds(
                leaf,
                water_leaf.type,
                plan.spacing_m,
                surface_moh=lake_surf,
                carve_depth_m=carve_depth_m,
                shore_slope=lake_slope,
                ramp_m=lake_ramp_m or None,
                min_depth_m=lake_min_depth_m,
                island=water_leaf.lake_island,
                estimate_missing=False,
                edge_is_shore=lake_edge_is_shore,
                shore_8_connected=lake_shore_8,
            )
        else:
            surveys = lakebed.parse_surveys(survey_layers, step_m=plan.spacing_m)
            # The model builds the scanned water plane only, from its anchor; the
            # rest of each lake is scanned ground and keeps its height.
            plane_type = np.where(shores.plane, water.TYPE_LAKE,
                                  water.TYPE_LAND).astype(water_leaf.type.dtype)
            leaf, lake_bed_report = lakebed.build_lake_beds(
                leaf, plane_type, plan.spacing_m,
                surface_moh=shores.anchor,
                ground_m=lake_ground,
                lake_id=water_leaf.lake_id,
                lake_table=water_leaf.lake_table,
                island=water_leaf.lake_island,
                surveys=surveys,
                world_origin=(plan.origin_x, plan.origin_y),
                params=lake_bed_params,
                edge_is_shore=lake_edge_is_shore,
                shore_8_connected=lake_shore_8,
                progress=stages.within,
            )
            lake_bed_report["dataset_has_bathymetry"] = survey_layers is not None
            del plane_type
            # The lake's own ring no longer sits on the waterline; hold it there
            # only where the lake would otherwise drain (see shoreline).
            shores.report["sealed_samples"] = shoreline.seal_shores(
                leaf, water_leaf, lake_surf, edge_is_shore=lake_edge_is_shore)
            lake_bed_report["shoreline"] = shores.report

            # 3b. Carry each river's channel on into its lake: the bed just built
            #     treats a mouth as shore, which left a line on the waterline right
            #     across every channel. Depths are the profile's: level over base
            #     ground, less the channel's depth. See rivermouth.
            mouths = rivermouth.find_mouths(
                plan, traced.segments,
                _vertex_beds(plan, traced.segments, shaped_profiles, lake_ground,
                             depth_scale),
                lake_surf, spacing_m=plan.spacing_m, depth_scale=depth_scale)
            raised: list = []
            leaf, lake_bed_report["river_mouths"] = rivermouth.carve_river_mouths(
                leaf, mouths, plan=plan, water_type=water_leaf.type,
                lake_id=water_leaf.lake_id, island=water_leaf.lake_island,
                params=mouth_params, raised_out=raised)
            # An outlet's riffle raises river samples. The water going over it is
            # the lake's, at the lake's level.
            riffle_level = {}
            for rr, cc, lvl in raised:
                cur = river_surf[rr, cc]
                river_surf[rr, cc] = np.where(np.isfinite(cur),
                                              np.maximum(cur, lvl), lvl)
                for i in (rr * plan.samples_x + cc).tolist():
                    riffle_level[i] = max(riffle_level.get(i, -np.inf), lvl)
            # ...and so must the polylines' `level`, which is read from the shaped
            # profiles rather than back from the raster. Only the outlet river's
            # own run of vertices straight after its lake span: another river
            # crossing a riffle sample is not leaving that lake, and raising it
            # mid-reach would make its level rise downstream.
            if riffle_level and shaped_profiles:
                for seg in traced.segments:
                    prof = shaped_profiles.get(seg.seg_id)
                    if prof is None or not seg.lake_spans:
                        continue
                    ri, ci = rivernet._nearest_idx(plan, seg.xy)
                    flat = ri * plan.samples_x + ci
                    for _a, b, _lid in seg.lake_spans:
                        k = b + 1
                        while k < seg.n and int(flat[k]) in riffle_level:
                            lv = riffle_level[int(flat[k])]
                            if not np.isfinite(prof[2][k]) or prof[2][k] < lv:
                                prof[2][k] = lv
                            k += 1

        # 4. Unified water surface (lakes = authored level, rivers = the channel
        #    level from step 2), then its water-only pyramid.
        stages.begin("surface_pyramid")
        water_surface = watersurface.combine_water_surface(lake_surf, river_surf)
        surface_levels = watersurface.build_surface_pyramid(water_surface, plan.num_levels)

        # 5. Class + authored lake identity. Ocean is flood-filled inward from the
        #    map edges, not thresholded, so inland sub-sea-level ground (including
        #    the bowls just carved) is never mislabelled sea.
        stages.begin("water_id")
        ocean = waterid.ocean_mask_from_edges(
            leaf, ocean_level_m,
            exclude=(water_leaf.type != water.TYPE_LAND))
        water_id_leaf = waterid.build_water_id(water_leaf, ocean)
        water_id_levels = waterid.build_water_id_pyramid(water_id_leaf, plan.num_levels)

        # 5b. THE SEABED. Kartverket gives the sea as 0 m with nothing below it, so
        #     the ocean plane needs a floor carved under it. After the ocean mask,
        #     which is read off the sea's own surface, and before anything that reads
        #     the ground as shipped. The terrain model whatever the lakes use: the
        #     ramp is a lake's, flat from 20 m down. The sea goes on past the map, so
        #     its edge is never shore.
        stages.begin("carve_ocean")
        leaf, sea_bed_report = lakebed.build_lake_beds(
            leaf,
            np.where(ocean, water.TYPE_LAKE, water.TYPE_LAND).astype(
                water_leaf.type.dtype),
            plan.spacing_m,
            surface_moh=np.where(ocean, np.float32(ocean_level_m), np.float32(np.nan)),
            ground_m=lake_ground,
            world_origin=(plan.origin_x, plan.origin_y),
            params=lake_bed_params,
            edge_is_shore=False,
            shore_8_connected=lake_shore_8,
            progress=stages.within,
        )

        # 6. The polylines. Open-channel `level` comes directly from the shaped
        #    vertices that were spread into the raster, avoiding a lossy
        #    nearest-pixel readback, and `z` is that level less the channel's depth.
        #    Lake spans stay authored.
        stages.begin("river_network")
        river_net = rivernet.build_river_network(
            plan, features, water_leaf, lake_ground,
            water_surface=water_surface,
            shaped_profiles=shaped_profiles,
            vertex_stride_m=vertex_stride_m, depth_scale=depth_scale,
            traced=traced, progress=stages.within)
        river_net.report["hydrology"] = hydrology_report
        river_net.report["width_model"] = {
            "formula": "width_m = clamp(a * discharge_m3_s^b, min_m, max_m) * scale",
            "quantity": "full channel width",
            "units": "metres",
            "evaluation": "evaluate in float64 from the stored f32 discharge, then store f32",
            "a": rivernet.DEFAULT_WIDTH_COEFFICIENT,
            "b": rivernet.DEFAULT_WIDTH_EXPONENT,
            "min_m": rivernet.DEFAULT_MIN_WIDTH_M,
            "max_m": rivernet.DEFAULT_MAX_WIDTH_M,
            "scale": raster_opts.get("width_scale", 1.0),
        }
        if river_depth_model == "discharge":
            river_net.report["depth_model"] = {
                "formula": "depth_m = clamp(c * discharge_m3_s^f, min_m, max_m) * scale",
                "quantity": "channel carve depth below the river's water level",
                "units": "metres",
                "c": rivernet.DEFAULT_DEPTH_COEFFICIENT,
                "f": rivernet.DEFAULT_DEPTH_EXPONENT,
                "min_m": rivernet.DEFAULT_MIN_DEPTH_M,
                "max_m": rivernet.DEFAULT_MAX_DEPTH_M,
                "scale": depth_scale,
                "note": "f differs from the runtime's DEPTH_EXPONENT (0.4) on "
                        "purpose: a steeper curve over this tile's discharge range. "
                        "water_surface.river_carve_depth_by_order_m now holds the "
                        "median of this depth per stream order, for readers that "
                        "still look depth up by order.",
            }
            by_order: dict = {}
            for s in traced.segments:
                if s.depth_m:
                    by_order.setdefault(min(max(int(s.order), 1), 8), []).append(s.depth_m)
            depth_by_order_compat = {
                str(o): round(float(np.median(by_order[o])) * depth_scale, 3)
                if o in by_order else round(rivernet.DEFAULT_MIN_DEPTH_M * depth_scale, 3)
                for o in range(1, 9)}
        else:
            depth_by_order_compat = None
        # Base ground: heights.atlas and everything built on it (hierarchy,
        # labels, flow, audit) carry no river trench. The runtime cuts a line
        # river's trench from rivers.bin, and an area river's from
        # river_area_beds.bin, both scaled by the river's flow.
        base_report = {"river_ground": ground_report,
                       "raised_beside_lakes": raise_rivers_beside_lakes(
                           leaf, river_surf, water_leaf.type,
                           mouth_band=mouth_band)}
        del mouth_band
        lo, hi = core.resolve_height_range(leaf, height_min, height_max)
        base_report["guide_lines"] = guide_river_lines(
            leaf, plan, river_net.segments, water_leaf.type, lake_surf,
            groove_m=(hi - lo) / 65535.0)
        # The river mouths opened inlet throats in the shore ring; where the
        # ground as shipped would let a lake drain through one, it closes again.
        base_report["shore_samples_resealed"] = shoreline.seal_shores(
            leaf, water_leaf, lake_surf, edge_is_shore=lake_edge_is_shore)
        area_depth, base_report["area_rivers"] = _area_depths(
            water_leaf, plan.spacing_m, area_idx, depth_scale=depth_scale,
            width_by_order=raster_opts.get("width_by_order"),
            width_scale=raster_opts.get("width_scale", 1.0))
        base_report["area_rivers"]["vertices_flattened"] = _flatten_area_vertices(
            plan, river_net.segments, area_idx)
        area_owner, area_reach = areabeds.assign_segments(
            plan, river_net.segments, area_idx)
        base_report["area_rivers"]["samples_without_segment"] = int((area_owner < 0).sum())
        del lake_ground, shaped_profiles

        # 7. THE DEPRESSION HIERARCHY, on the heights exactly as they will be
        #    packed. Nothing below this point may touch `leaf`: the hierarchy
        #    describes these codes and no others (WATER_REDESIGN.md §3).
        if build_hier:
            from . import flowdir, hierarchy, wateraudit
            stages.begin("hierarchy")
            hmin_p, hmax_p = core.resolve_height_range(leaf, height_min, height_max)
            codes0 = core.pack_leaf_codes(leaf, hmin_p, hmax_p, nodata_fill_m)
            hier = hierarchy.build_hierarchy(
                codes0, hmin_p, hmax_p, spacing_m=plan.spacing_m, ocean=ocean)
            river_net.report["hierarchy_attachment"] = \
                rivernet.attach_hierarchy_nodes(plan, river_net, hier)
            hypso = hierarchy.build_hypsometry(
                hier, codes0, spacing_m=plan.spacing_m)
            flow_dirs = flowdir.build_flow_directions(codes0)
            catchment_area, catchment_report = flowdir.node_catchment_areas(
                flow_dirs, hier.labels, hier.nodes, spacing_m=plan.spacing_m)

            # 8. Match authored lakes to nodes and audit rivers and depressions.
            #    Writes each matched lake into its node, so it runs before packing.
            stages.begin("water_audit")
            audit = wateraudit.run_audit(plan, hier, codes0, water_leaf, ocean,
                                         river_net)

        water_params = {
            "river_width_scale": raster_opts.get("width_scale", 1.0),
            "river_depth_scale": depth_scale,
            "river_depth_model": river_depth_model,
            "river_bank_tolerance_m": bank_tol_m,
            "river_vertex_stride_m": vertex_stride_m,
            "river_effective_runoff_m_per_year": runoff_m_per_year,
            "lake_carve_depth_m": carve_depth_m,
            "lake_shore_slope": lake_slope,
            "lake_shore_ramp_m": lake_ramp_m or (carve_depth_m / max(lake_slope, 1e-6)),
            "lake_min_depth_m": lake_min_depth_m,
            "lake_bed_model": lake_bed_model,
            "lake_bed": (lake_bed_params.to_dict()
                         if lake_bed_model == lakebed.MODEL_TERRAIN else None),
            "river_mouths": (mouth_params.to_dict()
                             if lake_bed_model == lakebed.MODEL_TERRAIN else None),
            "lake_shoreline": (shore_params.to_dict()
                               if lake_bed_model == lakebed.MODEL_TERRAIN else None),
            "lake_snap_px": lake_snap_px,
            "lake_holes_filled": fill_lake_holes,
            "ocean_level_m": ocean_level_m,
            "include_main_rivers": bool(getattr(features, "main_rivers", None)),
            "estimate_lake_levels": estimate_lake_levels,
            "lake_perimeter_cap": perimeter_cap,
            "lake_level_max_above_shore_m": max_above_shore,
            "downhill_river_bed": downhill_bed,
            "lake_edge_is_shore": lake_edge_is_shore,
            "lake_shore_8_connected": lake_shore_8,
            "hierarchy": build_hier,
        }

    stages.begin("pack")
    levels = core.build_pyramid(leaf, plan.num_levels)
    res = core.export_tiles(plan, levels, out_dir,
                            nodata_fill_m=nodata_fill_m,
                            height_min=height_min, height_max=height_max,
                            source_kind=source_kind)
    res.water_grid = water_leaf
    res.river_net = river_net
    res.water_id_leaf = water_id_levels[0] if water_id_levels else None
    res.coarse_level = levels[-1]
    res.terrain_leaf = leaf
    res.water_surface = water_surface
    res.hierarchy = hier
    res.water_audit = audit

    if hier is not None:
        from . import flowdir, hierarchy, wateraudit
        if (res.height_min, res.height_max) != (hier.height_min, hier.height_max):
            raise RuntimeError("hierarchy was built on a different packing range "
                               "than the atlas was written with")
        # Label pyramid: each coarse level from the one below and THAT level's
        # packed heights, i.e. exactly what heights.atlas holds there.
        # One code grid per level (the last is never gathered from, but keeps
        # the list aligned with the pyramid).
        code_levels = [codes0] + [
            core.pack_leaf_codes(levels[l], res.height_min, res.height_max,
                                 nodata_fill_m)
            for l in range(1, plan.num_levels)]
        label_levels = hierarchy.build_label_pyramid(hier.labels, code_levels)
        del code_levels
        labels_info = hierarchy.export_labels_atlas(plan, label_levels, out_dir)
        del label_levels
        hier_info = hierarchy.write_hierarchy_bin(
            hier, os.path.join(out_dir, hierarchy.HIERARCHY_FILE))
        hypso_info = hierarchy.write_hypsometry_bin(
            hypso, os.path.join(out_dir, hierarchy.HYPSOMETRY_FILE))
        flow_info = flowdir.export_flowdir_atlas(plan, flow_dirs, out_dir)
        catch_info = flowdir.write_catchments_bin(
            catchment_area, os.path.join(out_dir, flowdir.CATCHMENTS_FILE))
        res.manifest["atlas"]["labels_file"] = labels_info["atlas_file"]
        res.manifest["atlas"]["bytes_per_sample"][labels_info["atlas_file"]] = \
            hierarchy.LABELS_BYTES_PER_SAMPLE
        _note_atlas_file(res.manifest, labels_info["atlas_file"], labels_info["bytes"])
        res.manifest["atlas"]["flowdir_file"] = flow_info["file"]
        res.manifest["atlas"]["bytes_per_sample"][flow_info["file"]] = \
            flowdir.FLOWDIR_BYTES_PER_SAMPLE
        _note_atlas_file(res.manifest, flow_info["file"], flow_info["bytes"])
        res.manifest["hierarchy"] = hierarchy.manifest_block(
            hier, hier_file=hier_info, labels=labels_info,
            minor_depth_m=hierarchy.DEFAULT_MINOR_DEPTH_M,
            minor_area_m2=hierarchy.DEFAULT_MINOR_AREA_M2,
            ocean_level_m=ocean_level_m)
        res.manifest["hierarchy"]["hypsometry"] = hierarchy.hypsometry_manifest(
            hier, hypso, hypso_info, spacing_m=plan.spacing_m)
        res.manifest["hierarchy"]["catchments"] = flowdir.catchments_manifest(
            hier.node_count, catch_info, catchment_report,
            spacing_m=plan.spacing_m)
        res.manifest["flow_direction"] = flow_info
        res.manifest["water_audit"] = wateraudit.write_audit(audit, out_dir)

    if surface_levels is not None:
        from . import watersurface, waterid, rivernet

        # The surface atlas packs on the SAME [height_min, height_max] as the height atlas,
        # so it can only be written now that export_tiles has finalised that range.
        wsurf = watersurface.export_surface_tiles(
            plan, surface_levels, out_dir, res.height_min, res.height_max)
        # Name the surface atlas in the header so the runtime opens the second handle.
        res.manifest["atlas"]["surface_file"] = wsurf["atlas_file"]
        res.manifest["atlas"]["bytes_per_sample"][wsurf["atlas_file"]] = 2
        _note_atlas_file(res.manifest, wsurf["atlas_file"], wsurf["bytes"])
        wsurf["lake_count"] = lake_count
        if base_report is not None:
            wsurf["base_ground"] = base_report
        wsurf["lake_levels"] = level_report
        wsurf["discharge"] = river_net.report.get("hydrology", {})
        wsurf["width_model"] = river_net.report.get("width_model", {})
        if depth_by_order_compat is not None:
            wsurf["river_carve_depth_by_order_m"] = depth_by_order_compat
            wsurf["depth_model"] = river_net.report.get("depth_model", {})
        wsurf["visual_widths"] = {
            **width_report,
            "dataset_has_n50": n50_layer is not None,
            "method": "per-vertex visual width: the N50 river polygon's width across "
                      "the centreline where one exists (median- and mean-smoothed "
                      "along the river, tapered back over taper_m, mask clipped to "
                      "the polygon plus one sample), N50 width class 2 caps the "
                      "hydraulic width at 3 m and class 3 holds it to 3-15 m, "
                      "elsewhere the hydraulic width; written to river_widths.bin",
        }
        wsurf["thalweg_snap"] = {
            **thalweg_report,
            "method": "each stream vertex moved along its normal, at most "
                      "max_offset_m, to where the ground stands least above its "
                      "lower bank; a shortest path per segment with costs for "
                      "offset and sideways change, downstream-first so "
                      "confluences stay joined; lake vertices and rivers wider "
                      "than 2*max_half_width_m are moved to the middle of their "
                      "N50 river area instead. rivers.bin "
                      "carries the moved vertices; geom_hash still identifies "
                      "the mapped run",
        }
        wsurf["lake_bathymetry"] = _lake_bathymetry_block(
            lake_bed_model, lake_bed_report, snap_report, water_params) \
            if lake_bed_model == "terrain" else {
            "enabled": True,
            "model": "ramp",
            "carve_depth_m": float(carve_depth_m),
            "shore_slope_m_per_m": float(lake_slope),
            "shore_ramp_m": float(lake_ramp_m or (carve_depth_m / max(lake_slope, 1e-6))),
            "min_depth_m": float(lake_min_depth_m),
            "edge_is_shore": bool(water_params.get("lake_edge_is_shore", False)),
            "shore_8_connected": bool(water_params.get("lake_shore_8_connected", False)),
            "method": "linear_ramp_below_known_surface",
            "ramp_anchor": "waterline",
            "ramp_profile_m": "a STRAIGHT ramp: depth = carve_depth_m * clip((metres "
                              "from the waterline) / shore_ramp_m, 0, 1), flat from "
                              "there inward. shore_ramp_m = carve_depth_m / "
                              "shore_slope_m_per_m, so at slope 1.0 a 20 m bed takes "
                              "20 m of shore. A body too small to reach carve_depth_m "
                              "has its profile scaled up just far enough to reach "
                              "min_depth_m at its deepest sample",
            "shoreline_snap": snap_report,
            "islands": ("lake polygon holes are rasterised as lake so the surface "
                        "runs through them, but their DTM height is left alone and "
                        "they act as shore for the ramp; depth = max(0, level - "
                        "terrain) hides them"),
            "rationale": "LiDAR returns the lake SURFACE as terrain height, so "
                         "without a carve the water plane and the terrain are "
                         "coincident. Safe for the solver: ramped, never breaks "
                         "the rim, and the lake level is authored and pinned.",
        }
        wsurf["sea_bathymetry"] = {
            "method": "the terrain lake bed model (lake_bathymetry) on the ocean "
                      "samples at ocean_level_m, with the map edge as open sea",
            **sea_bed_report,
        }
        wsurf["river_bathymetry"] = {
            "enabled": True,
            "depth_scale": float(water_params.get("river_depth_scale", 1.0)),
            "method": "trench_under_the_channel_scaled_by_modelled_width",
            "bank_tolerance_m": float(water_params.get("river_bank_tolerance_m", 0.0)),
            "downhill_bed": bed_report,
            "level": "the uncarved centreline ground capped at the lowest dry bank, "
                     "made downstream-only and smoothed by a symmetric box mean; "
                     "accordant at confluences and graded onto authored lake levels, "
                     "then spread flat across the channel",
            "profile": "depth = depth_by_order(order) * smoothstep(distance from "
                       "bank / modelled channel half-width), cut in full while the "
                       "sample is within bank_tolerance_m of the water level and "
                       "tapering to nothing at twice that; a one-sample channel "
                       "takes full depth as a step",
            "rationale": "the bank ceiling prevents a water sheet sloping off a low "
                         "channel edge; symmetric smoothing removes running-minimum "
                         "stairs without fitting or raising; the bed target follows "
                         "every lowering so the shaped surface still fills its trench.",
        }
        res.manifest["water_surface"] = wsurf

        wid = waterid.export_water_id_tiles(plan, water_id_levels, out_dir)
        wid["lake_islands"] = waterid.export_lake_islands(
            water_leaf.lake_island, out_dir)
        res.manifest["atlas"]["water_id_file"] = wid["atlas_file"]
        res.manifest["atlas"]["bytes_per_sample"][wid["atlas_file"]] = 2
        _note_atlas_file(res.manifest, wid["atlas_file"], wid["bytes"])
        res.manifest["water_id"] = wid

        res.manifest["water_vector"] = rivernet.export_river_network(
            river_net, plan, out_dir, emit_geojson=emit_geojson)
        res.manifest["water_vector"]["river_area_beds"] = areabeds.write_area_beds_bin(
            plan, area_idx, area_depth, area_owner, area_reach,
            os.path.join(out_dir, areabeds.AREA_BEDS_FILE))
        del area_idx, area_depth, area_owner

        res.manifest["generator"] = rivernet.generator_metadata(plan, {
            "source_kind": source_kind,
            "nodata_fill_m": nodata_fill_m,
            "height_min_m": res.height_min,
            "height_max_m": res.height_max,
            "tile_cells": plan.tile_cells,
            "water": water_params,
        })

        with open(os.path.join(out_dir, "manifest.json"), "w") as f:
            json.dump(res.manifest, f, indent=2)

        # Post-processing: reads water_id/labels back from the finished atlases
        # (so it also runs on an old export) and rewrites the manifest.
        from . import lakeindex
        lakeindex.write_lake_indexes(out_dir, res.manifest)
    else:
        from . import rivernet
        res.manifest["generator"] = rivernet.generator_metadata(plan, {
            "source_kind": source_kind,
            "nodata_fill_m": nodata_fill_m,
            "height_min_m": res.height_min,
            "height_max_m": res.height_max,
            "tile_cells": plan.tile_cells,
            "water": None,
        })
        with open(os.path.join(out_dir, "manifest.json"), "w") as f:
            json.dump(res.manifest, f, indent=2)

    stages.done()
    res.stage_seconds = stages.seconds
    return res


def _area_river_samples(plan, areas, water_type: np.ndarray) -> np.ndarray:
    """Flat indices of the river samples inside an N50 river area (grown by one
    sample, the clip the river raster used)."""
    from . import water

    if areas is None or areas.is_empty:
        return np.zeros(0, dtype=np.intp)
    from rasterio.features import rasterize
    inside = rasterize([areas.buffer(plan.spacing_m)], out_shape=water_type.shape,
                       transform=water.sample_grid_transform(plan, level=0),
                       fill=0, default_value=1, dtype="uint8")
    return np.flatnonzero((inside != 0) & (water_type == water.TYPE_RIVER))


def _flatten_area_vertices(plan, segments: list, area_idx: np.ndarray) -> int:
    """An area river's bed is river_area_beds.bin, so its vertices carry no trench
    for the runtime's line stamp: bed = water level. Returns the vertices changed."""
    changed = 0
    for seg in segments:
        inside = (areabeds.area_vertex_mask(plan, seg, area_idx)
                  & np.isfinite(seg.level) & (seg.z < seg.level))
        seg.z[inside] = seg.level[inside]
        changed += int(inside.sum())
    return changed


def _area_depths(wg, spacing_m: float, idx: np.ndarray, *, depth_scale: float = 1.0,
                 width_by_order: Optional[dict] = None,
                 width_scale: float = 1.0) -> tuple[np.ndarray, dict]:
    """Each area-river sample's bed depth below base ground: the river
    cross-section rule (`bathymetry.river_cross_section_depth`)."""
    if idx.size:
        xs = bathymetry.river_cross_section_depth(
            wg.type, wg.weight, spacing_m, depth_scale=depth_scale,
            width_by_order=width_by_order, width_scale=width_scale,
            width_m=wg.width_m, depth_m=wg.depth_m)
        depth = xs.ravel()[idx].astype(np.float32)
        del xs
    else:
        depth = np.zeros(0, dtype=np.float32)
    cut = depth[depth > 0]
    return depth, {
        "samples": int(idx.size),
        "samples_below_base": int(cut.size),
        "depth_median_m": round(float(np.median(cut)), 3) if cut.size else 0.0,
        "depth_p95_m": round(float(np.percentile(cut, 95)), 3) if cut.size else 0.0,
        "depth_max_m": round(float(cut.max()), 3) if cut.size else 0.0,
    }


def _segment_half_widths(s, spacing_m: float) -> np.ndarray:
    """A segment's half-width per vertex: its visual width where it has one, else
    the hydraulic width, floored at half a cell as the river raster's is."""
    vw = getattr(s, "vertex_width_m", None)
    if vw is not None and len(vw) == s.n:
        w = np.asarray(vw, dtype=np.float64)
    else:
        w = np.full(s.n, float(s.width_m or 0.0))
    w = np.where(np.isfinite(w), w, 0.0)
    return np.maximum(0.5 * w, 0.5 * float(spacing_m))


def river_ground_mask(plan, segments: list, water_type: np.ndarray,
                      area_idx: np.ndarray) -> np.ndarray:
    """
    The samples base ground puts at a river's level: every centreline buffered to
    its half-width (`_segment_half_widths`), all samples touched, plus the river
    samples in an N50 river area. Never a lake sample.
    """
    from rasterio.features import rasterize
    from shapely.geometry import LineString, Point

    from . import water

    sp = float(plan.spacing_m)
    shapes = []
    for s in segments:
        if s.xy is None or s.n < 1:
            continue
        xy = np.asarray(s.xy, dtype=np.float64)
        half = _segment_half_widths(s, sp)
        if s.n == 1:
            shapes.append(Point(xy[0]).buffer(float(half[0])))
            continue
        # Runs of equal half-width (to a quarter metre), each buffered by its
        # widest vertex, so a segment costs a few shapes and not one per step.
        q = np.ceil(np.maximum(half[:-1], half[1:]) * 4.0) / 4.0
        start = 0
        for k in range(1, q.size + 1):
            if k == q.size or q[k] != q[start]:
                shapes.append(LineString(xy[start:k + 1]).buffer(float(q[start])))
                start = k
    mask = np.zeros(water_type.shape, dtype=bool)
    if shapes:
        mask = rasterize(((g, 1) for g in shapes), out_shape=water_type.shape,
                         transform=water.sample_grid_transform(plan, level=0),
                         fill=0, all_touched=True, dtype="uint8") != 0
    if area_idx.size:
        mask.ravel()[area_idx] = True
    mask &= water_type != water.TYPE_LAKE
    return mask


def river_outer_ceiling(plan, segments: list, mask: np.ndarray, scan: np.ndarray,
                        water_type: np.ndarray) -> tuple[dict, dict]:
    """
    Per open-channel vertex, the lowest ground just outside the river mask ACROSS
    the channel: along the vertex's normal, both ways, the first sample past the
    mask's edge, read only if it is land; the lower of the two sides (seg_id ->
    metres, inf where neither side reaches land within the half-width plus three
    cells). Read across the channel and at the vertex's own position along it,
    never ahead, so a stream's own fall does not pull its level down. The
    downhill profile caps its level there (`riverbed.downhill_profiles`'s
    `outer_ceiling`).
    """
    from . import riverbed, water

    sp = float(plan.spacing_m)
    SY, SX = mask.shape
    land = water_type == water.TYPE_LAND
    out: dict = {}
    capped = 0
    for s in segments:
        if s.xy is None or s.n < 1:
            continue
        xy = np.asarray(s.xy, dtype=np.float64)
        cap = np.full(s.n, np.inf)
        open_v = np.ones(s.n, dtype=bool)
        for a, b, _lid in s.lake_spans:
            open_v[a:b + 1] = False
        normals = riverbed._vertex_normals(xy)
        reach = _segment_half_widths(s, sp) + 3.0 * sp
        steps = int(np.ceil(float(reach.max()) / (0.5 * sp)))
        for side in (1.0, -1.0):
            found = ~open_v.copy()
            val = np.full(s.n, np.inf)
            for k in range(1, steps + 1):
                t = k * 0.5 * sp
                todo = ~found & (t <= reach)
                if not todo.any():
                    break
                pts = xy[todo] + side * t * normals[todo]
                ri, ci = rivernet._nearest_idx(plan, pts)
                ok = (ri >= 0) & (ri < SY) & (ci >= 0) & (ci < SX)
                ri, ci = np.clip(ri, 0, SY - 1), np.clip(ci, 0, SX - 1)
                outside = ok & ~mask[ri, ci]
                idx = np.flatnonzero(todo)
                hit = idx[outside]
                g = scan[ri[outside], ci[outside]].astype(np.float64)
                is_land = land[ri[outside], ci[outside]] & np.isfinite(g)
                val[hit[is_land]] = g[is_land]
                found[hit] = True
                found[idx[~ok]] = True
            cap = np.minimum(cap, val)
        out[s.seg_id] = cap
        capped += int(np.isfinite(cap).sum())
    return out, {"vertices_with_outer_ground": capped}


def _vertex_levels(plan, segments: list, shaped_profiles: Optional[dict],
                   level: np.ndarray, measured: np.ndarray):
    """Per open-channel vertex: world xy, shaped level and measured level. The
    shaped profile where there is one, else the level raster under the vertex."""
    xs, lv, ms = [], [], []
    for s in segments:
        if s.xy is None or s.n < 1:
            continue
        ri, ci = rivernet._nearest_idx(plan, s.xy)
        open_v = np.ones(s.n, dtype=bool)
        for a, b, _lid in s.lake_spans:
            open_v[a:b + 1] = False
        prof = (shaped_profiles or {}).get(s.seg_id)
        if prof is not None:
            vl = np.asarray(prof[2], dtype=np.float64)
            vm = np.asarray(prof[0], dtype=np.float64)
        else:
            vl = level[ri, ci].astype(np.float64)
            vm = measured[ri, ci].astype(np.float64)
        ok = open_v & np.isfinite(vl)
        xs.append(np.asarray(s.xy, dtype=np.float64)[ok])
        lv.append(vl[ok])
        ms.append(np.where(np.isfinite(vm[ok]), vm[ok], vl[ok]))
    if not xs:
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0)
    return np.concatenate(xs), np.concatenate(lv), np.concatenate(ms)


def base_river_ground(leaf: np.ndarray, plan, segments: list, mask: np.ndarray,
                      level: np.ndarray, measured: np.ndarray,
                      water_type: np.ndarray,
                      shaped_profiles: Optional[dict] = None, *,
                      bank_tolerance_m: float = bathymetry.DEFAULT_BANK_TOLERANCE_M
                      ) -> dict:
    """
    Base ground on the river mask, in place on `leaf` (the scan): the river's
    level, whether the scan stands above it (lowered) or below it (a pool under the
    river's water, lifted), so base ground holds no channel shape at all and the
    runtime's stamp cuts the whole bed profile. Except where the scan stands more
    than twice `bank_tolerance_m` above the channel's MEASURED level (`measured`,
    the level before downhill shaping): a bank or a cliff face the mask laps
    onto, which the old carve's bank taper never touched either, keeps its
    height. A mask sample off the level raster takes the levels of its nearest
    open-channel vertex.
    """
    from scipy.spatial import cKDTree

    lv = np.full(leaf.shape, np.nan, dtype=np.float32)
    ms = np.full(leaf.shape, np.nan, dtype=np.float32)
    lv[mask] = np.asarray(level)[mask]
    ms[mask] = np.asarray(measured)[mask]
    ms[mask & ~np.isfinite(ms)] = lv[mask & ~np.isfinite(ms)]
    miss = mask & ~np.isfinite(lv)
    from_vertex = 0
    if miss.any():
        vxy, vl, vm = _vertex_levels(plan, segments, shaped_profiles, level, measured)
        if vl.size:
            rr, cc = np.nonzero(miss)
            sp = float(plan.spacing_m)
            wx = plan.origin_x + cc * sp
            wy = plan.origin_y + (plan.samples_y - 1 - rr) * sp
            reach = float(np.max([_segment_half_widths(s, sp).max()
                                  for s in segments if s.n])) + 2.0 * sp
            dist, k = cKDTree(vxy).query(np.stack([wx, wy], 1),
                                         distance_upper_bound=reach)
            hit = np.isfinite(dist)
            lv[rr[hit], cc[hit]] = vl[k[hit]]
            ms[rr[hit], cc[hit]] = vm[k[hit]]
            from_vertex = int(hit.sum())
    scan = leaf
    kept = mask & np.isfinite(lv) & (scan > ms + 2.0 * float(bank_tolerance_m))
    lower = mask & np.isfinite(lv) & (lv < scan) & ~kept
    lift = mask & np.isfinite(lv) & (lv > scan)
    drop = (scan[lower] - lv[lower]).astype(np.float64)
    rise = (lv[lift] - scan[lift]).astype(np.float64)
    leaf[lower] = lv[lower]
    leaf[lift] = lv[lift]
    del ms, lv
    return {
        "mask_samples": int(mask.sum()),
        "levels_from_nearest_vertex": from_vertex,
        "lowered_to_level": int(lower.sum()),
        "lifted_to_level": int(lift.sum()),
        "kept_as_bank": int(kept.sum()),
        "lowered_median_m": round(float(np.median(drop)), 3) if drop.size else 0.0,
        "lowered_p95_m": round(float(np.percentile(drop, 95)), 3) if drop.size else 0.0,
        "lowered_max_m": round(float(drop.max()), 3) if drop.size else 0.0,
        "lifted_median_m": round(float(np.median(rise)), 3) if rise.size else 0.0,
        "lifted_p95_m": round(float(np.percentile(rise, 95)), 3) if rise.size else 0.0,
        "lifted_max_m": round(float(rise.max()), 3) if rise.size else 0.0,
    }


def _vertex_beds(plan, segments: list, shaped_profiles: Optional[dict],
                 ground: np.ndarray, depth_scale: float) -> dict:
    """Each segment's bed per vertex, for the river mouths: the shaped level over
    base ground (no higher than the ground under the vertex) less the channel's
    depth."""
    out = {}
    for s in segments:
        if s.xy is None or s.n < 1:
            continue
        ri, ci = rivernet._nearest_idx(plan, s.xy)
        g = ground[ri, ci].astype(np.float64)
        prof = (shaped_profiles or {}).get(s.seg_id)
        top = g if prof is None else np.fmin(np.asarray(prof[2], np.float64), g)
        out[s.seg_id] = top - bathymetry.segment_depth(
            s, bathymetry.DEFAULT_RIVER_DEPTH_BY_ORDER, depth_scale)
    return out


def raise_rivers_beside_lakes(leaf: np.ndarray, river_surf: np.ndarray,
                              water_type: np.ndarray,
                              mouth_band: Optional[np.ndarray] = None) -> int:
    """
    Beside a lake a river's ground is its surface, in place on `leaf`: an outlet
    riffle's crest and the samples a lake tie-in lifted the level over go up to
    it, so a lake's spill is its level. Only there: a wide river area's surface
    can stand metres above its scanned floor far from the centreline, and that is
    not ground. With `mouth_band` (lake id per sample in a river's own inlet or
    outlet band, 0 elsewhere), only inside that band. Returns the samples raised.
    """
    from scipy.ndimage import binary_dilation

    from . import water

    level = np.asarray(river_surf)
    near_lake = binary_dilation(water_type == water.TYPE_LAKE,
                                structure=np.ones((3, 3), bool), iterations=2)
    river = ((water_type == water.TYPE_RIVER) & near_lake & np.isfinite(level)
             & (leaf < level))
    if mouth_band is not None:
        river &= mouth_band != 0
    leaf[river] = level[river]
    return int(river.sum())


def _mouth_band(plan, segments: list, wg) -> np.ndarray:
    """Lake id per sample within a river's own inlet or outlet (the three open
    vertices either side of each lake span, buffered to the river's half-width
    plus two cells), 0 elsewhere."""
    from scipy.ndimage import grey_dilation

    sp = float(plan.spacing_m)
    band = np.zeros(wg.type.shape, dtype=np.int32)
    radius = 0
    for s in segments:
        if not s.lake_spans or s.xy is None:
            continue
        ri, ci = rivernet._nearest_idx(plan, s.xy)
        half = _segment_half_widths(s, sp)
        for a, b, lid in s.lake_spans:
            for k in list(range(max(a - 3, 0), a)) + list(range(b + 1, min(b + 4, s.n))):
                band[ri[k], ci[k]] = int(lid)
                radius = max(radius, int(np.ceil(half[k] / sp)) + 2)
    if radius and band.any():
        band = grey_dilation(band, size=(2 * radius + 1, 2 * radius + 1))
    return band


def _line_cells(r: np.ndarray, c: np.ndarray, with_vertex: bool = False):
    """(row, col) of an 8-connected path through consecutive vertex samples; with
    `with_vertex`, also the vertex each cell leads up to."""
    out = [(int(r[0]), int(c[0]))]
    vtx = [0]
    for i in range(1, r.size):
        r0, c0 = out[-1]
        r1, c1 = int(r[i]), int(c[i])
        n = max(abs(r1 - r0), abs(c1 - c0))
        for k in range(1, n + 1):
            out.append((r0 + round((r1 - r0) * k / n), c0 + round((c1 - c0) * k / n)))
            vtx.append(i)
    cells = np.asarray(out, dtype=np.intp)
    return (cells, np.asarray(vtx, dtype=np.intp)) if with_vertex else cells


def guide_river_lines(leaf: np.ndarray, plan, segments: list,
                      water_type: np.ndarray, lake_surf: np.ndarray, *,
                      groove_m: float) -> dict:
    """
    One sample wide along every open-channel centreline, in place on `leaf`: the
    river's own level less `groove_m` (one heights.atlas code step). Base ground
    on the river mask stands at the level, so that groove is invisible and holds
    no channel shape a dam could leave behind, but it breaks the tie with the
    banks so a steepest-descent walk on base ground takes the line.

    Each line sample takes the level of the path it belongs to (its segment's
    vertex level, as a running minimum downstream, so its own line never rises)
    or, where paths meet or share a sample, the lowest of them. A barrier's climb (`riverbed._find_barriers`: a
    ridge the mapped line crosses and the profile does not cut through) rises on
    purpose and is followed as it is. Never inside a lake, and a line sample
    beside a lake never goes below that lake's level, so the line cannot drain it.
    """
    from scipy.ndimage import maximum_filter

    from . import rivernet, water

    lake = water_type == water.TYPE_LAKE
    path_level = np.full(leaf.shape, np.inf, dtype=np.float64)
    runs = []
    n_paths = climb_samples = held = 0
    held_max = 0.0
    for s in segments:
        if s.xy is None or len(s.xy) < 2 or s.level is None:
            continue
        n_paths += 1
        ri, ci = rivernet._nearest_idx(plan, np.asarray(s.xy))
        cells, vtx = _line_cells(ri, ci, with_vertex=True)
        on_climb = np.zeros(len(s.xy), dtype=bool)
        for first, crest in (getattr(s, "barriers", None) or []):
            on_climb[first:crest + 1] = True
        lv = np.asarray(s.level, dtype=np.float64)[vtx]
        climb = on_climb[vtx]
        # The path's own level, as a running minimum downstream (a vertex's
        # level is non-increasing already; the cells between two vertices take
        # the lower one's).
        run = np.full(lv.shape, np.nan)
        cur = np.inf
        for k in range(lv.size):
            r, c = cells[k]
            if lake[r, c] or not np.isfinite(lv[k]):
                cur = np.inf
                continue
            if climb[k]:
                climb_samples += 1
                cur = lv[k]
            elif lv[k] < cur:
                cur = lv[k]
            elif lv[k] > cur + 1e-6:
                held += 1
                held_max = max(held_max, float(lv[k] - cur))
            run[k] = cur
        ok = np.isfinite(run)
        np.minimum.at(path_level, (cells[ok, 0], cells[ok, 1]), run[ok])
        runs.append((cells[ok], run[ok]))
    on_line = np.isfinite(path_level)
    # Where paths meet or share a sample the line takes the lowest of them. That
    # is not carried on down the higher path: two rivers sharing a sample
    # without joining would otherwise drag the higher one down for good.
    shared_lower = sum(int((path_level[c[:, 0], c[:, 1]] < r - 1e-6).sum())
                       for c, r in runs)
    hold = maximum_filter(np.where(np.isfinite(lake_surf), lake_surf, -np.inf)
                          .astype(np.float32), size=3)
    target = np.maximum(path_level[on_line] - float(groove_m), hold[on_line])
    before = leaf[on_line].astype(np.float64)
    leaf[on_line] = target.astype(leaf.dtype)
    moved = leaf[on_line].astype(np.float64) - before
    return {
        "paths": n_paths,
        "line_samples": int(on_line.sum()),
        "samples_taking_a_lower_meeting_path": int(shared_lower),
        "samples_held_down_by_running_min": int(held),
        "held_down_max_m": round(held_max, 3),
        "barrier_climb_samples": int(climb_samples),
        "lowered_samples": int((moved < -1e-6).sum()),
        "raised_samples": int((moved > 1e-6).sum()),
        "moved_median_abs_m": round(float(np.median(np.abs(moved))), 3) if moved.size else 0.0,
        "moved_max_abs_m": round(float(np.abs(moved).max()), 3) if moved.size else 0.0,
    }


# --------------------------------------------------------------------------- #
# Dataset entry point                                                          #
# --------------------------------------------------------------------------- #

def _note_atlas_file(manifest: dict, file_name: str, file_bytes: int) -> None:
    """Record an unfiltered kvtiles_v1 atlas's size on disk in the atlas block."""
    from . import tilepack
    atlas = manifest["atlas"]
    atlas.setdefault("file_bytes", {})[file_name] = int(file_bytes)
    atlas.setdefault("tile_filter", {})[file_name] = \
        tilepack.FILTER_NAMES[tilepack.FILTER_NONE]


def _lake_bathymetry_block(model: str, rep: dict, snap_report: dict,
                           water_params: dict) -> dict:
    """The manifest's account of the `terrain` lake-bed model."""
    return {
        "enabled": True,
        "model": model,
        "method": "terrain_continuation_with_nve_surveys",
        "profile": "depth = S * dmax * b * (1 - exp(-k * q / b)), q = distance "
                   "from shore / the body's max distance (centreline rounded), "
                   "S = secant slope of the land ring around the lake blended over "
                   "the water, k = slope_ratio, b = curvature; then depth *= "
                   "(1 + noise_amplitude * n) with world-anchored fractal noise n "
                   "in [-1, 1]",
        "tiers": {
            "surveyed": "NVE depth contours/points: the synthetic shape times a "
                        "smooth multiplier fitted through the survey depths "
                        "(re-referenced from the survey water level to today's)",
            "summary": "NVE max/mean depth only: the synthetic shape scaled to the "
                       "max, with a profile exponent that reproduces the mean",
            "synthetic": "no survey: the shape alone, scaled up to min_depth_m "
                         "if a body is too small to reach it",
        },
        "edge_is_shore": bool(water_params.get("lake_edge_is_shore", False)),
        "shore_8_connected": bool(water_params.get("lake_shore_8_connected", False)),
        "shoreline_snap": snap_report,
        "islands": "island samples keep their DTM height and count as shore",
        "river_mouths_method": "each river's channel continued into its lake along "
                               "its polyline, only ever lowering the lake bed: a "
                               "delta at inflows (the river's depth, capped at its "
                               "order's, fading out over ~12 channel widths), a "
                               "funnel at outlets holding the river's depth until "
                               "deeper lake bed. The shore ring stays on the "
                               "waterline except the throats: an inlet's opens "
                               "unless the flood below the level escapes; an "
                               "outlet's opens onto a riffle, the river's first "
                               "samples raised to a crest above the river bed and "
                               "above the rim of any hollow a real share of the "
                               "lake drains into, with the lake's level as the "
                               "river surface there; base ground raises that "
                               "river sample to the level, so it is the lake's "
                               "spill (see kvterrain/rivermouth.py)",
        "rationale": "lakes can drain at runtime, so the bed must pass for ground: "
                     "it continues the land around it, never breaks the waterline "
                     "(multiplicative noise cannot move a zero or cross it), and "
                     "uses real bathymetry wherever NVE has surveyed the lake",
        **rep,
    }


def process_dataset(
    ds,
    out_dir: str,
    *,
    tile_cells: Optional[int] = None,
    nodata_fill_m: float = 0.0,
    height_min: Optional[float] = None,
    height_max: Optional[float] = None,
    include_water: Optional[bool] = None,
    water_opts: Optional[dict] = None,
    progress: Optional[Progress] = None,
    stage_cache=None,
) -> core.PackResult:
    """
    Process a `kvterrain.dataset.Dataset` into a finished export.

    `tile_cells` defaults to the tiling the fetch was planned with, but any value
    in `ds.lattice.valid_tile_cells()` re-tiles the SAME samples — no refetch.
    `include_water` defaults to whatever the dataset actually holds; asking for
    water from a dataset fetched without it is an error rather than a silent
    dry export.
    """
    if include_water is None:
        include_water = ds.has_water
    if include_water and not ds.has_water:
        raise ValueError(
            f"dataset {ds.name!r} was fetched without water, so there are no NVE "
            f"vectors to process. Re-fetch it with water on.")

    plan = ds.plan(tile_cells)

    def stage(frac: float, label: str) -> None:
        if progress:
            progress(frac, label)

    features = None
    if include_water:
        # Parsing is ~seconds against a fetch of ~minutes, and doing it here rather
        # than at fetch time is what lets a field-map fix reach old datasets.
        stage(0.0, "parsing stored NVE vectors")
        features = ds.water_features()

    started = time.time()
    res = run_process(
        plan, ds.heights(), out_dir,
        features=features,
        survey_layers=ds.bathymetry_geojson() if include_water else None,
        n50_layer=ds.n50_rivers() if include_water else None,
        source_kind=ds.source_kind,
        nodata_fill_m=nodata_fill_m,
        height_min=height_min, height_max=height_max,
        include_water=include_water,
        water_opts=water_opts,
        progress=progress,
        stage_cache=stage_cache,
    )

    if ds.has_forest:
        from . import forestatlas
        stage(1.0, "resampling the SR16 forest")
        sr16 = ds.forest_sr16()
        fb = forestatlas.export_forest_atlas(plan, sr16, ds.manifest["forest"], out_dir)
        res.manifest["atlas"]["forest_file"] = fb["atlas_file"]
        res.manifest["atlas"]["bytes_per_sample"][fb["atlas_file"]] = \
            forestatlas.BYTES_PER_SAMPLE
        _note_atlas_file(res.manifest, fb["atlas_file"], fb["bytes"])
        res.manifest["forest"] = fb
        from . import forestcontext
        res.manifest["forest_context"] = forestcontext.export_forest_context(
            plan, ds.heights(), sr16, ds.manifest["forest"], out_dir)

    # Record which dataset this came from, so an export can always be traced back
    # to the fetch it was built from (and reproduced from it). Slug, not path:
    # `kvterrain process --dataset <slug>` finds it again, while an absolute path
    # would bake one machine's directory layout into a file that ships onward and
    # would go stale the moment the dataset moved.
    res.manifest.setdefault("generator", {})["dataset"] = {
        "name": ds.name,
        "slug": ds.slug,
        "created_utc": ds.created_utc,
        "format": ds.manifest.get("format"),
        "source": ds.source_kind,
        "demo": ds.is_demo,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(res.manifest, f, indent=2)

    # Log the run beside the DATASET, not the export: `process` overwrites the
    # export in place, so the export only ever remembers the last run's settings.
    # The question you actually have two runs later — "was the shoreline better at
    # slope 0.8 or 1.0?" — needs the history, and it has to outlive the export.
    from . import runlog
    runlog.append(ds.root, runlog.summarise_run(
        manifest=res.manifest,
        tile_cells=plan.tile_cells,
        include_water=include_water,
        water_opts=water_opts,
        nodata_fill_m=nodata_fill_m,
        height_min=height_min, height_max=height_max,
        out_dir=out_dir,
        seconds=time.time() - started,
        stage_seconds=res.stage_seconds,
    ))
    return res
