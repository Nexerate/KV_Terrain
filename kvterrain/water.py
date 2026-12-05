"""
kvterrain.water
===============

River + lake water masks aligned pixel-for-pixel with the R16 height tiles.

This module fetches NVE's national hydrology vectors and rasterises them onto the
SAME corner-centered sample lattice the height pipeline uses (`core.GridPlan`).
The result is an in-memory `WaterGrid` (per-pixel `type`, river `weight`, and
`lake_id` + `lake_table`) that downstream passes consume:

  * `bathymetry.carve_lake_beds`  reads `type` to carve lake bowls,
  * `bathymetry.river_cross_section_depth` reads `type` + `weight` for channel depth,
  * `watersurface`                reads `type` and
                                  `lake_surface_moh()` to build the per-pixel
                                  `.wsurf` water-surface field that is actually
                                  written to disk.

On-disk products derived from this grid (0.5.0):

  * `surface.atlas`   — per-pixel water-surface elevation (see `watersurface`).
  * `water_id.atlas`  — per-pixel class + authored lake identity (see `waterid`).

The old categorical `.water` record (type/weight/flow/lake_id, four channels) and
its quad-tree pyramid are still gone. `water_id` is its narrower replacement: a
single u16 channel carrying Dry/River/Ocean plus the authored lake id, which is
what the runtime actually needs to pin an authored lake level to a solver basin.
`weight` (stream order) stays in memory only — the river channel carve is sized by
it and `rivernet` samples it — and the old `flow` bearing byte remains gone with
the tile it served, since flow direction now lives on the polylines where it
belongs.

Sources (open data, ArcGIS REST MapServers — same service family as the height
ImageServer, so we query them the same way and let the server reproject to the
plan's UTM zone via `outSR`):

* Rivers — NVE **Elvenett (ELVIS)**, the national river-network database. Every
  watercourse (river/stream/lake-through-line) is a polyline in a connected
  network *with defined flow direction*. We use two layers:
    - `elvenett` (all segments)   -> every stream, base ("minor") size
    - `hovedelv` (main rivers)    -> upgrades size where a main river runs
* Lakes — NVE **Innsjødatabase**, ~243k lake polygons; lakes > 2500 m² carry a
  unique national number (løpenummer).

Conventions match core.py exactly: corner-centered ("pixel is a point"), one
assembled array sliced into shared-edge tiles, north-up rows.

Field/attribute names on the live services are not contractually stable; every
attribute read here is *optional* and the pipeline degrades gracefully (size
falls back to a main/minor split). Endpoints, layer indices and candidate field
names are constants below — adjust if NVE renames things.

Data © NVE (Elvenett / Innsjødatabase).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from . import core


# --------------------------------------------------------------------------- #
# Endpoints / layers / attribute candidates (NVE ArcGIS Enterprise, cloud-hosted)
# --------------------------------------------------------------------------- #
#
# NVE migrated ALL map services to a new cloud host in Dec 2025 (announced
# 17.12.2025: https://www.nve.no/kart/nytt-om-gis-api/nye-url-er-for-alle-nve-s-karttjenester/).
# The old host `nve.geodataonline.no` no longer resolves at all (NXDOMAIN) --
# it wasn't a network/firewall issue, the domain was retired. Service names and
# layer indices carried over unchanged; only the host + path prefix changed:
#   old: https://nve.geodataonline.no/arcgis/rest/services
#   new: https://kart.nve.no/enterprise/rest/services
# If these ever move again, browse https://kart.nve.no/enterprise/rest/services
# (or whatever NVE's "Nytt om GIS API" page points to) to find the new base.

RIVER_SERVICE = "https://kart.nve.no/enterprise/rest/services/Elvenett1/MapServer"
RIVER_LAYER_ALL = 2        # 'elvenett'  — all watercourse segments (polyline)
RIVER_LAYER_MAIN = 1       # 'hovedelv'  — main rivers only (polyline)

LAKE_SERVICE = "https://kart.nve.no/enterprise/rest/services/Innsjodatabase2/MapServer"
LAKE_LAYER = 5             # 'Innsjodatabase' — lake polygons

# Surveyed lake bathymetry, in the SAME service (group layer 0 'Batymetri'). About
# 690 lakes nationally carry a survey. Every layer keys on `vatnlnr`, the lake
# number `LAKE_ID_FIELDS` resolves, so a survey joins to its lake without geometry.
#
#   4 Dybdekart               one polygon per survey: maksdyp_m, middeldyp_m, and
#                             `oppmaltvannstand_m` — the water level the depths are
#                             measured FROM, which is not always today's `hoyde`
#                             (regulated lakes especially). Some surveys stop here:
#                             Tunnsjøen has its max and mean depth but no contours.
#   2 DybdeKurve              depth contours, `dybde_m` (positive down)
#   1 DybdePunkt              spot depths, `dybde_m`
#   3 Innsjo_ved_dybdemaling  the shoreline as surveyed
BATHY_SURVEY_LAYER = 4
BATHY_CONTOUR_LAYER = 2
BATHY_POINT_LAYER = 1
BATHY_SHORE_LAYER = 3
# Layers 1-3 are queried by lake number, not by bbox, so a survey that the region
# only clips still arrives whole. This many numbers go in one `IN (...)` clause.
BATHY_IDS_PER_QUERY = 40

# Attribute names, tried in order; the FIRST entry of each tuple is the name the
# live service actually uses, verified against the layer's own `?f=json` metadata
# (see `describe_layer` / `kvterrain describe-services`). The rest are historical
# or defensive spellings kept only so an older/mirrored service still resolves.
#
# Read the metadata before editing these. Two of these tuples were wrong for the
# whole of 0.5.0 because they were written from guesswork and from field ALIASES
# rather than field NAMES — ArcGIS returns names in GeoJSON `properties`, and the
# alias ("Strahler") is not the name ("elveordenstrahler").
RIVER_ORDER_FIELDS = ("elveordenstrahler", "STRAHLER", "strahler",
                      "elveOrden", "elveorden", "orden", "ORDEN")

# ── ELVIS stable identity ────────────────────────────────────────────────────
# NVE documents these as persistent across service updates; they are what makes a
# river segment addressable from one export to the next.
#
#   strekn_lnr    segment-level national serial number — THE primary key. NVE
#                 describes it as the national reference for all watercourse
#                 elements.
#   elvid         identifies the river/tributary as a whole (string, len 15).
#   vassdragsnr   REGINE drainage-basin number (string, len 15).
#   vatnlnr       lake serial number, present when the segment touches a lake —
#                 also the natural cross-check for a detected junction.
#
# `objectid` is deliberately NOT read: it is an Esri-internal OID, ephemeral
# across service updates, and persisting it would silently rot.
RIVER_STREKN_FIELDS = ("strekninglnr", "strekn_lnr", "streknLnr", "STREKN_LNR",
                       "streknlnr")
RIVER_ELVID_FIELDS = ("elvid", "elvId", "ELVID", "elv_id")
RIVER_VASSDRAG_FIELDS = ("vassdragsnr", "vassdragNr", "VASSDRAGSNR", "vassdragsnummer")
RIVER_VATNLNR_FIELDS = ("vatnlnr", "vatnLnr", "VATNLNR", "vatn_lnr")
RIVER_CATCHMENT_FIELDS = ("vnrnfelt", "vnrNfelt", "VNRNFELT")
RIVER_REGINE_AREA_FIELDS = ("arealregineenhet_km2", "arealRegineenhet_km2",
                            "AREALREGINEENHET_KM2", "arealregine_km2")
LAKE_ID_FIELDS = ("vatnLnr", "vatnlnr", "lopenr", "LOPENR", "vassdragLnr", "objektNr")
LAKE_NAME_FIELDS = ("navn", "NAVN", "sjonavn", "objektNavn", "vatnNavn")
LAKE_AREA_FIELDS = ("areal_km2", "arealKm2", "areal", "AREAL")   # km² if *_km2, else m²
# Lake surface elevation (metres above sea level). Innsjodatabase layer 5 exposes
# `hoyde`; the others are defensive aliases. This is the authoritative water level —
# when present, the runtime reads depth = hoyde - terrain directly, and the carve
# places the bed relative to it, so no rim discovery or shore estimation is needed.
LAKE_HOYDE_FIELDS = ("hoyde", "hoyde_moh", "hoydeMoh", "vannstand_moh",
                     "vannstandMoh", "HOYDE", "z_moh")

WATER_ATTRIBUTION = "© NVE — Elvenett (ELVIS) & Innsjødatabase"
WATER_LICENSE = "NLOD / CC BY 4.0 (confirm current terms at geonorge.no)"

# ArcGIS MapServer paging cap for these layers (MaxRecordCount=2000 on the new
# cloud host, up from 1000 on the old geodataonline.no host).
DEFAULT_PAGE = 2000


# --------------------------------------------------------------------------- #
# On-disk encoding                                                             #
# --------------------------------------------------------------------------- #

TYPE_LAND = 0
TYPE_RIVER = 1
TYPE_LAKE = 2

# Relative river size -> full channel width in metres. `weight` carried per sample
# IS the stream order (clamped 1..255); this table only drives how wide the
# centerline is buffered before rasterising, so bigger rivers seed more pixels.
DEFAULT_WIDTH_BY_ORDER = {
    1: 2.0, 2: 3.0, 3: 5.0, 4: 8.0, 5: 14.0, 6: 25.0, 7: 45.0, 8: 80.0,
}
DEFAULT_ORDER_MAIN = 5      # assumed order for a 'hovedelv' segment lacking an order attr
DEFAULT_ORDER_MINOR = 2     # assumed order for an 'elvenett' segment lacking an order attr

# Local lake ids are re-encoded into the u16 water-id raster as
# `waterid.LAKE_ID_BASE + local_id`, so the usable range is shortened by the
# reserved low codes. Kept here (not in waterid) because this is where ids are
# handed out; waterid asserts the two agree.
MAX_LOCAL_LAKE_ID = 65535 - 16


def order_to_width_m(order: int, width_by_order: dict, scale: float) -> float:
    """Full channel width for a stream order, scaled; clamps to the table ends."""
    if not width_by_order:
        return max(0.5, scale)
    keys = sorted(width_by_order)
    o = min(max(order, keys[0]), keys[-1])
    return float(width_by_order[o]) * float(scale)


# --------------------------------------------------------------------------- #
# Feature containers                                                           #
# --------------------------------------------------------------------------- #

@dataclass
class RiverSeg:
    """
    One polyline in the plan's CRS (metres), vertices ordered downstream.

    Vertex order is taken on trust from ELVIS, which is DESIGNED to encode flow
    direction — but that is design intent, not a per-feature guarantee, and
    nothing upstream of us verifies it. `rivernet.validate_flow_direction`
    therefore derives a direction independently from the sampled Z and reports
    the disagreement rate as a diagnostic. It never flips a segment: Z-derived
    direction is noisy on flat reaches, weirs, lakes and DTM artefacts, so it is
    a worse authority than the source order, not a better one.
    """
    xy: np.ndarray             # (N,2) float64
    order: int                 # stream size class (>=1)
    # ── ELVIS stable identity (all optional; None when the service omits them) ──
    strekn_lnr: Optional[int] = None    # primary segment key
    elvid: Optional[str] = None         # river/tributary key
    vassdragsnr: Optional[str] = None   # REGINE catchment key
    vatnlnr: Optional[int] = None       # lake serial, when the segment touches one
    vnrnfelt: Optional[str] = None      # parent catchment's vassdragsnr
    regine_area_km2: Optional[float] = None  # local REGINE unit area, not accumulated
    width_m: Optional[float] = None     # optional hydraulic width override
    # Optional full width per vertex (the visual width, `riverwidth`); overrides
    # width_m piece by piece where given.
    vertex_width_m: Optional[np.ndarray] = None
    depth_m: Optional[float] = None     # modelled channel depth (unscaled)
    part_index: int = 0                # part number within a MultiLineString
    feature_index: int = -1             # index of the parent GeoJSON feature in the
                                        # RAW layer (before repeated copies are dropped)


@dataclass
class LakePoly:
    """A lake as exterior + optional holes, in the plan's CRS (metres)."""
    rings: list                # [exterior(M,2), hole0, hole1, ...]
    lopenr: Optional[int]      # NVE national lake number, if present
    navn: Optional[str]
    area_m2: Optional[float]
    hoyde_moh: Optional[float] = None   # lake surface elevation (m.o.h.), if present
    regulated: bool = False    # NVE marks it a regulated reservoir (objekttype/magasinnr)


@dataclass
class WaterFeatures:
    """
    `rivers` is the AUTHORITATIVE network: the `elvenett` layer, one RiverSeg per
    linestring part, carrying ELVIS identity. This is what `rivernet` serialises.

    `main_rivers` is the `hovedelv` layer, kept SEPARATE and used for one purpose
    only: it is rasterised alongside `rivers` so that the last-write-wins burn
    upgrades the per-pixel stream order where a main river runs.

    Before 0.5.0 the hovedelv segments were appended straight into `rivers`, so
    every main river existed twice as overlapping geometry with two different
    orders. Harmless while the only product was a raster; fatal for a connectivity
    graph, which would have emitted each trunk river twice and linked neither copy
    correctly. Keeping them apart means the polyline set is exactly the elvenett
    network, while the raster still gets its upgrade — and `rivernet` recovers each
    segment's upgraded order by sampling the rasterised weight grid along its own
    pixel path, so the polyline order and the raster order cannot disagree.
    """
    rivers: list = field(default_factory=list)        # list[RiverSeg] — elvenett
    main_rivers: list = field(default_factory=list)   # list[RiverSeg] — hovedelv, raster only
    lakes: list = field(default_factory=list)         # list[LakePoly]


@dataclass
class WaterGrid:
    """North-up assembled masks, shape (SY, SX) each; lake_table maps id->info.

    `weight` is the per-pixel river stream order (clamped 1..255; 0 off-river),
    which `bathymetry.river_cross_section_depth` reads to size the channel — and
    which `watersurface` no longer needs, now that a river's surface is simply the
    ground above that trench. The old `flow` bearing byte was dropped together with
    the `.water` tile it served.
    """
    type: np.ndarray           # u1
    weight: np.ndarray         # u1
    lake_id: np.ndarray        # u2
    lake_table: dict           # {local_id:int -> {lopenr,navn,area_m2,hoyde_moh}}
    # Stream order BEFORE the lake mask zeroes river pixels under lakes. The
    # display path must not see these (a lake pixel is a lake), but `rivernet`
    # must: Elvenett includes lake-through-lines, and a through-line's order can
    # only be recovered from the pre-mask grid. Reading `weight` there would
    # return 0 and silently demote every trunk river crossing a lake.
    weight_raw: np.ndarray = None      # u1
    # Lake samples that are really ISLANDS — inside a hole of the lake polygon.
    # The mask calls them lake (so the water surface runs through them, see
    # `rasterize_water`) but they are dry land: the carve leaves their DTM height
    # alone and treats them as shore, and the level estimator ignores them.
    lake_island: np.ndarray = None     # bool
    # Full modelled width on river samples.  This is an intermediate used by the
    # surface/carve; the runtime reads the same per-segment width from rivers.bin.
    width_m: np.ndarray = None         # f4, 0 off-river
    # Modelled channel depth from discharge on river samples (unscaled); 0 off-river
    # and wherever a segment has none (the order table then applies).
    depth_m: np.ndarray = None         # f4

    def lake_level(self, info: dict):
        """
        The level this lake should actually be rendered and carved at.

        `level_m` when `apply_estimated_levels` has filled one in, else the NVE
        `hoyde_moh`. Kept as one accessor so the carve, the surface raster, the
        river tie-in and lakes.json cannot disagree about a lake's level — they
        did disagree before, and the result was a 20 m dry pit wherever NVE had
        no `hoyde` (see `apply_estimated_levels`).
        """
        lvl = info.get("level_m")
        return info.get("hoyde_moh") if lvl is None else lvl

    def lake_surface_moh(self) -> np.ndarray:
        """
        Per-pixel lake water-surface elevation (m.o.h.), float32, NaN everywhere
        except lake pixels whose lake has a resolved level (see `lake_level`).
        This is the array the carve reads to place the bed and the runtime reads
        for depth = surface - terrain. Lakes with no level from either source stay
        NaN — and MUST then be left uncarved, or they become a dry hole.
        """
        surf = np.full(self.type.shape, np.nan, dtype=np.float32)
        if not self.lake_table:
            return surf
        # Build an id->level lookup array indexed by local lake id (0..maxid).
        maxid = int(self.lake_id.max()) if self.lake_id.size else 0
        if maxid == 0:
            return surf
        lut = np.full(maxid + 1, np.nan, dtype=np.float32)
        for lid, info in self.lake_table.items():
            h = self.lake_level(info)
            if lid <= maxid and h is not None:
                lut[lid] = np.float32(h)
        is_lake = self.type == TYPE_LAKE
        surf[is_lake] = lut[self.lake_id[is_lake]]
        return surf


# --------------------------------------------------------------------------- #
# Grid transform: pixel CENTERS coincide with corner-centered sample points    #
# --------------------------------------------------------------------------- #

def sample_grid_transform(plan: core.GridPlan, level: int = 0):
    """
    Affine mapping raster (col,row) -> world (UTM) for a north-up raster whose
    pixel CENTERS land exactly on the sample lattice. This is the raster-space
    equivalent of the half-texel bbox offset `export_image_fetch` uses, so a
    rasterised water sample sits on the identical world point as the height
    sample with the same (row,col).
    """
    from affine import Affine

    sp = plan.spacing_m * (2 ** level)
    SY = _level_samples(plan, level)[1]
    return Affine(sp, 0.0, plan.origin_x - 0.5 * sp,
                  0.0, -sp, plan.origin_y + (SY - 0.5) * sp)


def _level_samples(plan: core.GridPlan, level: int) -> tuple[int, int]:
    """(SX, SY) sample counts at a pyramid level (matches build_pyramid shapes)."""
    SX, SY = plan.samples_x, plan.samples_y
    for _ in range(level):
        SX = (SX - 1) // 2 + 1
        SY = (SY - 1) // 2 + 1
    return SX, SY


# --------------------------------------------------------------------------- #
# Fetch: ArcGIS REST /query -> GeoJSON, paged, reprojected to the plan CRS     #
# --------------------------------------------------------------------------- #

# A WaterFetcher takes a GridPlan and returns WaterFeatures. Swappable so the
# rasterise/pyramid/pack pipeline is testable offline with no network.
WaterFetcher = Callable[[core.GridPlan], WaterFeatures]


def _arcgis_query_geojson(
    server: str, layer: int, epsg: int,
    bbox: Optional[tuple[float, float, float, float]],
    *, where: str = "1=1", session=None, out_fields: str = "*", page: int = DEFAULT_PAGE,
    timeout: int = 120, retries: int = 4, pause: float = 1.5,
    progress: Optional[Callable[[int, int, str], None]] = None, label: str = "",
) -> list:
    """
    Page through an ArcGIS MapServer feature layer's /query endpoint, asking the
    server for GeoJSON already projected into `epsg` (outSR). Returns the raw list
    of GeoJSON feature dicts intersecting `bbox` (every feature matching `where`
    when `bbox` is None).
    """
    import requests

    url = f"{server.rstrip('/')}/{layer}/query"
    base = {
        "outSR": str(epsg),
        "where": where,
        "outFields": out_fields,
        "returnGeometry": "true",
        "geometryPrecision": "2",
        "f": "geojson",
        "resultRecordCount": str(page),
    }
    if bbox is not None:
        xmin, ymin, xmax, ymax = bbox
        base.update({
            "geometry": f"{xmin},{ymin},{xmax},{ymax}",
            "geometryType": "esriGeometryEnvelope",
            "inSR": str(epsg),
            "spatialRel": "esriSpatialRelIntersects",
        })
    sess = session or requests.Session()
    feats: list = []
    offset = 0
    while True:
        params = dict(base, resultOffset=str(offset))
        last_err = None
        for attempt in range(retries):
            try:
                r = sess.get(url, params=params, timeout=timeout)
                r.raise_for_status()
                js = r.json()
                if isinstance(js, dict) and js.get("error"):
                    raise RuntimeError(f"ArcGIS error: {js['error']}")
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(pause * (attempt + 1))
        else:
            raise RuntimeError(f"{label} query failed after {retries} tries: {last_err}")

        batch = js.get("features", []) or []
        feats.extend(batch)
        if progress:
            progress(len(feats), len(feats) + len(batch), f"{label}: {len(feats)} feats")
        # ArcGIS signals more pages via exceededTransferLimit or a full batch.
        more = js.get("exceededTransferLimit") or (len(batch) == page)
        if not batch or not more:
            break
        offset += page
    return feats


def _norm_key(s) -> str:
    """Fold a property name to letters+digits only, lowercased."""
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


# NOTE: `_first_attr` lived here and is now DELETED. It resolved one property per
# call, per feature, by rescanning the whole property dict — so a schema mismatch
# was invisible unless a caller happened to check the result and complain.
# `resolve_fields` replaces it: the schema is resolved ONCE per layer against the
# union of property names, and `report_field_map` prints the outcome whether or
# not it succeeded. That inversion is the actual fix here; the two corrected
# spellings above are just the symptom it was hiding.


# Logical field -> candidate spellings, for the two feature layers we parse.
# `resolve_fields` turns these into "logical name -> the name this service really
# uses", once per layer per run, and `report_field_map` prints the result.
RIVER_FIELD_CANDIDATES = {
    "order": RIVER_ORDER_FIELDS,
    "strekn_lnr": RIVER_STREKN_FIELDS,
    "elvid": RIVER_ELVID_FIELDS,
    "vassdragsnr": RIVER_VASSDRAG_FIELDS,
    "vatnlnr": RIVER_VATNLNR_FIELDS,
    "vnrnfelt": RIVER_CATCHMENT_FIELDS,
    "regine_area_km2": RIVER_REGINE_AREA_FIELDS,
}
LAKE_FIELD_CANDIDATES = {
    "lopenr": LAKE_ID_FIELDS,
    "navn": LAKE_NAME_FIELDS,
    "area": LAKE_AREA_FIELDS,
    "hoyde": LAKE_HOYDE_FIELDS,
}

# Logical fields whose absence changes the OUTPUT rather than just dropping a
# label, and which must therefore be shouted about rather than mentioned. `order`
# is here because losing it is invisible downstream: every segment silently takes
# DEFAULT_ORDER_MINOR, every river gets the same width and the same surface
# raise, and nothing in the export says so. That is exactly what happened for the
# whole of 0.5.0.
#
# Criticality is PER LAYER, not global: hovedelv carries no order field at all
# and is not supposed to, so flagging it there would train the reader to ignore
# the warning — which is how the real one went unnoticed in the first place.
CRITICAL_FIELDS = frozenset({"order", "hoyde"})
NO_CRITICAL_FIELDS: frozenset = frozenset()


def resolve_fields(available, candidates: dict) -> dict:
    """
    Map each logical field to the name THIS service actually uses (or None).

    Three passes, narrowing in confidence: exact name, then case/punctuation-
    folded name, then a folded SUBSTRING match that is only accepted when exactly
    one field matches. The substring pass is what would have caught
    `elveordenstrahler` from the candidate `strahler` without anyone noticing the
    rename; the uniqueness requirement is what stops it pairing `navn` with
    `elvenavnhierarki`.
    """
    available = list(available)
    exact = set(available)
    folded: dict = {}
    for k in available:                      # first spelling wins ties
        folded.setdefault(_norm_key(k), k)

    out: dict = {}
    for logical, names in candidates.items():
        hit = None
        for n in names:
            if n in exact:
                hit = n
                break
        if hit is None:
            for n in names:
                hit = folded.get(_norm_key(n))
                if hit:
                    break
        if hit is None:
            for n in names:
                want = _norm_key(n)
                near = [k for fk, k in folded.items() if want in fk]
                if len(near) == 1:
                    hit = near[0]
                    break
        out[logical] = hit
    return out


_FIELD_MAP_REPORTED: set = set()


def report_field_map(layer_label: str, fmap: dict, available,
                     critical=CRITICAL_FIELDS, note: Optional[str] = None) -> None:
    """
    Print, once per layer per run, how every logical field resolved.

    Deliberately prints on success too. The predecessor only spoke up when the
    river primary key was missing, so a missing `order` — which matters more —
    went unreported for an entire release. Silence should mean "not run", never
    "nothing to say".
    """
    if layer_label in _FIELD_MAP_REPORTED:
        return
    _FIELD_MAP_REPORTED.add(layer_label)

    got = {k: v for k, v in fmap.items() if v}
    lost = [k for k, v in fmap.items() if not v]
    pairs = ", ".join(f"{k}->{v}" for k, v in sorted(got.items()))
    print(f"[kvterrain.water] {layer_label}: matched {len(got)}/{len(fmap)} fields ({pairs})")
    if not lost:
        return
    hot = sorted(set(lost) & set(critical))
    if not hot:
        # Expected absence (see WATER_LAYERS notes): say so and stay quiet.
        print(f"[kvterrain.water] {layer_label}: no {', '.join(sorted(lost))} field"
              f"{' — ' + note if note else ''}")
        return
    print(f"[kvterrain.water] {layer_label}: UNMATCHED {', '.join(sorted(lost))}\n"
          f"  *** {', '.join(hot)} affects the exported geometry — "
          f"fix before trusting this export ***\n"
          f"  service fields: {sorted(available)}\n"
          f"  add the right spelling to the *_FIELDS tuples in water.py, or run "
          f"`kvterrain describe-services` to see the live schema.")


def _iter_line_coords(geom: dict):
    """Yield each list-of-[x,y] linestring from a (Multi)LineString GeoJSON geom."""
    if not geom:
        return
    t = geom.get("type")
    c = geom.get("coordinates")
    if t == "LineString":
        yield c
    elif t == "MultiLineString":
        for part in c:
            yield part


def _iter_polygon_rings(geom: dict):
    """Yield [exterior, *holes] ring-lists for each polygon of a (Multi)Polygon."""
    if not geom:
        return
    t = geom.get("type")
    c = geom.get("coordinates")
    if t == "Polygon":
        yield c
    elif t == "MultiPolygon":
        for poly in c:
            yield poly


# NVE's Elvenett layers hold the same stream several times: on Lierne 16 669 of the
# 20 437 elvenett geometries come back FIVE times, each copy its own `objectid` with
# identical coordinates and attributes, differing only in `statusdatofra`
# (2022-08-12, 2024-03-11, and three at 2024-11-14; in 399 groups also in a name
# hierarchy, a catchment area or `vassdragsnr`). No field marks one copy current
# (`skaarsversjon` and `tilinnsyn` are the same on all), so the layer is a stack of
# loads rather than a versioned table. Every copy used to become its own river
# segment: rivers.bin carried 87 126 segments for 20 437 streams, and the runtime
# drew each one five times. hovedelv has the same pattern (56 features, 25 distinct).
VERSION_DATE_FIELD = "statusdatofra"
VERSION_ID_FIELD = "objectid"


def dedupe_feature_versions(feats: list, label: str = "") -> list:
    """
    One (raw index, feature) per distinct geometry, keeping the copy with the
    latest `statusdatofra` (then the highest `objectid`) and placing it where the
    geometry FIRST occurred, so the surviving order follows the source order.

    Keyed on the exact coordinates, which are what every downstream step reads:
    two records with the same coordinates would rasterise, link and carve
    identically, so dropping one cannot change the terrain, only stop repeating it.
    """
    import json as _json

    def rank(f):
        p = f.get("properties") or {}
        d, o = p.get(VERSION_DATE_FIELD), p.get(VERSION_ID_FIELD)
        try:
            d = float(d) if d is not None else float("-inf")
        except (TypeError, ValueError):
            d = float("-inf")
        try:
            o = float(o) if o is not None else float("-inf")
        except (TypeError, ValueError):
            o = float("-inf")
        return (d, o)

    slot: dict = {}          # geometry key -> index into `kept`
    kept: list = []          # [raw_index, feature]
    for i, f in enumerate(feats or []):
        key = _json.dumps((f.get("geometry") or {}).get("coordinates"),
                          separators=(",", ":"))
        j = slot.get(key)
        if j is None:
            slot[key] = len(kept)
            kept.append([i, f])
        elif rank(f) > rank(kept[j][1]):
            kept[j] = [i, f]
    dropped = len(feats or []) - len(kept)
    if dropped:
        print(f"[kvterrain.water] {label}: {len(feats)} records, {len(kept)} distinct "
              f"geometries; dropped {dropped} repeated copies (kept the latest "
              f"{VERSION_DATE_FIELD})")
    return [(i, f) for i, f in kept]


def features_from_geojson(
    river_all: list, river_main: list, lakes: list,
    *, order_fields=RIVER_ORDER_FIELDS,
    default_order_minor: int = DEFAULT_ORDER_MINOR,
    default_order_main: int = DEFAULT_ORDER_MAIN,
) -> WaterFeatures:
    """
    Turn raw GeoJSON feature lists into typed, CRS-metre WaterFeatures.

    `river_all` (elvenett) becomes the authoritative network with full ELVIS
    identity. `river_main` (hovedelv) becomes `main_rivers`, geometry retained for
    the raster order upgrade only — see WaterFeatures for why the two are no
    longer merged.
    """
    def _to_int(v):
        try:
            return int(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    def _to_str(v):
        if v is None:
            return None
        s = str(v).strip()
        return s or None

    def _to_float(v):
        try:
            x = float(v) if v is not None else None
            return x if x is not None and np.isfinite(x) else None
        except (TypeError, ValueError):
            return None

    def _parse_rivers(feats, default_order, keep_identity: bool, label: str) -> list:
        out: list = []
        # Resolve the schema ONCE per layer instead of re-scanning every property
        # of every feature for every field, then read straight through the map.
        cands = dict(RIVER_FIELD_CANDIDATES, order=tuple(order_fields))
        if not keep_identity:
            cands = {"order": cands["order"]}     # hovedelv carries no identity
        keys: set = set()
        for f in feats or []:
            keys |= set((f.get("properties") or {}).keys())
        fmap = resolve_fields(keys, cands)
        if keys:
            report_field_map(
                label, fmap, keys,
                critical=CRITICAL_FIELDS if keep_identity else NO_CRITICAL_FIELDS,
                note=None if keep_identity else HOVEDELV_NO_ORDER)
        f_order = fmap.get("order")

        for fi, f in dedupe_feature_versions(feats, label):
            props = f.get("properties", {}) or {}
            ov = props.get(f_order) if f_order else None
            try:
                order = int(round(float(ov))) if ov is not None else int(default_order)
            except (TypeError, ValueError):
                order = int(default_order)
            order = max(1, min(255, order))

            if keep_identity:
                strekn = _to_int(props.get(fmap["strekn_lnr"]) if fmap["strekn_lnr"] else None)
                elvid = _to_str(props.get(fmap["elvid"]) if fmap["elvid"] else None)
                vdrag = _to_str(props.get(fmap["vassdragsnr"]) if fmap["vassdragsnr"] else None)
                vatn = _to_int(props.get(fmap["vatnlnr"]) if fmap["vatnlnr"] else None)
                nfelt = _to_str(props.get(fmap["vnrnfelt"]) if fmap["vnrnfelt"] else None)
                regine_area = _to_float(
                    props.get(fmap["regine_area_km2"])
                    if fmap["regine_area_km2"] else None)
            else:
                strekn = elvid = vdrag = vatn = nfelt = regine_area = None

            # A MultiLineString is several parts of ONE feature. Each part becomes
            # its own RiverSeg (they are geometrically disjoint) but all of them
            # keep the parent's identity plus a part_index, so the link back to the
            # source feature survives instead of being dissolved as it used to be.
            for pi, line in enumerate(_iter_line_coords(f.get("geometry") or {})):
                if line and len(line) >= 2:
                    out.append(RiverSeg(
                        xy=np.asarray(line, dtype=np.float64)[:, :2],
                        order=order,
                        strekn_lnr=strekn, elvid=elvid, vassdragsnr=vdrag,
                        vatnlnr=vatn, vnrnfelt=nfelt,
                        regine_area_km2=regine_area,
                        part_index=pi, feature_index=fi,
                    ))
        return out

    rivers = _parse_rivers(river_all, default_order_minor, keep_identity=True,
                           label="elvenett")
    main_rivers = _parse_rivers(river_main, default_order_main, keep_identity=False,
                                label="hovedelv")

    lake_keys: set = set()
    for f in lakes or []:
        lake_keys |= set((f.get("properties") or {}).keys())
    lmap = resolve_fields(lake_keys, LAKE_FIELD_CANDIDATES)
    if lake_keys:
        report_field_map("innsjodatabase", lmap, lake_keys)
    # The km² -> m² conversion keys off the resolved field's own NAME, so it stays
    # correct whichever spelling the service turned out to use.
    area_is_km2 = bool(lmap["area"]) and lmap["area"].lower().endswith("km2")

    lake_polys: list = []
    for f in lakes or []:
        props = f.get("properties", {}) or {}
        lopenr = props.get(lmap["lopenr"]) if lmap["lopenr"] else None
        try:
            lopenr = int(lopenr) if lopenr is not None else None
        except (TypeError, ValueError):
            lopenr = None
        navn = props.get(lmap["navn"]) if lmap["navn"] else None
        area = props.get(lmap["area"]) if lmap["area"] else None
        area_m2 = None
        if area is not None:
            try:
                area_m2 = float(area) * (1e6 if area_is_km2 else 1.0)
            except (TypeError, ValueError):
                area_m2 = None
        hv = props.get(lmap["hoyde"]) if lmap["hoyde"] else None
        hoyde_moh = None
        if hv is not None:
            try:
                hoyde_moh = float(hv)
            except (TypeError, ValueError):
                hoyde_moh = None
        regulated = ("regulert" in str(props.get("objekttype") or "").lower()
                     or props.get("magasinnr") not in (None, ""))
        for rings in _iter_polygon_rings(f.get("geometry") or {}):
            arr_rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in rings if len(r) >= 4]
            if arr_rings:
                lake_polys.append(LakePoly(arr_rings, lopenr, navn, area_m2, hoyde_moh,
                                           regulated))

    return WaterFeatures(rivers=rivers, main_rivers=main_rivers, lakes=lake_polys)


LEVEL_SOURCE_NVE = "nve_hoyde"
LEVEL_SOURCE_ESTIMATED = "dtm_interior_low"
LEVEL_SOURCE_CORRECTED = "dtm_corrected"
LEVEL_SOURCE_RAISED = "dtm_raised"
LEVEL_SOURCE_TWIN = "nve_neighbour"

# A published NVE level more than this far above the RING_PERCENTILE of the land
# just outside the polygon is contradicted by the terrain, and is replaced by the
# DTM estimate (owner's decision, 2026-09-17: "above all the surrounding terrain").
DEFAULT_LEVEL_MAX_ABOVE_SHORE_M = 2.0
LEVEL_CHECK_RING_PERCENTILE = 90.0
# The mirror: a published level more than this far below the lake's own flown
# water, with the land ringing it standing above that water too, is raised to the
# DTM estimate. A lake cannot have been flown metres above its level; NVE's
# whole-metre hoyde explains up to half a metre (owner's decision, 2026-10-01: 77
# Lierne lakes, 254 ha, drew their water a metre or more below their own shore).
# Regulated reservoirs keep their published level: they can be flown full.
# 2026-10-02 the owner lowered it to 0.5 m: across Lierne's NVE lakes the flown
# water sits a median 0.23 m BELOW the published level, so half a metre above it
# is past both the whole-metre rounding and the usual offset.
DEFAULT_LEVEL_MAX_BELOW_SCAN_M = 0.5
# The other side of the p90 check: a published level that would spill the lake
# out over its polygon is lowered to the DTM estimate. It stands more than this
# over the lake's flown water, and at least LEVEL_OVERFLOW_MIN_SAMPLES land samples
# beside the polygon lie below it while standing LEVEL_OVERFLOW_DRY_M over that
# water, dry when flown. Kept, the shore seal holds such a lake on a zero-depth rim
# with the low land behind it filled to the same level, a second shore. NVE's
# whole-metre hoyde explains most of these (Norefjell: 170 lakes over 0.2 m above
# their water with low land beside them). A drawn-down lake is safe, because its
# shore stands above its level; regulated reservoirs are left alone.
DEFAULT_LEVEL_MAX_ABOVE_SCAN_M = 0.2
LEVEL_OVERFLOW_DRY_M = 0.1
LEVEL_OVERFLOW_MIN_SAMPLES = 5
# A lake NVE gives no level for that touches an NVE lake whose flown water is the
# same surface (within this) takes that lake's published level: they are one
# body of water split into two polygons, and the estimate would leave a step of
# up to NVE's rounding between them (Småtjørnin / Småtjønnin, 0.44 m).
DEFAULT_LEVEL_TWIN_MAX_SCAN_DIFF_M = 0.25

# How far outside its polygon a lake may claim samples that are still its own flat
# water surface in the DTM, and how close to that surface they have to be.
DEFAULT_LAKE_SNAP_PX = 2
DEFAULT_LAKE_SNAP_TOL_M = 0.35


def snap_lakes_to_flat_water(wg: WaterGrid, height_repaired: np.ndarray, *,
                             max_px: int = DEFAULT_LAKE_SNAP_PX,
                             tol_m: float = DEFAULT_LAKE_SNAP_TOL_M) -> dict:
    """
    Grow each lake into the samples just outside its polygon that are STILL that
    lake's flat water surface in the DTM. Mutates `wg` and returns a summary.

    An NVE outline and a Kartverket LiDAR block are independent products, so the
    polygon boundary lands somewhere near — not on — the flat plane the flight
    recorded for that lake, and it is rasterised centre-in-polygon on top of that.
    The result is a ring of samples, one or two texels wide, that ARE the lake's
    own water surface and are classified as dry land. They keep a terrain height at
    the flown water level while the lake beside them is carved to its authored
    level, so they render as a raised rim tracing the real shoreline while the
    water sits inside it. Measured on a Lierne export: of the samples immediately
    outside Kroktjønna's polygon, 55% were still its own flat water plane; for
    Klingervatnet, 21%.

    That rim is why a lake can be at exactly its published `hoyde` and still look
    wrong — it draws the true outline in dry land, just outside the water.

    The test is deliberately narrow: a candidate must be within `max_px` of the
    lake, must not already be water, and its height must be within `tol_m` of THAT
    lake's own flown surface (the median of its interior, which is flat to within
    0.25 m on 90-97% of samples). Real bank rises out of that window immediately,
    so the growth stops at the shoreline rather than crawling across flat ground.

    Run it AFTER `bathymetry.fill_lake_surface` (so voids are repaired and the
    interior median is meaningful) and BEFORE the levels are resolved.
    """
    from scipy.ndimage import distance_transform_edt

    is_lake = wg.type == TYPE_LAKE
    stats = {"max_px": int(max_px), "tol_m": float(tol_m), "samples_added": 0,
             "lakes_grown": 0}
    if not is_lake.any() or max_px <= 0:
        return stats

    # Each lake's flown water surface: the median of its own interior, islands out.
    ids = wg.lake_id
    sel = is_lake & np.isfinite(height_repaired)
    if wg.lake_island is not None:
        sel &= ~wg.lake_island
    if not sel.any():
        return stats
    gid = ids[sel]
    gh = np.asarray(height_repaired)[sel].astype(np.float64)
    order = np.argsort(gid, kind="stable")
    gid, gh = gid[order], gh[order]
    uniq, starts = np.unique(gid, return_index=True)
    ends = np.append(starts[1:], gid.size)
    flown = np.full(int(ids.max()) + 1, np.nan, dtype=np.float64)
    for u, a, b in zip(uniq, starts, ends):
        flown[int(u)] = np.median(gh[a:b])

    # Nearest lake sample for every dry sample, and that lake's flown surface.
    dist, ind = distance_transform_edt(
        ~is_lake, return_distances=True, return_indices=True)
    near_id = ids[ind[0], ind[1]]
    with np.errstate(invalid="ignore"):
        near_flown = flown[near_id]
        grow = ((wg.type == TYPE_LAND) & (dist <= float(max_px))
                & (near_id > 0) & np.isfinite(height_repaired)
                & np.isfinite(near_flown)
                & (np.abs(height_repaired - near_flown) <= float(tol_m)))
    if not grow.any():
        return stats

    wg.type[grow] = TYPE_LAKE
    wg.lake_id[grow] = near_id[grow].astype(wg.lake_id.dtype)
    wg.weight[grow] = 0
    if wg.lake_island is not None:
        wg.lake_island[grow] = False
    stats["samples_added"] = int(grow.sum())
    stats["lakes_grown"] = int(np.unique(near_id[grow]).size)
    return stats

# NOTE: a third source, `nve_hoyde_lowered_to_dtm`, existed briefly and is DELETED.
# It lowered a published `hoyde` to the LiDAR reading whenever `hoyde` stood above
# it, on the theory that a lake should never sit higher than the ground the DTM
# recorded around it.
#
# It was wrong, and the reason is what `hoyde` IS. It is the lake's AUTHORED level
# — for a regulated lake, its nominal/regulated level — while the DTM is a snapshot
# of whatever the water happened to be doing on the day that block was flown. On a
# regulated lake those differ by metres, and it is the authored level that the map,
# the shoreline and everyone's memory of the place agree with. Clamping took the
# drawdown as truth: recognisable lakes came out metres low, their shorelines
# retreated inland to a ring of exposed bed, and the rivers that used to meet them
# ended above the new surface.
#
# The measurement that motivated the clamp was real (over a Lierne block, `hoyde`
# sat up to 0.81 m above the LiDAR surface, and on the worst decile of those lakes
# nearly half the shoreline samples fell below the water plane) — but sub-metre
# overshoot on a shoreline the carve already feathers is a far smaller error than
# metres of drawdown on a reservoir. NVE publishes the level; we use the level.
# The interior reading is for lakes that have none, and `perimeter_levels` bounds
# THOSE.


def _land_beside_lakes(wg: WaterGrid, height: np.ndarray) -> dict:
    """{lake id -> heights of the land samples 8-connected to that lake}."""
    from scipy.ndimage import distance_transform_edt

    is_lake = wg.type == TYPE_LAKE
    if not is_lake.any():
        return {}
    dist, ind = distance_transform_edt(~is_lake, return_distances=True,
                                       return_indices=True)
    near = np.asarray(wg.lake_id)[ind[0], ind[1]]
    ring = ((wg.type == TYPE_LAND) & (dist < 1.5) & (near > 0)
            & np.isfinite(height))
    rid = near[ring]
    rh = np.asarray(height)[ring].astype(np.float64)
    order = np.argsort(rid, kind="stable")
    rid, rh = rid[order], rh[order]
    uniq, starts = np.unique(rid, return_index=True)
    ends = np.append(starts[1:], rid.size)
    return {int(u): rh[a:b] for u, a, b in zip(uniq, starts, ends)}


def touching_lakes(lake_id: np.ndarray) -> set:
    """{(a, b), a < b}: pairs of lake ids with 8-connected samples side by side."""
    ids = np.asarray(lake_id)
    pairs: set = set()
    H, W = ids.shape
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = ids[0:H - dy, max(0, -dx):W - max(0, dx)]
        b = ids[dy:H, max(0, dx):W - max(0, -dx)]
        m = (a > 0) & (b > 0) & (a != b)
        if m.any():
            u = np.unique(np.stack([np.minimum(a[m], b[m]), np.maximum(a[m], b[m])], 1), axis=0)
            pairs.update((int(x), int(y)) for x, y in u)
    return pairs


def apply_estimated_levels(wg: WaterGrid, height_repaired: np.ndarray, *,
                           enabled: bool = True, margin_m: Optional[float] = None,
                           island: Optional[np.ndarray] = None,
                           perimeter_cap: bool = True,
                           max_above_shore_m: Optional[float] = DEFAULT_LEVEL_MAX_ABOVE_SHORE_M,
                           max_below_scan_m: Optional[float] = DEFAULT_LEVEL_MAX_BELOW_SCAN_M,
                           max_above_scan_m: Optional[float] = DEFAULT_LEVEL_MAX_ABOVE_SCAN_M,
                           twin_max_scan_diff_m: Optional[float] = DEFAULT_LEVEL_TWIN_MAX_SCAN_DIFF_M,
                           ) -> dict:
    """
    Stamp every lake in `wg.lake_table` with a resolved `level_m` + `level_source`,
    estimating a level from the DTM for the lakes NVE gives no `hoyde` for.

    WHY THE ESTIMATE EXISTS. `hoyde` is null for a lot of small lakes — 25% of the records
    in a Lierne export, 37% of the lakes in the source data there, against 11% in
    a Krøderen one. Those lakes still rasterise, still classify as Lake, and still
    got carved (the carve had its own private shore-estimate fallback), but the
    surface raster only ever read `hoyde`, so it left them empty. A 20 m bowl dug
    into the terrain with no water in it — strictly worse than not carving at all.

    Resolving the level ONCE, here, and having every consumer read it through
    `WaterGrid.lake_level`, is what stops that divergence recurring. An estimated
    level is treated as authoritative from this point on: it goes into the surface
    raster and into `authored_level_m`, so the runtime pins it exactly as it pins
    an NVE one and needs to know nothing about where it came from. `level_source`
    records the provenance for anyone who does care.

    With `enabled=False` no estimate is made, those lakes keep a null level, and
    the caller MUST also stop carving them (`estimate_missing=False`) — otherwise
    it recreates the dry-pit bug this function was written to remove.

    A PUBLISHED `hoyde` IS USED AS PUBLISHED — unless the terrain flatly contradicts
    it. It is not averaged with the DTM and not lowered to the flown water surface:
    NVE is the authority on what a lake's level is, and on a regulated lake the
    flight can have caught metres of drawdown. See the note above
    `apply_estimated_levels` for the version of this function that got that
    backwards.

    The one exception (`max_above_shore_m`, 2 m by default; None disables it): a
    `hoyde` standing more than that above the 90th percentile of the land ring just
    outside the polygon is above practically ALL the surrounding terrain, which no
    lake can be. On Lierne that is 46 lakes, mostly small ponds published 5-14 m
    above both their shore and their own flown surface; left alone, the carve
    builds their bowl from a waterline hanging in the air. Such a level is replaced
    by the same DTM estimate a lake without `hoyde` gets (perimeter cap included),
    with `level_source = "dtm_corrected"`; `hoyde_moh` keeps the published value. A
    drawn-down reservoir is not caught by this, because its shore rises above its
    real level: the 12 largest Lierne lakes all sit at or below their ring.

    The same lowering also applies (`max_above_scan_m`, 0.2 m by default; None
    disables it) to a `hoyde` more than that above the DTM estimate (before the
    perimeter cap) that would spill the lake over its polygon: at least
    LEVEL_OVERFLOW_MIN_SAMPLES land samples beside the polygon lie below it, dry
    when flown. The p90 test cannot see a lake on a slope, whose high bank holds
    the p90 up. A drawn-down lake has its shore above its level, so it still
    passes; regulated reservoirs are skipped.

    The mirror exception (`max_below_scan_m`, 0.5 m by default; None disables it): a
    `hoyde` more than that BELOW the same DTM estimate, capped at the shore ring as
    always, puts the water below the lake's own flown surface and below its whole
    shoreline, a raised rim round the lake. On Lierne that is 134 lakes, mostly
    small tarns published several metres low. The level is raised to the estimate,
    with `level_source = "dtm_raised"` and `hoyde_moh` kept. A regulated reservoir
    (NVE `objekttype` InnsjøRegulert or a `magasinnr`) is left as published: it can
    have been flown full.

    TWINS (`twin_max_scan_diff_m`, 0.25 m; None disables it): a lake with no
    `hoyde` that touches a lake keeping its NVE level, with both flown water
    surfaces within that of each other, is one body of water split in two
    polygons. It takes the neighbour's published level
    (`level_source = "nve_neighbour"`) instead of its own estimate.

    THE PERIMETER CAP (`perimeter_cap`, on by default) therefore applies to
    ESTIMATED levels only. Those come from the polygon's interior, so the one
    failure they can have is a polygon that overlaps land — and the check for it is
    the ring of ground just outside the polygon: a lake should not be handed a
    surface standing above the land that encircles it. `bathymetry.perimeter_levels`
    reads a low percentile of that ring (not its minimum — an outlet is genuinely
    below the lake), and the estimate is capped there. It only lowers, and only a
    lake NVE told us nothing about.

    `height_repaired` must be the void-repaired, UNCARVED bed. Returns a small
    summary dict for the manifest.
    """
    from . import bathymetry

    table = wg.lake_table or {}
    for info in table.values():
        h = info.get("hoyde_moh")
        info["level_m"] = h
        info["level_source"] = LEVEL_SOURCE_NVE if h is not None else None

    missing = [lid for lid, info in table.items() if info.get("level_m") is None]
    estimated = 0
    capped = 0
    cap_max_m = 0.0
    corrected: list = []
    if island is None:
        island = wg.lake_island
    kw = {} if margin_m is None else {"margin_m": float(margin_m)}
    lazy: dict = {}

    def est_and_cap():
        if not lazy:
            lazy["est"] = bathymetry.estimate_levels_from_interior(
                height_repaired, wg.lake_id, exclude=island, **kw)
            lazy["cap"] = (bathymetry.perimeter_levels(
                height_repaired, wg.lake_id, wg.type) if perimeter_cap else {})
        return lazy["est"], lazy["cap"]

    if max_above_shore_m is not None and table:
        ring = bathymetry.perimeter_levels(
            height_repaired, wg.lake_id, wg.type,
            percentile=LEVEL_CHECK_RING_PERCENTILE)
        for lid, info in table.items():
            h = info.get("hoyde_moh")
            r = ring.get(lid)
            if h is None or r is None or not np.isfinite(r):
                continue
            if float(h) <= float(r) + float(max_above_shore_m):
                continue
            est, cap = est_and_cap()
            v = est.get(lid)
            c = cap.get(lid)
            if v is None or not np.isfinite(v):
                v = c if c is not None and np.isfinite(c) else float(r)
            elif c is not None and np.isfinite(c) and float(c) < float(v):
                v = float(c)
            v = min(float(v), float(h))
            info["level_m"] = v
            info["level_source"] = LEVEL_SOURCE_CORRECTED
            corrected.append({"lake_id": int(lid), "vatn_lnr": info.get("lopenr"),
                              "navn": info.get("navn"), "hoyde_moh": float(h),
                              "test": "above_shore_p90",
                              "ring_p90_m": round(float(r), 3),
                              "level_m": round(v, 3),
                              "lowered_m": round(float(h) - v, 3)})

    if max_above_scan_m is not None and table:
        beside_all = _land_beside_lakes(wg, height_repaired)
        for lid, info in table.items():
            h = info.get("hoyde_moh")
            beside = beside_all.get(lid)
            if (h is None or info.get("level_source") != LEVEL_SOURCE_NVE
                    or info.get("regulated") or beside is None):
                continue
            est, cap = est_and_cap()
            v = est.get(lid)
            if v is None or not np.isfinite(v):
                continue
            if float(h) <= float(v) + float(max_above_scan_m):
                continue
            spills = (beside < float(h)) & (beside > float(v) + LEVEL_OVERFLOW_DRY_M)
            if int(spills.sum()) < LEVEL_OVERFLOW_MIN_SAMPLES:
                continue
            c = cap.get(lid)
            if c is not None and np.isfinite(c) and float(c) < float(v):
                v = float(c)
            v = float(v)
            info["level_m"] = v
            info["level_source"] = LEVEL_SOURCE_CORRECTED
            corrected.append({"lake_id": int(lid), "vatn_lnr": info.get("lopenr"),
                              "navn": info.get("navn"), "hoyde_moh": float(h),
                              "test": "overflows_polygon",
                              "land_below_level": int(spills.sum()),
                              "level_m": round(v, 3),
                              "lowered_m": round(float(h) - v, 3)})

    raised: list = []
    if max_below_scan_m is not None and table:
        for lid, info in table.items():
            h = info.get("hoyde_moh")
            if (h is None or info.get("level_source") != LEVEL_SOURCE_NVE
                    or info.get("regulated")):
                continue
            est, cap = est_and_cap()
            v = est.get(lid)
            if v is None or not np.isfinite(v):
                continue
            c = cap.get(lid)
            if c is not None and np.isfinite(c) and float(c) < float(v):
                v = float(c)
            if float(v) <= float(h) + float(max_below_scan_m):
                continue
            info["level_m"] = float(v)
            info["level_source"] = LEVEL_SOURCE_RAISED
            raised.append({"lake_id": int(lid), "vatn_lnr": info.get("lopenr"),
                           "navn": info.get("navn"), "hoyde_moh": float(h),
                           "level_m": round(float(v), 3),
                           "raised_m": round(float(v) - float(h), 3)})

    if enabled and missing:
        est, cap = est_and_cap()
        for lid in missing:
            v = est.get(lid)
            if v is None or not np.isfinite(v):
                continue
            c = cap.get(lid)
            if c is not None and np.isfinite(c) and float(c) < float(v):
                cap_max_m = max(cap_max_m, float(v) - float(c))
                v = float(c)
                capped += 1
            table[lid]["level_m"] = float(v)
            table[lid]["level_source"] = LEVEL_SOURCE_ESTIMATED
            estimated += 1

    twins: list = []
    if twin_max_scan_diff_m is not None and estimated:
        est, _ = est_and_cap()
        for a, b in touching_lakes(wg.lake_id):
            for lid, nb in ((a, b), (b, a)):
                info, other = table.get(lid), table.get(nb)
                if (info is None or other is None
                        or info.get("level_source") != LEVEL_SOURCE_ESTIMATED
                        or other.get("level_source") != LEVEL_SOURCE_NVE):
                    continue
                va, vb = est.get(lid), est.get(nb)
                if va is None or vb is None or not (np.isfinite(va) and np.isfinite(vb)):
                    continue
                d = abs(float(va) - float(vb))
                if d > float(twin_max_scan_diff_m):
                    continue
                prev = info.get("_twin_d")
                if prev is not None and prev <= d:
                    continue
                info["_twin_d"] = d
                info["_twin_of"] = nb
        for lid, info in table.items():
            if "_twin_of" not in info:
                continue
            nb, d = info.pop("_twin_of"), info.pop("_twin_d")
            old = float(info["level_m"])
            info["level_m"] = float(table[nb]["level_m"])
            info["level_source"] = LEVEL_SOURCE_TWIN
            estimated -= 1
            twins.append({"lake_id": int(lid), "vatn_lnr": info.get("lopenr"),
                          "navn": info.get("navn"), "twin_lake_id": int(nb),
                          "twin_vatn_lnr": table[nb].get("lopenr"),
                          "scan_diff_m": round(d, 3), "estimate_m": round(old, 3),
                          "level_m": info["level_m"],
                          "shift_m": round(info["level_m"] - old, 3)})

    unresolved = sum(1 for i in table.values() if i.get("level_m") is None)
    drops = [c["lowered_m"] for c in corrected]
    return {
        "levels_corrected": len(corrected),
        "levels_corrected_max_drop_m": float(max(drops)) if drops else 0.0,
        "levels_corrected_median_drop_m": float(np.median(drops)) if drops else 0.0,
        "correction": {
            "enabled": max_above_shore_m is not None,
            "max_above_shore_m": max_above_shore_m,
            "ring_percentile": LEVEL_CHECK_RING_PERCENTILE,
            "max_above_scan_m": max_above_scan_m,
            "overflow_dry_m": LEVEL_OVERFLOW_DRY_M,
            "overflow_min_samples": LEVEL_OVERFLOW_MIN_SAMPLES,
            "rule": "a published hoyde more than max_above_shore_m above "
                    "ring_percentile of the land ring just outside the polygon "
                    "(test above_shore_p90), or, on an unregulated lake, more than "
                    "max_above_scan_m above the DTM estimate with at least "
                    "overflow_min_samples land samples beside the polygon below "
                    "it and more than overflow_dry_m above the estimate (test "
                    "overflows_polygon), is replaced by the DTM estimate "
                    "(perimeter cap included), never raised; hoyde_moh keeps the "
                    "published value",
            "lakes": sorted(corrected, key=lambda c: -c["lowered_m"]),
        },
        "levels_raised": len(raised),
        "levels_raised_max_m": float(max(r["raised_m"] for r in raised)) if raised else 0.0,
        "levels_raised_median_m": (float(np.median([r["raised_m"] for r in raised]))
                                   if raised else 0.0),
        "raise": {
            "enabled": max_below_scan_m is not None,
            "max_below_scan_m": max_below_scan_m,
            "rule": "a published hoyde more than max_below_scan_m below the DTM "
                    "estimate (perimeter cap included) is raised to it, never "
                    "lowered; regulated reservoirs are left as published; "
                    "hoyde_moh keeps the published value",
            "regulated_kept": sum(1 for i in table.values() if i.get("regulated")),
            "lakes": sorted(raised, key=lambda r: -r["raised_m"]),
        },
        "levels_from_twin": len(twins),
        "twins": {
            "enabled": twin_max_scan_diff_m is not None,
            "max_scan_diff_m": twin_max_scan_diff_m,
            "rule": "a lake without hoyde that touches a lake keeping its NVE "
                    "level, both flown water surfaces within max_scan_diff_m, "
                    "takes that published level",
            "lakes": twins,
        },
        "lakes_total": len(table),
        "levels_from_nve": sum(1 for i in table.values()
                               if i.get("level_source") == LEVEL_SOURCE_NVE),
        "levels_estimated": estimated,
        "levels_capped_to_perimeter": capped,
        "levels_cap_max_drop_m": cap_max_m,
        "perimeter_cap_enabled": bool(perimeter_cap),
        "levels_unresolved": unresolved,
        "estimation_enabled": bool(enabled),
        "margin_m": (bathymetry.DEFAULT_LEVEL_MARGIN_M
                     if margin_m is None else float(margin_m)),
        "band_pct": [bathymetry.DEFAULT_LEVEL_TRIM_PCT,
                     bathymetry.DEFAULT_LEVEL_BAND_PCT],
        "method": (f"a published NVE hoyde is used verbatim unless the terrain "
                   f"contradicts it (see correction and raise). For a lake without "
                   f"one: the mean of the "
                   f"{bathymetry.DEFAULT_LEVEL_TRIM_PCT:g}-"
                   f"{bathymetry.DEFAULT_LEVEL_BAND_PCT:g}th percentile band of the "
                   f"void-repaired DTM inside the polygon (LiDAR returns the water "
                   f"surface), ignoring island pixels, minus margin_m, then capped "
                   f"at the {bathymetry.DEFAULT_PERIMETER_PERCENTILE:g}th percentile "
                   f"of the land ring just outside the polygon so the estimate "
                   f"cannot stand above the terrain around it."),
    }


def describe_layer(server: str, layer: int, *, session=None, timeout: int = 60) -> dict:
    """
    The layer's own schema, from ArcGIS's `?f=json` endpoint: name, geometry type,
    paging cap, and every field with its type and alias.

    This is the authoritative answer to "what is this service actually called
    now", and it is why the *_FIELDS tuples no longer need to be guesswork. Note
    that GeoJSON `properties` carry field NAMES, not aliases — reading the alias
    column and writing it into a candidate tuple is the mistake that cost 0.5.0
    its Strahler orders.
    """
    import requests

    sess = session or requests.Session()
    url = f"{server.rstrip('/')}/{layer}"
    r = sess.get(url, params={"f": "json"}, timeout=timeout)
    r.raise_for_status()
    js = r.json()
    if js.get("error"):
        raise RuntimeError(f"ArcGIS error describing {url}: {js['error']}")
    return {
        "url": url,
        "name": js.get("name"),
        "geometry_type": js.get("geometryType"),
        "max_record_count": js.get("maxRecordCount"),
        "fields": [{"name": f.get("name"),
                    "type": str(f.get("type", "")).replace("esriFieldType", ""),
                    "alias": f.get("alias")}
                   for f in js.get("fields", []) or []],
    }


HOVEDELV_NO_ORDER = ("this layer has no Strahler field by design; every segment "
                     "takes DEFAULT_ORDER_MAIN and only upgrades the raster")

WATER_LAYERS = (
    {"label": "elvenett", "server": RIVER_SERVICE, "layer": RIVER_LAYER_ALL,
     "candidates": RIVER_FIELD_CANDIDATES, "critical": CRITICAL_FIELDS, "note": None},
    {"label": "hovedelv", "server": RIVER_SERVICE, "layer": RIVER_LAYER_MAIN,
     "candidates": {"order": RIVER_ORDER_FIELDS}, "critical": NO_CRITICAL_FIELDS,
     "note": HOVEDELV_NO_ORDER},
    {"label": "innsjodatabase", "server": LAKE_SERVICE, "layer": LAKE_LAYER,
     "candidates": LAKE_FIELD_CANDIDATES, "critical": CRITICAL_FIELDS, "note": None},
)


def describe_water_services(*, session=None) -> list:
    """Schema + logical-field resolution for every layer this module reads."""
    out = []
    for spec in WATER_LAYERS:
        base = {"label": spec["label"], "critical": spec["critical"],
                "note": spec["note"]}
        try:
            info = describe_layer(spec["server"], spec["layer"], session=session)
        except Exception as e:  # noqa: BLE001 — reported, not raised
            out.append(dict(base, url=f"{spec['server']}/{spec['layer']}",
                            error=str(e)))
            continue
        names = [f["name"] for f in info["fields"]]
        info.update(base)
        info["resolved"] = resolve_fields(names, spec["candidates"])
        out.append(info)
    return out


# The three layer queries a water fetch makes, in order. Named so a caller can
# size a progress bar before the first byte arrives.
WATER_LAYER_LABELS = ("rivers", "main-rivers", "lakes")


def fetch_water_geojson(
    plan: core.GridPlan, *, include_main_rivers: bool = True,
    session=None, progress: Optional[Callable[[int, int, str], None]] = None,
    on_layer: Optional[Callable[[int, int, str], None]] = None,
) -> tuple[list, list, list]:
    """
    Live fetch of the three NVE layers intersecting the plan bbox, returned RAW:
    `(elvenett, hovedelv, lakes)` as GeoJSON feature lists, already reprojected by
    the server into the plan's CRS.

    Raw rather than parsed because this is what `kvterrain.dataset` freezes on
    disk. Attribute resolution (`features_from_geojson`) is deliberately left for
    process time — it is fuzzy matching against field names NVE does not
    guarantee, and keeping the raw features means a better field map applies to
    datasets already fetched.

    `on_layer(i, n, label)` fires immediately BEFORE each layer query, so a UI can
    move its bar to the right third before a slow query starts rather than after.
    """
    import requests
    sess = session or requests.Session()
    bbox = plan.bbox_utm

    layers = [(RIVER_SERVICE, RIVER_LAYER_ALL, "rivers")]
    if include_main_rivers:
        layers.append((RIVER_SERVICE, RIVER_LAYER_MAIN, "main-rivers"))
    layers.append((LAKE_SERVICE, LAKE_LAYER, "lakes"))

    got: dict = {}
    for i, (service, layer, label) in enumerate(layers):
        if on_layer:
            on_layer(i, len(layers), label)
        got[label] = _arcgis_query_geojson(service, layer, plan.epsg, bbox,
                                           session=sess, progress=progress,
                                           label=label)
    return got.get("rivers", []), got.get("main-rivers", []), got.get("lakes", [])


def fetch_bathymetry_geojson(
    plan: core.GridPlan, *, session=None,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> dict:
    """
    Every NVE lake survey that intersects the plan bbox, RAW:
    `{"surveys", "contours", "points", "shores"}` as GeoJSON feature lists in the
    plan's CRS (see BATHY_*_LAYER for what each holds).

    The surveys are found by bbox; their contours, points and surveyed shorelines
    are then fetched by lake number, so a lake the region only clips still arrives
    whole and interpolates the same at the crop line as it would uncropped.
    """
    import requests
    sess = session or requests.Session()
    surveys = _arcgis_query_geojson(LAKE_SERVICE, BATHY_SURVEY_LAYER, plan.epsg,
                                    plan.bbox_utm, session=sess, progress=progress,
                                    label="lake-surveys")
    ids = sorted({int(v) for v in (
        (f.get("properties") or {}).get("vatnlnr") for f in surveys)
        if v is not None})
    out = {"surveys": surveys, "contours": [], "points": [], "shores": []}
    for key, layer, label in (("contours", BATHY_CONTOUR_LAYER, "depth-contours"),
                              ("points", BATHY_POINT_LAYER, "depth-points"),
                              ("shores", BATHY_SHORE_LAYER, "survey-shores")):
        for i in range(0, len(ids), BATHY_IDS_PER_QUERY):
            chunk = ids[i:i + BATHY_IDS_PER_QUERY]
            where = f"vatnlnr IN ({','.join(str(v) for v in chunk)})"
            out[key].extend(_arcgis_query_geojson(
                LAKE_SERVICE, layer, plan.epsg, None, where=where, session=sess,
                progress=progress, label=label))
    return out


def fetch_water_features(
    plan: core.GridPlan, *, include_main_rivers: bool = True,
    session=None, progress: Optional[Callable[[int, int, str], None]] = None,
) -> WaterFeatures:
    """Live fetch of rivers + lakes intersecting the plan bbox, in the plan CRS."""
    river_all, river_main, lakes = fetch_water_geojson(
        plan, include_main_rivers=include_main_rivers, session=session,
        progress=progress)
    return features_from_geojson(river_all, river_main, lakes)


# --------------------------------------------------------------------------- #
# NOTE: river -> lake SNAPPING was implemented here and then deleted.           #
# --------------------------------------------------------------------------- #
#
# The hypothesis was the obvious one: Elvenett and the Innsjødatabase are
# separate products, so a channel stops short of the lake it feeds and the gap
# survives rasterisation as a dry texel or two. The code walked each free river
# endpoint onto the nearest lake boundary and a little past it.
#
# It never fired, and the measurements say it never should. Over a 20x20 km
# Lierne block (51266 elvenett segments, 1251 lakes):
#
#   * 29221 segment endpoints already lie INSIDE a lake polygon;
#   * 5107 more lie 0-20 m outside one (median 4.9 m — the one-texel gap you can
#     see in a viewer), but not one of them is a free end. Every one is a shared
#     ELVIS join, and the segment continuing through it carries on into the lake;
#   * rasterised, 203 endpoints sat in that near-lake band and 203 of 203 were in
#     a connected wet component that INCLUDED the lake. Zero raster gaps.
#
# Extending shared joins anyway would have been actively harmful: they are what
# `rivernet._link_segments` matches last-vertex-to-first-vertex on, so moving one
# side of a join breaks the connectivity graph.
#
# The gap that IS visible between a river and a lake was never geometric. It was
# the lake tie-in in `watersurface.river_surface_moh` pinning the last river
# texels DOWN to the pool's level, which clipped their depth to zero and rendered
# them dry — 88% of all junction pixels. That function documents the fix.

# --------------------------------------------------------------------------- #
# Rasterise: burn features onto the leaf sample grid                           #
# --------------------------------------------------------------------------- #

def rasterize_water(
    plan: core.GridPlan, feats: WaterFeatures, *,
    width_by_order: Optional[dict] = None, width_scale: float = 1.0,
    all_touched_rivers: bool = True, fill_lake_holes: bool = True,
    clip_water=None,
) -> WaterGrid:
    """
    `clip_water` (a shapely geometry, see `riverwidth.water_areas`) holds any river
    piece drawn wider than its segment's own width to that area.

    Rasterise rivers (buffered by size) and lakes onto the leaf (SY,SX) grid.
    Priority at overlaps is lake > river; among rivers the larger (higher order)
    wins, and its weight (stream order) is the one kept.

    With `fill_lake_holes` (the default) a lake polygon's HOLES are rasterised as
    lake too, and recorded separately in `WaterGrid.lake_island`. The water surface
    therefore runs continuously through an island, and the island's own DTM height
    — which the carve leaves alone — is what covers the surface back up.

    That is a fix for the thin gap that used to appear around every island. A hole
    boundary almost never lands on the sample lattice, so the ring of pixels
    between the true shoreline and the first pixel whose CENTRE is inside the hole
    fell out of the lake mask, carried no water surface, and kept a terrain height
    that the LiDAR had flattened to the lake's own level. The result was a one-
    texel moat of bare, water-level ground around every island. Filling the hole
    covers that ring with water and lets `depth = max(0, level - terrain)` decide
    where the shoreline really is, at the resolution of the height data rather than
    the resolution of the polygon rasteriser.
    """
    from shapely.geometry import LineString, Polygon
    from rasterio.features import rasterize

    width_by_order = width_by_order or DEFAULT_WIDTH_BY_ORDER
    SX, SY = plan.samples_x, plan.samples_y
    transform = sample_grid_transform(plan, level=0)
    shape = (SY, SX)

    # ---- rivers -----------------------------------------------------------
    # One shapely polygon per sub-segment (each straight piece between two
    # vertices) buffered to the channel width, so a meandering river is covered
    # piece-by-piece. Only `weight` (stream order) is burned now — the surface
    # raise downstream is sized by it; flow bearing is no longer produced.
    # BOTH layers are rasterised: the elvenett network plus the hovedelv overlay.
    # They deliberately overlap; the sort below burns higher orders last, so a main
    # river upgrades the order of the pixels it shares with its elvenett twin.
    # Only `feats.rivers` is serialised as polylines — see WaterFeatures.
    weight_shapes = []   # (polygon, order, full width metres)
    clip_tree = clip_parts = None
    if clip_water is not None and not clip_water.is_empty:
        import shapely
        clip_parts = np.asarray(getattr(clip_water, "geoms", [clip_water]), dtype=object)
        clip_tree = shapely.STRtree(clip_parts)
    for seg in list(feats.rivers) + list(feats.main_rivers):
        xy = seg.xy
        if xy.shape[0] < 2:
            continue
        explicit = getattr(seg, "width_m", None)
        full_width = (float(explicit) if explicit is not None and
                      np.isfinite(explicit) and explicit > 0 else
                      order_to_width_m(seg.order, width_by_order, width_scale))
        half = 0.5 * full_width
        half = max(half, 0.51 * plan.spacing_m)  # ensure at least ~1 sample wide
        vw = getattr(seg, "vertex_width_m", None)
        if vw is not None and len(vw) != xy.shape[0]:
            vw = None
        for k in range(xy.shape[0] - 1):
            (x0, y0), (x1, y1) = xy[k], xy[k + 1]
            if x0 == x1 and y0 == y1:
                continue
            piece_w = full_width
            if vw is not None:
                piece_w = float(max(vw[k], vw[k + 1]))
            piece_half = max(0.5 * piece_w, 0.51 * plan.spacing_m)
            line = LineString([(x0, y0), (x1, y1)])
            poly = line.buffer(piece_half, cap_style=2, join_style=2)  # flat caps
            if clip_tree is not None and piece_w > full_width:
                # A width taken from N50's river areas stays inside them (plus a
                # margin), whatever a confluence or a bend did to the measurement;
                # the modelled channel is always kept.
                # Our centreline need not run down the middle of N50's river area,
                # so reach the full width out on EACH side and let the area itself
                # decide where the banks are.
                wide = line.buffer(2.0 * piece_half, cap_style=2, join_style=2)
                hits = clip_tree.query(wide)
                local = (clip_parts[hits[0]] if len(hits) == 1 else
                         shapely.union_all(clip_parts[hits]) if len(hits) else None)
                base = line.buffer(half, cap_style=2, join_style=2)
                poly = base if local is None else wide.intersection(local).union(base)
            if poly.is_empty:
                continue
            weight_shapes.append((poly, int(seg.order), float(piece_w),
                                  float(getattr(seg, "depth_m", None) or 0.0)))

    # Burn larger rivers LAST so they win (rasterize is last-write per pixel).
    order_sort = np.asarray(sorted(
        range(len(weight_shapes)),
        key=lambda i: (weight_shapes[i][2], weight_shapes[i][1], i)), dtype=int)
    weight_arr = np.zeros(shape, dtype=np.uint8)
    width_arr = np.zeros(shape, dtype=np.float32)
    depth_arr = np.zeros(shape, dtype=np.float32)
    if len(order_sort):
        w_sorted = [(weight_shapes[i][0], weight_shapes[i][1]) for i in order_sort]
        width_sorted = [(weight_shapes[i][0], weight_shapes[i][2]) for i in order_sort]
        rasterize(w_sorted, out=weight_arr, transform=transform,
                  all_touched=all_touched_rivers, merge_alg=_replace())
        rasterize(width_sorted, out=width_arr, transform=transform,
                  all_touched=all_touched_rivers, merge_alg=_replace())
        if any(weight_shapes[i][3] > 0 for i in order_sort):
            depth_sorted = [(weight_shapes[i][0], weight_shapes[i][3]) for i in order_sort]
            rasterize(depth_sorted, out=depth_arr, transform=transform,
                      all_touched=all_touched_rivers, merge_alg=_replace())

    type_arr = np.where(weight_arr > 0, TYPE_RIVER, TYPE_LAND).astype(np.uint8)

    # ---- lakes ------------------------------------------------------------
    # Map each lake's national number (or a running counter) to a compact local
    # uint16 id so the sim can group a lake's samples without a flood-fill.
    lake_id_arr = np.zeros(shape, dtype=np.uint16)
    lake_table: dict = {}
    lake_shapes = []
    hole_shapes = []
    next_id = 1
    lopenr_to_local: dict = {}
    for lk in feats.lakes:
        key = lk.lopenr if lk.lopenr is not None else ("_anon", next_id)
        if key in lopenr_to_local:
            local = lopenr_to_local[key]
        else:
            local = next_id
            next_id += 1
            if local > MAX_LOCAL_LAKE_ID:
                # Extremely unlikely for any drawn region; stop assigning ids.
                break
            lopenr_to_local[key] = local
            lake_table[local] = {
                "lopenr": lk.lopenr, "navn": lk.navn, "area_m2": lk.area_m2,
                "hoyde_moh": lk.hoyde_moh, "regulated": bool(lk.regulated),
            }
        shell = lk.rings[0]
        holes = lk.rings[1:] if len(lk.rings) > 1 else None
        poly = Polygon(shell, None if fill_lake_holes else holes)
        if not poly.is_empty:
            lake_shapes.append((poly, int(local)))
        if fill_lake_holes and holes:
            for h in holes:
                hp = Polygon(h)
                if not hp.is_empty:
                    hole_shapes.append((hp, 1))

    if lake_shapes:
        rasterize(lake_shapes, out=lake_id_arr, transform=transform,
                  all_touched=False, merge_alg=_replace())

    # Islands: pixels inside a filled hole. Rasterised with the SAME centre-in-
    # polygon rule as the lakes, so island and lake tile the polygon exactly and no
    # third state can appear between them.
    island_arr = np.zeros(shape, dtype=np.uint8)
    if hole_shapes:
        rasterize(hole_shapes, out=island_arr, transform=transform,
                  all_touched=False, merge_alg=_replace())
    island_mask = (island_arr > 0) & (lake_id_arr > 0)

    # Keep the order grid as it stood BEFORE lakes claimed their pixels. Elvenett
    # runs lake-through-lines across every lake, and those pixels are about to be
    # zeroed; `rivernet` needs them to recover a through-line's order (and, more
    # importantly, the through-line is the inflow->outflow connection that makes
    # the river network continuous across a lake).
    weight_raw = weight_arr.copy()

    # lake > river priority: where a lake covers a sample, it's a lake, and the
    # river weight there is cleared (weight is read only when type==RIVER).
    lake_mask = lake_id_arr > 0
    type_arr[lake_mask] = TYPE_LAKE
    weight_arr[lake_mask] = 0
    width_arr[lake_mask] = 0.0

    return WaterGrid(type_arr, weight_arr, lake_id_arr, lake_table,
                     weight_raw=weight_raw, lake_island=island_mask,
                     width_m=width_arr,
                     depth_m=depth_arr if depth_arr.any() else None)


def rerasterize_rivers(plan: core.GridPlan, wg: WaterGrid, segments: list,
                       *, all_touched_rivers: bool = True, clip_water=None) -> None:
    """Replace only the river footprint with hydraulically sized segments — or, per
    vertex, with their visual width where `vertex_width_m` is set (`riverwidth`).

    Lake ids, snapped shore pixels, resolved levels and island cells stay exactly
    as they are.  The provisional order-width raster exists only to recover the
    hovedelv order overlay before discharge is known; this second pass is the
    final river mask used by the surface and carve.
    """
    feats = WaterFeatures(rivers=[RiverSeg(
        xy=s.xy, order=int(s.order), width_m=float(s.width_m),
        vertex_width_m=getattr(s, "vertex_width_m", None),
        depth_m=getattr(s, "depth_m", None)) for s in segments])
    river_only = rasterize_water(
        plan, feats, all_touched_rivers=all_touched_rivers,
        fill_lake_holes=False, clip_water=clip_water)
    lake = wg.lake_id > 0
    wg.weight_raw = river_only.weight_raw
    wg.type[~lake] = np.where(
        river_only.weight_raw[~lake] > 0, TYPE_RIVER, TYPE_LAND).astype(np.uint8)
    wg.weight[~lake] = river_only.weight_raw[~lake]
    wg.width_m = river_only.width_m
    wg.width_m[lake] = 0.0
    wg.depth_m = river_only.depth_m
    if wg.depth_m is not None:
        wg.depth_m[lake] = 0.0


def _replace():
    from rasterio.enums import MergeAlg
    return MergeAlg.replace


# --------------------------------------------------------------------------- #
# Water source description (for the .wsurf manifest; no .water tiles are written)
# --------------------------------------------------------------------------- #

def water_source_manifest(width_scale: float = 1.0) -> dict:
    """
    Metadata describing where the water masks came from and how rivers were
    buffered. The runtime no longer reads a `.water` tile — this just travels in
    the manifest beside the `.wsurf` (water_surface) section for provenance.
    """
    return {
        "attribution": WATER_ATTRIBUTION,
        "license": WATER_LICENSE,
        "sources": {
            "rivers": f"{RIVER_SERVICE} (layer {RIVER_LAYER_ALL} elvenett — the "
                      f"authoritative network, serialised as polylines)",
            "rivers_order_overlay": f"{RIVER_SERVICE} (layer {RIVER_LAYER_MAIN} "
                                    f"hovedelv — rasterised for the stream-order "
                                    f"upgrade only, not serialised)",
            "lakes": f"{LAKE_SERVICE} (layer {LAKE_LAYER} Innsjodatabase)",
        },
        "identity_fields": {
            "segment_primary": "strekn_lnr",
            "river": "elvid",
            "catchment": "vassdragsnr",
            "lake": "vatnlnr",
            "note": "objectid is Esri-internal and NOT persisted — it is not "
                    "stable across NVE service updates.",
        },
        "width_model": {
            "note": "centerline buffered to this FULL width (m) by stream order, "
                    "then scaled; drives pixel coverage only.",
            "scale": width_scale,
            "width_by_order_m": DEFAULT_WIDTH_BY_ORDER,
            "default_order_main": DEFAULT_ORDER_MAIN,
            "default_order_minor": DEFAULT_ORDER_MINOR,
        },
    }


# --------------------------------------------------------------------------- #
# Synthetic features for offline demo/tests (no network)                       #
# --------------------------------------------------------------------------- #

def synthetic_water_features(plan: core.GridPlan) -> WaterFeatures:
    """
    A deterministic river + lake placed in the plan's UTM extent, for demo mode
    and offline tests. A diagonal 'main' river crosses the region; a rectangular
    lake sits near the centre.
    """
    x0, y0, x1, y1 = plan.bbox_utm

    def P(fx, fy):
        return [x0 + fx * (x1 - x0), y0 + fy * (y1 - y0)]

    # Diagonal trunk river SW->NE. Split at the confluence, the way Elvenett splits
    # real segments, so the connectivity builder has an end-meets-start join to
    # find rather than a T-junction mid-polyline (which it correctly would not
    # link, and which would make this demo silently under-report connectivity).
    trunk_up = RiverSeg(
        xy=np.array([P(0.10, 0.10), P(0.25, 0.22), P(0.40, 0.35)], dtype=np.float64),
        order=5,
        strekn_lnr=100001, elvid="SYN-ELV-0000001", vassdragsnr="002.A1Z",
        feature_index=0,
    )
    trunk_dn = RiverSeg(
        xy=np.array([P(0.40, 0.35), P(0.55, 0.60), P(0.90, 0.90)], dtype=np.float64),
        order=5,
        strekn_lnr=100002, elvid="SYN-ELV-0000001", vassdragsnr="002.A1Z",
        feature_index=1,
    )
    # A tributary meeting the trunk exactly at that split, so the confluence has
    # two upstream segments feeding one downstream.
    trib = RiverSeg(
        xy=np.array([P(0.20, 0.55), P(0.30, 0.45), P(0.40, 0.35)], dtype=np.float64),
        order=3,
        strekn_lnr=100003, elvid="SYN-ELV-0000009", vassdragsnr="002.A1Z",
        feature_index=2,
    )

    # A lake rectangle, plus an inflow / through-line / outflow chain across it, so
    # junction detection and the lake-span logic are exercised offline.
    cx0, cy0 = x0 + 0.60 * (x1 - x0), y0 + 0.25 * (y1 - y0)
    cx1, cy1 = x0 + 0.80 * (x1 - x0), y0 + 0.45 * (y1 - y0)
    lake = LakePoly(
        rings=[np.array([[cx0, cy0], [cx1, cy0], [cx1, cy1], [cx0, cy1], [cx0, cy0]],
                        dtype=np.float64)],
        lopenr=999001, navn="Synthetic Lake", area_m2=(cx1 - cx0) * (cy1 - cy0),
        hoyde_moh=320.0,
    )
    inflow = RiverSeg(
        xy=np.array([P(0.95, 0.60), P(0.85, 0.45), P(0.72, 0.40)], dtype=np.float64),
        order=4, strekn_lnr=100004, elvid="SYN-ELV-0000003",
        vassdragsnr="002.A2Z", vatnlnr=999001, feature_index=3,
    )
    through = RiverSeg(
        xy=np.array([P(0.72, 0.40), P(0.68, 0.32)], dtype=np.float64),
        order=4, strekn_lnr=100005, elvid="SYN-ELV-0000003",
        vassdragsnr="002.A2Z", vatnlnr=999001, feature_index=4,
    )
    outflow = RiverSeg(
        xy=np.array([P(0.68, 0.32), P(0.55, 0.22), P(0.40, 0.12)], dtype=np.float64),
        order=4, strekn_lnr=100006, elvid="SYN-ELV-0000003",
        vassdragsnr="002.A2Z", vatnlnr=999001, feature_index=5,
    )

    # hovedelv overlay: the trunk geometry again at a higher order, and NOT added
    # to `rivers`. Exercises the "upgrade by raster, not by duplicate polyline"
    # path — rivernet must recover order 6 for the trunk by sampling the weight
    # grid, without a sixth polyline ever existing.
    main = RiverSeg(xy=np.vstack([trunk_up.xy, trunk_dn.xy[1:]]), order=6)

    return WaterFeatures(
        rivers=[trunk_up, trunk_dn, trib, inflow, through, outflow],
        main_rivers=[main],
        lakes=[lake],
    )

# --------------------------------------------------------------------------- #
# Serialise back to raw GeoJSON                                                #
# --------------------------------------------------------------------------- #

def features_to_geojson(feats: "WaterFeatures") -> tuple[list, list, list]:
    """
    Inverse of `features_from_geojson`: typed features -> the three raw GeoJSON
    feature lists (elvenett, hovedelv, lakes) a live fetch would have returned.

    This exists so `kvterrain.dataset` can store a SYNTHETIC water fetch in the
    same raw form as a real one. Demo datasets then travel the identical
    raw-GeoJSON -> `features_from_geojson` -> rasterise path as live ones, which
    is the whole point of an offline dry run — a demo that skipped the parse
    would not exercise the code most likely to break when NVE renames a field.

    Properties are written under the FIRST candidate spelling for each logical
    field, so `resolve_fields` matches them exactly. Area is emitted in m² under
    a key that does not end in `km2`, so the unit heuristic reads it correctly.
    """
    def _river_feature(seg: "RiverSeg", idx: int, identity: bool) -> dict:
        props = {RIVER_ORDER_FIELDS[0]: int(seg.order)}
        if identity:
            for key, cands in (("strekn_lnr", RIVER_STREKN_FIELDS),
                               ("elvid", RIVER_ELVID_FIELDS),
                               ("vassdragsnr", RIVER_VASSDRAG_FIELDS),
                               ("vatnlnr", RIVER_VATNLNR_FIELDS),
                               ("vnrnfelt", RIVER_CATCHMENT_FIELDS)):
                val = getattr(seg, key)
                if val is not None:
                    props[cands[0]] = val
        return {
            "type": "Feature",
            "properties": props,
            "geometry": {
                "type": "LineString",
                "coordinates": [[float(x), float(y)]
                                for x, y in np.asarray(seg.xy, dtype=np.float64)],
            },
        }

    rivers = [_river_feature(s, i, True) for i, s in enumerate(feats.rivers)]
    main = [_river_feature(s, i, False) for i, s in enumerate(feats.main_rivers)]

    lakes = []
    for lp in feats.lakes:
        props = {}
        if lp.lopenr is not None:
            props[LAKE_ID_FIELDS[0]] = int(lp.lopenr)
        if lp.navn is not None:
            props[LAKE_NAME_FIELDS[0]] = str(lp.navn)
        if lp.area_m2 is not None:
            props["areal"] = float(lp.area_m2)          # m², no km2 suffix
        if lp.hoyde_moh is not None:
            props[LAKE_HOYDE_FIELDS[0]] = float(lp.hoyde_moh)
        lakes.append({
            "type": "Feature",
            "properties": props,
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[float(x), float(y)]
                                 for x, y in np.asarray(r, dtype=np.float64)]
                                for r in lp.rings],
            },
        })
    return rivers, main, lakes
