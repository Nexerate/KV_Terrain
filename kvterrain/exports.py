"""
kvterrain.exports
=================

Read a finished export back: what is in it, what it looks like, and whether it
is intact.

Every other module in this package *writes* the export. This one is the only one
that opens it again from the outside, which is exactly why it is worth having —
it exercises the same steps a consumer has to implement (the atlas tile index,
the kvtiles_v1 offset index and lz4 decode — or the older dense_v1 offset
formula — the u16 unpacking, the `rivers.bin` layout) against the bytes
that were actually written, rather than against the arrays that were in memory
at the time. A preview drawn by this module is proof the offsets are right;
a preview drawn from `PackResult` is not.

The checks here are the ones `kvterrain.cli validate-atlas`, `validate-water`
and `validate-hierarchy` run. They live in this module now, returning reports, and the CLI
prints them — so the UI and the CLI cannot drift into checking different things.

Nothing here writes to an export. Reading is all it does.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import core, tilepack

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ROOT = os.path.join(PROJECT_ROOT, "exports")

MANIFEST_NAME = "manifest.json"

# The atlases, in the order a reader most wants them.
ATLAS_KINDS = ("height", "surface", "water_id", "labels", "flowdir")
_ATLAS_KEYS = {"height": "height_file", "surface": "surface_file",
               "water_id": "water_id_file", "labels": "labels_file",
               "flowdir": "flowdir_file"}
_DTYPE_BY_BYTES = {1: "u1", 2: "<u2", 4: "<u4"}


# --------------------------------------------------------------------------- #
# Discovery                                                                    #
# --------------------------------------------------------------------------- #

@dataclass
class Export:
    """A finished export directory. Nothing is read until asked."""
    root: str
    manifest: dict = field(repr=False)

    # -- header facts ------------------------------------------------------- #
    @property
    def name(self) -> str:
        return os.path.basename(self.root)

    @property
    def epsg(self) -> int:
        return int(str(self.manifest["crs"]).split(":")[1])

    @property
    def tile_cells(self) -> int:
        return int(self.manifest["tile_cells"])

    @property
    def tile_samples(self) -> int:
        return int(self.manifest["tile_samples"])

    @property
    def leaf_tiles(self) -> tuple[int, int]:
        lx, ly = self.manifest["leaf_tiles"]
        return int(lx), int(ly)

    @property
    def num_levels(self) -> int:
        return int(self.manifest["num_levels"])

    @property
    def height_range(self) -> tuple[float, float]:
        return (float(self.manifest["height_min_m"]),
                float(self.manifest["height_max_m"]))

    @property
    def has_water(self) -> bool:
        return bool(self.manifest.get("atlas", {}).get("surface_file"))

    @property
    def generated_utc(self) -> str:
        return self.manifest.get("generator", {}).get("generated_utc", "")

    @property
    def dataset_slug(self) -> Optional[str]:
        """Which fetch this was built from, when `process` wrote the provenance."""
        return (self.manifest.get("generator", {}).get("dataset") or {}).get("slug")

    def atlas_path(self, kind: str) -> Optional[str]:
        fn = self.manifest.get("atlas", {}).get(_ATLAS_KEYS[kind])
        if not fn:
            return None
        p = os.path.join(self.root, fn)
        return p if os.path.exists(p) else None

    def bytes_per_sample(self, kind: str) -> int:
        """From `atlas.bytes_per_sample`; 2 for exports written before it existed."""
        atlas = self.manifest.get("atlas", {})
        fn = atlas.get(_ATLAS_KEYS[kind])
        return int((atlas.get("bytes_per_sample") or {}).get(fn, 2))

    def atlas_levels(self, kind: str) -> int:
        """Number of levels physically present; flowdir is deliberately L0-only."""
        if kind == "flowdir":
            return int(self.manifest.get("flow_direction", {}).get("levels", 1))
        return self.num_levels

    def atlas_tile_raw_bytes(self, kind: str) -> int:
        return core.atlas_tile_bytes(self.tile_samples, self.bytes_per_sample(kind))

    def atlas_tile_count(self, kind: str) -> int:
        lx, ly = self.leaf_tiles
        return core.atlas_tile_count(lx, ly, self.atlas_levels(kind))

    def open_atlas(self, kind: str) -> "tilepack.AtlasReader":
        """A tile reader for either atlas layout (dense_v1 or kvtiles_v1),
        checked against the tile count and tile size this manifest implies."""
        path = self.atlas_path(kind)
        if path is None:
            raise FileNotFoundError(f"export has no {kind} atlas")
        return tilepack.AtlasReader(path, self.atlas_tile_raw_bytes(kind),
                                    self.bytes_per_sample(kind),
                                    self.atlas_tile_count(kind))

    def tile_index(self, kind: str, level: int, x: int, y: int) -> int:
        levels = self.atlas_levels(kind)
        if level < 0 or level >= levels:
            raise ValueError(f"{kind} atlas has {levels} level(s), not level {level}")
        lx, ly = self.leaf_tiles
        return core.atlas_tile_index(lx, ly, level, x, y)

    def read_tile(self, kind: str, level: int, x: int, y: int) -> np.ndarray:
        """One (tile_samples, tile_samples) tile, rows north to south."""
        with self.open_atlas(kind) as r:
            return r.read_tile(self.tile_index(kind, level, x, y))

    @property
    def has_hierarchy(self) -> bool:
        return bool(self.manifest.get("hierarchy"))

    def files(self) -> list:
        """(name, bytes) for everything in the export, largest first."""
        out = []
        for base, _, names in os.walk(self.root):
            for fn in names:
                fp = os.path.join(base, fn)
                try:
                    out.append((os.path.relpath(fp, self.root), os.path.getsize(fp)))
                except OSError:
                    pass
        return sorted(out, key=lambda t: -t[1])

    def bytes_total(self) -> int:
        return sum(b for _, b in self.files())

    def bbox_utm(self) -> tuple[float, float, float, float]:
        return tuple(float(v) for v in self.manifest["region_bbox_utm"])

    def outline_latlon(self) -> list:
        from pyproj import Transformer
        tr = Transformer.from_crs(f"EPSG:{self.epsg}", "EPSG:4326", always_xy=True)
        x0, y0, x1, y1 = self.bbox_utm()
        ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        return [(lat, lon) for lon, lat in (tr.transform(x, y) for x, y in ring)]

    def summary(self) -> dict:
        lx, ly = self.leaf_tiles
        x0, y0, x1, y1 = self.bbox_utm()
        hmin, hmax = self.height_range
        return {
            "name": self.name,
            "root": self.root,
            "generated_utc": self.generated_utc,
            "dataset": self.dataset_slug,
            "epsg": self.epsg,
            "spacing_m": float(self.manifest["leaf_spacing_m"]),
            "tile_cells": self.tile_cells,
            "leaf_tiles": (lx, ly),
            "num_levels": self.num_levels,
            "tiles_total": _total_tiles(lx, ly, self.num_levels),
            "height_min_m": hmin,
            "height_max_m": hmax,
            "width_m": x1 - x0,
            "height_m": y1 - y0,
            "area_km2": (x1 - x0) * (y1 - y0) / 1e6,
            "bytes_total": self.bytes_total(),
            "has_water": self.has_water,
            "lakes": self.manifest.get("water_surface", {}).get("lake_count", 0),
            "river_segments": (self.manifest.get("water_vector", {})
                               .get("rivers", {}).get("segments", 0)),
            "source": self.manifest.get("source", "?"),
        }

    # -- reading the atlases ------------------------------------------------ #
    def level_shape(self, level: int) -> tuple[int, int]:
        lx, ly = self.leaf_tiles
        tx, ty = core.tiles_at_level(lx, ly, level)
        tc = self.tile_cells
        return (ty * tc + 1, tx * tc + 1)

    def read_level_u16(self, kind: str, level: int) -> np.ndarray:
        """`read_level` for the 2-byte atlases, kept under its old name."""
        return self.read_level(kind, level)

    def read_level(self, kind: str, level: int) -> np.ndarray:
        """
        Reassemble a whole pyramid level from an atlas, tile by tile.

        This is the consumer's job done in reverse, and it is the point of the
        module: every tile is located by its index (`core.atlas_tile_index`) and
        the file's own layout (the kvtiles_v1 offset index, or the dense_v1 offset
        formula) and nothing else, so if the header and the file disagree the
        picture comes out wrong rather than quietly plausible.
        """
        lx, ly = self.leaf_tiles
        ts, tc = self.tile_samples, self.tile_cells
        tiles_x, tiles_y = core.tiles_at_level(lx, ly, level)
        SY, SX = self.level_shape(level)
        dtype = _DTYPE_BY_BYTES[self.bytes_per_sample(kind)]
        out = np.zeros((SY, SX), dtype=dtype)

        with self.open_atlas(kind) as r:
            for ty in range(tiles_y):
                for tx in range(tiles_x):
                    tile = r.read_tile(self.tile_index(kind, level, tx, ty))
                    r0, c0, _ = core.north_up_tile_slice(SY, tc, tx, ty)
                    out[r0:r0 + ts, c0:c0 + ts] = tile
        return out

    def preview_level(self, max_px: int = 1100) -> int:
        """The finest level whose assembled sample grid still fits in `max_px`."""
        for lvl in range(self.num_levels):
            SY, SX = self.level_shape(lvl)
            if max(SY, SX) <= max_px:
                return lvl
        return self.num_levels - 1

    def read_heights(self, level: int) -> np.ndarray:
        """Metres above sea level, unpacked from the R16 atlas."""
        hmin, hmax = self.height_range
        packed = self.read_level_u16("height", level)
        return (hmin + (packed.astype(np.float32) / 65535.0) * (hmax - hmin))

    def read_surface(self, level: int) -> np.ndarray:
        """Water-surface m.o.h., NaN off water."""
        from . import watersurface
        hmin, hmax = self.height_range
        return watersurface.unpack_surface_u16(
            self.read_level_u16("surface", level), hmin, hmax)

    def read_area_beds(self) -> tuple[np.ndarray, np.ndarray]:
        """Leaf arrays of how far an area river's bed lies below the height atlas
        (NaN outside the area rivers) and the seg_id that owns each sample."""
        from . import areabeds
        info = self.manifest.get("water_vector", {}).get("river_area_beds")
        if not info:
            raise KeyError("no water_vector.river_area_beds in the manifest")
        return areabeds.read_area_beds(os.path.join(self.root, info["file"]),
                                       *self.level_shape(0))

    def read_water_id(self, level: int) -> tuple[np.ndarray, np.ndarray]:
        """(class, lake_id). class: 0 dry, 1 lake, 2 river, 3 ocean."""
        from . import waterid
        return waterid.decode_water_id(self.read_level_u16("water_id", level))


def _total_tiles(lx: int, ly: int, levels: int) -> int:
    n = 0
    for lvl in range(levels):
        tx, ty = core.tiles_at_level(lx, ly, lvl)
        n += tx * ty
    return n


def load(root: str) -> Export:
    with open(os.path.join(root, MANIFEST_NAME)) as f:
        man = json.load(f)
    if not str(man.get("format", "")).startswith("kvterrain"):
        raise ValueError(f"{root} is not a kvterrain export "
                         f"(format={man.get('format')!r})")
    return Export(root=os.path.abspath(root), manifest=man)


def list_exports(root: Optional[str] = None) -> list:
    """Every readable export under `root`, newest first. Also matches an export
    written directly INTO `root` rather than into a subdirectory of it."""
    root = root or DEFAULT_ROOT
    if not os.path.isdir(root):
        return []
    found = []
    if os.path.isfile(os.path.join(root, MANIFEST_NAME)):
        try:
            found.append(load(root))
        except Exception:      # noqa: BLE001
            pass
    for entry in sorted(os.listdir(root)):
        d = os.path.join(root, entry)
        if os.path.isfile(os.path.join(d, MANIFEST_NAME)):
            try:
                found.append(load(d))
            except Exception:      # noqa: BLE001 — one bad export must not hide the rest
                continue
    found.sort(key=lambda e: e.generated_utc, reverse=True)
    return found


# --------------------------------------------------------------------------- #
# Checks                                                                       #
#                                                                              #
# These return reports instead of printing, so the CLI and the UI run the same  #
# code and cannot end up checking different things.                            #
# --------------------------------------------------------------------------- #

def check_atlas(exp: Export, *, samples_per_level: int = 8) -> dict:
    """
    Verify each atlas against the manifest header.

    dense_v1: exact file size, and that a sample of computed tile offsets each
    yield a full tileBytes block inside the file. A size mismatch means the tile
    grid was not dense, which would silently misalign every tile past the gap for
    a reader using pure arithmetic.

    kvtiles_v1: the header agrees with the manifest (tile count, raw tile bytes,
    bytes per sample), the offset index is monotonic and ends at the file length,
    and a sample of tiles per level decodes to a full raw tile.
    """
    lx, ly = exp.leaf_tiles
    ts = exp.tile_samples
    tile_bytes = core.atlas_tile_bytes(ts)
    expect = core.atlas_total_bytes(lx, ly, exp.num_levels, ts)

    rng = np.random.default_rng(0)
    # `expected_bytes` / `tile_bytes` describe the RAW 2-byte atlases; each entry
    # carries its own, since labels.atlas is 4 bytes per sample.
    report = {"expected_bytes": expect, "tile_bytes": tile_bytes,
              "atlases": [], "ok": True}

    for kind in ATLAS_KINDS:
        path = exp.atlas_path(kind)
        if path is None:
            if kind == "height":
                report["atlases"].append(
                    {"kind": kind, "ok": False, "error": "missing height atlas"})
                report["ok"] = False
            continue

        entry = {"kind": kind, "file": os.path.basename(path)}
        bps = exp.bytes_per_sample(kind)
        a_tile_bytes = core.atlas_tile_bytes(ts, bps)
        levels = exp.atlas_levels(kind)
        a_expect = core.atlas_total_bytes(lx, ly, levels, ts, bps)
        actual = os.path.getsize(path)
        entry["bytes"] = actual
        entry["bytes_per_sample"] = bps
        entry["raw_bytes"] = a_expect
        entry["offsets_checked"] = 0
        entry["short_reads"] = []
        kvtiles = tilepack.is_kvtiles(path)
        entry["format"] = tilepack.FORMAT if kvtiles else tilepack.DENSE_FORMAT

        if kvtiles:
            try:
                reader = exp.open_atlas(kind)
            except Exception as e:      # noqa: BLE001
                entry["error"] = str(e)
                entry["size_ok"] = False
            else:
                entry["size_ok"] = True
                entry["filter"] = tilepack.FILTER_NAMES[reader.filter]
                with reader:
                    for lvl in range(levels):
                        tx, ty = core.tiles_at_level(lx, ly, lvl)
                        coords = [(x, y) for y in range(ty) for x in range(tx)]
                        pick = rng.choice(len(coords),
                                          size=min(samples_per_level, len(coords)),
                                          replace=False)
                        for idx in pick:
                            x, y = coords[int(idx)]
                            i = core.atlas_tile_index(lx, ly, lvl, x, y)
                            try:
                                ok = len(reader.read_tile_bytes(i)) == a_tile_bytes
                            except Exception:      # noqa: BLE001
                                ok = False
                            if not ok:
                                entry["short_reads"].append(
                                    {"level": lvl, "x": x, "y": y, "tile": i})
                            entry["offsets_checked"] += 1
        else:
            entry["expected_bytes"] = a_expect
            entry["size_ok"] = (actual == a_expect)
            if entry["size_ok"]:
                with open(path, "rb") as fh:
                    for lvl in range(levels):
                        tx, ty = core.tiles_at_level(lx, ly, lvl)
                        coords = [(x, y) for y in range(ty) for x in range(tx)]
                        pick = rng.choice(len(coords),
                                          size=min(samples_per_level, len(coords)),
                                          replace=False)
                        for idx in pick:
                            x, y = coords[int(idx)]
                            off = core.atlas_tile_offset(lx, ly, levels, ts,
                                                         lvl, x, y, bps)
                            fh.seek(off)
                            if len(fh.read(a_tile_bytes)) != a_tile_bytes:
                                entry["short_reads"].append(
                                    {"level": lvl, "x": x, "y": y, "offset": off})
                            entry["offsets_checked"] += 1

        entry["ok"] = entry["size_ok"] and not entry["short_reads"]
        report["ok"] &= entry["ok"]
        report["atlases"].append(entry)

    return report


def check_water(exp: Export) -> dict:
    """
    Re-read the exported water products and check them against the manifest:
    `rivers.bin` parses cleanly and its counts match, every segment link resolves,
    every junction names a lake that exists, the water_id atlas is dense, and
    the lake-island sidecar is structurally valid.

    The advisory checks (descent, flow direction) are replayed from the stored
    report rather than recomputed — the tool never corrects them, so the numbers
    only need surfacing.
    """
    from . import rivernet

    wv = exp.manifest.get("water_vector")
    if not wv:
        return {"ok": True, "skipped": "no water_vector block — built without water"}

    report = {"ok": True, "errors": [], "notes": [], "rivers": {}, "lakes": {},
              "junctions": {}, "validation": wv.get("validation", {})}

    # ---- rivers.bin -------------------------------------------------------- #
    path = os.path.join(exp.root, wv["rivers"]["file"])
    seen_ids, downstream_refs = set(), []
    discharge_by_id, width_by_id, node_by_id, downstream_by_id = {}, {}, {}, {}
    total_v = 0
    try:
        with open(path, "rb") as fh:
            hdr = fh.read(48)
            (magic, version, epsg, ox, oy, stride, nseg, nvert, _res) = struct.unpack(
                "<8sIIddfIII", hdr)
            if magic != rivernet.BIN_MAGIC:
                raise ValueError(f"bad magic {magic!r}")
            report["rivers"] = {"file": wv["rivers"]["file"], "version": version,
                                "epsg": epsg, "stride_m": stride,
                                "segments": nseg, "vertices": nvert}
            if version != 2:
                raise ValueError(f"unsupported rivers.bin version {version}; expected 2")
            # Per-segment record, in write_rivers_bin's exact order. Walking it
            # in full (rather than seeking past it) IS the check: a wrong field
            # width desynchronises the stream and the walk runs off the end,
            # which is precisely the corruption a length-only check would miss.
            for _ in range(nseg):
                (sid, strekn, vatn, order, down, discharge, width,
                 node_id) = struct.unpack("<IqqHiffI", fh.read(38))
                if not np.isfinite(discharge) or discharge < 0:
                    report["errors"].append(
                        f"segment {sid} has invalid discharge {discharge}")
                if not np.isfinite(width) or width <= 0:
                    report["errors"].append(
                        f"segment {sid} has invalid width {width}")
                node_count = exp.manifest.get("hierarchy", {}).get("node_count")
                if (node_count is not None and node_id != 0xFFFFFFFF and
                        node_id >= int(node_count)):
                    report["errors"].append(
                        f"segment {sid} names hierarchy node {node_id}, but only "
                        f"{node_count} nodes exist")
                discharge_by_id[sid] = float(discharge)
                width_by_id[sid] = float(width)
                node_by_id[sid] = int(node_id)
                downstream_by_id[sid] = int(down)
                (nup,) = struct.unpack("<H", fh.read(2))
                fh.read(4 * nup)                       # upstream ids, u32 each
                for _field in range(2):                # elvid, vassdragsnr
                    (slen,) = struct.unpack("<B", fh.read(1))
                    fh.read(slen)
                (nspans,) = struct.unpack("<H", fh.read(2))
                fh.read(nspans * 10)                   # lake spans: u32,u32,u16
                fh.read(16)                            # blake2b-128 geometry hash
                (nv,) = struct.unpack("<I", fh.read(4))
                fh.read(nv * 16)                       # 4 x f32 per vertex
                seen_ids.add(sid)
                total_v += nv
                if down >= 0:
                    downstream_refs.append(down)
            trailing = fh.read()
            if trailing:
                report["errors"].append(
                    f"rivers.bin has {len(trailing)} bytes after the last segment")
        report["rivers"]["vertices_walked"] = total_v
        if total_v != nvert:
            report["errors"].append(
                f"rivers.bin header says {nvert} vertices, walked {total_v}")
        if nseg != wv["rivers"]["segments"]:
            report["errors"].append(
                f"rivers.bin has {nseg} segments, manifest says "
                f"{wv['rivers']['segments']}")
        dangling = [d for d in downstream_refs if d not in seen_ids]
        report["rivers"]["dangling_downstream"] = len(dangling)
        if dangling:
            report["errors"].append(
                f"{len(dangling)} downstream links point at no segment")
        hydro = wv["rivers"].get("discharge", {})
        model = wv["rivers"].get("width_model", {})
        if hydro and model:
            q = np.asarray([discharge_by_id[i] for i in sorted(discharge_by_id)],
                           dtype=np.float32)
            got_width = np.asarray(
                [width_by_id[i] for i in sorted(width_by_id)], dtype=np.float32)
            expected_width = np.asarray(rivernet.width_from_discharge(
                q, coefficient=float(model["a"]), exponent=float(model["b"]),
                min_width_m=float(model["min_m"]),
                max_width_m=float(model["max_m"]),
                scale=float(model.get("scale", 1.0))), dtype=np.float32)
            width_exact = got_width.view("<u4") == expected_width.view("<u4")
            decreases = sum(
                1 for sid, down in downstream_by_id.items()
                if down >= 0 and discharge_by_id[down] + 1e-6 < discharge_by_id[sid])
            missing_nodes = sum(v == 0xFFFFFFFF for v in node_by_id.values())
            report["river_hydrology"] = {
                "segments": len(discharge_by_id),
                "width_exact": int(width_exact.sum()),
                "width_mismatched": int((~width_exact).sum()),
                "discharge_decreases_downstream": int(decreases),
                "segments_without_hierarchy_node": int(missing_nodes),
            }
            if not width_exact.all():
                report["errors"].append(
                    f"{int((~width_exact).sum())} river widths do not reproduce "
                    "from discharge and the manifest width function")
            if decreases:
                report["errors"].append(
                    f"{decreases} river links lose discharge downstream")
            if exp.manifest.get("hierarchy") and missing_nodes:
                report["errors"].append(
                    f"{missing_nodes} river segments have no hierarchy node")
    except Exception as e:      # noqa: BLE001 — reported, not raised
        report["errors"].append(f"rivers.bin: {e}")

    # ---- lakes.json / junctions.json --------------------------------------- #
    try:
        from . import water as kvwater
        with open(os.path.join(exp.root, wv["lakes"]["file"])) as f:
            lakes = json.load(f)
        rows = lakes.get("lakes", lakes)
        lake_ids = {int(l["lake_id"]) for l in rows if "lake_id" in l}
        # The runtime pin reads `authored_level_m`, which carries an ESTIMATED
        # level too — so this must not test `hoyde_moh`, or every estimated lake
        # would read as unpinnable.
        no_level = [l["lake_id"] for l in rows if l.get("authored_level_m") is None]
        est = [l for l in rows
               if l.get("level_source") == kvwater.LEVEL_SOURCE_ESTIMATED]
        report["lakes"] = {"count": len(rows), "with_ids": len(lake_ids),
                           "estimated_level": len(est),
                           "corrected_level": sum(
                               1 for l in rows if l.get("level_source")
                               == kvwater.LEVEL_SOURCE_CORRECTED),
                           "raised_level": sum(
                               1 for l in rows if l.get("level_source")
                               == kvwater.LEVEL_SOURCE_RAISED),
                           "twin_level": sum(
                               1 for l in rows if l.get("level_source")
                               == kvwater.LEVEL_SOURCE_TWIN),
                           "without_level": len(no_level)}
        if no_level:
            # Not an error: an unlevelled lake is left uncarved on purpose, so it
            # stays flat ground rather than becoming an empty bowl. It just cannot
            # be pinned AuthoredWins, which is worth knowing before you ship it.
            report.setdefault("notes", []).append(
                f"{len(no_level)} lakes have no level from either source. They "
                f"cannot be pinned AuthoredWins, and are left uncarved (flat "
                f"ground, not an empty bowl). Re-run with lake level estimation "
                f"on to fill them in.")
    except Exception as e:      # noqa: BLE001
        report["errors"].append(f"lakes.json: {e}")
        lake_ids = set()

    try:
        with open(os.path.join(exp.root, wv["junctions"]["file"])) as f:
            junc = json.load(f)
        rows = junc.get("junctions", junc)
        missing = [j for j in rows
                   if "lake_id" in j and int(j["lake_id"]) not in lake_ids]
        report["junctions"] = {"count": len(rows), "naming_unknown_lake": len(missing)}
        if missing:
            report["errors"].append(
                f"{len(missing)} junctions name a lake that is not in lakes.json")
    except Exception as e:      # noqa: BLE001
        report["errors"].append(f"junctions.json: {e}")

    # ---- water_id atlas ----------------------------------------------------- #
    wid_path = exp.atlas_path("water_id")
    if wid_path and not tilepack.is_kvtiles(wid_path):
        lx, ly = exp.leaf_tiles
        expect = core.atlas_total_bytes(lx, ly, exp.num_levels, exp.tile_samples)
        actual = os.path.getsize(wid_path)
        report["water_id"] = {"bytes": actual, "expected_bytes": expect,
                              "format": tilepack.DENSE_FORMAT, "ok": actual == expect}
        if actual != expect:
            report["errors"].append(
                f"water_id atlas is {actual} bytes, expected {expect}")
    elif wid_path:
        actual = os.path.getsize(wid_path)
        try:
            exp.open_atlas("water_id").close()
        except Exception as e:      # noqa: BLE001
            report["water_id"] = {"bytes": actual, "format": tilepack.FORMAT,
                                  "ok": False}
            report["errors"].append(f"water_id atlas: {e}")
        else:
            report["water_id"] = {"bytes": actual, "format": tilepack.FORMAT,
                                  "tiles": exp.atlas_tile_count("water_id"),
                                  "ok": True}
    elif exp.manifest.get("water_id"):
        report["errors"].append("manifest names a water_id atlas that is not there")

    # ---- lake_islands.bin ------------------------------------------------- #
    island_info = exp.manifest.get("water_id", {}).get("lake_islands")
    if island_info:
        try:
            from . import waterid
            island_path = os.path.join(exp.root, island_info["file"])
            indices = waterid.read_lake_islands(island_path)
            SY, SX = exp.level_shape(0)
            if island_info.get("count") != int(indices.size):
                raise ValueError(
                    f"manifest count {island_info.get('count')} != file count "
                    f"{indices.size}")
            if island_info.get("bytes") != os.path.getsize(island_path):
                raise ValueError(
                    f"manifest bytes {island_info.get('bytes')} != file bytes "
                    f"{os.path.getsize(island_path)}")
            if island_info.get("samples_x") != SX or island_info.get("samples_y") != SY:
                raise ValueError(
                    "manifest lake-island dimensions do not match level 0")
            if indices.size and int(indices[-1]) >= SX * SY:
                raise ValueError("lake-island cell index lies outside level 0")
            report["lake_islands"] = {
                "file": island_info["file"], "count": int(indices.size),
                "bytes": os.path.getsize(island_path), "ok": True}
        except Exception as e:      # noqa: BLE001
            report["lake_islands"] = {"ok": False, "error": str(e)}
            report["errors"].append(f"lake islands: {e}")
    elif exp.manifest.get("water_id"):
        report["errors"].append("water_id manifest has no lake_islands sidecar")

    # ---- lake_cells.bin / lake_samples.bin (optional post-processing) ------ #
    from . import lakeindex
    for key, reader in (("lake_cells", lakeindex.read_lake_cells),
                        ("lake_samples", lakeindex.read_lake_samples)):
        info = exp.manifest.get("water_id", {}).get(key)
        if not info:
            continue
        try:
            path = os.path.join(exp.root, info["file"])
            if info.get("bytes") != os.path.getsize(path):
                raise ValueError(f"manifest bytes {info.get('bytes')} != file bytes "
                                 f"{os.path.getsize(path)}")
            got = reader(path)
            n = len(got) if key == "lake_cells" else int(got.size)
            want = info.get("lake_count" if key == "lake_cells" else "record_count")
            if n != want:
                raise ValueError(f"manifest count {want} != file count {n}")
            report[key] = {"file": info["file"], "count": n,
                           "bytes": info["bytes"], "ok": True}
        except Exception as e:      # noqa: BLE001
            report[key] = {"ok": False, "error": str(e)}
            report["errors"].append(f"{key}: {e}")

    report["ok"] = not report["errors"]
    return report


def check_hierarchy(exp: Export) -> dict:
    """
    Re-read `hierarchy.bin` and `labels.atlas` and check them against the manifest
    and against `heights.atlas` itself:

      * the header agrees with the manifest and the file has no stray bytes;
      * the tree is a tree: parents resolve, a parent id is greater than its
        child's except under the root, spills never fall below floors, a child
        spills no higher than its parent and floors no lower;
      * the stored codes are the atlas's codes: floor_code at floor_cell, and
        spill_code = max over spill_cell and outlet_cell;
      * each saddle sits where it says: spill_cell drains into the node's own
        subtree, outlet_cell into overflow_to's;
      * every outflow head is reproduced exactly from surface.atlas and
        water_id.atlas;
      * every hypsometry record is rebuilt exactly from level-0 packed heights,
        level-0 labels, and immediate child curves;
      * every level-0 label is 0 or a leaf, and the per-node sample counts match;
      * every coarse label level is recomputed from the level below and the
        heights at that level, and must match exactly.

    Reads a whole level 0 of heights and labels, so it takes a few seconds and a
    few hundred MB on a large export.
    """
    from . import flowdir as F
    from . import hierarchy as H
    from . import waterid as WID

    hb = exp.manifest.get("hierarchy")
    if not hb:
        return {"ok": True, "skipped": "no hierarchy block — built without one"}
    report = {"ok": True, "errors": [], "notes": [], "stats": {}}
    errors = report["errors"]

    def fail(msg):
        errors.append(msg)

    path = os.path.join(exp.root, hb["file"])
    try:
        header, nodes = H.read_hierarchy_bin(path)
    except Exception as e:      # noqa: BLE001
        fail(f"{hb['file']}: {e}")
        report["ok"] = False
        return report
    report["header"] = header
    SY, SX = exp.level_shape(0)
    for key, want in (("node_count", hb["node_count"]), ("leaf_count", hb["leaf_count"]),
                      ("record_bytes", hb["record_bytes"]), ("samples_x", SX),
                      ("samples_y", SY), ("connectivity", hb["connectivity"]),
                      ("trailing_bytes", 0)):
        if header[key] != want:
            fail(f"header {key} = {header[key]}, expected {want}")

    n = int(header["node_count"])
    P = int(header["leaf_count"])
    ids = np.arange(n, dtype=np.int64)
    parent = nodes["parent"].astype(np.int64)
    flags = nodes["flags"]
    if n == 0 or parent[H.ROOT] != H.NONE:
        fail("node 0 is not a root")
    nonroot = ids != H.ROOT
    bad = nonroot & ((parent == H.NONE) | (parent >= n))
    if bad.any():
        fail(f"{int(bad.sum())} nodes have an unresolvable parent")
    else:
        p = parent[nonroot]
        v = ids[nonroot]
        if ((p != H.ROOT) & (p <= v)).any():
            fail("a parent id is not greater than its child's")
        has = (flags & H.FLAG_HAS_SPILL) != 0
        if not has[nonroot].all():
            fail("a non-root node has no spill")
        if (nodes["spill_code"][nonroot] < nodes["floor_code"][nonroot]).any():
            fail("a node spills below its own floor")
        inner = p != H.ROOT
        if (nodes["spill_code"][v[inner]] > nodes["spill_code"][p[inner]]).any():
            fail("a child spills higher than its parent")
        if (nodes["floor_code"][p[inner]] > nodes["floor_code"][v[inner]]).any():
            fail("a parent's floor is above its child's")
        head = nodes["outflow_head_m"]
        if not (np.isfinite(head) & (head >= 0)).all():
            fail("an outflow_head_m is negative or not finite")
        leaf_flag = (flags & H.FLAG_LEAF) != 0
        if not np.array_equal(leaf_flag, (ids >= 1) & (ids <= P)):
            fail("leaf flags do not match ids 1..leaf_count")
        ov = nodes["overflow_to"].astype(np.int64)
        if (ov[nonroot] >= n).any():
            fail("an overflow_to id does not resolve")
    if errors:
        report["ok"] = False
        return report

    codes = exp.read_level("height", 0).ravel()
    cells = (nodes["floor_cell"].astype(np.int64))
    if (cells >= codes.size).any() or (codes[cells] != nodes["floor_code"]).any():
        fail("floor_code does not match heights.atlas at floor_cell")
    sc = nodes["spill_cell"][nonroot].astype(np.int64)
    oc = nodes["outlet_cell"][nonroot].astype(np.int64)
    if (sc >= codes.size).any() or (oc >= codes.size).any():
        fail("a spill or outlet cell is off the lattice")
    elif (np.maximum(codes[sc], codes[oc]) != nodes["spill_code"][nonroot]).any():
        fail("spill_code is not max(code at spill_cell, code at outlet_cell)")

    labels = exp.read_level("labels", 0)
    lflat = labels.ravel()
    if int(lflat.max()) > P:
        fail("a level-0 label is not a leaf id")
    counts = np.bincount(lflat, minlength=n)
    if not np.array_equal(counts[:n].astype(np.uint32), nodes["cell_count"]):
        fail("cell_count does not match the level-0 label histogram")
    sub = nodes["cell_count"].astype(np.int64)
    for v in range(1, n):
        sub[parent[v]] += sub[v]
    if not np.array_equal(sub.astype(np.uint32), nodes["subtree_cells"]):
        fail("subtree_cells is not the sum over each subtree")

    if not errors:
        tin, tout = H.subtree_intervals(nodes)
        v = ids[nonroot]
        ls = lflat[sc].astype(np.int64)
        if ((tin[ls] < tin[v]) | (tin[ls] >= tout[v])).any():
            fail("a spill_cell does not drain into its own node's subtree")
        ov = nodes["overflow_to"][nonroot].astype(np.int64)
        lo = lflat[oc].astype(np.int64)
        if ((tin[lo] < tin[ov]) | (tin[lo] >= tout[ov])).any():
            fail("an outlet_cell does not drain into overflow_to's subtree")

    if exp.atlas_path("surface") and exp.atlas_path("water_id"):
        surface = exp.read_surface(0).ravel()
        water_id = exp.read_level("water_id", 0).ravel()
        expected_head = np.zeros(n, dtype=np.float64)
        spill_m = nodes["spill_m"].astype(np.float64)
        has = (flags & H.FLAG_HAS_SPILL) != 0
        for key in ("spill_cell", "outlet_cell"):
            cell = nodes[key].astype(np.int64)
            ok = has & (cell != H.NONE)
            c = cell[ok]
            level = np.where(
                water_id[c] == WID.CODE_RIVER, surface[c], np.nan).astype(np.float64)
            candidate = np.where(np.isfinite(level), level - spill_m[ok], 0.0)
            expected_head[ok] = np.maximum(expected_head[ok], candidate)
        expected_head = np.maximum(expected_head, 0.0).astype(np.float32)
        probe = nodes.copy()
        probe["outflow_head_m"] = expected_head
        own = None
        lakes_file = (exp.manifest.get("water_vector", {}).get("lakes", {})
                      .get("file"))
        if lakes_file and os.path.exists(os.path.join(exp.root, lakes_file)):
            with open(os.path.join(exp.root, lakes_file)) as f:
                rows = json.load(f)
            rows = rows.get("lakes", rows)
            levels = {int(r["lake_id"]): r.get("authored_level_m") for r in rows
                      if "lake_id" in r}
            lake_of = np.where(water_id >= WID.LAKE_ID_BASE,
                               water_id.astype(np.int64) - WID.LAKE_ID_BASE, 0)
            own = H.lake_sample_levels(nodes, lflat, lake_of, levels)
        expected_head, _capped = H.capped_heads(probe, own)
        actual_head = nodes["outflow_head_m"]
        exact = actual_head.view("<u4") == expected_head.view("<u4")
        mismatch = ~exact
        quantum_m = ((exp.height_range[1] - exp.height_range[0]) / 65534.0)
        within = mismatch & (np.abs(
            actual_head.astype(np.float64) - expected_head.astype(np.float64))
                             <= quantum_m)
        report["outflow_heads"] = {
            "nodes": n,
            "exact": int(exact.sum()),
            "within_one_surface_code": int(within.sum()),
            "mismatched": int(mismatch.sum()),
            "surface_code_step_m": float(quantum_m),
        }
        if mismatch.any():
            fail(f"{int(mismatch.sum())} outflow heads do not reproduce exactly "
                 "from the packed surface atlas")
        del surface, water_id, expected_head

    hypso_block = hb.get("hypsometry")
    if hypso_block:
        hypso_path = os.path.join(exp.root, hypso_block["file"])
        try:
            hypso_header, actual_hypso = H.read_hypsometry_bin(hypso_path)
        except Exception as e:      # noqa: BLE001
            fail(f"{hypso_block['file']}: {e}")
        else:
            for key, want in (
                    ("node_count", n),
                    ("record_bytes", hypso_block["record_bytes"]),
                    ("samples_per_node", H.HYPSOMETRY_SAMPLES),
                    ("below_spill_samples", H.HYPSOMETRY_BELOW_SPILL_SAMPLES)):
                if hypso_header[key] != want:
                    fail(f"hypsometry header {key} = {hypso_header[key]}, "
                         f"expected {want}")
            packed_hierarchy = H.Hierarchy(
                nodes=nodes, labels=labels, leaf_count=P,
                samples_x=SX, samples_y=SY,
                height_min=exp.height_range[0], height_max=exp.height_range[1],
                seconds={})
            expected_hypso = H.build_hypsometry(
                packed_hierarchy, codes.reshape(SY, SX),
                spacing_m=float(exp.manifest["leaf_spacing_m"]))
            exact = ((actual_hypso["max_code"] == expected_hypso["max_code"])
                     & (actual_hypso["flags"] == expected_hypso["flags"])
                     & np.all(actual_hypso["area_m2"].view("<u4") ==
                              expected_hypso["area_m2"].view("<u4"), axis=1))
            report["hypsometry"] = {
                "nodes": n,
                "exact": int(exact.sum()),
                "mismatched": int((~exact).sum()),
                "samples_per_node": H.HYPSOMETRY_SAMPLES,
            }
            if not exact.all():
                fail(f"{int((~exact).sum())} hypsometry records do not reproduce "
                     "exactly from the packed heights, labels and child curves")
            del expected_hypso, actual_hypso
    else:
        report["notes"].append("no hierarchy hypsometry block")

    flow_block = exp.manifest.get("flow_direction")
    catch_block = hb.get("catchments")
    if flow_block:
        try:
            actual_flow = exp.read_level("flowdir", 0)
            expected_flow = F.build_flow_directions(codes.reshape(SY, SX))
        except Exception as e:      # noqa: BLE001
            fail(f"flowdir.atlas: {e}")
        else:
            exact_flow = actual_flow == expected_flow
            report["flow_direction"] = {
                "samples": int(actual_flow.size),
                "exact": int(exact_flow.sum()),
                "mismatched": int((~exact_flow).sum()),
            }
            if not exact_flow.all():
                fail(f"{int((~exact_flow).sum())} flow directions do not reproduce "
                     "from the packed heights")

            if catch_block:
                catch_path = os.path.join(exp.root, catch_block["file"])
                try:
                    catch_header, actual_catch = F.read_catchments_bin(catch_path)
                    expected_catch, accumulation = F.node_catchment_areas(
                        actual_flow, labels, nodes,
                        spacing_m=float(exp.manifest["leaf_spacing_m"]))
                except Exception as e:      # noqa: BLE001
                    fail(f"{catch_block['file']}: {e}")
                else:
                    for key, want in (("node_count", n), ("record_bytes", 8)):
                        if catch_header[key] != want:
                            fail(f"catchments header {key} = {catch_header[key]}, "
                                 f"expected {want}")
                    if actual_catch.shape != expected_catch.shape:
                        fail(f"catchments payload has {actual_catch.size} records, "
                             f"expected {expected_catch.size}")
                        exact_catch = np.zeros(n, dtype=bool)
                    else:
                        exact_catch = (actual_catch.view("<u8") ==
                                       expected_catch.view("<u8"))
                    report["catchments"] = {
                        "nodes": n,
                        "exact": int(exact_catch.sum()),
                        "mismatched": int((~exact_catch).sum()),
                        "root_area_m2": float(actual_catch[0]),
                        "accumulation": accumulation,
                    }
                    if not exact_catch.all():
                        fail(f"{int((~exact_catch).sum())} catchment records do not "
                             "reproduce exactly from flowdir.atlas")
                    del actual_catch, expected_catch
            else:
                fail("flow_direction exists without hierarchy.catchments")
            del actual_flow, expected_flow
    elif catch_block:
        fail("hierarchy.catchments exists without flow_direction")
    else:
        report["notes"].append("no flow-direction or catchment products")
    del codes, lflat

    prev_labels = labels
    for lvl in range(1, exp.num_levels):
        heights_prev = exp.read_level("height", lvl - 1)
        want = H.build_label_pyramid(prev_labels, [heights_prev, None])[1]
        got = exp.read_level("labels", lvl)
        if not np.array_equal(want, got):
            fail(f"labels level {lvl} does not follow from level {lvl - 1} "
                 f"(lowest child in the 3x3 gather)")
            break
        prev_labels = got

    fl = nodes["flags"]
    report["stats"] = {
        "nodes": n, "leaves": P,
        "minor": int(((fl & H.FLAG_MINOR) != 0).sum()),
        "with_lake": int(((fl & H.FLAG_AUTHORED_LAKE) != 0).sum()),
        "spilling_off_map": int(((fl & H.FLAG_SPILLS_OFF_MAP) != 0).sum()),
    }
    audit = exp.manifest.get("water_audit")
    if audit:
        report["audit_summary"] = audit.get("summary")
    report["ok"] = not errors
    return report


def check_against_point_api(exp: Export, *, n: int = 12, session=None,
                            seed: int = 0, progress=None) -> dict:
    """
    Spot-check packed leaf heights against Kartverket's open point API.

    The only check here that needs the network, and the only one that can catch a
    georeferencing error: everything else verifies the export is self-consistent,
    while this asks whether the height at a world coordinate is the height
    Kartverket says is there. Errors include R16 quantisation, which is reported
    alongside so a small residual is not mistaken for a misalignment.

    CAVEAT, and it is a big one on a water-heavy export: the packed heights are
    the CARVED bed, while the point API returns the untouched DTM. Any sample
    that lands in a lake or a river channel will disagree by roughly the carve
    depth, and that is the pipeline working, not a misalignment. Read the median
    over many samples rather than any single row, and treat a handful of large
    errors as "those landed in water" until you have checked where they are.
    `water_class` on each sample says which ones did.
    """
    import requests

    man = exp.manifest
    hmin, hmax = exp.height_range
    tc, ts = exp.tile_cells, exp.tile_samples
    spacing = float(man["leaf_spacing_m"])
    ox, oy = man["origin_utm"]
    lx, ly = exp.leaf_tiles

    path = exp.atlas_path("height")
    if path is None:
        return {"ok": False, "errors": ["no height atlas"], "samples": []}

    rng = np.random.default_rng(seed)
    coords = [(x, y) for y in range(ly) for x in range(lx)]      # level-0 grid
    pick = rng.choice(len(coords), min(n, len(coords)), replace=False)

    sess = session or requests.Session()
    out = {"quantisation_m": (hmax - hmin) / 65535.0, "samples": [],
           "errors": [], "ok": True}

    with exp.open_atlas("height") as reader:
        for k, idx in enumerate(pick):
            x, y = coords[int(idx)]
            a16 = reader.read_tile(core.atlas_tile_index(lx, ly, 0, x, y))

            i = int(rng.integers(0, tc + 1))
            j = int(rng.integers(0, tc + 1))
            h_packed = hmin + (a16[tc - j, i] / 65535.0) * (hmax - hmin)
            X = ox + (x * tc + i) * spacing
            Y = oy + (y * tc + j) * spacing
            try:
                r = sess.get(core.POINT_API,
                             params={"ost": X, "nord": Y, "koordsys": exp.epsg},
                             timeout=30)
                h_api = (r.json().get("punkter", [{}])[0] or {}).get("z")
            except Exception as e:      # noqa: BLE001 — reported, not raised
                out["errors"].append(f"point API call failed: {e}")
                out["ok"] = False
                break
            if h_api is None:
                continue
            out["samples"].append({"x": X, "y": Y, "packed_m": float(h_packed),
                                   "api_m": float(h_api),
                                   "abs_error_m": abs(float(h_api) - float(h_packed)),
                                   "water_class": _class_at(exp, X, Y)})
            if progress:
                progress((k + 1) / len(pick), f"point {k + 1}/{len(pick)}")

    errs = [s["abs_error_m"] for s in out["samples"]]
    out["median_abs_error_m"] = float(np.median(errs)) if errs else None
    out["max_abs_error_m"] = float(np.max(errs)) if errs else None
    return out


_CLASS_NAMES = ("dry", "lake", "river", "ocean")


def _class_at(exp: Export, X: float, Y: float) -> str:
    """The water class of the leaf sample nearest (X, Y), or 'unknown' with no
    water_id atlas. Used to explain a large ground-truth error: a sample in a
    carved channel is SUPPOSED to sit below the untouched DTM."""
    path = exp.atlas_path("water_id")
    if path is None:
        return "unknown"
    man = exp.manifest
    spacing = float(man["leaf_spacing_m"])
    ox, oy = man["origin_utm"]
    tc, ts = exp.tile_cells, exp.tile_samples
    lx, ly = exp.leaf_tiles

    i = int(round((X - ox) / spacing))
    j = int(round((Y - oy) / spacing))
    if not (0 <= i <= lx * tc and 0 <= j <= ly * tc):
        return "outside"
    tx, ty = min(i // tc, lx - 1), min(j // tc, ly - 1)
    try:
        tile = exp.read_tile("water_id", 0, tx, ty)
    except Exception:      # noqa: BLE001
        return "unknown"
    from . import waterid
    cls, _ = waterid.decode_water_id(tile[tc - (j - ty * tc), i - tx * tc])
    return _CLASS_NAMES[int(cls)]
