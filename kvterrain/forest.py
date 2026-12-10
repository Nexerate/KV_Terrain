"""
kvterrain.forest
================

Forest attributes from NIBIO's forest resource map SR16 (open data, NLOD 2.0).

SR16R is a 16 m raster over all of Norway's forest: dominant species, crown cover,
height, stem count and more, predicted from airborne laser scans. NIBIO serves it
through a Geonorge-style download API at kart8.nibio.no, one zip per county, with
one BigTIFF per attribute inside. The zips are large (Innlandet is 5 GB), but the
server answers HTTP range requests and the zip stores its members uncompressed,
so a fetch reads only the rows of each attribute that lie under the region.

Every county file is on the same national 16 m grid and is clipped to its county,
nodata (-9999) outside it and wherever there is no forest. A region that spans
counties is the union of their valid pixels.

Raw, like every other fetch-stage layer: the window is stored on SR16's own grid
and values; resampling onto the lattice is a process-time decision.
"""

from __future__ import annotations

import io
import struct
import zipfile
import zlib
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

SR16_UUID = "5de45872-f534-4e97-840e-3cfd8db04398"
API_URL = "https://kart8.nibio.no/api"
ATTRIBUTION = "© NIBIO, SR16 Skogressurskart (NLOD 2.0)"
LICENSE = "NLOD 2.0"
PIXEL_M = 16.0
NODATA = -9999

# Stored name -> SR16 attribute. Band 1 of each; the multi-band attributes carry
# the lower and upper 95 % prediction bounds in bands 2 and 3.
LAYERS = {
    "species": "TRESLAG",               # 1 spruce, 2 pine, 3 deciduous
    "crown_cover_pct": "KRONEDEK",
    "dominant_height_dm": "OHOYDE",
    "stems_per_ha": "TREANTALL",
}

# Contiguous strips are fetched in requests of up to this many bytes.
SPAN_BYTES = 16 << 20

Progress = Callable[[float, str], None]


def _session(session=None):
    if session is not None:
        return session
    import requests
    return requests.Session()


# --------------------------------------------------------------------------- #
# Reading a member of a remote zip                                             #
# --------------------------------------------------------------------------- #

class RangeFile(io.RawIOBase):
    """A seekable read-only file over HTTP range requests."""

    def __init__(self, url: str, session, *, retries: int = 3):
        self.url, self.session, self.retries = url, session, retries
        self.pos = 0
        r = session.head(url, timeout=60, allow_redirects=True)
        r.raise_for_status()
        self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def read_at(self, offset: int, n: int) -> bytes:
        n = max(0, min(n, self.size - offset))
        if n == 0:
            return b""
        err = None
        for _ in range(self.retries):
            try:
                r = self.session.get(self.url, timeout=300,
                                     headers={"Range": f"bytes={offset}-{offset + n - 1}"})
                if r.status_code == 206 and len(r.content) == n:
                    return r.content
                err = RuntimeError(f"range {offset}+{n} of {self.url}: HTTP "
                                   f"{r.status_code}, {len(r.content)} bytes")
            except Exception as e:      # noqa: BLE001 — retried, then raised
                err = e
        raise err

    def readinto(self, b):
        data = self.read_at(self.pos, len(b))
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


class Member:
    """An uncompressed zip member, read by absolute offset within the member."""

    def __init__(self, fh, info: zipfile.ZipInfo):
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"{info.filename} is compressed inside its zip; "
                             f"only stored members can be read by range")
        self.fh, self.size = fh, info.file_size
        head = _read_at(fh, info.header_offset, 30)
        name_len, extra_len = struct.unpack("<HH", head[26:30])
        self.start = info.header_offset + 30 + name_len + extra_len

    def read(self, offset: int, n: int) -> bytes:
        return _read_at(self.fh, self.start + offset, n)


def _read_at(fh, offset: int, n: int) -> bytes:
    if hasattr(fh, "read_at"):
        return fh.read_at(offset, n)
    fh.seek(offset)
    return fh.read(n)


# --------------------------------------------------------------------------- #
# BigTIFF strips                                                               #
# --------------------------------------------------------------------------- #

_TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8,
              11: 4, 12: 8, 16: 8, 17: 8}
_TYPE_FMT = {1: "B", 3: "H", 4: "I", 6: "b", 8: "h", 9: "i", 11: "f", 12: "d",
             16: "Q", 17: "q"}
_DTYPE = {(1, 8): np.uint8, (1, 16): np.uint16, (1, 32): np.uint32,
          (2, 8): np.int8, (2, 16): np.int16, (2, 32): np.int32,
          (3, 32): np.float32, (3, 64): np.float64}


@dataclass
class Raster:
    """What a fetch needs from one strip-organised GeoTIFF."""
    member: Member
    width: int
    height: int
    bands: int
    dtype: np.dtype
    rows_per_strip: int
    compression: int
    strip_offsets: tuple        # (type, count, file offset) of the array
    strip_counts: tuple
    origin: tuple               # (x of left edge, y of top edge)
    pixel: tuple                # (x size, y size), both positive
    epsg: Optional[int]
    nodata: Optional[float]

    def _array(self, spec, first: int, n: int) -> np.ndarray:
        typ, _, off = spec
        size = _TYPE_SIZE[typ]
        raw = self.member.read(off + first * size, n * size)
        return np.frombuffer(raw, dtype="<" + _TYPE_FMT[typ]).astype(np.int64)

    def read_window(self, row0: int, rows: int, col0: int, cols: int,
                    band: int = 1) -> np.ndarray:
        """`rows` x `cols` of `band` from (row0, col0), filled with the raster's
        nodata (or 0) where the window leaves the raster."""
        fill = self.nodata if self.nodata is not None else 0
        out = np.full((rows, cols), fill, dtype=self.dtype)
        r0, r1 = max(row0, 0), min(row0 + rows, self.height)
        c0, c1 = max(col0, 0), min(col0 + cols, self.width)
        if r0 >= r1 or c0 >= c1:
            return out
        rps = self.rows_per_strip
        s0, s1 = r0 // rps, (r1 - 1) // rps + 1
        offs = self._array(self.strip_offsets, s0, s1 - s0)
        lens = self._array(self.strip_counts, s0, s1 - s0)
        for i, data in zip(range(s0, s1), _strip_bytes(self.member, offs, lens)):
            if self.compression == 8:
                data = zlib.decompress(data)
            elif self.compression != 1:
                raise ValueError(f"TIFF compression {self.compression} not supported")
            strip = np.frombuffer(data, dtype=np.dtype(self.dtype).newbyteorder("<"))
            strip = strip.reshape(-1, self.width, self.bands)
            top = i * rps
            a, b = max(r0, top), min(r1, top + strip.shape[0])
            out[a - row0:b - row0, c0 - col0:c1 - col0] = \
                strip[a - top:b - top, c0:c1, band - 1]
        return out


def _strip_bytes(member: Member, offs: np.ndarray, lens: np.ndarray):
    """Each strip's bytes, in order, fetching runs of adjacent strips together."""
    i = 0
    while i < len(offs):
        j = i + 1
        while (j < len(offs) and offs[j] == offs[j - 1] + lens[j - 1]
               and offs[j] + lens[j] - offs[i] <= SPAN_BYTES):
            j += 1
        span = member.read(int(offs[i]), int(offs[j - 1] + lens[j - 1] - offs[i]))
        for k in range(i, j):
            a = int(offs[k] - offs[i])
            yield span[a:a + int(lens[k])]
        i = j


def open_raster(member: Member) -> Raster:
    head = member.read(0, 16)
    if head[:2] != b"II":
        raise ValueError("only little-endian TIFF is supported")
    if struct.unpack("<H", head[2:4])[0] != 43:
        raise ValueError("only BigTIFF is supported")
    ifd = struct.unpack("<Q", head[8:16])[0]
    n = struct.unpack("<Q", member.read(ifd, 8))[0]
    table = member.read(ifd + 8, 20 * n)
    tags, arrays = {}, {}
    for i in range(n):
        tag, typ, count = struct.unpack("<HHQ", table[20 * i:20 * i + 12])
        field = table[20 * i + 12:20 * i + 20]
        size = _TYPE_SIZE.get(typ, 1) * count
        if tag in (273, 279):
            if size <= 8:
                raise ValueError("a single-strip TIFF is not supported")
            arrays[tag] = (typ, count, struct.unpack("<Q", field)[0])
            continue
        raw = field[:size] if size <= 8 else member.read(struct.unpack("<Q", field)[0], size)
        tags[tag] = (raw.rstrip(b"\0").decode("ascii", "replace") if typ == 2
                     else struct.unpack(f"<{count}{_TYPE_FMT[typ]}", raw))
    if tags.get(284, (1,))[0] != 1:
        raise ValueError("only chunky (interleaved) TIFF is supported")
    if tags.get(317, (1,))[0] != 1:
        raise ValueError("TIFF predictors are not supported")
    bits = tags[258][0]
    fmt = tags.get(339, (1,))[0]
    scale = tags[33550]
    tie = tags[33922]
    geokeys = tags.get(34735, ())
    epsg = None
    for k in range(4, len(geokeys), 4):
        if geokeys[k] == 3072:
            epsg = int(geokeys[k + 3])
    nodata = float(tags[42113]) if 42113 in tags else None
    return Raster(
        member=member, width=tags[256][0], height=tags[257][0],
        bands=tags.get(277, (1,))[0], dtype=np.dtype(_DTYPE[(fmt, bits)]),
        rows_per_strip=tags.get(278, (tags[257][0],))[0],
        compression=tags.get(259, (1,))[0],
        strip_offsets=arrays[273], strip_counts=arrays[279],
        origin=(tie[3] - tie[0] * scale[0], tie[4] + tie[1] * scale[1]),
        pixel=(scale[0], scale[1]), epsg=epsg, nodata=nodata)


# --------------------------------------------------------------------------- #
# The window and the fetch                                                     #
# --------------------------------------------------------------------------- #

@dataclass
class Window:
    """A block of SR16 pixels: its top-left corner and size."""
    x0: float
    y0: float
    cols: int
    rows: int

    @classmethod
    def covering(cls, bbox: tuple, grid_origin: tuple, pixel: float = PIXEL_M,
                 margin_px: int = 1) -> "Window":
        """The pixels of the grid through `grid_origin` that cover `bbox`
        (x0, y0, x1, y1), plus `margin_px` all round so a resample has
        neighbours at the edge."""
        gx, gy = grid_origin
        bx0, by0, bx1, by1 = bbox
        c0 = int(np.floor((bx0 - gx) / pixel)) - margin_px
        c1 = int(np.ceil((bx1 - gx) / pixel)) + margin_px
        r0 = int(np.floor((gy - by1) / pixel)) - margin_px
        r1 = int(np.ceil((gy - by0) / pixel)) + margin_px
        return cls(x0=gx + c0 * pixel, y0=gy - r0 * pixel, cols=c1 - c0, rows=r1 - r0)


def read_layers(rasters: dict, window: Window) -> dict:
    """Each named raster's band 1 over `window`. Every raster must sit on the
    window's grid."""
    out = {}
    for name, r in rasters.items():
        col = (window.x0 - r.origin[0]) / r.pixel[0]
        row = (r.origin[1] - window.y0) / r.pixel[1]
        if r.pixel != (PIXEL_M, PIXEL_M) or col != round(col) or row != round(row):
            raise ValueError(f"{name} is not on the {PIXEL_M:g} m grid of the window "
                             f"(origin {r.origin}, pixel {r.pixel})")
        out[name] = r.read_window(int(round(row)), window.rows, int(round(col)),
                                  window.cols)
    return out


def merge(parts: list) -> dict:
    """The union of several counties' layers: each pixel of each layer from the
    county that has it. Counties do not overlap, and a pixel can have some layers
    and not others."""
    merged = {k: v.copy() for k, v in parts[0].items()}
    for p in parts[1:]:
        for k in merged:
            take = (merged[k] == NODATA) & (p[k] != NODATA)
            merged[k][take] = p[k][take]
    return merged


def counties(plan, *, session=None) -> list:
    """(code, name) of every county under the region that SR16 is offered for."""
    from . import n50
    s = _session(session)
    codes = sorted({number[:2] for number, _ in n50.municipalities(plan, session=s)})
    r = s.get(f"{API_URL}/v2/codelists/area/{SR16_UUID}", timeout=60)
    r.raise_for_status()
    offered = {a["code"]: a for a in r.json() if a.get("type") == "fylke"}
    missing = [c for c in codes if c not in offered]
    if missing:
        raise RuntimeError(f"SR16 is not offered for counties {missing}")
    for c in codes:
        epsgs = [p["code"] for p in offered[c].get("projections", [])]
        if str(plan.epsg) not in epsgs:
            raise RuntimeError(f"SR16 for county {c} is not offered in EPSG:{plan.epsg} "
                               f"(only {epsgs})")
    return [(c, offered[c]["name"]) for c in codes]


def _order(code: str, name: str, epsg: int, session) -> str:
    body = {"email": "", "orderLines": [{
        "metadataUuid": SR16_UUID,
        "areas": [{"code": code, "type": "fylke", "name": name}],
        "projections": [{"code": str(epsg)}],
        "formats": [{"name": "RASTER"}]}]}
    r = session.post(f"{API_URL}/v2/order", json=body, timeout=60)
    r.raise_for_status()
    ok = [f for f in r.json().get("files") or [] if f.get("status") == "ReadyForDownload"]
    if not ok:
        raise RuntimeError(f"SR16 for county {code} {name} is not ready for download")
    return ok[0]["downloadUrl"]


def county_rasters(fh) -> dict:
    """The LAYERS rasters inside one county zip, opened from file object `fh`."""
    z = zipfile.ZipFile(fh)
    out = {}
    for name, attr in LAYERS.items():
        info = next((i for i in z.infolist()
                     if i.filename.endswith(f"_SRR{attr}.tif")), None)
        if info is None:
            raise RuntimeError(f"no SRR{attr}.tif in the SR16 zip")
        out[name] = open_raster(Member(fh, info))
    return out


def fetch_sr16(plan, *, session=None, progress: Optional[Progress] = None) -> dict:
    """The SR16 layers over the region, on SR16's 16 m grid:
    {"window": Window, "layers": {name: array}, "counties": [[code, name], ...],
     "urls": [...]}."""
    from . import n50
    s = _session(session)
    if progress:
        progress(0.0, "SR16: finding counties")
    found = counties(plan, session=s)
    parts, urls, window = [], [], None
    for i, (code, name) in enumerate(found):
        if progress:
            progress(i / len(found), f"SR16: {name} ({i + 1}/{len(found)})")
        url = _order(code, name, int(plan.epsg), s)
        urls.append(url)
        rasters = county_rasters(RangeFile(url, s))
        if window is None:
            window = Window.covering(n50.region_bbox(plan), rasters["species"].origin)
        parts.append(read_layers(rasters, window))
    if progress:
        progress(1.0, "SR16: done")
    return {"window": window, "layers": merge(parts),
            "counties": [list(c) for c in found], "urls": urls}
