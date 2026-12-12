# kvterrain — Kartverket height (+ NVE water) → Unity quad-tree terrain

A standalone offline tool that takes a rectangle drawn on a map of Norway,
fetches Kartverket elevation data, and builds a **quad-tree pyramid of 16-bit
height tiles**, packed into one dense `heights.atlas`, plus a `manifest.json` for
a Unity terrain system. It never talks to Unity — it only produces the data files
your engine will consume later.

It also fetches NVE's national river network and lake database (on by default,
`--no-water` to skip) and writes two more atlases, tile-for-tile and
sample-for-sample aligned with the heights: **`surface.atlas`** (the water's
elevation in metres above sea level) and **`water_id.atlas`** (water class plus
authored lake identity). Beside them go the river network as polylines
(`rivers.bin`), per-lake records (`lakes.json`) and river/lake junctions
(`junctions.json`). Depth is `max(0, water_surface − terrain)` — no rim
reconstruction, no seed-fill.

> **Water redesign in progress:** the river bed is
> enforced downhill, and every export now carries a depression hierarchy
> (`hierarchy.bin`, `labels.atlas`, `flowdir.atlas`, `catchments.bin`,
> `hypsometry.bin`) and a water audit (`water_audit.json`) — see
> [Depression hierarchy and water audit](#depression-hierarchy-and-water-audit).
> `rivers.bin` v2 adds modelled mean-annual discharge, hydraulic width and a
> hierarchy-node attachment. Flat-resolved D8 directions and per-node catchments
> are now exported for in-place runtime edits.
> in [`WATER_REDESIGN.md`](WATER_REDESIGN.md).

A fetch also reads NIBIO's SR16 forest resource map under the region (on by
default, `--no-forest` to skip; `kvterrain fetch-forest --dataset <name>` adds it
to a dataset fetched before): species, crown cover, dominant height and stems per
hectare on SR16's 16 m grid, stored as fetched in the dataset's `forest/sr16.npz`.
NIBIO serves one zip per county; the fetch reads only the rows under the region,
by HTTP range, from each county the region touches.

Height data © Kartverket, licensed **CC BY 4.0**. Water data © **NVE** (Elvenett /
Innsjødatabase). Forest data © **NIBIO** (SR16, NLOD 2.0). Attribute "© Kartverket",
"© NVE" and "© NIBIO" in anything you ship.

---

## Two tools, one application

Fetching a region takes minutes of network and never changes once you have it.
Post-processing it takes minutes more and is the part you actually iterate on —
lake carving, river rasterisation, level estimation, packing. Doing both in one
pass meant re-downloading twenty square kilometres of LiDAR every time you moved
a slider, so the tool comes apart in the middle:

```
        FETCH                      dataset                    PROCESS
  ┌──────────────────┐      ┌───────────────────┐      ┌──────────────────┐
  │ rectangle        │      │ heights.hgt.gz    │      │ rasterise water  │
  │ spacing, DTM/DOM │─────▶│ (raw float32,     │─────▶│ repair, snap     │
  │ Kartverket       │      │  as fetched)      │      │ resolve levels   │
  │ NVE elvenett     │      │ water/*.geojson.gz│      │ carve, pyramid   │
  │ NVE innsjø       │      │ dataset.json      │      │ pack the atlases │
  │                  │      │ preview.png       │      │                  │
  └──────────────────┘      │ runs.jsonl        │      └──────────────────┘
     network, minutes       └───────────────────┘        no network, re-run
                             data/datasets/<name>/         as often as you like
```

A **dataset** is a fetch frozen on disk: the assembled height lattice exactly as
the servers returned it, plus the raw NVE vectors that intersect it. Nothing in
it has been carved, rasterised, repaired or packed. Fetch Lierne once, then carve
it twenty different ways for free.

The split itself changed nothing in the export. The water redesign then changed
it deliberately: terrain conditioning changes atlas content, new hierarchy and
audit sidecars sit beside the old products, and `rivers.bin` is now version 2.
The dataset format in between is internal and ours to change; see
[The dataset format](#the-dataset-format-intermediate).

The Streamlit app is one process with three pages — **Fetch**, **Process**, and
**Exports** (open a finished export and check it holds together) — and the CLI
has the matching `fetch` / `process` / `validate-*` subcommands. `build` still
does both stages in one pass for when you genuinely only want the region once.

---

## What it produces

```
out/
  manifest.json     header: lattice, pyramid, packing range, atlas names, water metadata
  heights.atlas     carved terrain, every tile of every level, one dense blob
  surface.atlas     water surface (moh), same layout            (water only)
  water_id.atlas    water class + authored lake id, same layout (water only)
  rivers.bin        river network polylines                     (water only)
  lakes.json        one record per authored lake                (water only)
  junctions.json    where rivers enter and leave lakes          (water only)
  labels.atlas      u32 depression label per sample, same tiling (hierarchy)
  hierarchy.bin     depression hierarchy node table             (hierarchy)
  water_audit.json  authored water checked against the hierarchy (hierarchy)
```

The last three are written when water is processed and `--hierarchy` is on (the
default).

### The atlas format (`kvtiles_v1`)

Each `.atlas` file holds **every tile of every pyramid level** (flowdir: level 0
only) in one fixed order — levels ascending (L0 finest first), row-major within a
level — so a tile's **index** follows from `manifest.json` alone:

```
tile_samples         = tile_cells + 1                      (default 129)
tileRawBytes         = tile_samples * tile_samples * bytesPerSample
tilesX(L), tilesY(L) = max(1, leaf_tiles >> L)
tileIndex(L, x, y)   = Σ_{l<L} tilesX(l) * tilesY(l) + y * tilesX(L) + x
```

The tile index is the same in every atlas. Each tile is compressed on its own
and the file says where it is (`kvterrain/tilepack.py` is the contract), all
little-endian:

```
header, 32 bytes   magic "KVTILE01", u32 version = 1, u32 header_bytes = 32,
                   u32 tile_count, u32 tile_raw_bytes, u32 bytes_per_sample,
                   u32 filter (0 none, 1 delta_split)
index              (tile_count + 1) u64 absolute file offsets; tile i is bytes
                   [off[i], off[i+1]), off[tile_count] == file length
payload            lz4 block (HC level 9, no size prefix) of the filtered tile,
                   or the filtered tile itself when lz4 would not be smaller:
                   a payload of exactly tile_raw_bytes is stored, shorter is lz4
```

Filter 1, `delta_split`, is used by `heights.atlas` only: over the tile's u16
samples `a[r][c]` (rows north → south), `d[0][0] = a[0][0]`, `d[r][0] = a[r][0] −
a[r−1][0]`, `d[r][c] = a[r][c] − a[r][c−1]`, all mod 2¹⁶; then every low byte of
`d` in sample order, followed by every high byte. Every other atlas uses filter 0.
`manifest.atlas.tile_filter` and `manifest.atlas.file_bytes` record both per file.

Bytes per sample (of the **decoded** tile) is recorded per file in
`manifest.atlas.bytes_per_sample`: `heights`, `surface` and `water_id` are 2,
`labels` 4, `flowdir` 1. `atlas.height_bytes` stays the decoded size of the height
atlas. Offsets exceed 32 bits on real exports, so use 64-bit arithmetic.

Exports written before this (`atlas.format = "dense_v1"`) have no header and no
index — tile i is simply at `i * tileRawBytes` — and are still read everywhere in
this tool. `python -m kvterrain.cli pack-atlases <src> <dst>` converts one, copying
every other file unchanged and checking every tile decodes byte-identical.

- **`heights.atlas`** — little-endian **uint16**, `tile_samples²` per tile, rows
  **north → south**. Packed against one **global** `[height_min_m,
  height_max_m]` range from the manifest, so every tile at every level shares one
  vertical scale. These are the **carved** heights (see [The carves](#the-carves)).
- **`surface.atlas`** — little-endian **uint16** on the **same** range, mapped to
  `[0, 65534]`, with **65535 = no water**. See [Water surface](#water-surface-surfaceatlas).
- **`water_id.atlas`** — little-endian **uint16** code per sample. See
  [Water class and lake identity](#water-class-and-lake-identity-water_idatlas).

All atlases share one lattice, one row order and one shared-edge guarantee, so
sample `(i,j)` of tile `(L,x,y)` is the same world point in every one of them.

### The conventions that matter

- **Corner-centered / "pixel-is-a-point".** A tile of `tile_cells` cells carries
  `tile_cells + 1` samples. Sample `(i,j)` _is_ the height at a fixed world
  point. Adjacent tiles **share their boundary samples** — the right column of
  one tile is bit-identical to the left column of the next — so a meshed terrain
  has no cracks. Matches a 128×128-quad patch using a 129×129 height texture.
- **One assembled array, then sliced.** The whole region is fetched into a single
  continuous sample grid; tiles are cut out of it. Shared edges are identical by
  construction.
- **Centered `[1 2 1]/4` decimation for parents** (height), _not_ a 2×2 box
  average, so a parent sample lands exactly on the world point of child sample
  `2i`. Interior parent samples are exact; the outermost row/column of the whole
  region is an edge-clamp approximation — extend your rectangle slightly if you
  need the rim exact.
- **Single UTM zone** (EUREF89 / EPSG:25832 / 25833 / 25835, picked by longitude
  unless overridden). Fine for city- or mountain-range-sized areas.

---

## Install & run

```bash
pip install -r requirements.txt
```

`numba` (for the depression hierarchy) is in there. For the tests:

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

### The UI

```bash
streamlit run app.py
```

Three pages in the left nav.

**Fetch.** Draw a rectangle with the toolbar (top-left of the map). A **dashed
orange outline** appears around it: that is the area actually fetched, which is
bigger than what you drew because the grid is padded out to whole power-of-two
tiles. Use the toolbar's **edit tool to drag or resize** the rectangle — the
outline and the plan follow it — so you can slide the region off a border or a
coverage gap instead of deleting and redrawing by eye. The panel beside the map
previews the snapped grid, the extent in UTM, how much padding was added on each
axis, the size of the height lattice and the fetch-request count before you
commit. Leave the name blank and the dataset is named after the municipality
under its centre (Kartverket's `kommuneinfo` API). **Demo mode** builds from a
synthetic surface and a synthetic river + lake with no network.

**Process.** Pick a dataset, tune the pipeline, run it. Its run history for that
dataset is right there, so you can see what you tried last time and what it did. The picker shows each
fetch's stored thumbnail, area, resolution, height range, coverage and size, and
what NVE vectors came with it. After a run you get, as pictures:

| Panel | What it answers |
| --- | --- |
| Terrain | what the bed looks like after every carve |
| Water classes | where the rasteriser decided river and lake are |
| **Depth** (`surface − terrain`) | **what the runtime will actually render** — a lake that came out as a dry pan shows up here and nowhere else |
| Water surface | how the level runs along a river and across a lake |
| Ground changed (`fetched − processed`) | signed: blue removed by the carves, orange added by the lake void repair and the shoreline snap |

…plus a **Water audit** tab (the hierarchy's size, lake and river findings on a
map, and the tables behind them — see
[Depression hierarchy and water audit](#depression-hierarchy-and-water-audit)), a
**detail inspector** at native resolution (the overview panels are
strided down, and a shoreline judged from a 900-px thumbnail of a 4097-px lattice
is not judged), the lake-level breakdown, the advisory network validation, and
stage timings.

**Exports.** Open a finished export and check it — see
[Reading an export back](#reading-an-export-back).

### Headless

```bash
# stage one: fetch a region into data/datasets/<name>/
python -m kvterrain.cli fetch --bbox 8.30 61.28 8.55 61.40 \
    --spacing 4 --source DTM

# tighter on disk, still lossless (the default); --compress mm halves it again
python -m kvterrain.cli fetch --bbox 8.30 61.28 8.55 61.40 \
    --spacing 4 --compress lossless

# what have I already got?
python -m kvterrain.cli datasets

# stage two: build the export — run this as often as you like
python -m kvterrain.cli process --dataset lierne --out ./out \
    --lake-bed-noise 0.35 --river-width-scale 1.5

# add NVE lake surveys to a dataset fetched before they were part of a fetch
python -m kvterrain.cli fetch-bathymetry --dataset lierne

# add Kartverket N50 river widths to a dataset fetched before they were part of a fetch
python -m kvterrain.cli fetch-n50 --dataset lierne

# score the synthetic lake bed against NVE-surveyed lakes (cached after first run)
python -m kvterrain.cli calibrate-lake-beds --n 130

# re-tile the SAME fetched samples, no network
python -m kvterrain.cli process --dataset lierne --out ./out --tile-cells 256

# both at once, storing nothing in between (the old single-pass build)
python -m kvterrain.cli build --bbox 8.30 61.28 8.55 61.40 \
    --spacing 4 --out ./out --source DTM --water

# offline synthetic dry-run of the whole thing (no network)
python -m kvterrain.cli fetch --bbox 8.30 61.28 8.55 61.40 --spacing 4 --demo
python -m kvterrain.cli process --dataset demo --out ./out
```

`--dataset` takes a directory path or the slug/name of one under the dataset
root. `kvterrain datasets --verbose` prints each dataset's full summary,
including the `tile_cells` values its lattice can be re-tiled to.

**Which flags go where.** A flag belongs to `fetch` if changing it means new
bytes have to come off the network — the rectangle, `--spacing`, `--epsg`,
`--source`, `--max-px`, `--compress`, and `--no-main-rivers` (a second NVE
query). Everything
else is a `process` flag and is free to re-run: `--river-width-scale`,
`--river-depth-scale`, `--river-bank-tolerance`, `--lake-bed` (`terrain`, the
default, or the legacy `ramp`), the terrain model's `--lake-slope-ratio`,
`--lake-bed-curvature`, `--lake-ring-fraction`, `--lake-bed-noise`,
`--lake-bed-noise-wavelength`, `--lake-bed-seed`, `--lake-bed-max-depth` and
`--(no-)lake-surveys`, `--(no-)river-mouths`, `--(no-)lake-shoreline`,
`--(no-)river-n50-widths`, `--(no-)river-thalweg-snap`, `--(no-)river-side-channels`,
`--river-depth-model`, the ramp model's `--lake-max-depth` and
`--lake-shore-slope`, `--lake-min-depth`, `--lake-snap-px`, `--ocean-level`,
`--river-vertex-stride-m`, `--tile-cells`, `--hmin` / `--hmax`, and the
`--(no-)estimate-lake-levels` / `--(no-)lake-perimeter-cap` pair,
`--(no-)correct-lake-levels` with `--lake-level-max-above-shore` (default 2 m),
`--lake-level-max-above-scan` (default 0.2 m) and `--lake-level-max-below-scan`
(default 0.5 m), and
the water-redesign switches `--(no-)downhill-river-bed`, `--(no-)lake-edge-is-shore`,
`--(no-)lake-shore-8-connected` and `--(no-)hierarchy` (all on by default). `build`
accepts both sets.

`--tile-cells` is the one that straddles the line: `fetch` needs one to pad the
region out to whole power-of-two tiles, but the padded lattice supports every
smaller power-of-two tiling too, so `process --tile-cells` re-slices the same
samples without refetching.

---

## The dataset format (intermediate)

Ours to change; not what your engine consumes.

```
data/datasets/<slug>/
  dataset.json                 lattice, provenance, stats, what's inside
  heights.hgt.gz               float32 (samples_y, samples_x), north-up, NaN = nodata
  runs.jsonl                   every process run made on this dataset
  preview.png                  stored thumbnail for the picker
  water/rivers.geojson.gz      NVE elvenett  — RAW GeoJSON features
  water/main_rivers.geojson.gz NVE hovedelv  — RAW GeoJSON features
  water/lakes.geojson.gz       NVE Innsjødatabase — RAW GeoJSON features
  water/bathymetry.geojson.gz  NVE lake surveys — {surveys, contours, points,
                               shores}, RAW GeoJSON features (absent in datasets
                               fetched before 2026-09-29; `fetch-bathymetry` adds it)
  water/n50_rivers.geojson.gz  Kartverket N50 river centrelines (width class) and
                               river-area polygons for the region, from every
                               municipality under it (absent before 2026-09-30;
                               `fetch-n50` adds it)
```

### How the lattice is stored

Plain gzip on float32 elevations only saves ~17%: the high bytes of neighbouring
samples are nearly identical, but the mantissa bytes are noise, and interleaving
them hands zlib no runs to find. A **byte shuffle** fixes that — group byte-plane
0 of every sample, then plane 1, and so on, so each plane is internally smooth.

Measured on real Kartverket DTM10:

| mode | size | error | notes |
| --- | --- | --- | --- |
| `none` | 100% | — | plain `.npy`, memory-mappable |
| `lossless` **(default)** | **60%** | none | byte shuffle + gzip |
| `mm` | 47% | ≤ 0.6 mm | rounds first — 200× finer than the DTM's own accuracy |
| `cm` | 32% | ≤ 5 mm | rounds first — at the DTM's own accuracy |

Decompression is ~60 ms on a full 4097² lattice, which is nothing next to a
process run. `--compress` on `fetch` picks the mode; `dataset.json` records it
and the layout, so a reader never has to guess.

### Five decisions worth knowing:

* **Heights are stored uncooked** — exactly what `core.assemble_region` returned,
  before void repair, before the shoreline snap, before any carve. All of those
  are post-processing decisions, and freezing a repaired array would bake today's
  repair into every future run. `.npy` rather than raw `.f32` so the file is
  self-describing and `np.load(mmap_mode="r")` works.

* **Water vectors are stored RAW, not parsed.** `water.features_from_geojson`
  does fuzzy attribute resolution against NVE field names that are not
  contractually stable — exactly the kind of thing you fix without wanting to
  refetch. Keeping the raw features means a better field map applies
  retroactively to datasets already on disk. Parsing costs seconds; the fetch
  costs minutes.

* **The lattice is the contract, not the tile grid.** A dataset records
  `origin / spacing / samples`, not `leaf_tiles` / `num_levels`, so the tiling is
  a process-time choice (`dataset.Lattice.valid_tile_cells`).

* **Nothing here is a Unity product.** The final format is produced only by
  `kvterrain.process`.

* **`runs.jsonl` remembers what you tried.** `process` overwrites its output in
  place, so the export only ever carries the LAST run's settings. The log lives
  beside the dataset — one JSON object per line, appended — and pairs each run's
  settings with what they produced: unresolved lakes, vertical range, flow-direction
  disagreement, per-stage timings. Settings alone tell you what you did; the
  pairing tells you whether it worked. Written by `process_dataset`, so the CLI
  logs too, not just the UI.

`process` records which dataset an export came from under `generator.dataset` in
the exported `manifest.json` — an additive provenance block (name, slug, fetch
date; no absolute path, which would bake one machine's layout into a file that
ships onward). Every pre-existing key is untouched.

### Where the time goes

`process` records per-stage timings on every run (see `runs.jsonl`), which is
worth looking at before optimising anything. A 1 678 km² / 5 m Lierne export,
87 131 river features:

| stage | before | after |
| --- | ---: | ---: |
| building the river polyline network | 1 075.4 s | **20.1 s** |
| rasterising rivers & lakes | 36.6 s | 37.8 s |
| everything else | 73.5 s | 81.8 s |
| **total** | **1 185.5 s** | **139.7 s** |

The river-network pass was 90.7% of the run. It was not an algorithmic problem —
the pass is linear in features — but a single `np.asarray(water_surface,
dtype=np.float64)` **inside** the per-feature loop. On an 8193² export that
rebuilt the entire surface grid as float64 (537 MB), allocated it, converted it,
read a few hundred values out of it and threw it away — once per feature, 87 131
times. Selecting the vertices first and converting those is identical arithmetic
on a few hundred elements instead of 67 million; every exported byte is
unchanged.

Two things worth taking from it. The cost scaled with *grid area × feature
count*, so it stayed invisible on small test regions (Grong, 513×1025, was
0.26 ms/feature; Lierne, 8193², was 12 ms/feature) — and per-stage timings are
what made it visible at all. And a stage that runs for eighteen minutes behind a
label that never changes is indistinguishable from a hang, which is why the
longest loop now reports its own progress and every stage says which step it is.

---

## Reading an export back

The **Exports** page — and `kvterrain/exports.py` behind it — opens a finished
export from the outside: what is in it, which fetch and which settings produced
it, what it looks like, and whether it holds together.

The previews are assembled tile by tile through `core.atlas_tile_offset`, the
same arithmetic a consumer has to implement. That makes the page a test as much
as a viewer: a picture that comes out right is evidence the header and the bytes
agree, which a preview drawn from the in-memory arrays could never be.

Three checks, shared with the CLI so the two cannot drift:

| check | CLI | needs network |
| --- | --- | --- |
| dense atlases: exact size, sampled offsets land on full tiles | `validate-atlas` | no |
| `rivers.bin` walks cleanly, links resolve, junctions name real lakes, `water_id` is dense | `validate-water` | no |
| `hierarchy.bin` is a well-formed tree whose codes, saddles and counts agree with `heights.atlas` and `labels.atlas`; every coarse label level recomputes exactly | `validate-hierarchy` | no |
| packed heights vs Kartverket's point API | `validate` | **yes** |

One caveat on the last one, and it is a big one on a water-heavy export: the
packed heights are the **carved** bed, while the point API returns untouched DTM.
A sample landing in a lake disagrees by roughly the carve depth, and that is the
pipeline working. Each sample is therefore tagged with the water class it hit,
and the **dry-only median** is the number that actually measures alignment — on
a 10 m Grong export that is 0.26 m, while the all-sample median is dragged to
0.50 m by one 20.00 m lake sample that is exactly the 20 m carve.

```bash
python -m kvterrain.cli validate-atlas  --out ./exports/lierne
python -m kvterrain.cli validate-water  --out ./exports/lierne
python -m kvterrain.cli validate-hierarchy --out ./exports/lierne
python -m kvterrain.cli validate        --out ./exports/lierne --n 12
```

The ground-truth check calls `ws.geonorge.no/hoydedata/v1/punkt`. If it errors,
check the live Swagger page and adjust `ost`/`nord`/`koordsys` in
`exports.check_against_point_api`.

---

## Source & limits (height)

- Primary fetch: **ArcGIS ImageServer `exportImage`** at
  `https://hoydedata.no/arcgis/rest/services/{DTM,DOM}/ImageServer`, requesting
  `format=tiff, pixelType=F32` — true 32-bit float heights. The request bbox is
  offset by half a texel so pixel centers land on the sample grid (this is what
  makes the output corner-centered).
- **Per-request cap is 15000 px/side**; the tool tiles fetches at ≤4096 by default
  (`--max-px`) and stitches them seamlessly. Chunks are balanced so a lattice of
  2^k + 1 samples is not sent as full chunks plus a 1-sample sliver (that used to
  be 9 of Lierne's 25 requests at 2048, each costing a full request's latency).
- **Requests run in parallel** (`--fetch-workers`, default 4). A chunk that fails is
  split in four and the quarters go back into the same pool (down to 256 px, where
  a piece is retried after pauses of 5, 20, 60 and 120 s) rather than asking the server again for
  the request it just failed to finish:
  on a bad day hoydedata.no's proxy answers any request it cannot finish in
  ~90–110 s with a 502, whatever the client's timeout (seen 2026-09-29, when even
  512² requests took ~30 s and the Lierne heights took 1 917 s against 43 s on
  2026-09-01).
- **An interrupted fetch resumes.** Chunks land in
  `<dataset root>/.fetch-cache/<key>/` as they arrive; running the same fetch again
  reads them back, and the cache is deleted once the dataset is written.
- **DTM1 / DOM1 are 1 m** national coverage — don't set `--spacing` below ~1 m or
  you're just paying to interpolate. The default is 4 m: Terraform draws one unit as one
  metre with quad cells of 4, 8, 16 m and up, so a 4 m export's samples land on its vertices
  at every level. Another spacing still loads, resampled.
- No API key; open data. Be polite with concurrency: the default of 4 in flight is
  enough to hide one slow response behind the others.

---

## Water (rivers & lakes)

Unless `--no-water` is given, the tool fetches two NVE datasets for the same
rectangle, in the same UTM zone, stores them raw in the dataset, and at process
time rasterises them onto the **identical** corner-centered sample grid as the
heights:

- **Rivers** — NVE **Elvenett (ELVIS)**, the national river-network database: a
  connected set of polylines _with defined flow direction_. Two layers are read:
  `elvenett` (every stream) and `hovedelv` (main rivers, used to upgrade size).
  Elvenett geometry is strictly **2D** — it has no elevation.
- **Lakes** — NVE **Innsjødatabase** (~243k lakes). The lake polygon layer carries
  a **`hoyde`** attribute: the lake's **surface elevation in metres above sea
  level**. This is the authoritative water level and is used directly.

Water products:

| File | What it is |
| --- | --- |
| `surface.atlas` | water surface elevation per sample, lakes and rivers in one field |
| `water_id.atlas` | water class (dry / river / ocean / lake) plus authored lake identity per sample |
| `labels.atlas` | Priority-Flood leaf label per sample |
| `flowdir.atlas` | level-0 flat-resolved D8 pointer per sample |
| `hierarchy.bin` | packed-height depression hierarchy |
| `catchments.bin` | f64 upstream contributing area per hierarchy node |
| `hypsometry.bin` | composable absolute-axis flooded-area curve per hierarchy node |
| `rivers.bin` | the river network as densified polylines with links, Q/width/node per segment, bed and surface per vertex |
| `lakes.json` | one record per authored lake: NVE ids, name, area, level and its provenance, bbox |
| `junctions.json` | points where a river segment enters (`Inflow`) or leaves (`Outflow`) a lake |

The manifest describes them under `water_surface` (encoding, sources, width
model, lake levels, carve parameters), `water_id` (encoding) and `water_vector`
(the polyline products and their validation report).

### Authored river graph (`rivers.bin` v2)

The 48-byte little-endian header is `<8sIIddfIII`: magic `KVRIVER2`, version 2,
EPSG, origin x/y, vertex stride, segment count, vertex count, reserved zero.
Every variable-length segment record starts with this 38-byte prefix:

| offset | field | type |
| ---: | --- | --- |
| 0 | `seg_id` | u32 |
| 4 | `strekn_lnr` (`-1` absent) | i64 |
| 12 | `vatn_lnr` (`-1` absent) | i64 |
| 20 | Strahler `order` | u16 |
| 22 | `downstream_id` (`-1` absent) | i32 |
| 26 | modelled mean-annual `discharge_m3_s` | f32 |
| 30 | full hydraulic `width_m` | f32 |
| 34 | downstream `node_id` (`0xFFFFFFFF` absent) | u32 |

The existing variable tail is unchanged: upstream ids, two length-prefixed ASCII
keys, lake spans, geometry hash, then `(x, y, bed z, surface level)` f32 vertices.
`node_id` is the level-0 hierarchy leaf label at the segment's downstream-most
vertex; 0 means it drains straight off-map.

Q is explicitly a model, not a gauge value. Each unique NVE
`arealregineenhet_km2` is apportioned once over that REGINE unit's emitted ELVIS
segments by polyline length, accumulated downstream on the authored graph, then
multiplied by the manifest's uniform effective runoff (default 1.0 m/year, or
31.688 L/s/km²). Width uses the manifest function
`clamp(a * Q^b, min_m, max_m) * scale`; its default coefficients are `a=8`,
`b=0.5`, `min_m=2`, `max_m=80`. Q is rounded to its stored f32 before width is
computed, so Terraform can reproduce every shipped width bit-for-bit.

### Water class and lake identity (`water_id.atlas`)

One little-endian **uint16** code per sample, same layout as the height atlas:

| code | meaning |
| :---: | --- |
| `0` | dry |
| `1` | river |
| `2` | ocean |
| `3–15` | reserved |
| `16 + n` | lake with local id `n` — the `lake_id` in `lakes.json` |

Class and identity share one channel because the lake id already encodes "is
lake", and 2 bytes per sample keeps the atlas on the same offsets as the other
two. **Ocean** is flood-filled inward from the map edges at `--ocean-level`, not
thresholded, so inland ground below sea level (including carved lake bowls) is
never labelled sea. Precedence at any overlap is lake > river > ocean > dry.
Coarse levels are **categorical**, never averaged: the same precedence over the
3×3 children, and among lakes the id held by the most children.

`lakes.json` emits no polygon geometry; `water_id.atlas` is the geometry
reference (`water_id == 16 + lake_id`).

### Water surface (`surface.atlas`)

Every water sample — lake or river — carries its **surface elevation (moh)**,
packed as uint16 on the **same** `[height_min_m, height_max_m]` range as the
height atlas, with **65535 = no water**. The runtime reads one field for all
water:

```python
import json, numpy as np
from kvterrain import core

m = json.load(open("out/manifest.json"))
TS, (ltx, lty), n = m["tile_samples"], m["leaf_tiles"], m["num_levels"]
off = core.atlas_tile_offset(ltx, lty, n, TS, level=0, x=3, y=2)

def tile(name):
    return np.fromfile(f"out/{name}", dtype="<u2", count=TS * TS,
                       offset=off).reshape(TS, TS)          # row 0 = north

hmin, hmax = m["height_min_m"], m["height_max_m"]
code = tile(m["atlas"]["surface_file"])
is_water = code != 65535
surface_moh = hmin + (code / 65534.0) * (hmax - hmin)     # where is_water
terrain_moh = hmin + (tile(m["atlas"]["height_file"]) / 65535.0) * (hmax - hmin)
depth = np.where(is_water, np.maximum(0, surface_moh - terrain_moh), 0)
```

Where the surface comes from:

- **Lakes:** the lake's resolved level, stamped on every one of its pixels (flat),
  and stored per lake in `lakes.json` as `authored_level_m`.
  **NVE `hoyde` is used as published** wherever it exists — it is the lake's
  authored level, and the DTM gets no vote on it. (It is worth being explicit: the
  DTM is one flight's snapshot of where the water was that day, so on a regulated
  lake it can sit metres below the level the place actually has. Second-guessing
  `hoyde` against it drags recognisable lakes down and pulls their shorelines
  inland.) **The one exception is a `hoyde` the terrain flatly contradicts:** one
  standing more than `--lake-level-max-above-shore` (default **2 m**) above the
  **90th percentile of the land ring** just outside the polygon is above
  practically all of the lake's shore, which no lake can be. Such a level is
  replaced by the DTM estimate below (`level_source = dtm_corrected`, the published
  value kept in `hoyde_moh`), before anything is carved from it. A drawn-down
  reservoir is not caught, because its shore rises above its real level (the 12
  largest Lierne lakes all sit at or below their ring). On Lierne 46 levels are
  corrected, mostly small unnamed ponds, by a median 8.0 m and at most 14.0 m;
  The p90 test cannot see a lake cut into a slope, whose high bank holds the p90
  up, so a second test lowers the same way a `hoyde` more than
  `--lake-level-max-above-scan` (default **0.2 m**) above the lake's own flown
  water (the DTM estimate) that would spill the lake over its polygon: at least
  five land samples beside the polygon lie below the level and more than 0.1 m
  above the flown water, dry when flown. Kept, the shore seal holds such a lake on
  a rim of zero depth with that land behind it filled to the same level, a second
  shore; NVE's whole-metre levels cause most of them. A drawn-down lake still
  passes, because its shore stands above its level; regulated reservoirs are
  skipped. The manifest's `water_surface.lake_levels.correction.lakes` lists each one, with
  the `test` that caught it.
  **The mirror exception is a `hoyde` below the lake's own flown water:** one more
  than `--lake-level-max-below-scan` (default **0.5 m**) below the same DTM estimate,
  shore cap included, puts the water below the whole shoreline, a raised rim
  round the lake. NVE's whole-metre `hoyde` explains up to half a metre, and
  across Lierne's NVE lakes the flown water sits a median 0.23 m *below* the
  published level, so half a metre above it is past both. Such a level is raised to the estimate
  (`level_source = dtm_raised`, the published value kept in `hoyde_moh`), never
  lowered. Regulated reservoirs (NVE `InnsjøRegulert` or a `magasinnr`) keep their
  published level, since they can be flown full. On Lierne 134 levels are raised
  (530 ha, mostly small tarns; a median 1.1 m, up to 7.6 m; Midtitjønna 0.9 m,
  Storflyen 0.75 m), and the 4
  reservoirs are kept; `water_surface.lake_levels.raise.lakes` lists each one.
  **Twins:** a lake NVE gives no level for that touches a lake keeping its NVE
  level, with their flown water within 0.25 m, is one body of water split into two
  polygons; it takes the neighbour's published level (`level_source =
  nve_neighbour`) rather than its own estimate, so no step of NVE's rounding is
  left between them (Lierne: Småtjørnin takes Småtjønnin's 474 m, 0.44 m over its own estimate).
  `--no-correct-lake-levels` turns all of these off.
  `hoyde` very often does not exist, though (25% of lake records in a Lierne
  export, 11% in a Krøderen one). Those lakes get a level read off the **LiDAR
  water surface inside the polygon**: the mean of its 1st–25th percentile band —
  low enough that land inside an over-wide polygon cannot float the lake, high
  enough that one stray low cell cannot sink it — and then **capped by a perimeter
  scan**, a low percentile of the land ring just outside the polygon, so an
  estimated lake cannot end up standing above the terrain that encircles it.
  `--no-estimate-lake-levels` turns the estimate off (those lakes are then left
  uncarved rather than guessed at); `--no-lake-perimeter-cap` turns off the cap.
  `lakes.json` carries the level used as `authored_level_m` and its provenance as
  `level_source` (`nve_hoyde`, `dtm_interior_low`, `dtm_corrected`, `dtm_raised` or
  `nve_neighbour`); the raw NVE
  field stays visible (null where NVE has none) as `hoyde_moh`.
- **Rivers:** Elvenett has no elevation, so the surface is the **terrain height
  under the channel's own centreline**, sampled from the leaf DTM before any carve
  and spread flat across the samples that centreline seeded. So a river surface is
  **level across a channel and descends along it**, like water — it is not each
  sample's own ground, which would paint water onto whatever the rasterised buffer
  covers and send a thin film climbing every cliff a channel runs past. A sample
  more than `--river-bank-tolerance` (default 2 m) above that level is a bank: it
  is not flooded, so the waterline lands where the ground crosses the level rather
  than where the buffer ends. The water column itself comes from the **trench the
  runtime cuts under the river** (see below). Where a channel meets a lake the
  surface is **raised** to the lake's level — never lowered to it, or the last texel
  or two of river would clip to zero depth and render as a dry gap.

### The carves

The DTM records a lake's **surface** flat at the water level (LiDAR gets no bed
return), and a river's channel is likewise only as deep as the DTM resolved it.
Neither leaves room for water in a depth renderer, so the tool cuts the bed down
and leaves the water surface where the ground is:

- **Lakes** (`--lake-bed terrain`, the default) get a bed that still passes for
  ground once the water is gone — the runtime drains lakes, and a flat floor at a
  fixed depth behind a uniform wall is obviously invented. The bed continues the
  land around the lake under the water (`kvterrain/lakebed.py`):

      depth = S · dmax · b · (1 − exp(−k · q / b))

  `q` is distance from the shore over the body's maximum (rounded at the
  centreline), so the deepest water is furthest from any shore, narrows are
  shallow and the bed rises to meet islands. `S` is the slope of the land around
  the lake — height gained per metre walked away from the water, read over a ring
  as wide as the lake's own max distance from shore and blended over the water —
  so a lake under cliffs is deep, one in a bog shallow, and the deepest point leans
  toward the steeper side. `k` (`--lake-slope-ratio`, 0.9) is the submerged slope
  at the shore as a fraction of the land's, and `b` (`--lake-bed-curvature`, 0.6)
  makes the floor ease off toward the middle without ever going flat. Both were
  calibrated against 130 NVE-surveyed lakes (`calibrate-lake-beds`): median error
  ×1.35 on max depth and ×1.28 on mean depth, where the same shape with a constant
  slope manages only ×1.64 and ×1.7.

  **NVE surveys come first.** About 690 lakes have one. Where the dataset carries
  contours or spot depths (re-referenced from the survey's water level to today's),
  the synthetic shape is multiplied by a smooth field fitted through them; where a
  survey gives only max and mean depth (Tunnsjøen: 222 m / 87 m), the shape is
  scaled to that max with a profile exponent that reproduces the mean. A survey is
  applied to its lake as a whole, across every body it falls into, and a lake mostly
  outside the region is not forced to a max depth it may not have here.

  **Noise never touches the shoreline.** It is multiplicative, `depth · (1 + a·n)`
  with `|a·n| < 1` (`--lake-bed-noise`, 0.35): zero depth stays zero, so the outline
  is exactly the polygon's, and positive depth stays positive, so no shoal reaches
  the surface. A fine detail term in metres roughens the shallows and fades with
  depth, bounded by 30 % of the local depth. Both are anchored to world
  coordinates. Closed hollows in a bed are allowed: a drained lake leaves water in
  them. `--lake-min-depth` (2 m) is still the floor for the smallest ponds, and
  `--lake-bed-max-depth` is an optional ceiling (none by default). On Lierne the
  deepest bed is Tunnsjøen at 225 m; the median body is a 2 m pond.

  **The scan decides where the water ends** (`--lake-shoreline`, on by default;
  `kvterrain/shoreline.py`). The NVE outline and the LiDAR disagree at every shore,
  and holding every outline sample on the waterline drew a line of zero depth all
  round each lake. Now each lake sample is sorted by the scan. Scanned water — flat,
  or level with flat water beside it — gets the modelled bed, its rim at least
  30 cm under the level. Scanned ground below the level is flooded as it is, and
  enclosed low ground just outside the outline joins the lake. Scanned land above
  the level within 15 m of the outline stops being lake, so the shore follows the
  land's contour instead of the outline's staircase; further in, dry scan rising a
  metre above the level is an island and lower bumps (reeds and sedge on a boggy
  lake) are water. A sample is held on the waterline only where the lake would
  otherwise drain: beside ground below the level, a river, another lake or the map
  edge. On Lierne about 1.2% of the lake area becomes shore (the median lake loses
  10% of its outline, nearly all in the edge strip), and the water audit improves:
  4 lakes without a node and 4 above their spill.

  **Rivers run on into their lakes** (`--river-mouths`, on by default;
  `kvterrain/rivermouth.py`). The bed above treats a river mouth as shore, which
  left a line on the waterline across every channel and a lake shallower than the
  river for the next 10 m. So each river's channel is continued along its polyline:
  the river's depth at the mouth (capped at its order's modelled depth), widening
  into a delta at inflows and a funnel behind outlets, fading out over about twelve
  channel widths. It only ever lowers the bed. Every shore ring stays on the
  waterline — it is the shoreline, and it is what holds each lake at its level in
  the depression hierarchy — except an inlet's throat: the lake backs up the
  inflow's trench until the bed rises above its level, as a real lake does. A
  throat stays shut only if that flood escapes (reaches the map edge, or runs
  more than 1.5 km), since then the lake would drain. An outlet opens onto a
  **riffle**: the river's first samples are raised to a crest just above the
  river's own bed (and above the rim of any real hollow in the lake bed, so the
  lake stays one basin), with the lake's level as the river surface over it. The
  lake's spill is then that river sample, and the depression hierarchy holds the
  lake at its spill (outflow heads were removed: the export is base ground, so a
  lake's outlet is ground at its level). On Lierne 1 488 of 1 573 inlets and 827 of
  1 159 outlets open (riffles a median 1.4 m deep).

  `--lake-bed ramp` restores the legacy carve: a straight ramp at
  `--lake-shore-slope` (1.0 m per m) down to `--lake-max-depth` (20 m), flat from
  there inward, sized only so the renderer reads the water as opaque.
- **The sea** arrives as a flat 0 m with no seabed. Once the ocean is classified, the
  same terrain model carves a bed under it (whatever `--lake-bed` is), with two
  differences: there are no surveys, and the map edge is open sea, not shore. Land
  and the coastline keep their heights. The depth has no ceiling unless
  `--lake-bed-max-depth` sets one.
- **Rivers** are not cut by the export. heights.atlas is base ground: on the
  river mask (each centreline buffered to its width, all samples touched, plus
  the N50 river areas) the ground is the river's level, lowered or lifted to it,
  so base ground holds no channel shape, except where the scan stands more than
  twice `--river-bank-tolerance` above the channel's measured water (a bank or a
  cliff face the mask laps onto), which keeps its height. The
  runtime cuts the trench: a line river's to rivers.bin `z` = level − depth, an
  area river's by river_area_beds.bin, deepest along the middle and feathering
  out at the banks (`bathymetry.river_cross_section_depth`), as deep as the
  river's modelled discharge says —
  `2.0 · Q^0.3` m, clamped to 0.5–5 m, × `--river-depth-scale` — and as wide as its
  channel. On Lierne a headwater stream stays at the 0.5 m floor, a lake inlet or
  outlet (0.1–0.5 m³/s) is 1–1.6 m deep and the largest rivers (about 13 m³/s)
  about 4 m. The textbook `0.3 · Q^0.4` left nearly every river 0.5–0.8 m deep,
  too shallow to read through the water. `--river-depth-model order` restores the legacy
  table by stream order (1.5 m for a headwater stream to 11 m for an order-8 trunk),
  which made a 6 m wide river 5.5 m deep.

  **River widths come from N50 where it has them** (`--river-n50-widths`, on by
  default; `kvterrain/riverwidth.py`, data fetched by `kvterrain/n50.py`). The
  discharge model is right for streams and made the trunk rivers a uniform 5–15 m
  ribbon where Kartverket's N50 maps them as 15–57 m wide water areas (Lierne,
  median 28 m). Each river vertex now gets a visual width: across N50's river area
  where there is one (smoothed along the river, tapered back where the area ends,
  and the mask clipped to the area so a confluence cannot spill past the banks), the
  discharge width held to N50's width class on its centrelines (under 3 m, or
  3–15 m), and the discharge width elsewhere. The river mask, carve, level and
  mouths all use it, and it ships per vertex in `river_widths.bin` beside an
  unchanged `rivers.bin`, whose `width_m` stays the hydraulic width. The runtime
  needs `docs/runtime-spec-river-widths.md` to draw it; without it the wide
  channels are carved but stamped at the hydraulic width. Where the width comes
  from an N50 area the line is moved to the middle of that area, and each width is
  capped so a circle of it stays inside the area, so the runtime's stamp never
  spills past a mapped bank by more than a few metres.

  **Streams are moved onto the channel the scan shows** (`--river-thalweg-snap`,
  on by default; `kvterrain/thalweg.py`). NVE's lines come from N50 (position
  accuracy about 20 m) and often run a few metres up a valley side. The downhill
  bed then had to drop the water to the lower bank and trench the hillside to
  hold it: on Lierne 1 000 km of channel sat more than 1 m below the ground under
  its own line. Each vertex now moves up to 15 m sideways, along the line's
  normal, to where the ground stands least above its lower bank, as a smooth
  shortest path per segment, with junctions kept joined and lake and wide-river
  vertices left alone. That leaves 300 km over 1 m, and the median drop of the
  water below the ground under its line goes from 0.43 m to 0.13 m.
  `rivers.bin` carries the moved vertices; `geom_hash` still identifies the
  mapped run.

  **Side channels from N50's river areas** (`--river-side-channels`, on by
  default; `kvterrain/riverbranch.py`). NVE maps one line per river, so where a
  river splits round islands or fans into a lake over several mouths, the line
  follows one channel and N50's area holds them all. Ågardselva narrowed to a
  third of its width 230 m above Skjeldbreivatnet, where two of its three mouths
  left it, and 18% of Lierne's N50 river area was undrawn. Each undrawn piece
  that leaves a drawn river and rejoins it (a side arm), or ends in the lake that
  river runs into (a delta channel), gets a line down its middle: the cheapest
  path through the piece at 1 m, with a cost that falls with the distance to its
  banks, smoothed, joined to the river as a Y, and as wide at each vertex as the
  piece. It is a segment of its own with no graph links, carrying `branch_of`
  (`river_branches.bin`): the segment and vertex it leaves, its share of that
  segment's flow, `w_b² / (w_t² + Σ w²)` over the river alongside and every channel
  beside the same reach of it, and where it rejoins. Its level
  runs evenly from the river's at the split to the river's at the rejoin, or the
  lake's. On Lierne: 92 side arms and 2 delta channels, 25.4 km, and the undrawn
  share of the N50 river area falls from 18% to 13%. Pieces with one
  contact (bulges, backwaters, pools) are not traced yet. The runtime needs
  `docs/runtime-spec-river-branches.md` for a side channel to dry with its
  river; without it a side channel keeps its exported flow.

- **Bank-capped downhill river profile** (`--downhill-river-bed`, on by default).
  Before base ground is set, each densified centreline samples the lowest dry bank
  at the runtime-visible carved-strip edge and one texel beyond. That edge is
  `max(modelled half-width, half a texel) + 0.70711 texel`, matching the runtime
  stamp rather than reading inside the strip the exporter lowers. Its raw ground is capped there,
  made downstream-only across graph links, and smoothed with a symmetric box
  mean whose half-window is the channel half-width (clamped to 2–6 vertices).
  Capping and a second running minimum after the mean ensure the ordinary profile
  never rises or leaves its banks. A downstream-first pass makes confluences accordant
  and grades lake inlets at no more than 0.3 m/m. At a below-lake inlet the lake
  expands as a flat backwater upstream, across segment links, until it meets a
  river point already at or above lake level. The lake is authoritative there,
  so the flooded mouth may be deeper than the ordinary bank cap allows. The bed
  is always `level − depth`, so every level lowering carries its trench with it.
  Base ground follows the level on the whole buffered centreline, so a 2–3 m
  stream that rasterises to a gappy mask is still continuous. An outlet
  channel lower than a lake's inflow may therefore cut the lake's rim — accepted
  (owner's decision, 2026-09-17). On Lierne: the level and bed were lowered at
  1.45 M of 4.48 M vertices (median 0.07 m, max 59 m); rises along the polylines'
  own samples went from 21.0 % of open-channel steps to 1 step in 3.28 M.
  A ridge is not cut through: where the profile would run more than 5 m below
  the ground for more than 40 m (a line drawn over a hill, not a road
  embankment), the ridge's upstream flank keeps its own fall and the profile
  starts afresh at its crest. That leaves a pit behind the ridge instead of a
  canyon through it (Lierne: 20 ridges; the deepest cut went from 28 m to 14 m).
- **Lakes ramp up at the map edge** (`--lake-edge-is-shore`, on by default). The
  lake carve's distance-to-shore used to see only shore inside the array, so a
  lake the export boundary cuts through was at full depth right at the edge
  (Lierne: 26 lakes, 3 796 edge samples, median 20.0 m). Every edge sample is an
  outlet in the depression hierarchy, so such a lake would drain off the map
  through its own floor. The map edge now counts as shore: the bed ramps back up
  to the waterline there (Lierne: median 0.005 m at the edge).
- **Lake shorelines are watertight diagonally** (`--lake-shore-8-connected`, on by
  default). The ramp is measured with a Euclidean distance, so the zero-depth
  waterline sat only on samples with a dry 4-neighbour; a sample whose only dry
  neighbour is diagonal is √2 cells from shore and was carved 2.07 m deep. The
  depression hierarchy is 8-connected, so wherever that diagonal ground lies below
  the lake level the lake drained through the corner. On Lierne that single
  artefact was behind about 1 580 of the lakes the audit had standing above their
  spill, each by up to exactly 2.08 m. Every lake sample with any dry 8-neighbour
  now sits on the waterline, and lake bodies for the minimum-depth floor are
  8-connected too, so a diagonal sliver is not stepped 2 m deep at the shore.

The river trench and the legacy lake ramp are not bathymetry; they exist to give
the renderer enough depth to read opaque. (If your engine compresses height, e.g.
1:5, size them so they still clear your opaque threshold after compression: 20 m →
4 units at 1:5.) The terrain lake bed is modelled, or surveyed where NVE has it.

**Shoreline snap.** An NVE outline and a Kartverket LiDAR block are independent
products, so the polygon boundary lands *near* — not on — the flat plane the flight
recorded for that lake, and it is then rasterised centre-in-polygon on top of that.
The leftover ring, one or two texels wide, IS the lake's own water surface and would
be classified as dry land: it keeps its flown height while the lake beside it is
carved to the authored level, so it renders as a raised rim tracing the true
shoreline just outside the water. `--lake-snap-px` (default 2) lets a lake claim
those samples back — only samples within a couple of texels whose height is within
0.35 m of that lake's own flown surface, so real bank stops the growth immediately.
On the export that showed it, Kroktjønna went from 855 such samples rendered as land
to 50, and its mask grew 9.6% to match the real shoreline.

**Islands** — holes in a lake polygon — are rasterised **as lake**, so the water
surface runs underneath them continuously, but their DTM height is left alone and
they act as shore for the depth ramp. `depth = max(0, level − terrain)` then hides
the surface again wherever the island stands above the water. Without this, the
half-texel misalignment between a hole boundary and the sample lattice leaves a
one-texel dry moat around every island. `--keep-lake-holes` restores the old
behaviour.

### Depression hierarchy and water audit

WATER_REDESIGN.md §4.2 and §4.4, first milestone. Built by `process` when water
is processed and `--hierarchy` is on (the default); `kvterrain/hierarchy.py` and
`kvterrain/wateraudit.py`.

**The hierarchy is built on `heights.atlas` level 0 as packed** — the u16 codes,
not the floats. Unpacking is monotone, so this is exactly the hierarchy a reader
of the atlas gets, and every stored `floor_code` / `spill_code` compares exactly
against it. Nothing may touch the heights after it is built.

- **Pits** are maximal 8-connected sets of equal-code samples with no strictly
  lower neighbour and no map-edge sample. A flat that drains anywhere is not a pit
  (one code step is ~1.5 cm on Lierne, so flats are everywhere).
- **Priority-Flood** (Numba; one FIFO bucket per code, seeded with every pit and
  every edge sample in raster order) labels each sample with the pit it drains
  into. The first time two regions touch across already-flooded samples is their
  lowest saddle, so merges happen during the flood with a union-find (Barnes,
  Callaghan & Wickert 2020, implemented from scratch).
- **Every map-edge sample is an outlet** into the root, node 0 ("off the map"):
  an inland export has no other sensible choice. Cropped lakes are protected by
  the lake edge ramp above.
- Lierne (8193², 5 m), all defaults: 227 762 leaves, 268 466 nodes, 3.4 s for the
  hierarchy, under a second for `validate-hierarchy`. The design doc's "about
  324 000 leaf pits" was measured with a looser pit definition; with every
  redesign switch but the hierarchy off, this definition gives 250 304.

**`hierarchy.bin`** — a 40-byte header (`KVDEPH01`, version, header_bytes,
record_bytes, node_count, leaf_count, samples_x, samples_y, connectivity = 8) and
one 52-byte little-endian record per node:

| offset | field | type | meaning |
| ---: | --- | --- | --- |
| 0 | `parent` | u32 | `0xFFFFFFFF` on the root |
| 4 | `overflow_to` | u32 | the node across the saddle when it merged (its sibling); 0 for children of the root |
| 8 | `floor_cell` | u32 | lowest sample; cell index = row × samples_x + col, row 0 north |
| 12 | `spill_cell` | u32 | the sample on this node's side of its lowest saddle |
| 16 | `outlet_cell` | u32 | the neighbour across that saddle |
| 20 | `cell_count` | u32 | samples labelled with this node (leaves and root only) |
| 24 | `subtree_cells` | u32 | samples in its subtree; area = × spacing² |
| 28 | `floor_code` | u16 | exact, in `heights.atlas` units |
| 30 | `spill_code` | u16 | max of the codes at `spill_cell` and `outlet_cell` |
| 32 | `floor_m` | f32 | |
| 36 | `spill_m` | f32 | NaN on the root |
| 40 | `authored_level_m` | f32 | the matched lake's level, NaN if none |
| 44 | `lake_id` | u16 | `lakes.json` lake id, 0 = none |
| 46 | `flags` | u16 | leaf, has_spill, spills_off_map, outlet_ocean, authored_lake, minor (bit 7 was head_capped and is now unused; bit 6 is the runtime's) |

Ids: 0 root, 1…leaf_count leaves (raster order of their first sample), then
internal nodes in merge order, so every parent id is greater than its child's
except under the root and ascending ids walk the tree bottom-up. Readers must take
`record_bytes` from the header so fields can be appended later. `minor` marks
nodes shallower than 0.5 m or smaller than 250 m² (kept in the tree, not worth
displaying). `manifest.hierarchy` repeats the layout, the flag bits and the
thresholds.

**`labels.atlas`** — little-endian **u32**, 4 bytes per sample: the leaf the
sample drains into, 0 for samples that drain straight off the map. Coarse levels
take the label of the **lowest child** (by that level's `heights.atlas` code) in
the same corner-anchored 3×3 gather `water_id` uses, ties to the lower label, so
the whole pyramid can be recomputed from the export alone — which
`validate-hierarchy` does.

These labels are the Priority-Flood depression partition, **not D8 catchment
accumulation**. `cell_count` counts samples carrying that exact label (only leaves
and the root have any); `subtree_cells` sums those partition cells through the
depression tree. Neither is the upstream contributing area of a node or river.

**`flowdir.atlas`** — level 0 only, one **u8** per sample in the same dense,
north-up, row-major tile order as the other atlases. It deliberately has one
level; `manifest.flow_direction.levels == 1`. Codes are `0 = terminal`, then
clockwise `1..8 = N, NE, E, SE, S, SW, W, NW`. Every map-edge sample is a zero
terminal. On a strict slope the pointer takes the steepest D8 descent, comparing
integer `drop²/distance²`, with ties to the lower direction code.

An 8-connected equal-code flat is resolved by seeding its edge samples and its
samples with a strictly lower neighbour, sorting those seeds by row-major cell
index, then running a multi-source FIFO breadth-first walk whose neighbours are
visited in direction-code order; first reach wins. A closed flat instead uses
its lowest row-major sample as its sole terminal. The field is built from
level-0 packed `heights.atlas` codes, so there is no floating-point elevation
comparison for Terraform to reproduce.

**`catchments.bin`** — one f64 square-metre value per hierarchy node. Its
24-byte header is `<8sIIII>`: magic `KVCTCH01`, version, header bytes, record
bytes (8), and node count. Payload record `i` belongs to hierarchy node `i`.
A leaf receives the area of every level-0 source sample whose D8 chain ends at
that leaf's pit, including the terminal sample; membership is by flow, not by
the Priority-Flood label count. An internal node is exactly the sum of its
immediate children. Root additionally includes the trees that terminate
directly off-map, so its value is the area assigned to the whole sample lattice.
The canonical descriptors are `manifest.flow_direction` and
`manifest.hierarchy.catchments`.

**`hypsometry.bin`** — fixed-size little-endian records indexed by hierarchy node
id. The 32-byte header is `<8sIIIIII>`: magic `KVHYPS01`, version, header bytes,
record bytes, node count, samples per node (64), and lower-block sample count
(48). Each 260-byte record is `max_code:u16`, `flags:u16` (`bit 0 = valid`),
then 64 cumulative flooded areas in square metres as f32. Record 0 (the root) is
invalid; every other node is valid.

The sample axis is absolute `heights.atlas` u16 elevation, derived from the node
record rather than stored: 48 inclusive integer-half-up samples from
`floor_code` to `spill_code`, then 16 samples after the lower block from the
spill toward the subtree's `max_code`, inclusive of `max_code`. Interpolation is
piecewise linear in absolute code, zero below the first sample and constant
above the last; duplicate codes use the rightmost value. Leaf curves come from
level-0 packed heights and labels. An internal curve is the sum of its immediate
child curves at its own absolute samples, with children in ascending id order,
f64 accumulation and f32 storage. This exact rule is what lets Terraform compose
a rebuilt parent from untouched children. `validate-hierarchy` independently
rebuilds every record from the shipped atlases and child curves and requires
bit-for-bit equality.

**`water_audit.json`** — the authored water checked against the hierarchy, with
UTM coordinates. A summary also goes into `manifest.water_audit`.

- **Lakes.** From the leaf under most of the lake's mask, climb the tree through
  every node spilling below the lake's level (or at it, within tolerance); at each
  node the pool up to `min(level, spill)` is flooded and compared with the mask,
  and the best overlap is the lake's node (written into `hierarchy.bin`). Status:
  - `ok` — the level is at or below the node's spill (tolerance 0.05 m plus one
    height step);
  - `level_above_spill` — above the spill, with `excess_m` measured from it, the spill location and `spill_through`: `river_channel`, `land`,
    `other_lake` or `map_edge`;
  - `below_spill_regulated` (report only), `no_node`, `no_level`.
- **Rivers.** The historical audit still uses direct steepest descent on packed
  heights from each segment's first open-channel vertex. A walk that gets within two
  samples of a lake has reached it. Findings: `pit` (listed from 0.5 m deep,
  shallower ones counted) and `leaves_corridor`.
- **Unexplained depressions.** Deep (≥ 2 m), large (≥ 5 000 m²), no lake in or
  around them, outermost only, ranked by area × depth. One that spills into a
  matched lake at or below that lake's level joins the lake (typically an inflow
  trench carved below the lake level) and is only counted. Geometric only until
  geometric ranking is retained for continuity even though node catchments now ship.

**A node's ceiling is its spill.** The export is base ground (a river's ground
is its level where the scan stands higher), so a lake's outlet is ground at its level and nothing
extra is carried over the spill. Records are 48 bytes; earlier exports had an
`outflow_head_m` at offset 48, which readers taking `record_bytes` from the
header skip.

**Lierne, all defaults:** 2 173 of 2 180 lakes `ok`, 1 regulated, 2 with no
node, 4 above spill (two by 5 m and 9 m over land, two over a neighbouring
lake at a different level). The ~1 190 lakes that once looked held above their
spill were leaking through diagonal shore corners (see [The carves](#the-carves)). River
pits ≥ 0.5 m: 3 504 (34 445 shallower); rivers leaving their corridor: 1 493;
unexplained depressions: 796, plus 374 that join a lake. For comparison, with
the downhill bed off (and before the shoreline fix) there were 8 416 river pits
and 878 depressions.

### Design decisions worth knowing

- **Surface, not depth, is baked.** Depth is a property of water + terrain, so it
  breaks under terrain edits; surface (moh) is a property of the water alone. Bake
  the surface and the runtime re-derives depth from whatever terrain is current —
  so an edited or streamed-over channel stays consistent with no reseed.
- **Flow direction from geometry.** ELVIS polylines are digitised downstream, so a
  segment's bearing comes from its vertex order — no dependence on attribute names.
- **River width & depth are modelled.** ELVIS has no width or discharge, so channel
  width (pixels seeded) and carve depth are heuristics keyed on Strahler order
  (`manifest.water_surface.width_model`, scaled by `--river-width-scale`). A river's
  rendered depth is a modeled constant; its surface _is_ the real terrain.
- **Depth is carved, never raised.** Both water types put the surface on the ground
  and cut the bed beneath it. Raising a surface above the terrain instead — which
  is how river depth used to be produced — guarantees a water column at the price of
  water standing proud of the landscape, which is exactly what it looks like.
- **A water surface is a level, not a copy of the ground.** Lakes get one level per
  lake; rivers get one level per channel cross-section, from the centreline. Any
  rule that gives each _sample_ its own surface height paints water onto terrain —
  the same artefact whether the surface floats above the ground or sits on it, and
  most visible where the ground is steepest.
- **Priority is lake > river > ocean > dry** at any overlap, at every level.
- **Two different pyramids.** `water_id.atlas` uses a **categorical** downsample
  (highest-priority class in the 3×3 neighbourhood wins, so thin rivers survive
  to the coarsest level). `surface.atlas` uses a **water-only** downsample: a
  parent is water if **any** child is, and its surface is the **min over water
  children** (the conservative spill level). This is what keeps thin rivers and
  small lakes visible at the coarse fallback resolution instead of averaging into
  their banks.
- **Rivers are also kept as polylines.** Rasterising a river destroys its flow
  direction, its connectivity and its links to lakes, so `rivers.bin` keeps them:
  densified vertices with bed `z` and surface `level`, upstream/downstream links
  and lake spans. `level` is a shaped centreline profile: capped at the lowest dry
  bank, downstream-only, smoothed with a symmetric box mean, accordant at
  confluences and graded onto lake levels. The raster is spread from those same
  vertices, so the two share one source rather than quantising the profile through
  a nearest-pixel readback.
- **Same shared-edge guarantee.** All atlases are sliced from one assembled array
  per product, so adjacent edges are bit-identical and mutually aligned.

`manifest.water_surface` records the surface encoding, the `65535` sentinel, the
runtime depth formula, the width model, attribution and the lake level and carve
reports. `manifest.water_id` records the class/identity encoding.
`manifest.water_vector` names the polyline products and carries their validation.

### Water source & limits

- Fetch: **ArcGIS REST `/query?f=geojson`** on
  `kart.nve.no/enterprise/rest/services/Elvenett1` (layers `2` elvenett, `1`
  hovedelv) and `.../Innsjodatabase2` (layer `5`). NVE migrated all their map
  services to this cloud host in Dec 2025 — the old `nve.geodataonline.no` no
  longer resolves (the domain was retired; see NVE's
  [migration notice](https://www.nve.no/kart/nytt-om-gis-api/nye-url-er-for-alle-nve-s-karttjenester/)).
  If the endpoints move again, browse `kart.nve.no/enterprise/rest/services` and
  update `RIVER_SERVICE` / `LAKE_SERVICE` at the top of `kvterrain/water.py`.
  The server reprojects to the plan's UTM zone via `outSR`; results page at up to
  2000 features.
- Attribute field names (stream order, lake number/name/area, **`hoyde`**) are
  **not contractually stable**. Every attribute read is optional with a graceful
  fallback; candidate names live in constants at the top of `kvterrain/water.py`
  (`RIVER_ORDER_FIELDS`, `LAKE_*_FIELDS`, `LAKE_HOYDE_FIELDS`) — adjust there if a
  query returns empty attributes. Flow direction and geometry don't depend on
  attributes and will still be correct; a lake missing `hoyde` falls back to a DTM
  shoreline estimate.
- No API key; open data. Be polite with concurrency: the default of 4 in flight is
  enough to hide one slow response behind the others.

---

## Unity import notes

The atlases are for a runtime that reads tiles by byte offset, not for Unity's
terrain importer. A single tile is nonetheless exactly the raw 16-bit layout
Unity's terrain RAW import expects, so one can be cut out with
`core.atlas_tile_offset` and imported by hand:

- **Bit depth:** 16-bit. **Byte order:** Windows / little-endian.
- **Resolution:** `tile_samples` (129 by default).
- **Flip:** rows are written **north→south**; use Unity's RAW vertical-flip toggle
  (or the manifest's `"row_order": "north_to_south"` if you load bytes yourself).
- **Vertical scale:** map packed `[0,65535]` → `[height_min_m, height_max_m]`. In a
  `TerrainData`, set height `size.y = height_max_m − height_min_m` and offset the
  object by `height_min_m`.
- **Horizontal placement:** there is no per-tile table. Tile `(x, y)` at level `L`
  covers `tile_cells × leaf_spacing_m × 2^L` metres per side, measured from
  `origin_utm` (the south-west corner): `x` counts east and `y` counts **north**,
  so `y = 0` is the southernmost row of tiles even though samples inside a tile run
  north → south (see `north_up_tile_slice` in `kvterrain/core.py`).

Because tiles share edges, neighbouring patches line up seamlessly at matching
levels (or morph CDLOD-style at the shared edge).

**Water** (`surface.atlas`, `water_id.atlas`) is data for the runtime water
system, not Unity terrain layers. It shares the height atlas's layout, row order
and offsets, so the same placement logic applies.

- `water_id.atlas` is categorical — sample it **nearest-neighbour**, never
  bilinear.
- `surface.atlas` is a scalar height field — it can be filtered like height, but
  **do not let filtering blend the `65535` sentinel** into real water. Gate on the
  sentinel (or on `water_id != 0`) first.
- Runtime depth for any water sample is `max(0, surface_moh − terrain_moh)`. If
  your engine applies a vertical scale to terrain height (e.g. 1:5 compression),
  apply the **identical** scale to the unpacked surface before subtracting — the
  surface is packed in the same moh space as the heights precisely so the two are
  comparable.
- `hoyde` is a reference level and the DTM is a single-day capture, so a lake's
  waterline won't trace the DTM contour to the centimetre — expect a thin shore
  ring that may read slightly wet or dry. `max(0, …)` handles it; it's data, not a
  bug. Measured over a Lierne block, `hoyde` sits above the LiDAR shoreline on
  about 11% of shore samples, by up to 0.92 m. That is **deliberately not
  corrected**: the alternative — pulling `hoyde` down to the DTM — is metres wrong
  on any regulated lake, where the flight caught the reservoir drawn down. A
  sub-metre shore ring is the cheaper error, and the first texel of the shore ramp
  feathers it. Only a `hoyde` more than 2 m above practically the whole shore is
  corrected (see [Water surface](#water-surface-surfaceatlas)).

---

## Files

**The split**

- `kvterrain/fetch.py` — **stage one**. The only module that talks to the height
  and water services on its own account. Assembles the lattice, pulls the NVE
  vectors, writes a dataset, stops. Also holds the single copy of the synthetic
  demo surface (it used to exist verbatim in both `cli.py` and `app.py`).
- `kvterrain/dataset.py` — the intermediate format: `Lattice` (the sample grid,
  and which tilings it supports), `Dataset` (read one), `write` (write one),
  `list_datasets`, plus the municipality name suggestion.
- `kvterrain/process.py` — **stage two**. The whole post-fetch sequence —
  rasterise, repair, snap, resolve levels, river surface, trace rivers and
  enforce the downhill bed, carve, pyramid, water id, polylines, depression
  hierarchy, audit, pack — with staged progress and per-stage timings. It began
  as `core.run_export`'s second half.
- `kvterrain/exports.py` — the only module that opens a finished export from the
  OUTSIDE: reassembles a pyramid level from an atlas by computed byte offset,
  unpacks it, and holds the three checks (`check_atlas`, `check_water`,
  `check_against_point_api`) that both the CLI and the Exports page run.
- `kvterrain/runlog.py` — the per-dataset `runs.jsonl`: each process run's
  settings paired with the outcomes they produced.

**The engine**

- `kvterrain/core.py` — headless height engine (plan, fetch, assemble, pyramid,
  slice, pack) + the shared `north_up_tile_slice` used by every tile packer, and
  the dense-atlas offset arithmetic that IS the format contract. `run_export` is
  now a thin fetch-then-process wrapper for one-shot builds. No UI or Unity deps.
- `kvterrain/water.py` — water engine: fetch NVE rivers/lakes (`fetch_water_geojson`
  returns them raw, for the dataset; `fetch_water_features` parses), rasterise
  onto the height grid, lake identity and levels, shoreline snap. Pulls in
  rasterio/shapely; imported lazily.
- `kvterrain/bathymetry.py` — resolves lake levels (published `hoyde`, else the
  LiDAR interior capped by a perimeter scan), the river cross-section rule the
  runtime cuts by, and the legacy straight-ramp lake carve.
- `kvterrain/lakebed.py` — lake beds: the terrain-continuation model, NVE surveys
  (contours, spot depths, max/mean) and world-anchored noise.
- `kvterrain/shoreline.py` — lets the scan decide where each lake's water ends
  (land, flooded ground, scanned water) and seals the lake only where it would
  drain.
- `kvterrain/n50.py` — fetches Kartverket N50 river centrelines and river areas for
  a region, municipality by municipality.
- `kvterrain/riverwidth.py` — a visual width for every river vertex from N50, the
  discharge width where N50 has none.
- `kvterrain/rivermouth.py` — continues each river's channel into its lake: delta
  at inflows, funnel behind outlets, with the leak check that decides which inlets
  may open.
- `kvterrain/lakecalib.py` — scores the synthetic bed against NVE-surveyed lakes
  and sweeps its parameters (`calibrate-lake-beds`).
- `kvterrain/watersurface.py` — computes the initial channel-level raster and the
  unified per-pixel water surface (lakes = `hoyde`, rivers = the shaped profile)
  and packs `surface.atlas`.
- `kvterrain/waterid.py` — per-pixel class + authored lake identity, packed into
  `water_id.atlas`.
- `kvterrain/rivernet.py` — the polyline network: tracing (densify, clip, order,
  lake spans, links) and sampling as two passes, junctions, validation,
  `rivers.bin` / `lakes.json` / `junctions.json`.
- `kvterrain/riverbed.py` — bank ceilings, symmetric profile smoothing,
  confluence/lake tie-ins and the raster spread.
- `kvterrain/hierarchy.py` — the depression hierarchy (Numba Priority-Flood),
  the label pyramid, `hierarchy.bin` and `labels.atlas`.
- `kvterrain/wateraudit.py` — lakes matched to nodes, river walks, unexplained
  depressions; `water_audit.json`.
- `kvterrain/preview.py` — hillshade, hypsometric, depth, signed-delta and water
  ramps; the dataset thumbnail. Presentation only, numpy + Pillow, no matplotlib.
- `kvterrain/cli.py` — `fetch`, `datasets`, `process`, `build`, `validate`,
  `validate-atlas`, `validate-water`, `validate-hierarchy`, `describe-services`. The three `validate*`
  commands print reports that `exports.py` produces, so the CLI and the UI check
  exactly the same things.

**Tests**

- `tests/` — pytest: synthetic hierarchy worlds with known answers, the hierarchy
  against brute force on random fields full of ties, the downhill bed (including
  a river through a pit), atlas and file round trips, and a small end-to-end
  export read back through every check.

**The UI**

- `app.py` — the router: one Streamlit process, three pages.
- `ui/fetch_page.py` — draw a rectangle, fetch it, store it.
- `ui/process_page.py` — pick a dataset, tune, run, look at what it did.
- `ui/exports_page.py` — open a finished export, preview it from its own bytes,
  run the checks.
- `ui/widgets.py` — shared formatting, dataset cards, map overlays, image panels.

## Known caveats

- Region **outer rim** height decimation is an edge-clamp approximation (interior
  is exact). Extend the rectangle slightly if you need the rim exact.
- Non-square regions produce a small **forest** of root tiles rather than one root;
  the pyramid stops when the smaller axis reaches a single tile.
- **Water attribute names** on the NVE services are best-effort. If a build reports
  0 lakes/rivers, all rivers come out the same size, or lakes lack a surface, the
  layer's field names likely changed — check the live REST layer and update the
  candidate lists in `kvterrain/water.py`.
- **Modelled river width & depth** are heuristics, not surveyed values. Tune
  `--river-width-scale` / the `width_by_order` table; width decides how many
  pixels a river seeds, how wide its level is flattened, and how wide the trench feathers.
- **Synthetic lake depth is a model**, calibrated but not measured: a typical lake
  lands within ×1.35 of its true max depth, one in ten is off by ×3 or more. Only
  lakes NVE surveyed are real, and only where the dataset carries the survey
  layers (`fetch-bathymetry` adds them to older datasets). The water audit matches
  a handful more tiny sliver lakes to no node than it did with the flat ramp
  (Lierne: 7 of 2 180, from 1); they were already borderline there.
- **River descent is enforced on the terrain and in `rivers.bin`.** With
  `--downhill-river-bed` (the default) the shaped level is carried in downstream
  order along the graph (see [The carves](#the-carves)), and `z` is that level
  less the channel's depth. With `--no-downhill-river-bed` the
  level is the measured ground under the centreline and DTM noise makes it step
  up, as before. The downhill bed also cuts through anything a mapped channel
  crosses — a road embankment included.
- **Confluences are accordant.** In a downstream-first pass, each tributary tail
  takes the main stem's level while the two channel widths touch, then approaches
  it at no more than a 0.3 grade. This prevents the nearest-centreline Voronoi
  boundary from drawing a level edge between the two surfaces.
- **Lake inlets are graded onto the lake.** A high inlet is lowered onto the
  authored lake level at the same maximum grade. A river arriving below the lake
  becomes a flat extension of the lake upstream until the profile meets water at
  or above lake level. That backwater propagates across segment links and may
  stand above an ordinary bank sample: the lake is authoritative at its mouth,
  and the existing lower river bed simply makes the flooded mouth deeper. The
  older raise-only raster tie-in remains as a guard, only in a river's own inlet
  or outlet band (a river that merely passes a lake keeps its level), while lake
  spans themselves carry the authored lake level. On base ground each centreline
  sits one height code below its own level (the rest of the river mask at the
  level), an invisible groove that steers a steepest-descent walk along the
  river; a line never rises downstream except on a barrier's climb, and where two
  meet or share a sample it takes the lower.
- **Coarse rivers fade.** A ~5 m channel in a coarse cell has its bed averaged with
  its banks, so `surface − coarse_terrain` shrinks and distant thin rivers render
  faint even though the surface field keeps the cell marked as water. Carving the
  channel instead of raising its surface made this start one level earlier: over a
  Lierne block, river samples still holding >0.25 m of depth went 100% / 74% / 35%
  (L0/L1/L2) under the old raise and 100% / 40% / 8% under the trench. `--river-depth-scale`
  is the knob if distant rivers matter more than close-up ones; the structural fix
  would be to re-apply the channel carve to each pyramid level, which is not done
  because it widens the trench to a whole coarse cell and pops as you approach.
- `hovedelv` is slightly generalised; where it deviates from `elvenett` you can get
  a faint double line. `--no-main-rivers` avoids it at the cost of the size signal.
- The NVE layer ids and attribute names can change without notice. After any
  fetch that looks wrong, run `validate` for height and `validate-water` for the
  water products, and use `describe-services` to check the live layers and fields.
