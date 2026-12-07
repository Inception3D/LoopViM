# Dataset preparation

The training recipe uses **22 sources: 13 WAI and 9 CUT3R/STream3R**. Validation
uses the same 13 WAI datasets with separate frozen validation selections. The
independent benchmark uses ETH3D, ScanNet++ and TartanAirV2-WB. Dataset acquisition,
conversion, and training-cache preparation are separate operations.

- [WAI downloads, environments and conversions](data/wai.md)
- [CUT3R/STream3R downloads and conversions](data/cut3r.md)
- [Official preprocessed evaluation data](data/benchmarks.md)
- [Dataset statistics: scene/frame counts, validation limits and training shares](data/statistics.md)

The reference prepared training mixture contains **198,154 scenes/sequences**
and **68,188,516 frame entries**. The statistics table separates the **8,843-scene
WAI validation pool** from its **551-scene validation-pass limit**, and lists
the three independent benchmark selections separately.

The exact dataset order, sampling parameters and repeat factors remain in
[`final_mix.yaml`](../src/dvlt/config/experiments/data/final_mix.yaml).
[`catalog.py`](../src/dvlt/data/preparation/catalog.py) describes all 25 source
IDs, official acquisition pages, required downloads and processing stages.
The packaged [selection manifest](../src/dvlt/data/preparation/resources/manifest.json)
records the SHA256 and count of each ordered split/sequence selection. These
resources are included in the installed package. No random split is generated
and no list is shortened to match the locally available scenes.

## Dataset provenance and software roles

Images, depths and camera annotations come from each dataset's original release,
under that dataset's access conditions. The projects below supply reused data
formats, preparation tools, readers or metadata conventions. The catalogue links
the original acquisition page for every source; software attribution is recorded
in [third-party notices](../THIRD_PARTY_LICENSES.md).

| Project | Role in this repository's data pipeline | Where it is used |
|---|---|---|
| MapAnything | WAI scene representation, conversion tools and WAI readers; distribution of the official preprocessed dense benchmarks. Required modifications are bundled here. | `third_party/map-anything/`, the `*_wai` sources, and the three benchmark sources. |
| CUT3R | Selected image/depth/camera preprocessing for CO3D, WildRGB-D, ARKitScenes, ScanNet, MapFree, TartanAir V1 and Hypersim; the preprocessed VKITTI2 asset route. | The separately installed `third_party/cut3r-preparation/` tools and processed layouts described in the CUT3R guide. |
| R3 | The compact MapFree covisibility metadata convention, plus OmniWorld-Game's native layout and camera/encoded-depth reading conventions. | MapFree H5 preparation and the local OmniWorld reader; see the package notices and the [OmniWorld source reference](data/cut3r.md#omniworld-game--omniworld_stream3r). |
| STream3R | Names the compatible non-WAI source family in the `*_stream3r` configuration IDs. | The release implements these readers in `dvlt.data.sources.datasets.stream3r_cut3r`; they do not import STream3R code or consume its pickle caches. |

The released mixture has two input routes:

- **13 WAI sources:** ASE, BlendedMVS, DL3DV, Dynamic Replica, MegaDepth, MPSD,
  MVS-Synth, Parallel Domain 4D, SAIL-VOS 3D, ScanNet++ v2, Spring, TartanAirV2-WB
  and UnrealStereo4K. They enter through the bundled MapAnything readers and
  LoopViM's WAI adapters. Validation uses separate selections from these sources.
- **9 non-WAI sources:** CO3D, WildRGB-D, ARKitScenes, ScanNet, MapFree,
  TartanAir V1, Hypersim, OmniWorld-Game and VKITTI2. They enter through this
  repository's processed-data readers and training adapter. OmniWorld follows
  R3's native-layout input route and preserves its extracted assets; it does not
  pass through WAI conversion. Sampling and caches use this repository's implementation.

Both routes feed the released data module, sampling and cache system. The exact
training mixture is defined by `final_mix.yaml` and the packaged selections.
The supported adaptations include public ASE V1, DL3DV `images_4` scaling, TAV2
bad-frame/matrix alignment and the 1024px UnrealStereo4K variant; follow the
per-source guides when reproducing these inputs. Software reuse alone does not
establish identical datasets, splits or training settings to an upstream model.
The three evaluation sources use the separately documented MapAnything dense
benchmark assets and protocol.

## Inspect before executing

Run the public interface from the installed training environment. It invokes
conversion tools through a separate interpreter when conversion is requested:

```bash
python -m dvlt.scripts.prepare_dataset list
python -m dvlt.scripts.prepare_dataset plan --dataset ase_wai
python -m dvlt.scripts.prepare_dataset download --dataset blendedmvs_wai \
  --raw-root /data/raw/blendedmvs --dry-run
python -m dvlt.scripts.prepare_dataset preprocess --dataset blendedmvs_wai \
  --raw-root /data/raw/blendedmvs/blendedmvs \
  --output-root /data/wai_data/blendedmvs --stage convert --dry-run
```

`list`, `plan`, and `--dry-run` do not download, preprocess or create caches.
Remove `--dry-run` to execute the explicitly selected operation. `--report`
optionally writes a JSON report. `--stage` selects one stage from the plan;
preprocessing defaults to all listed stages. `--scene` can be repeated for a
bounded conversion. Archive downloaders may only offer whole archives: a
scene-selective download is rejected when the source cannot provide it.

The **download root** contains upstream archives/extractions. The **conversion
raw root** is the dataset-specific directory inside that download; the WAI guide
lists these suffixes. `--output-root` always means one processed dataset, not the
parent containing every dataset. Raw inputs and generated outputs must be
separate, non-nested directories. Retain raw files because some converted assets
refer to them with symbolic links.

Use the official access procedure for gated sources, then supply the obtained
artifact URL if appropriate:

```bash
python -m dvlt.scripts.prepare_dataset download --dataset ase_wai \
  --raw-root /data/raw/ase --url "$DATASET_ARTIFACT_URL" \
  --filename ase_v1.zip
```

If the dataset publisher provides a SHA-256 digest, add `--sha256 HASH` to verify
both new downloads and cached files.

Use standard dataset login mechanisms and `HF_TOKEN` for authenticated Hub
access. Do not store tokens or signed links in repository files. Direct HTTP
transfers retain partial files and resume only when the server's entity identity
matches. Complete downloads record checksums; archive extraction refuses paths
outside its output, links, and conflicting files. Repeated extraction checks
complete output hashes. Failed stages do not receive completion receipts.
WAI `--overwrite` applies only to the selected generated stage. CUT3R outputs
are immutable: `--resume` checks a matching complete result; use a fresh output
for a different conversion. These tools never delete the raw dataset to save space.

## Paths and formats

Copy `.env.example` to `.env` and edit it before sourcing. The relevant roots are:

| Variable | Contents |
|---|---|
| `WAI_DATA` | Converted, original-resolution WAI dataset directories |
| `WAI_META` | Frozen `train/`, `val/`, `test/` scene-list files |
| `DVLT_CUT3R_ROOT` | Processed CUT3R/STream3R datasets |
| `DVLT_MAPANYTHING_UNREALSTEREO4K_ROOT` | Required width-1024 UnrealStereo4K variant |
| `DVLT_MAPANYTHING_UNREALSTEREO4K_COVISIBILITY_ROOT` | Corresponding original-resolution UnrealStereo4K scenes |
| `LOOPVIM_BENCHMARK_ROOT` | Separate dense benchmark scenes |
| `WAI_PROCESSING_PYTHON` / `CUT3R_PROCESSING_PYTHON` | Independent optional preprocessing interpreters |

WAI scenes contain `scene_meta.json`, RGB/depth assets and dense covisibility
under `covisibility/v0/`. New metadata uses scene-relative paths. WAI camera
poses are camera-to-world matrices in the OpenCV convention; conversions handle
source-specific coordinate and depth conventions. CUT3R layouts and depth units
vary by dataset; see the per-source guide. Never infer units from a plausible
looking depth range or rename one dataset variant into another's directory.

The formal UnrealStereo4K input is **width 1024**, RGB LANCZOS, nearest-neighbor
HALF EXR depth, and pixel-center intrinsic scaling. Retain the original-resolution
covisibility source. Full-resolution RGB is an optional data variant and changes
the training input; it is not the documented default.

Materialize the frozen WAI selections after conversion:

```bash
python -m dvlt.scripts.prepare_dataset preprocess --dataset ase_wai \
  --stage metadata --metadata-root "$WAI_META"
```

Repeat for each WAI source. This writes both training and validation lists and
refuses incompatible existing lists. CO3D and WildRGBD conversion receives the
packaged selected sequences/frames automatically. Keep tiny conversion fixtures
and their metadata in separate directories from formal caches.

## Check converted data

Use the actual released readers on a bounded number of scenes and frames:

```bash
python -m dvlt.scripts.prepare_dataset verify --dataset ase_wai \
  --split train --max-scenes 1 --max-frames 2
python -m dvlt.scripts.prepare_dataset verify --dataset ase_wai \
  --split val --max-scenes 1 --max-frames 2
python -m dvlt.scripts.prepare_dataset verify --dataset mapfree_stream3r \
  --output-root "$DVLT_CUT3R_ROOT/processed_mapfree" --max-frames 2
```

A report checks split identity, selected RGB/depth decoding, calibration, poses,
required modalities and applicable covisibility indexing. It fails on corrupted
selected files and missing required information. `--scene` selects a specific
scene and must belong to the requested fixed split; increase `--max-scenes` if
passing several scenes. These bounded checks do **not** certify all files,
physical units without source calibration, or formal training-cache readiness.
Use the conversion fixtures for numerical unit/convention checks and the full
cache/preflight stages for all configured training assets.

## Build training caches

After all processed data and metadata are present, source `.env` and inspect:

```bash
bash scripts/prepare_data.sh --dry-run
bash scripts/prepare_data.sh
```

The no-argument command retains the full CPU-only workflow:

1. Build or identity-check the TAV2 sparse covisibility graph, threshold **0.25**.
2. Inventory and fully decode/checksum the 13 WAI training sources.
3. Finalize and verify the readonly raw index, including bad-frame filtering.
4. Build the source-orientation manifest across all 22 training sources.
5. Build and verify deterministic validation samples for the 13 WAI sources.

`--stage graph|inventory|index|orientation|validation` runs one part of this
sequence; `--workers N` (or `DVLT_PREP_WORKERS`) controls CPU parallelism.
No-argument execution can take substantial CPU time and storage. It does not
start training and does not duplicate every training RGB/depth file in a cache.

The graph must match its source frame order, dense matrices, threshold and
version. Reuse computes SHA256 over the complete source matrices and graph;
targeted later stages perform this check first. It can therefore involve
substantial disk reads. Dry-run does not perform these checks.
A graph without verifiable source identity is not silently reused.
Prepare a new cache path or explicitly request `--rebuild-graph` for the generated
graph. A differently sized dense matrix must first be aligned using known source
frame IDs or recomputed; truncating its leading rows is not a valid repair.
See the WAI guide for dense frame-order provenance.

Keep these locations fixed throughout preparation and training:

- `DVLT_TRAIN_PREPROCESS_ROOT`: resumable inventory work.
- `DVLT_TRAIN_ASSET_CACHE_ROOT`: finalized raw indexes.
- `DVLT_SOURCE_ORIENTATION_MANIFEST`: SQLite source orientations.
- `DVLT_VALIDATION_CACHE_ROOT`: deterministic validation samples.
- `DVLT_TAV2_WB_COVISIBILITY_GRAPH_CACHE_PATH`: training sparse graph.

Cache fingerprints are computed from your resolved configuration and data roots.
Moving roots or changing data requires a matching fresh preparation; do not copy
fingerprints from another installation. Use identical resolved paths on all
training nodes. Avoid concurrent writers to the same work directories or SQLite
database. Close/checkpoint SQLite writers before copying databases.

Source orientation is the majority direction of non-square frames in a sequence.
Ties use the first non-square frame; all-square sequences are landscape. Retries
stay in the same direction bucket. No additional portrait probability is imposed.

## Support and provenance

The bundled CPU fixtures exercise conversion geometry, frozen order/splits,
corrupt/missing assets, restart behavior and output protection. MoGe, MVSAnywhere
and mesh rendering require external weights, compatible GPU dependencies and
resources; a successful command plan or CPU test is not evidence that those
heavy stages have executed successfully. Run their small-scene checks in your
preprocessing environment before bulk processing.

Tools derive from the pinned MapAnything, CUT3R and R3 revisions listed by
`prepare_dataset list`. Dataset terms and third-party code licenses remain their
own; see [third-party notices](../THIRD_PARTY_LICENSES.md). MapFree's existing H5
can be checked and reused; building a new one requires original pair metadata
and explicit filtering parameters. Its exact existing-cache reconstruction is
not asserted. Other sources follow the documented conversion and metadata paths.
