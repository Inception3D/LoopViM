# CUT3R-format training datasets

This guide covers the nine non-WAI sources in the released 22-source training
mixture. These sources use the `train` split; the training validation set is the
separate WAI13 protocol. Dataset files are not redistributed with the code.
Download original data through the official links below and retain each dataset's
access and usage terms. The preparation tools are adapted from
[CUT3R at 8bc15dc](https://github.com/CUT3R/CUT3R/tree/8bc15dc92a6d7fd92920b4ec81540d3dec7d3ecf)
and the MapFree metadata format from
[R3 at e345f11](https://github.com/KevinXu02/R3/tree/e345f1112fbc9c451d44c9c5aa22d9bfec2a954d).
Their licenses and original notices are retained in
[`third_party/cut3r-preparation`](../../third_party/cut3r-preparation).

## Environment and commands

The optional tools have a separate installation entry point. In your chosen
preprocessing environment, install the main release for CPU reader validation
and the required preparation extras:

```bash
python -m pip install .
python -m pip install './third_party/cut3r-preparation[all]'
export CUT3R_PROCESSING_PYTHON=/path/to/preprocessing/environment/bin/python
export DVLT_CUT3R_ROOT=/path/to/processed/cut3r
```

Use a separate environment if these extra dependencies do not belong in your
training environment. The base preparation tools need NumPy, Pillow, OpenCV,
SciPy, h5py and tqdm. CO3D additionally needs torch and matplotlib; WildRGB-D
needs matplotlib; ARKitScenes needs numpy-quaternion; Hypersim needs pandas and
matplotlib. The `download` extra contains huggingface-hub and gdown. MapFree's
initial COLMAP staging also uses the `colmap` executable. Installing preprocessing
tools does not replace the main package's editable source location.

Inspect the exact command before starting a full conversion:

```bash
python -m dvlt.scripts.prepare_dataset plan --dataset co3d_stream3r
python -m dvlt.scripts.prepare_dataset preprocess --dataset co3d_stream3r \
  --raw-root /path/to/raw/co3dv2 \
  --output-root "$DVLT_CUT3R_ROOT/co3d_processed" --dry-run
```

The root command accepts the formal dataset IDs listed below. It invokes
`cut3r_preparation.prepare` with the configured interpreter. `--scene` can be
repeated to test a few scenes; a small subset is not the complete training set.
The examples show fresh output directories. Successful conversion creates a
completion receipt. `--resume` verifies options and input file identities:
downloads continue using Hub/gdown resume support, and archive extraction checks
completed members before retrying incomplete files atomically. Conversion and
metadata stages restart from raw inputs; prior partial work is preserved in
a sibling `.partial.failed-*` directory. Completed outputs are reused only
when their hashes still match. Unidentified staging is rejected. Inputs and outputs must
be separate, non-nested directories. No source dataset is modified in place.

Each conversion checks the release reader's file layout, all selected paired
file paths and the first/last image, depth and camera in each sequence. Follow it
with the common sample check:

```bash
python -m dvlt.scripts.prepare_dataset verify --dataset DATASET_ID \
  --output-root /path/to/processed/dataset --max-scenes 2 --max-frames 2
```

This is a bounded reader check. The complete training inventory, bad-frame
filtering and cache construction remain the next step in [data.md](../data.md).
After converting a subset with `--scene`, pass the same scene keys to `verify`
and set `--max-scenes` to cover their count. CO3D and WildRGB-D retain the
complete supplied selection JSON in the output, including scenes whose assets
have not been converted. Their completion receipt records `coverage: bounded`
and the converted scene keys. Validation covers only those keys; the full
selection remains available for strict protocol identity checks. Reusing a
completed output with `--resume` requires the same scene scope and complete
selection identity. Use a fresh output directory for a different scope.

## CO3Dv2 — `co3d_stream3r`

Acquire [CO3Dv2](https://github.com/facebookresearch/co3d) with RGB, masks, depth,
frame annotations, sequence annotations and `set_lists/`. Keep the official
category/sequence layout. The root CLI materializes the packaged
`selected_seqs_train.json` and passes it to the converter; it does not draw a new
random set of sequences. An explicit `--selection-file` may be used for a
separate, intentionally different protocol.
The public `verify` command requires the packaged frozen selection, including
for bounded checks; it does not accept a filtered or custom selection as the
formal training protocol.

```bash
python -m dvlt.scripts.prepare_dataset preprocess --dataset co3d_stream3r \
  --raw-root /path/to/raw/co3dv2 \
  --output-root "$DVLT_CUT3R_ROOT/co3d_processed" --workers 4
```

Conversion retains the CUT3R 512px image-size rule and adjusts intrinsics after
cropping/resizing. Output consists of `selected_seqs_train.json` and
`<category>/<sequence>/images/frameNNNNNN.jpg`, camera NPZ files beside images,
and `depths/frameNNNNNN.jpg.geometric.png`. Camera NPZ keys are
`camera_intrinsics`, `camera_pose` (camera-to-world) and `maximum_depth`.
The reader restores depth as `uint16 / 65535 * maximum_depth`; this source does
not supply metric scale. Verification ID: `co3d_stream3r`.

## WildRGB-D — `wildrgbd_stream3r`

Acquire [WildRGB-D](https://github.com/wildrgbd/wildrgbd/) with per-category
`camera_eval_list.json`, `nvs_list.json`, and `scenes/<sequence>/` containing
`rgb/`, `depth/`, `masks/`, `metadata` and `cam_poses.txt`. Preserve the `scenes/`
component: packaged sequence keys are relative paths such as
`category/scenes/scene_001`, not flattened directory names.

```bash
python -m dvlt.scripts.prepare_dataset preprocess --dataset wildrgbd_stream3r \
  --raw-root /path/to/raw/wildrgbd \
  --output-root "$DVLT_CUT3R_ROOT/wildrgbd_processed" --workers 4
```

The root CLI supplies the frozen train sequence/frame selection. Conversion
uses the same 512px image-size rule as CUT3R. Outputs retain that sequence layout
with `rgb/NNNNN.jpg`, `depth/NNNNN.png` and `metadata/NNNNN.npz`. NPZ fields are
`camera_intrinsics` and camera-to-world `camera_pose`; uint16 depth is in
millimeters and the reader divides it by 1000. Verification ID:
`wildrgbd_stream3r`.

## ARKitScenes — `arkitscenes_stream3r`

Download the low-resolution raw [ARKitScenes](https://github.com/apple/ARKitScenes)
assets, including `vga_wide`, `lowres_depth`, `vga_wide_intrinsics`, and
`lowres_wide.traj`. Also download and extract the
[DUSt3R ARKitScenes pair archive](https://download.europe.naverlabs.com/ComputerVision/DUSt3R/arkitscenes_pairs.zip),
which contains split scene lists and per-scene `selected_pairs.npz`. The
high-resolution ARKitScenes depth subset is a different input variant.

```bash
python -m dvlt.scripts.prepare_dataset preprocess --dataset arkitscenes_stream3r \
  --raw-root /path/to/raw/arkitscenes \
  --pairs-root /path/to/arkitscenes_pairs \
  --output-root "$DVLT_CUT3R_ROOT/arkitscenes_processed"
```

This performs image/depth/camera conversion and sorted metadata generation.
Output `Training/<scene>/` contains `vga_wide/*.jpg`, `lowres_depth/*.png`, and
`new_scene_metadata.npz` with `images`, `intrinsics`, `trajectories` and `pairs`.
Camera trajectories are camera-to-world; depth PNG values remain millimeters.
Image sorting reindexes the sparse pairs consistently. The generation interval
is 5 seconds; the reader uses the retained pair scores for covisibility sampling.
Missing usable pair metadata is an error. Verification ID:
`arkitscenes_stream3r`.

## ScanNet v2 — `scannet_stream3r`

Apply for [ScanNet](https://github.com/ScanNet/ScanNet) access through its official
instructions, then obtain the approved v2 `.sens` scene collection and split
lists. Supply the intended training collection as the sensor input root. Do not
mix test sensors into that root and label them as training.

```bash
python -m dvlt.scripts.prepare_dataset preprocess --dataset scannet_stream3r \
  --raw-root /path/to/raw/scannet_training_sensors \
  --output-root "$DVLT_CUT3R_ROOT/processed_scannet" --workers 4
```

The default `all` operation consists of two distinct steps: `.sens` export to a
separate extraction directory, then CUT3R conversion to the final output. To
inspect or reuse the stages separately, use `--stage extract` or
`--stage preprocess` and pass the extracted root to the latter. The sensor
export preserves original JPEG bytes, exports ushort depth PNG, camera poses
and both intrinsic/extrinsic calibration matrices. The supported public format
is `.sens` v4 with JPEG color, zlib ushort depth and a depth shift of 1000.

Converted output is `scans_train/<scene>/{color,depth,cam}/`, with camera NPZ keys
`intrinsics` and camera-to-world `pose`. RGB is resized to the depth resolution
using the upstream LANCZOS rule; the reader converts depth millimeters to meters.
Nonfinite poses are omitted as in CUT3R. No `generate_set_scannet.py` output is
needed by this reader. Optional camera/pose-neighbor caches can be built after
data preparation. Verification ID: `scannet_stream3r`.

## MapFree — `mapfree_stream3r`

Obtain [MapFree training RGB and COLMAP data](https://github.com/nianticlabs/map-free-reloc),
then the MVS depth/sky-mask assets linked by the
[pinned CUT3R preparation guide](https://github.com/CUT3R/CUT3R/blob/8bc15dc92a6d7fd92920b4ec81540d3dec7d3ecf/docs/preprocess.md#mapfree).
The raw image root contains `<scene>/seq0` and `seq1`; the COLMAP root contains
the corresponding reconstruction models. Extract the depth/mask release into a
separate root with `<scene>/dense*/depth` and `sky_mask`.

A compatible existing compact H5 can be supplied directly:

```bash
python -m dvlt.scripts.prepare_dataset preprocess --dataset mapfree_stream3r \
  --raw-root /path/to/mapfree/train \
  --colmap-root /path/to/mapfree/colmap \
  --assets-root /path/to/mapfree_mvs_assets \
  --h5-source /path/to/cached_metadata_50_col_only.h5 \
  --output-root "$DVLT_CUT3R_ROOT/processed_mapfree"
```

COLMAP conversion uses separate staging and leaves raw reconstruction files
unchanged. Output is `<scene>/dense*/{rgb,depth,cam,sky_mask}/`, plus
`cached_metadata_50_col_only.h5` at the dataset root. Camera NPZ keys are singular
`intrinsic` and camera-to-world `pose`; depth is metric float NPY. Sky-mask names
match the RGB names, including `.jpg`. Existing reader-side 98th-percentile depth
filtering and the 400m limit are unchanged.

When original per-scene `metadata.pkl` is available, build the compact H5 with
an **explicit** group threshold instead:

```bash
python -m dvlt.scripts.prepare_dataset preprocess --dataset mapfree_stream3r \
  --stage metadata --raw-root /path/to/processed_mapfree \
  --metadata-root /path/to/mapfree_pair_metadata --min-group-size 64 \
  --output-root /path/to/new_mapfree_metadata
```

This metadata-only operation writes the H5 into the new directory; place it in
the processed dataset root before training. Alternatively, pass
`--metadata-root` and `--min-group-size` to the full preprocessing command in
place of `--h5-source`. The builder preserves anchor/neighbor ordering, writes
H5 arrays incrementally and records the chosen threshold.

Here, 64 is an example group-size threshold. To reproduce an existing cache's
training anchors, use its original pair metadata and filtering settings.
The filename `cached_metadata_50_col_only.h5` does not encode the threshold.
Verification ID: `mapfree_stream3r`.

## TartanAir V1 — `tartanair_stream3r`

Use the [TartanAir V1 download tools](https://github.com/castacks/tartanair_tools)
and retain `<environment>/<Easy|Hard>/<trajectory>/image_left`, `depth_left` and
`pose_left.txt`. Only the left camera is consumed. The separate WAI TAV2-WB source
is not a replacement for this source. Optical flow and flow masks are not needed.

```bash
python -m dvlt.scripts.prepare_dataset preprocess --dataset tartanair_stream3r \
  --raw-root /path/to/raw/tartanair_v1 \
  --output-root "$DVLT_CUT3R_ROOT/processed_tartanair"
```

Output retains environment/difficulty/trajectory paths and contains
`NNNNNN_rgb.png`, `NNNNNN_depth.npy` and `NNNNNN_cam.npz`. Original RGB/depth
files are copied unchanged; camera conversion retains CUT3R's axis convention.
NPZ fields are `camera_intrinsics` and camera-to-world `camera_pose`. Depth is in
meters. Reader-side 98th-percentile filtering and invalid depths at or above
1000m remain unchanged. Verification ID: `tartanair_stream3r`.

## Hypersim — `hypersim_stream3r`

Download [Hypersim](https://github.com/apple/ml-hypersim) scenes and metadata.
Keep `metadata_camera_parameters.csv` at the raw root. Each scene needs its
`_detail/metadata_scene.csv`, `metadata_cameras.csv`, camera keyframe position and
orientation HDF5, and matching color, depth-meters and render-entity-ID HDF5
under `images/`.

```bash
python -m dvlt.scripts.prepare_dataset preprocess --dataset hypersim_stream3r \
  --raw-root /path/to/raw/hypersim \
  --output-root "$DVLT_CUT3R_ROOT/hypersim_processed" --workers 4
```

Output is `<scene>/<camera>/*_rgb.png`, `*_depth.npy` and `*_cam.npz`.
The processor retains upstream tone mapping, camera orientation conversion,
scene translation scaling and ray-distance-to-camera-Z conversion. NPZ keys are
`intrinsics` and camera-to-world `pose`; output depth is metric. The reader's
explicit broken-scene exclusions remain in force; no additional random split is
introduced. Verification ID: `hypersim_stream3r`.

## OmniWorld-Game — `omniworld_stream3r`

This source follows R3's native OmniWorld input route. The reference is
[`OmniWorldGame_Multi` at the pinned R3 revision](https://github.com/KevinXu02/R3/blob/e345f1112fbc9c451d44c9c5aa22d9bfec2a954d/R3/training/datasets/omniworld_game.py):
scene layout, `split_info.json`, split-local camera JSON, camera conventions and
encoded-depth decoding. The release implements its own reader and retains its
configured frame filtering, sampling and caches; it does not import the R3
training package or reuse its pickle caches. The `*_stream3r` configuration ID
groups this source with the other non-WAI readers.

Use the original [OmniWorld release](https://huggingface.co/datasets/InternRobotics/OmniWorld).
The helper pins revision `4e34897a2fcf8e1cc44b1ae8d2bbd0188c8f2841`, downloading
`videos/OmniWorld-Game/<UID>/*_rgb_*.tar.gz`, annotation depth archives and
`<UID>_others.tar.gz`. Standard Hugging Face login or `HF_TOKEN` is used; no
credential is read from project scripts.

```bash
python -m dvlt.scripts.prepare_dataset download --dataset omniworld_stream3r \
  --raw-root /path/to/raw/omniworld
python -m dvlt.scripts.prepare_dataset preprocess --dataset omniworld_stream3r \
  --raw-root /path/to/raw/omniworld \
  --output-root "$DVLT_CUT3R_ROOT/../OmniWorld/extracted"
```

Native extraction preserves the original PNG/JSON bytes under
`<UID>/{color,depth,camera}/` and `split_info.json`. The split lists define
sequences; `camera/split_N.json` contains focal lengths, scalar-first quaternion
rotations and translations. The release reader performs camera inversion and
encoded-depth decoding. It preserves the native invalid-frame handling and
98th-percentile depth filtering. **Do not use the WAI OmniWorld converter** for
this source: its metric-scale transformation and output schema are different.
Verification ID: `omniworld_stream3r`.

## Virtual KITTI2 — `vkitti_stream3r`

CUT3R provides a
[preprocessed Virtual KITTI2 archive](https://drive.google.com/file/d/1KdAH4ztRkzss1HCkGrPjQNnMg5c-f3aD/view)
from the [official VKITTI2 dataset](https://europe.naverlabs.com/research/computer-vision/proxy-virtual-worlds-vkitti-2/).
Use that format directly:

```bash
python -m dvlt.scripts.prepare_dataset download --dataset vkitti_stream3r \
  --raw-root /path/to/downloads/vkitti
python -m dvlt.scripts.prepare_dataset preprocess --dataset vkitti_stream3r \
  --raw-root /path/to/downloads/vkitti/vkitti_processed.zip \
  --output-root "$DVLT_CUT3R_ROOT/processed_vkitti"
```

If the provider supplies a SHA-256 checksum, pass it to both commands with
`--sha256 HASH`. The downloader records the checksum of the file it receives.

Output must contain the complete official scene collection, with
`<Scene>/<variant>/Camera_{0,1}/*_rgb.jpg`, `*_depth.png` and `*_cam.npz`.
The camera keys are `camera_intrinsics` and camera-to-world `camera_pose`.
Depth PNG values are centimeters; the reader divides by 100 and invalidates
values at or above 655m. The train reader sorts scene directories and excludes
the final scene, so do not add unrelated directories or remove a scene before
applying the split. Verification ID: `vkitti_stream3r`.
