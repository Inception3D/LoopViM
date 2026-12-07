# CUT3R-format data preparation

These selected tools prepare the nine CUT3R-format training sources consumed
by LoopViM. They are installed separately from the training dependencies:

```bash
python -m pip install ./third_party/cut3r-preparation
# Add only the processors you need, for example:
python -m pip install './third_party/cut3r-preparation[co3d,arkitscenes,hypersim]'
```

CO3D needs torch and matplotlib, WildRGB-D needs matplotlib, ARKitScenes needs
numpy-quaternion, and Hypersim needs pandas and matplotlib. MapFree also needs
the external COLMAP executable. Download helpers use the optional `download`
extra. Validation imports the installed `dvlt` readers on CPU; install the main
project in the same environment. See `LICENSE`, `NOTICE` and `R3-NOTICE.txt` for
these tools' separate upstream terms.

## Interface

```bash
python -m cut3r_preparation.prepare --dataset DATASET --stage STAGE \
  --raw-root /path/to/input --output-root /path/to/new/output \
  --workers 4 --dry-run
```

Supported stages:

| Dataset | Stages |
| --- | --- |
| co3d, wildrgbd, arkitscenes, tartanair, hypersim | preprocess, validate |
| scannet | extract, preprocess, validate |
| mapfree | preprocess, metadata, validate |
| omniworld, vkitti | download, extract, validate |

`--dry-run` performs no writes, optional dependency imports, or downloads.
`--scene` may be repeated for small subsets. For CO3D/WildRGB-D it is the
`category/sequence` key, including WildRGB-D's `scenes/` component. Prepared
outputs are published only after conversion and reader validation succeed.
CO3D/WildRGB-D always copy the complete supplied selection JSON into the output;
`--scene` limits conversion and completion validation, not protocol metadata.
The receipt marks such output `coverage: bounded` and records its scene scope.
Use the same scene keys for a bounded reader check. To process a different set
of scenes, use a fresh output directory.
`--resume` first verifies the recorded options and input file identities.
Downloads continue with the upstream Hub/gdown resume support; archive extraction
revalidates completed files and atomically retries incomplete files. Interrupted
conversion/metadata stages restart from raw inputs because upstream converters
cannot reliably validate partial work; their previous staging is preserved in
a sibling `.partial.failed-*` directory. Completed outputs require matching
checksums. Unknown or mismatched staging is rejected.
Use separate non-nested input/output roots. Raw data is never rewritten.

## Dataset-specific inputs

- **CO3Dv2 / WildRGB-D:** pass `--selection-file selected_seqs_train.json` from
  the released protocol resources. The sequence and frame selection is explicit;
  no replacement random sample is drawn. Images use the upstream 512px
  preprocessing rule (`--img-size 512`), independent of training crop sizes.
- **ARKitScenes:** download original low-resolution assets plus the
  [DUSt3R pair release](https://download.europe.naverlabs.com/ComputerVision/DUSt3R/arkitscenes_pairs.zip).
  Supply `--pairs-root /path/to/extracted/pairs`; preprocessing also produces
  sorted `new_scene_metadata.npz` and reindexes sparse covisibility pairs.
- **ScanNet:** first run `--stage extract` over downloaded `.sens` v4 files,
  then run `--stage preprocess` with the extraction directory as `--raw-root`.
  Use `--split train` (default) or `--split test` with the corresponding downloaded
  scene collection. Do not mix scene collections in one sensor input root. The
  reader expects JPEG color, zlib ushort depth, and millimeter depth units.
- **TartanAir:** use the V1 `Easy/Hard` left RGB, left depth and `pose_left.txt`
  assets. Optical-flow files are not required by LoopViM. This source is distinct
  from the WAI TAV2-WB source.
- **Hypersim:** retain root `metadata_camera_parameters.csv`, scene `_detail/`
  metadata, camera trajectories and color/depth/render-entity HDF5 files. The
  original tone mapping, camera convention and metric depth conversion apply.
- **MapFree:** supply original RGB as `--raw-root`, downloaded models as
  `--colmap-root`, and extracted CUT3R MVS depths/sky masks as `--assets-root`.
  Also supply `--h5-source` for an existing compatible compact metadata file,
  or `--metadata-root` and an explicit `--min-group-size` to build it from
  per-scene `metadata.pkl`. COLMAP work is performed in separate staging.
- **OmniWorld-Game:** `download` fetches only RGB/depth/other archives from
  `InternRobotics/OmniWorld` at the pinned revision. Standard Hugging Face login
  or `HF_TOKEN` is used. `extract` preserves native `color/`, encoded `depth/`,
  `camera/`, and `split_info.json` files, without WAI conversion or rescaling.
- **Virtual KITTI2:** `download` fetches the CUT3R-provided preprocessed archive;
  `extract` takes that archive file as `--raw-root`. An expected
  `--archive-sha256` can be supplied. The reader reserves the final sorted scene
  for test, so retain the complete official scene collection.

For an already processed dataset, use `--stage validate --raw-root ...`.
Validation checks the reader layout, first and last RGB/depth/camera per sequence,
frame counts and available sparse covisibility. It is a preparation check, not an
exhaustive replacement for the main project's training inventory/preflight.

## MapFree metadata

```bash
python -m cut3r_preparation.prepare --dataset mapfree --stage metadata \
  --raw-root /path/to/processed_mapfree --output-root /path/to/new_metadata \
  --metadata-root /path/to/scene_metadata --min-group-size 64
```

Set `--min-group-size` when building MapFree metadata. The example uses 64.
The builder preserves source dictionary order and records the threshold in an
H5 attribute. To reuse a compatible cache, pass `--h5-source` to validate and
copy it. Place the resulting `cached_metadata_50_col_only.h5` in the processed
MapFree root before training.

Original dataset downloads, access applications and third-party MVS assets are
linked from the main project's data documentation. These commands never accept
licenses, obtain credentials, start training, or download data implicitly during
preprocessing or validation.
