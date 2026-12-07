# Preparing the WAI datasets

The training mixture uses the 13 sources below, each with its packaged ordered
train/validation scene selection. Conversion code comes from
[MapAnything revision `c845b8f`](https://github.com/facebookresearch/map-anything/tree/c845b8f4f6cde0c20aecd87573656c3f69f5b2b0/data_processing),
with the public ASE V1 adapter and the format handling described here. This guide
prepares data for the unchanged training readers; dataset downloads and optional
GPU preprocessing are explicit operations.

## Environment and command interface

Use a separate Python 3.12 preprocessing environment. Keep the training
environment and its editable installation unchanged. Install a PyTorch build
compatible with the machine's CUDA toolkit following the main installation
guide, then install this repository and the optional processing package there:

```bash
python3.12 -m venv /path/to/venvs/loopvim-wai
export WAI_PROCESSING_PYTHON=/path/to/venvs/loopvim-wai/bin/python
"$WAI_PROCESSING_PYTHON" -m pip install .
"$WAI_PROCESSING_PYTHON" -m pip install ./third_party/map-anything/wai_processing
```

CPU conversions use PyTorch, NumPy, OpenCV with OpenEXR support, SciPy, Pillow,
HDF5 and the bundled WAI utilities. The processing package uses OmegaConf 2.3
compatible overrides and does not require the upstream development-version
OmegaConf pin. Python 3.11 CPU fixtures are also supported. Additional modules
are installed only for the stages that need them:

```bash
# ASE V1 RGB calibration and fisheye undistortion.
"$WAI_PROCESSING_PYTHON" -m pip install \
  './third_party/map-anything/wai_processing[aria]'

# MoGe-2 implementation; the model itself remains moge-2-vitl-normal.
"$WAI_PROCESSING_PYTHON" -m pip install \
  'git+https://github.com/microsoft/MoGe.git@74fbce054ebed49800de42d0ad0e83495065719a'

# ScanNet++ mesh rasterization. The CUDA compiler must match the PyTorch build.
"$WAI_PROCESSING_PYTHON" -m pip install \
  './third_party/map-anything/wai_processing[render]'
"$WAI_PROCESSING_PYTHON" -m pip install --no-build-isolation \
  'git+https://github.com/NVlabs/nvdiffrast.git@729261dc64c4241ea36efda84fbf532cc8b425b8'
```

For DL3DV, install the [WAI-compatible MVSAnywhere fork](https://github.com/arknapit/mvsanywhere),
which is the fork referenced by MapAnything's processing guide:

```bash
git clone https://github.com/arknapit/mvsanywhere.git /path/to/tools/mvsanywhere
git -C /path/to/tools/mvsanywhere checkout fdd999338409a7a314a671c49aa92c64fa065e8c
"$WAI_PROCESSING_PYTHON" -m pip install \
  './third_party/map-anything/wai_processing[mvsanywhere]'
```

Use its published
[mvsanywhere_hero.ckpt](https://storage.googleapis.com/niantic-lon-static/research/mvsanywhere/mvsanywhere_hero.ckpt).
Pass the repository path and checkpoint explicitly. MoGe defaults to
[`Ruicheng/moge-2-vitl-normal`](https://huggingface.co/Ruicheng/moge-2-vitl-normal).
The pinned model revision is `cb0e8bbd6b1e243589717c78e750b1ba4c093acf` (`model.pt`).
`--moge-model /path/to/model.pt` selects an existing local checkpoint. Keep the
model identity, normal-capable MoGe-2 variant, resolution level 9 and resize 1600
settings when reproducing this pipeline. A CPU conversion does not need MoGe,
MVSAnywhere or nvdiffrast imports. ScanNet++ rendering and MVSAnywhere require
CUDA; MoGe and full-size covisibility are normally run on a GPU.

The public root command is `python -m dvlt.scripts.prepare_dataset`:

```bash
python -m dvlt.scripts.prepare_dataset list
python -m dvlt.scripts.prepare_dataset plan --dataset blendedmvs_wai \
  --raw-root /data/raw/blendedmvs/blendedmvs \
  --output-root /data/wai/blendedmvs --metadata-root /data/wai_metadata

python -m dvlt.scripts.prepare_dataset preprocess --dataset blendedmvs_wai \
  --raw-root /data/raw/blendedmvs/blendedmvs \
  --output-root /data/wai/blendedmvs --metadata-root /data/wai_metadata \
  --python "$WAI_PROCESSING_PYTHON" --stage convert --dry-run
```

Remove `--dry-run` to run a selected stage. Use `--stage all` for the dataset's
complete listed pipeline, after installing its optional dependencies. Without
`--scene`, preparation uses the packaged train/validation union, preserving its
scene identities. Repeat `--scene` to make a bounded conversion or test. This
does not redefine the full train/validation split.

The root command's `download --raw-root` names a **download destination**;
`preprocess --raw-root` names the **extracted converter input**. They are often
different directories, as the table shows. `--output-root` always names one
dataset's output directory, not the common WAI parent. Keep raw data, WAI output,
metadata and runtime caches separate. Converters can link original images or
depth assets; keep the extracted raw volumes while using the WAI outputs.

## Acquisition and per-dataset conversion

In this table, `D` means the directory passed to `download --raw-root`. The listed
suffix is passed to `preprocess --raw-root`. The standard final output is
`$WAI_DATA/<output name>`; the root command provides the same ordered stages in
`plan`. `metadata` writes the packaged fixed train/validation scene lists.

| Dataset ID and official acquisition | Required release/files | Extracted converter input | Output name and ordered stages |
|---|---|---|---|
| `ase_wai` — [Project Aria ASE](https://www.projectaria.com/datasets/ase/) | Public **V1**, RGB vignette images, range depth PNG and `trajectory.csv` per numeric scene. Use the official downloader and its CDN listing; internal ASE V2 is not interchangeable. | Directory directly containing numeric scenes with `rgb/`, `depth/`, `trajectory.csv` | `ase`: convert → covisibility → metadata |
| `blendedmvs_wai` — [BlendedMVS](https://github.com/YoYo000/BlendedMVS) | Low-resolution v1.0.0 split ZIP volumes, images, `cams/`, rendered PFM depths; neither BlendedMVS+ nor ++ is required. | `D/blendedmvs` | `blendedmvs`: convert → moge → covisibility → metadata |
| `dl3dv_wai` — [DL3DV-10K tools](https://github.com/DL3DV-10K/Dataset) | Valid scenes from the 1K–11K subsets, `images_4` (or matching `images`), `transforms.json`, `colmap/`; preserve the official valid/benchmark metadata. | Directory containing `1K/`, …, `11K/` | `dl3dv`: convert → undistort → moge → mvsanywhere → covisibility → confidence → metadata |
| `dynamicreplica_wai` — [Dynamic Replica](https://dynamic-stereo.github.io/) | RGB/depth ZIP archives and all `frame_annotations_{train,valid,test}.jgz` files expected by the converter. | `D/extracted`, containing scene left/right directories and annotation files | `dynamicreplica`: convert → covisibility → metadata |
| `megadepth_wai` — [MegaDepth](https://www.cs.cornell.edu/projects/megadepth/) | MegaDepth_v1 images/depth, matching SfM archive and pair metadata; include the source's Tanks & Temples content. | `D/megadepth` after assembling `megadepth_v1` and `megadepth_v1_SfM` | `megadepth`: convert → moge → covisibility → metadata |
| `mpsd_wai` — [Mapillary Planet Scale Depth](https://www.mapillary.com/dataset/depth) | Official image/depth/reconstruction volumes, with matching scene camera data. Obtain the URLs through the official access workflow. | Extracted dataset root directly containing Mapillary scenes | `mpsd`: convert → moge → covisibility → metadata |
| `mvs_synth_wai` — [MVS-Synth](https://phuang17.github.io/DeepMVS/mvs-synth.html) | GTAV_1080 RGB, depth and calibration release. | `D/extracted/GTAV_1080` | `mvs_synth`: convert → covisibility → metadata |
| `paralleldomain4d_wai` — [Parallel Domain 4D](https://gcd.cs.columbia.edu/#datasets) | Both public archive groups; assembled scene RGB, depth, calibration and JSON metadata. | `D/extracted/paralleldomain4d` | `paralleldomain4d`: convert → covisibility → metadata |
| `sailvos3d_wai` — [SAIL-VOS 3D](https://sailvos.web.illinois.edu/_site/_site/index.html) | Train/val image and depth split TARs, camera and `rage_matrices` ZIPs. Mesh/voxel/visibility annotations are not used by this converter. | `D/extracted/sailvos3d` | `sailvos3d`: convert → covisibility → metadata |
| `scannetpp_wai` — [ScanNet++](https://kaldir.vc.in.tum.de/scannetpp/) | Approved **v2** DSLR images, calibration/COLMAP data, anonymization masks, aligned mesh/semantic resources and splits. Follow the official registration/download process. | `D/data`; keep the sibling `D/splits/nvs_test.txt` | `scannetppv2`: convert → undistort → render → covisibility → metadata |
| `spring_wai` — [Spring](https://spring-benchmark.org/), [official archives](https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/darus-3376) | Training stereo images, disparity/depth and cameras. Test scenes without ground-truth depth are not a substitute for the selected training data. | Extracted `D/train/spring` (adjust if the extraction tool uses a different outer directory) | `spring`: convert → moge → covisibility → metadata |
| `tav2_wb_wai` — [TA-WB-MapAnything](https://huggingface.co/datasets/infinity1096/TA-WB-MapAnything) | Wide-baseline HDF5 and all train/val/test camera-data folders; pinned revision `f04225615e3a642baf27ddb5c1dc51f7b3719301`. Distinct from CUT3R's TartanAir V1 videos. | `D/tav2_wb`, extracted from sibling `D/tav2_wb_h5` | `tav2_wb`: convert → moge → covisibility → metadata |
| `unrealstereo4k_wai` — [SMD-Nets / UnrealStereo4K](https://github.com/fabiotosi92/SMD-Nets) | Full-resolution stereo images, disparity/depth and camera files. | `D/extracted` | `unrealstereo4k`: convert → covisibility → metadata → separate 1024px lowres output |

Where a vendored downloader is listed by the root `plan`, run it through:

```bash
python -m dvlt.scripts.prepare_dataset download --dataset tav2_wb_wai \
  --raw-root /data/raw/tav2 --python "$WAI_PROCESSING_PYTHON" --dry-run
```

Dataset-specific access steps remain explicit for sources requiring an
application, account, or official downloader. A download is not proof that the
required extracted modalities exist. For MegaDepth archives using uppercase
outer directory names, provide lowercase compatibility links to
`megadepth_v1` and `megadepth_v1_SfM` before the helper's merge step. Assembly
retains the original volumes; it does not delete the extracted source trees.

Download helpers use source-identity and SHA256 receipts. They resume matching
HTTP partial files and reject existing unverified archives. Extraction publishes
files atomically and rejects conflicting outputs. BlendedMVS needs the system
`zip` utility to assemble its split volumes; the combined archive has a separate
input/output checksum receipt. TAV2 HDF5 extraction records all eight files of
each pair and checks their hashes before reusing them. Keep these receipts; an
incomplete or unreceipted HDF5 extraction needs a new destination rather than
being accepted as complete. Failed preprocessing stages require an explicit
`--overwrite` before they can replace partially written stage output.

## Camera, depth and modality contracts

All retained WAI conversions store OpenCV camera-to-world poses with the
corresponding pinhole intrinsics. Do not apply another world-to-camera inversion
or an extra depth rescaling in a subsequent export.

| Source | Conversion and reader contract |
|---|---|
| ASE public V1 | RGB-only 704px fisheye calibration; invalid range values 0/65535 are masked; millimetre range is converted to metre Z-depth, then the configured portrait rotation is applied to images, depth and calibration. The inherited `asev2` JSON label is a format label, not a source version claim. |
| BlendedMVS, MegaDepth | Camera files are converted to camera-to-world; preserve the source's COLMAP scale. Do not relabel these datasets as metric merely because depth is floating point. Readers require the MoGe2 non-ambiguous mask. |
| DL3DV | OpenGL transforms are converted to OpenCV. `images_4` scaling updates image dimensions and intrinsics; nonuniform scaling is rejected. MVSAnywhere predicts depth and its confidence; the reader filters confidence at the configured threshold and applies the MoGe2 mask. |
| Dynamic Replica | Preserve stereo identity, annotation camera transforms and decoded source depth. Both left/right streams remain in the configured scene order. |
| MPSD | Depth centimetres are converted to metres; camera calibration follows the converted image coordinates. Preserve the MoGe2 mask and training reader's depth filtering. |
| MVS-Synth | Preserve the source metric depth/camera conversion and frame IDs; zero/invalid depth remains invalid. |
| Parallel Domain 4D | Preserve the LFU-to-OpenCV pose conversion and depth validity threshold; generated image/depth metadata paths are scene-relative. |
| SAIL-VOS 3D | NDC/range data is converted using `rage_matrices` and cameras; preserve its depth scaling, sky masking, and camera conventions. |
| ScanNet++ v2 | Undistort the DSLR image and anonymization mask, then rasterize the aligned labeled mesh to `rendered_depth`. The retained reader does not require an additional MoGe step. |
| Spring | Preserve stereo disparity-to-depth, source sky mask, and MoGe2 mask. |
| TAV2-WB | Preserve per-frame metric depth, pose and intrinsics; empty or undecodable RGB is excluded before writing WAI frames. |
| UnrealStereo4K | Convert full-resolution stereo depth/cameras before making the runtime low-resolution variant; do not recompute stereo depth from the resized RGB. |

For DL3DV pass the external model locations explicitly:

```bash
python -m dvlt.scripts.prepare_dataset preprocess --dataset dl3dv_wai \
  --raw-root /data/raw/DL3DV-10K --output-root /data/wai/dl3dv \
  --metadata-root /data/wai_metadata --python "$WAI_PROCESSING_PYTHON" \
  --moge-model /data/weights/moge2/model.pt \
  --mvsanywhere-root /path/to/tools/mvsanywhere \
  --mvsanywhere-checkpoint /data/weights/mvsanywhere_hero.ckpt --dry-run
```

Its confidence stage follows MVSAnywhere depth generation. The reader expects
`covisibility/v0`; do not copy the upstream aggregation tool's differently named
`v0_mvsa_based` convention into the reader configuration.

## Splits and covisibility identity

The packaged scene-ID resources define the released selection. Public ASE V1
has 94,596 train and 4,978 validation scenes. Parallel Domain 4D has 813 train and
44 validation scenes. Use the packaged scene lists for both splits.
Verification reports any missing scenes.

The [official MapAnything metadata](https://huggingface.co/datasets/facebook/map-anything)
contains precomputed covisibility and upstream split files. Preserve downloaded
metadata as an input. To import a matrix, supply the source frame names in the
same order as its rows:

```bash
"$WAI_PROCESSING_PYTHON" -m wai_processing.metadata \
  --source /data/mapanything_metadata/wai_data/tav2_wb/SCENE/covisibility/v0/MATRIX.npy \
  --source-frames /data/wai/tav2_wb/SCENE/source_frame_names.json \
  --target-scene /data/wai/tav2_wb/SCENE
```

For TAV2 the converter records the original natural-sorted raw RGB names in
`source_frame_names.json`. Use that list only when it matches the source matrix's
documented row order. Alignment selects both axes by frame identity and writes
the converted order. If source ordering cannot be established, recompute the
matrix from the converted frames rather than guessing from its dimensions.

Newly computed or explicitly aligned matrices write a `<matrix.npy>.frames.json`
sidecar with `schema_version`, ordered `frame_names` and `matrix_sha256`. The
training graph builder validates this binding before constructing or reusing a
sparse graph. Changing a matrix or scene order invalidates the graph identity.
Benchmark data keeps dense matrices and is separate from training graph caches.

Recomputation retains dataset-specific configurations: ASE/MegaDepth use 224×224;
BlendedMVS uses the MVS depth tolerance; MPSD uses 126×224 and the MVS tolerance;
DL3DV uses predicted MVSAnywhere depth; the remaining sources use the GT-depth
configuration with long side 224. Numerical identity with an independently
downloaded matrix is not inferred from using the same configuration.

## UnrealStereo4K runtime variant

Generate covisibility against the full-resolution WAI scene first. Then create
a separate maximum-width 1024 runtime root using the existing low-resolution
converter. Depth uses nearest-neighbor sampling and HALF EXR storage. Intrinsics
use pixel-center scaling, for example `cx' = (cx + 0.5) * sx - 0.5`, with the same
frame names and camera-to-world transforms.

```bash
python -m dvlt.scripts.prepare_dataset preprocess --dataset unrealstereo4k_wai \
  --stage lowres --output-root /data/wai/unrealstereo4k \
  --lowres-root /data/wai_lowres/unrealstereo4k_1024w --dry-run
```

Set `DVLT_MAPANYTHING_UNREALSTEREO4K_ROOT` to the low-resolution root and
`DVLT_MAPANYTHING_UNREALSTEREO4K_COVISIBILITY_ROOT` to the full-resolution root.
Keep the two directories distinct. Dense covisibility and its frame identity
remain associated with the full-resolution source.

## Verify before building runtime caches

Run this for every dataset ID in the table, substituting its output path:

```bash
python -m dvlt.scripts.prepare_dataset verify --dataset blendedmvs_wai \
  --output-root /data/wai/blendedmvs --metadata-root /data/wai_metadata \
  --max-scenes 1 --max-frames 2
```

This example checks up to two frames from one scene. Building the training
inventory and raw index later decodes and validates the configured source assets.
Once the datasets and metadata are ready, follow the [data preparation guide](../data.md)
to build the graph caches, inventory, raw index, orientation manifest, and
validation cache with `scripts/prepare_data.sh`.
