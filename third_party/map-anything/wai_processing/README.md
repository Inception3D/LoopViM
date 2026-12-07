# WAI preparation

This optional package converts the 13 WAI training sources into the format read
by the bundled MapAnything loaders. The upstream source and license are recorded
in `NOTICE` and `LICENSE`.

Use a separate preprocessing environment (Python 3.12 recommended). Install the
main repository in that environment, then install this directory:

```bash
python -m pip install ./third_party/map-anything/wai_processing
python -m wai_processing.prepare --help
```

CPU conversion uses the main repository's PyTorch, NumPy, OpenCV/EXR and WAI
dependencies. Additional dependencies are stage specific: `projectaria-tools`
for public ASE V1, MoGe for six sources' masks, MVSAnywhere for DL3DV depth, and
`nvdiffrast` with a matching CUDA compiler/PyTorch installation for ScanNet++ mesh
depth. The stage command reports missing optional packages before processing.
Install those tools in the preprocessing environment; do not modify PyTorch's
compiler compatibility checks. MoGe and MVSAnywhere source/weight acquisition is
documented in the repository's dataset guide.

```bash
python -m wai_processing.prepare --dataset blendedmvs --stage convert \
  --raw-root /data/raw/blendedmvs/blendedmvs \
  --output-root /data/wai/blendedmvs --dry-run
```

Remove `--dry-run` to execute. `--output-root` is the **dataset** directory, not
the parent of all WAI datasets. Repeat `--scene` to select a bounded subset.
`--workers` controls data loading, and parallel scene conversion for ASE.
Completed conversions are skipped only when their metadata exists. Incomplete
conversion directories are rejected; `--overwrite` explicitly rebuilds them.
Keep the original extracted volumes: conversions and volume assembly use links
to original assets. Moving only the WAI directory does not move those assets.

Public ASE V1 conversion uses RGB-only 704-pixel calibration, portrait rotation,
and range-to-Z-depth conversion in metres. Its inherited `asev2` metadata label
does not identify the source release. Use the repository's fixed ASE scene lists;
the official internal ASE split is a different dataset.

Copying covisibility requires matching frame identities, not just matrix sizes.
TAV2 conversion writes `source_frame_names.json` before excluding corrupt RGB
frames. Given an authoritative source frame order, align the original matrix:

```bash
python -m wai_processing.metadata --source /data/metadata/matrix.npy \
  --source-frames /data/wai/tav2_wb/SCENE/source_frame_names.json \
  --target-scene /data/wai/tav2_wb/SCENE
```

The original matrix remains unchanged. Recomputed matrices use `covisibility/v0`,
including DL3DV, as required by the release readers. Fixed split materialization
never silently removes missing scenes. Full cache construction remains the main
repository's `scripts/prepare_data.sh` step after preprocessing and validation.

MoGe, nvdiffrast and MVSAnywhere execution requires the corresponding external
dependencies and resources. CPU fixture tests do not certify their GPU runtime.
