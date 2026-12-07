# Evaluation data

Use the official [MapAnything benchmarking release](https://huggingface.co/datasets/facebook/map-anything-benchmarking)
for all three sources. The downloader defaults to immutable Hub revision
`4e93cd6969ccf2a8836c2d256df5aaf2ffa91936`. An explicit `--revision` is resolved
and recorded before downloading, including interrupted transfers.

| Public ID | Archive/output folder | Split |
|---|---|---|
| `eth3d_benchmark` | `eth3d` | Frozen test selection |
| `scannetpp_benchmark` | `scannetppv2` | Frozen test selection |
| `tav2_wb_benchmark` | `tav2_wb` | Frozen test selection |

Keep these dense benchmark assets separate from WAI training data and training
sparse HDF5 graph caches. The archives contain prepared images, depth, calibration,
scene metadata and dense covisibility. Use their native resolution and frame
order. ScanNet++ uses the benchmark's rendered depth; TAV2-WB is distinct from
CUT3R TartanAir V1. Converting raw source data is not a substitute for the default
benchmark release.

For ETH3D (repeat with the other IDs and folders):

```bash
python -m dvlt.scripts.prepare_dataset download --dataset eth3d_benchmark \
  --raw-root /data/downloads/benchmark-eth3d --workers 4 --dry-run
# Remove --dry-run after inspecting the requested archives.
python -m dvlt.scripts.prepare_dataset download --dataset eth3d_benchmark \
  --raw-root /data/downloads/benchmark-eth3d --workers 4
python -m dvlt.scripts.prepare_dataset preprocess --dataset eth3d_benchmark \
  --raw-root /data/downloads/benchmark-eth3d/eth3d \
  --output-root "$LOOPVIM_BENCHMARK_ROOT/eth3d" --metadata-root "$WAI_META"
python -m dvlt.scripts.prepare_dataset verify --dataset eth3d_benchmark \
  --metadata-root "$WAI_META" --max-scenes 1 --max-frames 2
```

Download supports repeatable `--scene NAME` selection. Use a separate download
directory for a changed scene selection or revision. Extraction retains archives,
checks repeated output hashes, rejects conflicts and publishes a completion
receipt only after every archive member succeeds. The `metadata` stage creates
the frozen test list; it does not filter it to the subset downloaded for a smoke
check. Preparing one scene therefore does not make the full benchmark ready.

Verification uses the bundled WAI readers and benchmark data contract to check the packaged scene
selection, frame order, decoded modalities, camera matrices and dense matrix
shape/alignment. It reads only the requested bounded sample. Before a full run,
[`evaluate prepare`](../evaluation.md) checks the protocol's actual selected
scenes and frames and binds them to that run. The preparation tools do not change
its data seed, view counts, method configurations or source identity checks.
