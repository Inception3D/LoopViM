# Dataset statistics

These counts describe the prepared inputs selected by the released four-stage
recipe, not the full size of each original dataset. All four stages use the
same [22-source mixture](../../src/dvlt/config/experiments/data/final_mix.yaml).
The [selection manifest](../../src/dvlt/data/preparation/resources/manifest.json)
pins the WAI train/validation splits, CO3D/WildRGB-D selections, and benchmark splits.

## Training and validation inventory

**Total: 198,154 training scenes/sequences and 68,188,516 training frame entries.**
The 13 WAI validation pools contain 8,843 scenes; the configured per-source caps
select at most 551 scenes per validation pass.

| Dataset ID | Input route | Train scenes / sequences | Train frame entries | Val scenes: pool / cap | Nominal draws / epoch | Train share | View sampling |
|---|---|---:|---:|---:|---:|---:|---|
| `ase_wai` | WAI | 94,596 | 54,894,440 | 4,978 / 128 | 34,594 | 10.82% | WAI covisibility |
| `blendedmvs_wai` | WAI | 450 | 104,618 | 43 / 43 | 9,610 | 3.01% | WAI covisibility |
| `dl3dv_wai` | WAI | 9,967 | 3,405,892 | 129 / 128 | 17,616 | 5.51% | WAI covisibility |
| `dynamicreplica_wai` | WAI | 497 | 322,200 | 26 / 26 | 12,811 | 4.01% | WAI covisibility |
| `megadepth_wai` | WAI | 266 | 40,831 | 3 / 3 | 9,610 | 3.01% | WAI covisibility |
| `mpsd_wai` | WAI | 67,857 | 801,577 | 3,569 / 128 | 9,610 | 3.01% | WAI covisibility, threshold 0.15 |
| `mvs_synth_wai` | WAI | 114 | 11,400 | 6 / 6 | 9,610 | 3.01% | WAI covisibility |
| `paralleldomain4d_wai` | WAI | 813 | 768,983 | 44 / 44 | 25,945 | 8.12% | WAI covisibility |
| `sailvos3d_wai` | WAI | 163 | 74,323 | 8 / 8 | 19,217 | 6.01% | WAI covisibility |
| `scannetpp_wai` | WAI | 895 | 947,032 | 30 / 30 | 25,945 | 8.12% | WAI covisibility |
| `spring_wai` | WAI | 34 | 9,508 | 3 / 3 | 960 | 0.30% | WAI covisibility |
| `tav2_wb_wai` | WAI | 46 | 331,437 | 3 / 3 | 28,827 | 9.02% | WAI covisibility, sparse graph |
| `unrealstereo4k_wai` | WAI, 1024px runtime | 8 | 14,400 | 1 / 1 | 3,843 | 1.20% | WAI covisibility |
| `co3d_stream3r` | CUT3R | 2,511 | 251,745 | — | 9,609 | 3.01% | Pose ranking + random |
| `wildrgbd_stream3r` | CUT3R | 1,894 | 189,400 | — | 18,578 | 5.81% | Pose ranking + random |
| `arkitscenes_stream3r` | CUT3R | 3,345 | 957,701 | — | 7,046 | 2.20% | Covisibility + ordered random |
| `scannet_stream3r` | CUT3R | 1,433 | 2,290,115 | — | 29,468 | 9.22% | Pose ranking + random |
| `mapfree_stream3r` | CUT3R + R3 H5 | 920 | 522,883 | — | 11,211 | 3.51% | Covisibility + ordered random |
| `tartanair_stream3r` | CUT3R, TartanAir V1 | 369 | 306,637 | — | 13,773 | 4.31% | Index window + random |
| `hypersim_stream3r` | CUT3R | 492 | 47,734 | — | 1,921 | 0.60% | Pose ranking + random |
| `omniworld_stream3r` | Native layout, following R3 | 11,424 | 1,876,660 | — | 17,616 | 5.51% | Index window + ordered random |
| `vkitti_stream3r` | CUT3R, VKITTI2 | 60 | 19,000 | — | 2,162 | 0.68% | Index window + ordered random |
| **Total** | **22 sources** | **198,154** | **68,188,516** | **8,843 / 551** | **319,582** | **100%** | |

### Counting conventions

- **Scenes/sequences** are entries addressed by the training reader, before
  applying repeat factors. They are not necessarily independent physical scenes.
  MapFree counts dense sub-sequences; OmniWorld counts `split_info.json` segments;
  Hypersim counts camera trajectories; VKITTI2 counts scene/condition/camera
  trajectories in its training split. The final sorted VKITTI2 scene is held out
  by the reader and is excluded from the training count.
- **Train frame entries** sum the prepared inventory's per-sequence frame counts
  over exactly those training sequences. Validation frames are excluded. Repeated
  training draws do not multiply this column; a frame referenced by separate
  sequences can occur more than once.
- **Val pool / cap** gives the full fixed validation split and the number allowed
  by `min(split_size, max_scenes)`. The recipe sets `max_scenes=128` and
  `max_frames=24` per selected scene. A dash marks sources omitted from training-time validation.
- **View sampling** describes the active reader path. WAI rows use
  `sampling_mode=wai`, normally with covisibility threshold 0.25; MPSD uses 0.15.
  The exact non-WAI window sizes, ordering, masks and depth filters remain in
  `final_mix.yaml` and the [WAI](wai.md) / [CUT3R](cut3r.md) guides.

### Training share

Let `n_i` be a source's training sequence count and `r_i` its configured
`train_config.repeat_factors` value. The [sampler](../../src/dvlt/data/sampler.py)
builds complete shuffled repetitions plus a fractional subsample:

```text
draws_i = n_i * floor(r_i) + floor(n_i * (r_i - floor(r_i)))
share_i = 100 * draws_i / sum(draws_j)
```

The table uses the full configured factors, not rounded factors. Percentages
are rounded to two decimal places. These are nominal sequence-draw shares
before distributed partitioning and orientation-aware batching; they are not
fractions of stored images, optimizer updates, tokens, or GPU time. A finite
training run need not realize exactly these proportions. Subsets for factors
below one are redrawn across epochs rather than fixing a permanent scene subset.

## Independent benchmark selections

| Public dataset ID | Prepared benchmark | Fixed test scenes |
|---|---|---:|
| `eth3d_benchmark` | ETH3D | 13 |
| `scannetpp_benchmark` | ScanNet++ | 30 |
| `tav2_wb_benchmark` | TartanAirV2-WB | 5 |
| **Total** | **3 benchmarks** | **48** |

These counts come from the packaged test selections and are not added to the
training or validation totals. Evaluation uses the shared sample manifest at
2, 4, 8, 16, 24, 32, 50 and 100 input views; these view counts are per sample,
not total image counts for the benchmark archives. See the
[benchmark preparation guide](benchmarks.md) and [evaluation protocol](../evaluation.md).

## Checking another prepared copy

Scene selections must match the packaged lists and the released readers. The
training frame counts can be checked against a completed source-orientation
inventory built for that same prepared copy by the [cache pipeline](../data.md#build-training-caches):

```bash
python - <<'PY'
import os
import sqlite3
from pathlib import Path

path = Path(os.environ["DVLT_SOURCE_ORIENTATION_MANIFEST"]).expanduser().resolve()
with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
    metadata = dict(db.execute("SELECT key, value FROM manifest_meta"))
    if metadata.get("status") != "ready":
        raise RuntimeError("Use a completed inventory for the selected prepared data")
    for name, sequences, frames in db.execute(
        "SELECT dataset_name, COUNT(*), SUM(frame_count) "
        "FROM sequence_orientation GROUP BY dataset_name ORDER BY dataset_name"
    ):
        print(f"{name}\t{sequences:,}\t{frames:,}")
PY
```

The query is read-only. An inventory from different scene selections or
different invalid-frame filtering is not interchangeable. Use the existing
preparation verification and cache identity checks before comparing counts.
Storage sizes and loading times depend on representation, compression and
hardware and are therefore not mixed into this dataset-size table.
