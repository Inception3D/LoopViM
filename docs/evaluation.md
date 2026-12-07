# Evaluation

The evaluation compares the Stage4 Conv model with nine baseline configurations.
The default model is `outputs/final_models/loopvim-stage4-conv-final/model.safetensors`;
use `--final-model` to select another directory.
Replace that file with weights of the same architecture before preparing a new run.
Each run records the weights and inference configuration used for its measurements.

## Prepare and run

Install the project and the [optional baseline packages](inference.md#optional-baselines)
in the environment used for evaluation. All model weights must already be local;
preparing or running this evaluation does not download missing weights. The dense
benchmark data root is separate from the WAI training data root.
Download and check the official archives using the [benchmark data guide](data/benchmarks.md).

First prepare an immutable run and inspect its plan. This step reads metadata,
checks test scene names and order against the packaged lists, fixes frame selections,
and fingerprints weights and source files on the CPU.
Use a new directory for every change to weights, source code, or the protocol.

```bash
python -m dvlt.scripts.evaluate prepare \
  --data-root /path/to/map-anything-benchmarking-dataset \
  --metadata-root /path/to/mapanything_dataset_metadata \
  --offline-root /path/to/offline-ckpts \
  --final-model outputs/final_models/loopvim-stage4-conv-final \
  --external-sources-root /path/to/optional-sources \
  --output outputs/evaluation/my_run

python -m dvlt.scripts.evaluate run \
  --manifest outputs/evaluation/my_run/manifest.json --dry-run
```

`--external-sources-root` is optional. When provided, it fingerprints the
`vggt-omega`, `Pi3`, and `Depth-Anything-3` source directories below that root;
these packages still need to be installed in the active environment. The default
model seed is zero (`--seed 0`) and the fixed data seed is 777. `--num-workers`
controls data-loader workers per accuracy task and defaults to 12.

The offline root uses `hf/<owner>/<model>/model.safetensors` directories for
Hugging Face weights, plus
`local/vggt-omega/VGGT-Omega-1B-512/vggt_omega_1b_512.pt` for VGGT-Ω.
The MapAnything baseline also requires `config.json` in the same directory as
its checkpoint. Preparation stores that architecture configuration in the run
manifest for subsequent evaluation tasks.
Alternatively, pass `--checkpoints /path/to/checkpoints.json` to override any
baseline's checkpoint path. For example:

```json
{
  "dvlt_r8": "/path/to/dvlt/model.safetensors",
  "dvlt_r16": "/path/to/dvlt/model.safetensors",
  "vggt_omega": "/path/to/vggt_omega.pt",
  "mapanything_me": "/path/to/map-anything/model.safetensors"
}
```

Unspecified baseline IDs use the offline-root layout. Other accepted IDs are
`vggt`, `da3_giant`, `da3_large`, `pi3`, and `pi3x`. The two DVLT depths use the
same baseline weights; the sixteen LoopViM configurations use `--final-model`.

After the dry-run succeeds, execute one coordinator inside an existing Slurm
allocation with eight available GPUs. It starts smoke checks, CPU structural FLOPs
counting, full accuracy evaluation, formal profiling, capacity refinement, and
plot generation in sequence:

```bash
python -m dvlt.scripts.evaluate run \
  --manifest outputs/evaluation/my_run/manifest.json \
  --gpus 0 1 2 3 4 5 6 7 \
  --figures outputs/selected_visualizations/loopvim_paper_layout
```

The coordinator uses the current allocation; it does not request or release one.
Run long evaluations in a persistent terminal such as tmux. GPU profiles are
exclusive per device. Do not start a second coordinator for the same run.
Repeat the command to resume a partial run: successful records are verified and
reused only within that run. The plan contains 600 accuracy tasks
(25 models × 8 view counts × 3 datasets) and 225 structural FLOPs records.
Profiling stops larger-view attempts after an observed resource failure and adds
formal measurements as needed to refine capacity.

`status.json` records the active phase and changes to `failed` or `interrupted`
when the coordinator catches an error. Failure receipts are retained under
`failures/`. An abrupt process or node termination can leave the last reported
status unchanged; check the coordinator process before resuming.

After resolving a transient execution or I/O failure without changing weights,
source code, or the protocol, pass `--retry-failed` to the same run command.
The coordinator first validates the complete run identity, then moves verified
`status=error` records and their logs into a new `attempts/retry-*/` archive.
Successful records and measured resource limits remain unchanged. The archive
retains file hashes and task identities; subsequent execution retries the missing
tasks. `--retry-failed --dry-run` does not archive or alter results. Invalidated
shared-GPU measurements, mismatched identities, and unknown or malformed result
files require inspection and are never silently cleared by this flag.

Smoke accuracy checks use one complete batch at the formal accuracy batch size:
ten samples for two views and one sample for 100 views. Synthetic resource
profiling remains batch size one.

For a targeted continuation, select `--phase smoke`, `accuracy`, `flops`,
`profile`, `capacity`, or `render`. `--cpu-workers` controls concurrent FLOPs
workers and defaults to four. For example, after all measurements have completed:

```bash
python -m dvlt.scripts.evaluate run \
  --manifest outputs/evaluation/my_run/manifest.json --phase render \
  --figures outputs/selected_visualizations/my_new_figures
```

## Comparison protocol

LoopViM uses the same weights for all sixteen combinations of memory capacity
`C = 16, 32, 64, 128` and recurrent depth `R = 8, 16, 24, 32`.
The quantitative benchmark reports five representative presets.

| Preset | Capacity C | Depth R |
| --- | ---: | ---: |
| low | 16 | 16 |
| med | 32 | 16 |
| high | 64 | 16 |
| xhigh | 64 | 24 |
| max | 128 | 24 |

The baseline configurations are DVLT R8, DVLT R16, VGGT-Ω, VGGT, DA3-Giant,
DA3-Large, Pi3, Pi3X, and MapAnything with memory-efficient inference.
Accuracy and resource measurements must use the same inference mode for each
configuration. Models retain their declared native input resolutions; resource
comparisons therefore describe those complete inference configurations.

LoopViM, DVLT and DA3 use native width 504; VGGT-Ω uses 512; VGGT, Pi3,
Pi3X and MapAnything use 518. ETH3D and ScanNet++ use the benchmark's landscape
shapes (width × height: 504 × 322, 512 × 336 or 518 × 336), while TartanAirV2-WB
uses square images. Synthetic resource profiling uses square images at each
method's native width. Its cost is a standardized synthetic workload, not the
measured cost of a particular accuracy dataset's crops.

Accuracy is measured on ETH3D, ScanNet++, and TartanAirV2-WB at
`2, 4, 8, 16, 24, 32, 50, 100` input views. A run uses one shared sampling manifest
and one seed for every model. Dataset, sampling, and configuration identities are
checked when the figures are generated.

Six metrics are retained: point-map AbsRel and inliers@1.03, pose ATE and
AUC@5°, and depth AbsRel and inliers@1.03. Dataset means have equal weight within
each view count. The eight view counts then have equal weight in aggregate
figures. Samples from differently sized datasets are not pooled into one mean.

Pose ATE is the **mean Euclidean translation error after rigid trajectory
alignment**. For aligned camera-center residuals `e_i = ||t_i_aligned - t_i_reference||_2`,
the per-sample metric is `sum(e_i) / N`, not `sqrt(sum(e_i**2) / N)`.
Translations use the benchmark's scene-normalized coordinates, not meters.
The JSON and CSV field remains `pose_ate_rmse` for result-schema compatibility;
plots display `Pose ATE ↓` to match the calculation.

The task-score plots use this explicit summary:

```text
Mean task score = (100 × point-map inliers@1.03
                  + pose AUC@5°
                  + 100 × depth inliers@1.03) / 3
```

Inlier rates are stored as fractions and pose AUC as a percentage. Mean task
score gives point maps, camera poses, and depth equal weight on a 0–100 scale.
The figure CSVs also report all six metrics.

Resource profiles use batch size one, BF16, three warmup forwards, and five timed
forwards on an otherwise idle GPU. Runtime is the arithmetic mean of those five
observations. Peak allocated GPU memory is the maximum of the five timed
forward-pass peaks, reported in GiB separately from device-wide memory usage.
Resource curves measure model inference with synthetic
inputs, not complete benchmark data-loading and metric-computation time.
LoopViM and DVLT use the same declared depth-decoder chunk size in accuracy and
resource measurements.

To measure the maximum supported view count, the profiler records the largest
successful input and the first observed resource failure, then narrows the gap
to at most 50 views. If the largest tested input succeeds, that view count is a
lower bound. Out-of-memory failures and indexing limits are distinct
from software errors. Untested points above a failure are not reported as measured
failures. A plotted failure cross has the measured failure view count on the
horizontal axis; its vertical location extends the previous successful segment
for display only. The corresponding CSV explicitly separates this display
coordinate from measured runtime and memory.

Structural FLOPs count matrix products, convolutions, and attention QK/AV products,
with one multiply-accumulate counted as two FLOPs. They are analytical architecture
counts, not runtime measurements. The weighted cost is the equal mean over the
same eight view counts used for accuracy. The 1,000-view FLOPs figure combines
1,000-view analytical compute with 2–100-view accuracy; it does not report
1,000-view benchmark accuracy. Unsupported major operations prevent publication.
These counts cover the active neural branches, excluding pointwise operations,
data movement, and non-learned geometry or sky postprocessing. Runtime profiling
includes the inference wrapper's postprocessing and therefore has a broader scope.

Parameter counts include every unique parameter object of the instantiated model,
including frozen parameters. Bubble area is proportional to that count, using
`225 × parameter_count / 1e9` square points for both plotted circles and their
legend. The five presets share the same architecture and therefore parameter
count. The center marker identifies the method independently of bubble area.

Speedup is `DVLT R16 mean runtime / LoopViM mean runtime` at the same view count.
It is computed only when both configurations have a successful measurement at
that view count.

<a id="paper-figures"></a>

## Evaluation plots

The CPU renderer reads one completed run manifest. Its `paths` entries are
relative to that manifest and point to accuracy, profiling, FLOPs, and capacity
records from the same run. It checks all sixteen LoopViM configurations and nine
baselines before rendering. Missing records, mismatched configuration or sampling
identities, incomplete capacity measurements, and incompatible profiling protocols
produce an error instead of a partial figure collection.

The Python API is:

```python
from dvlt.evaluation.paper import render_paper_figures

render_paper_figures(
    "outputs/evaluation/my_run/manifest.json",
    "outputs/selected_visualizations/loopvim_paper_layout",
)
```

Use a new output directory. Existing figures are never overwritten. Rendering is
CPU-only and does not start model inference, download weights, or reuse another
run's measurements.

To render an already completed run with the current figure labels and filenames:

```bash
python -m dvlt.scripts.evaluate render \
  --run outputs/evaluation/my_run \
  --output outputs/selected_visualizations/my_new_figures
```

This command checks the stored manifest and measurement identities without
changing the run or requiring the original model source to be the currently
installed version. Executing or resuming measurements still requires the
original source and weight identities. Exported capacity and depth fields use
`memory_capacity` and `recurrent_depth`.

The default `--suite paper` output contains eleven PNG/PDF/CSV triplets, with six figures under
`full_width/` and five under `single_column/`. The full-width figures cover the
complete Capacity/Depth grid, six-metric accuracy curves, 1,000-view FLOPs for the
complete grid and for presets with baselines, weighted FLOPs, and memory/runtime.
The single-column figures show task score against depth, against weighted FLOPs
with and without parameter-size bubbles, against 1,000-view FLOPs, and speedup
over DVLT R16.

Compute-versus-performance figure filenames identify the input-view scope;
their horizontal axes show only the quantity and unit:

| Filename scope | Horizontal axis | Accuracy scope |
| --- | --- | --- |
| `weighted_2_100views` | Mean TFLOPs over 2, 4, 8, 16, 24, 32, 50, 100 views, equally weighted | The same eight view counts, equally weighted |
| `1000views` | PFLOPs at 1,000 views | The same eight view counts from 2 to 100; not accuracy measured at 1,000 views |

Both average accuracy equally across the three benchmark datasets. The
1,000-view CSVs record compute and accuracy scopes separately. FLOPs are
analytical estimates, including for baselines that cannot execute 1,000-view
inference on the profiling GPU; these plots do not imply measured runtime or
memory feasibility at that input size.

Full-width figures are 6.875 inches wide; single-column figures are 3.28125 inches
wide. PNG files have a white background at 300 DPI and PDF files retain vector
graphics. Each CSV contains the values used in its corresponding figure and
portable model identifiers, without machine-specific source paths. Axes adapt to
the measured values. Use `--suite datasets` for the task-score Pareto frontiers.

### Per-dataset comparisons and Pareto frontiers

Use the optional dataset suite to export the same set of comparisons separately
for ETH3D, ScanNet++ and TartanAirV2-WB, together with their equal-weight Average3:

```bash
python -m dvlt.scripts.evaluate render \
  --run outputs/evaluation/my_run \
  --output outputs/selected_visualizations/dataset_comparisons \
  --suite datasets
```

The output has four directories: `ETH3DWAI`, `ScanNetPPWAI`,
`TartanAirV2WBWAI` and `Average3`. Each contains twelve PNG/PDF/CSV triplets
(48 figures, 144 files in total):

| Figures per group | Content |
| --- | --- |
| 3 | Six-metric accuracy against input views; six-metric C/R sweep; task score against R |
| 4 | Six-metric compute comparisons for the five presets plus baselines and for all sixteen C/R configurations, each at mean compute and 1,000-view compute |
| 3 | Preset task score against mean compute, mean compute with parameter-size bubbles, and 1,000-view compute |
| 2 | Task-score Pareto frontiers over all sixteen C/R configurations and nine baselines, at mean compute and 1,000-view compute |

The five presets remain `low`, `med`, `high`, `xhigh`, and `max`. The complete
C/R plots include C128/R32. Compute scopes and accuracy units follow the table
above; 1,000-view compute still uses 2–100-view average accuracy. Structural
FLOPs use batch-one native-square inputs and are shared across datasets.

Single-dataset figures average the eight view counts equally. Average3 first
averages the three datasets equally at each view count, then averages views.
It does not weight datasets by their scene counts. CSVs record source dataset
IDs, dataset and view weights, and separate compute and accuracy scopes.
Axes fit each dataset independently; compare numerical ticks when placing
different datasets side by side.

In `task_score_pareto_*`, the gray dashed line connects the nondominated
observed points: no other displayed configuration has both lower-or-equal
compute and higher-or-equal task score with at least one strict improvement.
Membership uses unrounded values and retains exact ties. The connecting line
is a visual guide; intermediate positions are not measured configurations.
All 25 configurations remain visible and are included in the CSV.

Other compute plots retain their colored configuration/preset connectors.
Their CSVs also include `pareto_optimal`, evaluated only among the configurations
displayed in that figure and separately for each metric. Error metrics minimize
both coordinates; score metrics minimize compute and maximize accuracy.
The preset and grid CSV flags therefore need not match the all-25 frontier.
This CPU-only export uses the same completed-run validation and refuses to
overwrite an existing output directory or modify the original measurements.

LoopViM uses one filled-circle marker for every measured configuration. Color
identifies the series being compared:

| Element | Meaning |
| --- | --- |
| Warm color in preset comparisons | Increasing inference effort: low gold, med orange, high brick red, xhigh red, max dark red |
| Warm color in C/R analysis | Memory capacity: C16 gold, C32 orange, C64 brick red, C128 burgundy |
| Filled circle | A measured LoopViM point; shape does not encode recurrent depth |
| Colored solid line | A LoopViM configuration across input sizes, or one capacity across recurrent depths |
| Gradient solid line | Smooth transition between adjacent preset colors in compute-versus-performance plots |
| Open marker / dashed line | Baseline; color identifies its model family and the legend identifies the variant |
| Translucent circle area | Parameter count, only in the model-size figure |
| `×` | First measured resource failure; its vertical placement is a display-only extrapolation |

Baseline families use blue for DVLT, green for VGGT, purple for DA3, blue-gray
for Pi3, and gray for MapAnything. Their open marker shapes identify model
variants. Single-column preset legends show only `low`, `med`, `high`, `xhigh`,
and `max` on one row. Full-width comparison legends retain their C/R settings:
low=C16/R16, med=C32/R16, high=C64/R16, xhigh=C64/R24, and max=C128/R24.
Preset connectors interpolate the endpoint colors from gold to dark red as
inference effort increases. Each segment stays straight on the logarithmic
compute axis; intermediate colors do not represent additional measurements.

In C/R analysis, depth is given by the horizontal axis or by the four points on
each capacity curve, ordered left to right as R8, R16, R24, R32. The FLOPs plot
checks that compute strictly increases in this order before publishing.

Compute-versus-performance plots place a gray diagonal arrow and `Better` label
in free space near the LoopViM sweep, avoiding marks, connecting lines, and
parameter bubbles. The arrow points up-left for scores and down-left for errors:
lower compute and respectively higher scores or lower errors are preferred.
These annotations do not define a trade-off rate. Colored lines join configurations;
only the gray dashed line in the optional `task_score_pareto_*` figures denotes a
computed frontier. Input-view and recurrent-depth sweeps have no diagonal direction cue.

Accuracy plots retain all eight measured view counts, with sparse markers and
horizontal tick labels; only the 24-view tick label is omitted to prevent overlap.
The displayed baseline name is
`MapAnything`; its evaluation mode remains memory-efficient (ME), as recorded in
the protocol and the `mapanything_me` model ID.
FLOPs axes retain logarithmic spacing and show explicit numeric tick labels
(for example, `2`, `5`, `10`, `20`), rather than powers of ten.

## DA3 CUDA initialization

DA3 profiling initializes the CUDA solver before loading the model. This avoids
creating the solver handle during a high-memory ray-pose forward. The setup is
outside the measurement interval; the three full model warmups and five timed
forwards remain unchanged. The measurement record includes
`cuda_linalg_initialization`. Solver initialization failures remain errors and
do not define a memory-capacity boundary.
