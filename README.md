<h1 align="center"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/media/loopvim-mark.svg"><img src="docs/media/loopvim-sparkle.webp" width="37" height="40" align="absmiddle" alt=""></picture>&nbsp;<a href="https://rover-xingyu.github.io/LoopViM/">LoopViM: Looped Visual Memory Transformer</a></h1>

<p align="center">
  <a href="https://rover-xingyu.github.io/LoopViM/"><img src="docs/media/project-page.svg" height="20" alt="LoopViM project page"></a>&nbsp;<picture><img src="docs/media/arxiv.svg" height="20" alt="arXiv"></picture>&nbsp;<a href="https://huggingface.co/Inception3D/LoopViM"><img src="docs/media/model-weights.svg" height="20" alt="Model weights on Hugging Face"></a>
  <a href="https://x.com/RoverXingyu"><img src="docs/media/x.svg" height="20" alt="X @RoverXingyu"></a>&nbsp;<a href="https://bsky.app/profile/xingyu-chen.bsky.social"><img src="docs/media/bluesky.svg" height="20" alt="Xingyu Chen on Bluesky"></a>
</p>

<p align="center">
  <a href="https://rover-xingyu.github.io/">Xingyu Chen</a>,
  <a href="https://fanegg.github.io/">Yue Chen</a>,
  <a href="https://gaohchen.github.io/">Huachen Gao</a>,
  <a href="https://mabaorui.github.io/">Baorui Ma</a>,
  <a href="https://www.cvlibs.net/">Andreas Geiger</a>,
  <a href="https://apchenstu.github.io/">Anpei Chen</a>
</p>

https://github.com/user-attachments/assets/0b85e9a5-3620-450e-892b-e97882e3b456

More loops let a transformer think deeper, but each takes time. We run **24 loops, going 3× deeper than full attention on the same time budget.**

How? We loop over a summary of the images in working memory. Full attention links every pair of image patches. LoopViM links them through working memory.

The more images you add, the bigger the speedup. At 1,000 images, LoopViM runs the same number of loops in about **10% of the time** full attention takes.

LoopViM sets a **new Pareto frontier for 3D reconstruction**. You get better results with less compute. [See the quality–compute curve.](https://rover-xingyu.github.io/LoopViM/#lvmt-pareto)

[![Mean reconstruction task score versus mean TFLOPs for LoopViM and the comparison models](docs/media/quality-compute.png)](https://rover-xingyu.github.io/LoopViM/#lvmt-pareto)

Here’s what thinking deeper looks like in 3D. [Try the slider.](https://rover-xingyu.github.io/LoopViM/#effort)

https://github.com/user-attachments/assets/02bbd7cb-26b5-48c3-80ba-4cb2aae83c92

## Install

From the repository root, create a Python 3.11 environment and install LoopViM.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[demos,dev]'
```

## Final models and Demo

Choose a checkpoint for inference. Within each model, all reasoning effort presets
share the same weights.

| Checkpoint | Depth output | When to use it |
| --- | --- | --- |
| [Stage 4 Conv](https://huggingface.co/Inception3D/LoopViM/tree/main/loopvim-stage4-conv-final) | Convolutional | Default demo and the paper's main results |
| [Stage 2 Linear](https://huggingface.co/Inception3D/LoopViM/tree/main/loopvim-stage2-linear-final) | Linear | Reconstruction with the Stage 2 checkpoint |

For private access, sign in with `hf auth login`. Set `MODEL` to the checkpoint
you want to download and run.

```bash
MODEL=loopvim-stage4-conv-final  # or loopvim-stage2-linear-final
hf download Inception3D/LoopViM "$MODEL/model.safetensors" --local-dir outputs/final_models
```

Start the demo on a GPU.

```bash
CUDA_VISIBLE_DEVICES=0 GRADIO_ANALYTICS_ENABLED=False \
python -m dvlt.scripts.gradio_demo \
  --default-model "$MODEL" --server-port 7861 \
  --output-root outputs/gradio_render
```

Open [the demo](http://localhost:7861), upload images or a video, and select
**Run Inference** to view the reconstruction. The default preset is **xhigh**
(C64/R24). For a remote GPU, forward port 7861 to your browser.
See the [inference guide](docs/inference.md) for Python examples and offline export.

## Prepare data

For training or evaluation, configure the dataset and output paths in `.env`.

```bash
cp .env.example .env
# Edit the data, cache, checkpoint and output paths in .env.
source .env
```

Follow [the data guide](docs/data.md) for official downloads, separate preprocessing
environments, per-source conversions and checks. It covers all 22 training sources,
13 WAI validation sources and three dense benchmark sources. The
[dataset statistics table](docs/data/statistics.md) lists scene/frame counts,
validation limits and nominal training shares. Inspect a dataset's stages before executing them:

```bash
python -m dvlt.scripts.prepare_dataset list
python -m dvlt.scripts.prepare_dataset plan --dataset ase_wai
```

After converting the data and checking sample frames, source `.env` and build the covisibility
graph, WAI inventory, raw index, source-orientation database and validation cache:

```bash
bash scripts/prepare_data.sh --dry-run
bash scripts/prepare_data.sh
```

Preparation scans and decodes the datasets. Set the cache paths in `.env` to a
volume with room for the generated files.

## Train

Stage 1 initializes the ViT-B/14 encoder from DINOv2 and trains the full
reconstruction model with a linear depth head. Each subsequent stage starts
from the preceding stage's checkpoint.

Training uses PyTorch 2.5.1 and Accelerate 1.8.1. All nodes need the same
environment and access to the configured data and output paths.
Run the launcher **once inside an existing Slurm allocation**. The default is
**4 nodes × 8 GPUs (32 GPUs)**; use `--nodes 1` for 8 GPUs. Both use the same
per-rank data budgets and optimizer schedules.

```bash
python -m dvlt.scripts.train_recipe stage1 --dry-run
python -m dvlt.scripts.train_recipe stage1
python -m dvlt.scripts.train_recipe stage2 --init-checkpoint /path/to/stage1/checkpoint-200000
python -m dvlt.scripts.train_recipe stage3 --init-checkpoint /path/to/stage2/checkpoint-200000
python -m dvlt.scripts.train_recipe stage4 --init-checkpoint /path/to/stage3/checkpoint-100000
```

| Stage | Training | Steps | Learning rate | Warmup |
|---|---|---:|---:|---:|
| 1 | Full model / Linear depth output | 200,000 | 3e-4 | 0 |
| 2 | Full model / Linear, R = 8, 16, 24, 32 | 200,000 | 1e-5 | 5,000 |
| 3 | Depth decoder only / Conv depth output | 100,000 | 1e-4 | 500 |
| 4 | Full model / Conv depth output | 100,000 | 1e-6 | 2,000 |

To resume an interrupted stage, use its complete checkpoint and the same world size.

```bash
python -m dvlt.scripts.train_recipe stage2 --resume-checkpoint /path/to/stage2/checkpoint-120000
```

See the [training guide](docs/training.md) for launcher options, the validation
schedule, and the DINOv2 checkpoint layout.

## Evaluate

The [evaluation guide](docs/evaluation.md) covers the three-dataset benchmark,
16 LoopViM configurations and nine baseline configurations, runtime and peak GPU
memory, the maximum number of input views tested, FLOPs, and plotting commands. Preparation fixes the
actual input frame sequences and current model weights for a run. Quality evaluation uses
each model's native image width with rectangular crops for ETH3D and ScanNet++ and
square inputs for TartanAirV2-WB. FLOPs and runtime use square inputs at the same width.

For completed runs, `python -m dvlt.scripts.evaluate render --run /path/to/run
--output /path/to/new_figures --suite datasets` produces twelve figure triplets
for each benchmark and Average3, including all-configuration Pareto frontiers.
The default `--suite paper` generates eleven evaluation plots.

Use `python -m dvlt.scripts.evaluate prepare --help` to configure local data and
weights, then `python -m dvlt.scripts.evaluate run --manifest /path/to/manifest.json
--dry-run` to verify the run before execution. The coordinator uses an existing
Slurm allocation. Use the same manifest to resume an interrupted run.

## Development

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest tests -q
python -m pip wheel --no-deps . --wheel-dir dist
```

For release builds, run the wheel command from a clean checkout.

## Attribution and licenses

The `loopvim` distribution includes the `dvlt` and modified `mapanything` Python
packages. MapAnything provides the WAI dataset readers and its inference baseline.
Its modified sources are in `third_party/map-anything`. Original DVLT code and
attribution are retained. Optional baselines are listed in the
[inference guide](docs/inference.md#optional-baselines).

See [LICENSE](LICENSE), [third-party notices](THIRD_PARTY_LICENSES.md) and the
[MapAnything notice](third_party/map-anything/NOTICE). Baseline weights and
dependencies retain their respective upstream terms.
