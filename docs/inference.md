# Inference and Demo

The two final model IDs are `loopvim-stage2-linear-final` and
`loopvim-stage4-conv-final`. The Demo selects the Conv model by default.

The loader reads the architecture from the configuration bundled with the package.
See [Stage 2 Linear](../src/dvlt/config/experiments/loopvim-stage2-linear-final.yaml)
and [Stage 4 Conv](../src/dvlt/config/experiments/loopvim-stage4-conv-final.yaml).

Place each model's `model.safetensors` in:

```text
outputs/final_models/
├── loopvim-stage2-linear-final/model.safetensors
└── loopvim-stage4-conv-final/model.safetensors
```

Set `LOOPVIM_FINAL_MODELS_ROOT` to use another root. Relative paths, including the
default `outputs/final_models`, are relative to the current working directory.
You can replace a weight file in place; restart the Demo after replacing a loaded model. No manifest is
required. Loading enforces matching state keys and tensor shapes, and checks
the final architecture against its shipped configuration. C, R, memory initialization seed
and decoding chunk size can change without changing that architecture. For direct
Python use, a composed config can override `trainer.ckpt_dir` with a local
weight file or model directory. Missing final weights fail locally.

```bash
GRADIO_ANALYTICS_ENABLED=False python -m dvlt.scripts.gradio_demo \
  --default-model loopvim-stage4-conv-final --server-port 7861 \
  --output-root outputs/gradio_render
```

Run one Demo process per user. The app keeps uploaded frames, predictions and
model settings in process-wide state. For remote use, bind it to localhost
and forward the port to your browser.

Upload images or a video, then click **Run Inference**. For final models, the
default is **xhigh**. The paper compares five presets from **low** to **max** on
the quantitative benchmark. The Demo also offers **ultra**, used in the
supplementary qualitative comparisons.

| Effort | Memory capacity C | Recurrent depth R |
| --- | ---: | ---: |
| low | 16 | 16 |
| med | 32 | 16 |
| high | 64 | 16 |
| xhigh (default) | 64 | 24 |
| max | 128 | 24 |
| ultra | 128 | 32 |

Selecting a preset updates both R and C. The two dropdowns also allow independent
adjustment; the preset label follows a matching pair or displays `custom`.
R offers 8/16/24/32 and accepts other integers from 1 to 64; C offers 16/32/64/128.
The sampling seed remains independently editable and defaults to 0. Changing
effort, R, C or seed invalidates the previous prediction. The interactive Demo
and `--offline` preserve image orientation. Each frame is resized by its longest
side, center-cropped to multiples of the patch size and padded when frame shapes
differ. The input gallery can change the reference frame. Video export keeps
the original chronological order.

The interactive Demo and `--offline` both use **xhigh** (C64/R24, seed 0)
for the two final LoopViM models. Baselines use their own inference settings.
The direct Python loader follows its model configuration (C64/R16, seed 0 by default).

C is the per-view-equivalent patch budget. For S views, initialization samples
S×C patch features without replacement across all views after the first local
update. It also copies each view's camera token and four register tokens,
giving S×(C+5) memory tokens. R is the number of recurrent iterations.

The point cloud supports confidence filtering and point limits. The default
confidence percentile threshold is 10, and camera frustums use 3% of the scene
radius. Download GLB
from the viewer or RRD from the download field. **Render Video** reuses the
current prediction and supports bird's-eye, follow, or source cameras, with
either original or sampled playback timing. Install the `demos` extra for video
export. Rendering uses FFmpeg from `PATH`, or the bundled `imageio-ffmpeg` binary
when no system FFmpeg is available.

Released DVLT, VGGT, VGGT-Omega, DA3, Pi3, Pi3X and MapAnything baselines
remain available. Their wrappers load on selection, so only the selected
baseline's optional dependencies and weights are needed. `OFFLINE_CKPTS` can
point to an existing bundle of baseline weights.

For headless export, use `--offline`. To regenerate an existing export with
the current defaults, add `--overwrite` or choose a new output directory.

```bash
python -m dvlt.scripts.gradio_demo --offline \
  --input /path/to/images --models loopvim-stage4-conv-final \
  --output-root outputs/predictions
```

You can repeat `--input` for multiple scenes. For example, `office/images` and
`library/images` get separate directories under the output root: `images/` and
`images--<path-hash>/`. The log shows which input owns each directory. Subsequent
runs reuse that mapping, including with `--overwrite`. An export from an older
version has no input marker, so a new export goes alongside it.

Add `--render-video` to also write an MP4, or `--video-only` for the MP4 alone.
Like the web Demo, the default video uses a bird's-eye camera, a 500,000-point
limit, the 10th confidence percentile, sky masking and a 3% camera frustum.
For input videos, both sample at 2 FPS and play back on the original RGB timeline.
`--max-points`, `--conf-threshold` and `--frustum-scale` also apply to the video.
An explicit `--render-config` YAML overrides just the video fields it supplies.

The API also accepts runtime inference overrides:

```python
from accelerate import Accelerator
from dvlt.util.final_models import load_final_model
from dvlt.util.model_registry import compose_experiment

config = compose_experiment("loopvim-stage4-conv-final")
config.model.recurrent_depth = 32
config.model.memory_capacity = 128
config.model.memory_init_seed = 0
model = load_final_model(
    "loopvim-stage4-conv-final",
    accelerator=Accelerator(mixed_precision=config.trainer.mixed_precision),
    config=config,
)
```

## Optional baselines

The original DVLT and MapAnything code are installed with this project. Install
only the other baselines you intend to use; their weights and upstream terms are
separate from this code. Use `--no-deps` to preserve this project's version pins,
then install any missing optional dependencies required by that baseline.

```bash
python -m pip install --no-deps git+https://github.com/facebookresearch/vggt.git
python -m pip install --no-deps git+https://github.com/facebookresearch/vggt-omega.git
python -m pip install --no-deps git+https://github.com/ByteDance-Seed/Depth-Anything-3.git
python -m pip install --no-deps git+https://github.com/yyfz/Pi3.git
```

Pi3 and Pi3X share the Pi3 source package. These baseline packages are optional
for LoopViM training. Each wrapper reports any missing dependency when selected.

An optional `OFFLINE_CKPTS` root can contain Hugging Face-style asset directories
at `hf/<owner>/<model>/` and DINO encoder weights under
`torch_hub/checkpoints/`. Otherwise the baseline's upstream loader resolves its
checkpoint. The two final LoopViM models always require their explicit local weights.
