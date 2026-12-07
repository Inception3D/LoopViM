# Training

Prepare the environment and datasets using the README and [data guide](data.md).
Activate that environment, edit `.env.example` into `.env`, and run `source .env`.
Stage 1 needs the pretrained DINOv2 ViT-B/14 register encoder at
`$OFFLINE_CKPTS/torch_hub/checkpoints/dinov2_vitb14_reg4_pretrain.pth`.

To prepare the public encoder checkpoint in a new environment:

```bash
mkdir -p "$OFFLINE_CKPTS/torch_hub/checkpoints"
curl -fL https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth \
  -o "$OFFLINE_CKPTS/torch_hub/checkpoints/dinov2_vitb14_reg4_pretrain.pth"
```

| Stage | Initialization and trainable parameters | Steps | Peak LR | Warmup | Training R | Images / tokens per rank |
|---|---|---:|---:|---:|---|---|
| 1 | Pretrained DINO encoder; Linear head, full model | 200,000 | 3e-4 | 0 | integers 8–16 | 288 / 135360 |
| 2 | Stage 1 endpoint; Linear head, full model | 200,000 | 1e-5 | 5,000 | 8, 16, 24, 32 | 288 / 110000 |
| 3 | Stage 2 endpoint; Conv head, depth decoder only | 100,000 | 1e-4 | 500 | same as stage 2 | 36 / 20736 |
| 4 | Stage 3 endpoint; Conv head, full model | 100,000 | 1e-6 | 2,000 | same as stage 2 | 108 / 62208 |

Each training sample contains 2–18 views with a nominal long side of 504 pixels.
Batch orientation matches the source sequence's orientation. Stage 1 samples recurrent depth
as `R = round(8 + 8u)` with `u ~ Beta(2, 1)`. In stages 2–4, `round(3u)` indexes
the four depths in the table. All stages independently sample memory capacity
from 16, 32, 64, and 128 using the same index rule.

All losses use predictions from the final recurrent state. All stages use BF16, seed 42,
AdamW, weight decay 0.05, and one optimizer update per packed batch. The encoder
LR multiplier is 0.1 in stages 1, 2, and 4. Cosine decay ends at 1% of peak LR.
Gradient checkpointing is enabled except in stage 3.

Stage 3 retains the depth decoder's projection and transformer blocks, initializes
the Conv output layers, and trains the entire depth decoder with ray and camera
losses disabled. Stage 4 fine-tunes the full model with the trained Conv output
and enables both losses.

## Launch

The launcher uses an existing Slurm allocation. It defaults to **4 nodes × 8 GPUs**;
pass `--nodes 1` for 1 node × 8 GPUs. Execute once from an allocated compute node.
It checks ownership, GPU availability and each node's data/config consistency.
It never submits an allocation or releases one.

```bash
bash scripts/train.sh stage1 --dry-run
bash scripts/train.sh stage1
bash scripts/train.sh stage2 --init-checkpoint "$DVLT_EXPERIMENT_OUTPUT/<stage1>/<timestamp>/checkpoint-200000"
bash scripts/train.sh stage3 --init-checkpoint "$DVLT_EXPERIMENT_OUTPUT/<stage2>/<timestamp>/checkpoint-200000"
bash scripts/train.sh stage4 --init-checkpoint "$DVLT_EXPERIMENT_OUTPUT/<stage3>/<timestamp>/checkpoint-100000"
```

`--dry-run` checks files and prints the resolved configuration and commands on
CPU; it does not launch Slurm workers, Accelerate or CUDA. Data/cache/DINO assets
must already exist. `--output-dir`, `--experiment-name` and `--master-port` customize
deployment without changing the recipe. Use the same output root and experiment
name when resuming a custom-named run.

The paper reports training on 32 GPUs in all four stages. The optional 8-GPU
launch keeps the same per-GPU packing limits, learning rates and step counts,
so it processes fewer samples per update.

## Stage transitions and interruption

Keep complete stage endpoint checkpoint directories together with their parent
`config.yaml` and generated `training_stage.json`. Cross-stage initialization
loads model weights and resets optimizer/scheduler/RNG state. An 8-rank parent
can initialize a 32-rank stage, or the reverse. Inference-only weights do not
replace these complete training checkpoints.

Training runs are logged to the `loopvim` tracker project.

For interruption within a stage, preserve the same world size and data identity:

```bash
bash scripts/train.sh stage2 --resume-checkpoint "$DVLT_EXPERIMENT_OUTPUT/<stage2>/<timestamp>/checkpoint-<step>"
```

Choose the highest complete checkpoint. An interrupted newer save is skipped and
listed under `incomplete_checkpoints` in the launch plan; its files are preserved.
Selecting an incomplete checkpoint or an older complete checkpoint is rejected.
Do not also pass `--init-checkpoint`.
Full-state resume preserves trained weights, optimizer, scheduler, sampler and
per-rank RNG. It checks the saved resolved configuration and recorded dataset,
cache and orientation-manifest identities. Keep the run's `config.yaml` and
`training_stage.json` beside its checkpoint directories. DINO initialization
files are not required for full-state resume.
Validation and checkpoints run every 2,000 updates; stage 1 validates
R16 and stages 2–4 validate R16, R24 and R32. For the reconstruction benchmark,
see [evaluation.md](evaluation.md).
