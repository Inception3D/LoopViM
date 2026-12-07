# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for LoopViM.

import copy
import gc
import json
import logging
import math
import os
import random
import shutil
import subprocess
import tempfile
import time
import warnings
from collections.abc import Mapping
from datetime import datetime, timedelta
from numbers import Number
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import (
    DistributedDataParallelKwargs,
    InitProcessGroupKwargs,
    ProjectConfiguration,
    broadcast_object_list,
    set_seed,
)
from omegaconf import OmegaConf
from torch import nn
from torch.utils.collect_env import get_pretty_env_info

from dvlt.common.constants import DataField
from dvlt.common.tensor import to_device
from dvlt.config.schema import Config
from dvlt.data.module import DataModule
from dvlt.engine.profiler import Profiler
from dvlt.engine.progress import ProgressBar
from dvlt.engine.scheduler import SchedulerType, get_scheduler
from dvlt.model.base import Module
from dvlt.model_components import set_attn_backend
from dvlt.util.sanity_check import MockAcceleratorTrackers


logger = get_logger(__name__)


_MEMORY_WORKLOAD_METRICS = (
    "recurrent_depth",
    "memory_capacity",
    "batch_scenes",
    "batch_views",
    "patch_tokens",
    "spatial_patch_tokens",
    "num_sampled_patch_tokens",
    "accounted_patch_tokens",
    "accounted_patch_tokens_per_view",
    "effective_tokens",
)


def _normalize_validation_dataset_groups(groups) -> dict[str, tuple[str, ...]]:
    if groups is None:
        return {}
    if not isinstance(groups, Mapping):
        raise ValueError("trainer.validation_dataset_groups must be a mapping of group names to dataset lists")
    normalized: dict[str, tuple[str, ...]] = {}
    assigned: set[str] = set()
    for group_name, dataset_names in groups.items():
        if not isinstance(group_name, str) or not group_name:
            raise ValueError(f"validation group names must be non-empty strings, got {group_name!r}")
        if isinstance(dataset_names, (str, bytes)):
            raise ValueError(f"validation group {group_name!r} must contain a sequence of dataset names")
        names = tuple(dataset_names)
        if not names or not all(isinstance(name, str) and name for name in names):
            raise ValueError(f"validation group {group_name!r} must contain non-empty dataset names")
        if len(set(names)) != len(names):
            raise ValueError(f"validation group {group_name!r} contains duplicate datasets: {names!r}")
        overlap = assigned.intersection(names)
        if overlap:
            raise ValueError(f"validation datasets may belong to only one group; repeated: {sorted(overlap)!r}")
        assigned.update(names)
        normalized[group_name] = names
    return normalized


def _normalize_validation_recurrent_depths(step_counts) -> Optional[tuple[int, ...]]:
    if step_counts is None:
        return None
    if isinstance(step_counts, (str, bytes)):
        raise ValueError("trainer.validation_recurrent_depths must be a non-empty sequence of unique positive ints")
    try:
        normalized = tuple(step_counts)
    except TypeError as exc:
        raise ValueError(
            "trainer.validation_recurrent_depths must be a non-empty sequence of unique positive ints"
        ) from exc
    if not normalized:
        raise ValueError("trainer.validation_recurrent_depths must not be empty")
    if not all(isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in normalized):
        raise ValueError(f"trainer.validation_recurrent_depths must contain only positive ints, got {normalized!r}")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"trainer.validation_recurrent_depths must contain unique values, got {normalized!r}")
    return normalized


def _checkpoint_step(checkpoint_path: str | os.PathLike[str]) -> int:
    """Extract a non-negative optimizer step from a checkpoint directory."""

    checkpoint_name = os.path.basename(os.fspath(checkpoint_path).rstrip(os.sep))
    if not checkpoint_name.startswith("checkpoint-"):
        raise ValueError(f"Checkpoint name must start with 'checkpoint-', got {checkpoint_name!r}")
    step_text = checkpoint_name.removeprefix("checkpoint-")
    if not step_text.isdigit():
        raise ValueError(f"Checkpoint step must be a non-negative integer, got {checkpoint_name!r}")
    return int(step_text)


def _capture_training_rng_state(device: torch.device) -> Dict[str, Any]:
    """Capture process-local RNG streams that validation may consume."""

    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state(device)
    return state


def _restore_training_rng_state(state: Dict[str, Any], device: torch.device) -> None:
    """Restore RNG streams captured by :func:`_capture_training_rng_state`."""

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state:
        torch.cuda.set_rng_state(state["torch_cuda"], device)


def _train_loader_rebuild_due(
    enabled: bool,
    global_step: int,
    validation_steps: int,
    single_batch_overfit: bool,
    every_n_validations: int = 1,
) -> bool:
    """Return whether this optimizer step is a validation rebuild boundary."""

    if every_n_validations < 1:
        raise ValueError("rebuild_train_dataloader_every_n_validations must be at least 1")
    if not enabled or single_batch_overfit or global_step % validation_steps != 0:
        return False
    validation_ordinal = global_step // validation_steps
    return validation_ordinal % every_n_validations == 0


def _gather_train_loader_rebuild_time_max(accelerator, local_rebuild_time: float) -> Dict[str, float | int]:
    """Return the slowest rank's loader lifecycle work time and rank."""

    local_value = torch.tensor([[local_rebuild_time]], device=accelerator.device, dtype=torch.float32)
    gathered = accelerator.gather(local_value).reshape(-1).detach().cpu()
    max_value, max_rank = gathered.max(dim=0)
    return {
        "train_loader_rebuild_time_max": float(max_value.item()),
        "train_loader_rebuild_time_max_rank": int(max_rank.item()),
    }


class SingleBatchIterator:
    """Iterator that yields fresh copies of a single batch indefinitely."""

    def __init__(self, batch, length, device):
        self.batch = batch
        self.length = length
        self.device = device
        self.index = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.index >= self.length:
            raise StopIteration
        self.index += 1
        # Create a copy and then move to device - more efficient than copying on device
        batch_copy = copy.deepcopy(self.batch)
        return to_device(batch_copy, self.device, non_blocking=True)

    def __len__(self):
        return self.length


class TensorBoardEventTracker:
    """Small tracker adapter for auxiliary TensorBoard event streams."""

    name = "tensorboard"

    def __init__(self, log_dir: os.PathLike[str] | str, purge_step: Optional[int] = None):
        from torch.utils.tensorboard import SummaryWriter  # noqa: PLC0415 - optional dependency

        self.writer = SummaryWriter(str(log_dir), purge_step=purge_step)

    def log(self, values: Dict[str, Any], step: Optional[int] = None):
        step = 0 if step is None else step
        for key, value in values.items():
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu()
                if value.numel() == 1:
                    self.writer.add_scalar(key, value.item(), step)
                else:
                    self.writer.add_histogram(key, value.float(), step)
            elif isinstance(value, Number):
                self.writer.add_scalar(key, value, step)

    def close(self):
        self.writer.flush()
        self.writer.close()


class Trainer:
    """Trainer class.

    This class is responsible for training a model, logging, checkpointing, etc.
    """

    def __init__(
        self,
        model: Module,
        data: DataModule,
        # callbacks
        callbacks: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
        # prediction caching
        load_cached_predictions: bool = False,
        write_predictions: bool = False,
        # logging
        output_dir: str = "outputs",
        experiment_name: str = "unnamed",
        timestamp: Optional[str] = None,
        logging_dir: str = "logs",
        experiment_logger: Tuple[str, ...] = ("wandb",),
        wandb_project_name: str = "dvlt",
        tqdm: bool = False,
        print_step_interval: int = 10,
        batched_metric_sync: bool = False,
        metric_log_interval: int = 1,
        tensorboard_purge_on_resume: bool = False,
        # training loop
        seed: Optional[int] = None,
        max_train_steps: int = 50_000,
        validation_steps: int = 5000,
        validation_batches: int = 0,  # 0 means use all batches
        rebuild_train_dataloader_after_validation: bool = False,
        rebuild_train_dataloader_every_n_validations: int = 1,
        preserve_training_rng_during_validation: bool = False,
        replay_incomplete_validation_on_resume: bool = False,
        ckpt_dir: str = "",
        pretrained_load_strict: bool = False,
        validation_recurrent_depths: Optional[List[int]] = None,
        validation_dataset_groups: Optional[Dict[str, List[str]]] = None,
        # debugging
        single_batch_overfit: bool = False,
        sanity_check: bool = False,
        # checkpointing
        checkpointing_steps: int = 5000,
        checkpoints_total_limit: int = 2,
        resume_from_checkpoint: Optional[str] = None,
        # ddp
        find_unused_parameters: bool = False,
        static_graph: bool = False,
        # training & speed optimizations
        gradient_accumulation_steps: int = 1,
        gradient_checkpointing: bool = False,
        gradient_bucket_view: bool = True,
        allow_tf32: bool = False,
        cudnn_deterministic: bool = False,
        cudnn_benchmark: bool = True,
        mixed_precision: str = "no",
        attn_backend: str = "auto",
        set_grads_to_none: bool = False,
        # learning rate & scheduler
        learning_rate: float = 1e-5,
        lr_scheduler: str = "constant",
        lr_warmup_steps: int = 500,
        lr_num_cycles: float = 0.5,
        lr_power: float = 1.0,
        lr_min_ratio: float = 0.01,
        lr_param_group_multipliers: Optional[Dict[str, float]] = None,
        scale_lr: Optional[str] = None,
        # optimizer & grad
        adam_beta1: float = 0.9,
        adam_beta2: float = 0.999,
        adam_weight_decay: float = 1e-2,
        adam_epsilon: float = 1e-08,
        max_grad_norm: float = 1.0,
        # profiling
        profiler: str = "minimal",
        profiler_dir: str = "profiler_stats",
        pytorch_profile_memory: bool = True,
        pytorch_with_stack: bool = True,
        pytorch_record_shapes: bool = True,
    ):
        """Trainer init.

        Args:
            model: The model to use.
            data: The data module to use.
            output_dir: Output directory.
            experiment_name: Experiment name.
            timestamp: Timestamp.
            logging_dir: Logging subdir.
            experiment_logger: Experiment logger(s) to use: tensorboard or wandb.
            wandb_project_name: Wandb project name.
            tqdm: Whether to use tqdm for progress bar. If False, the progress bar print sequentially every 10 steps.
            print_step_interval: Print progress bar every X steps.
            batched_metric_sync: Whether to synchronize train loss/logging scalars with one mean all-reduce.
            metric_log_interval: Accumulate and synchronize train logging metrics every X optimizer steps.
            tensorboard_purge_on_resume: Hide abandoned TensorBoard events after a full-state resume checkpoint.
            seed: Random seed.
            max_train_steps: Total number of training steps to perform.
            validation_steps: Run validation every X steps.
            validation_batches: Number of batches to validate on. 0 means use all batches.
            rebuild_train_dataloader_after_validation: Whether to replace training workers at validation boundaries.
            rebuild_train_dataloader_every_n_validations: Replace workers every N global validation boundaries.
            preserve_training_rng_during_validation: Restore training RNG streams after validation.
            replay_incomplete_validation_on_resume: Replay incomplete configured validation sweep routes at resume.
            ckpt_dir: Pretrained checkpoint to init the model from.
            pretrained_load_strict: Require a clean architecture match for model-only warm starts.
            validation_recurrent_depths: Optional ordered inference-step sweep. The first value uses the
                primary validation output/event stream; later values use depth-specific streams.
            validation_dataset_groups: Optional disjoint dataset groups for macro metrics from the same forward pass.
            single_batch_overfit: Whether to train on a single batch repeatedly (for debugging).
            sanity_check: Whether to run in sanity check mode (temp dirs, mock loggers, limited steps).
            find_unused_parameters: Whether to find unused parameters in DDP.
            static_graph: Whether to use static graph in DDP.
            checkpointing_steps: Save a checkpoint of the training state every X updates. Checkpoints can be used for resuming training via `--resume_from_checkpoint`.
            checkpoints_total_limit: Max number of checkpoints to store. Set to -1 to keep all.
            resume_from_checkpoint: Whether training should be resumed from a previous checkpoint. Use 'latest', a checkpoint path or name (e.g. 'checkpoint-100').
            gradient_accumulation_steps: Number of updates steps to accumulate before performing a backward/update pass.
            gradient_checkpointing: Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.
            gradient_bucket_view: Whether or not to use gradient bucket view to save memory.
            allow_tf32: Whether or not to allow TF32 on Ampere GPUs. Note that this trades off numerical precision for speed.
            cudnn_deterministic: Whether to use deterministic cudnn operations.
            cudnn_benchmark: Whether to use cudnn benchmark mode.
            mixed_precision: Whether to use mixed precision. Choose between no, fp16 and bf16 (bfloat16). Bf16 requires PyTorch >= 1.10 and an Nvidia Ampere GPU.
                Default to the value of accelerate config of the current system or the flag passed with the `accelerate.launch` command.
                Use this argument to override the accelerate config.
            set_grads_to_none: Save more memory by using setting grads to None instead of zero. Be aware, that this changes certain behaviors,
                so disable this argument if it causes any problems.
            learning_rate: Initial learning rate (after the potential warmup period) to use.
            lr_scheduler: One of linear, cosine, cosine_with_restarts, polynomial, constant, constant_with_warmup.
            lr_warmup_steps: Number of steps for the warmup in the lr scheduler.
            lr_num_cycles: Number of hard resets of the lr in cosine_with_restarts scheduler.
            lr_power: Power factor of the polynomial scheduler.
            lr_param_group_multipliers: Multipliers for the learning rate of different parameter groups.
            scale_lr: Scale learning rate based on batch size.
            adam_beta1: The beta1 parameter for the Adam optimizer.
            adam_beta2: The beta2 parameter for the Adam optimizer.
            adam_weight_decay: Weight decay to use.
            adam_epsilon: Epsilon value for the Adam optimizer.
            max_grad_norm: Maximum gradient norm.
            profiler: Profiler mode ('minimal', 'full', 'pytorch', 'memory').
            profiler_dir: Relative directory within output_dir to save profiler data.
            pytorch_profile_memory: For PyTorch profiler, whether to track memory usage (increases output size).
            pytorch_with_stack: For PyTorch profiler, whether to record stack traces (increases output size).
            pytorch_record_shapes: For PyTorch profiler, whether to record tensor shapes.
        """
        # Store model and data
        self.model = model
        self.data_module = data
        self.callbacks = {k: v for k, v in (callbacks or {}).items() if v is not None}
        self.load_cached_predictions = load_cached_predictions
        self.write_predictions = write_predictions

        # Store all parameters
        self.timestamp = timestamp if timestamp is not None else datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.experiment_name = experiment_name
        self.output_dir = output_dir
        self.logging_dir = logging_dir
        self.experiment_logger = experiment_logger
        self.wandb_project_name = wandb_project_name
        self.tqdm = tqdm
        self.print_step_interval = print_step_interval
        self.batched_metric_sync = batched_metric_sync
        self.metric_log_interval = metric_log_interval
        self.tensorboard_purge_on_resume = tensorboard_purge_on_resume
        self.seed = seed
        self.max_train_steps = max_train_steps
        self.validation_steps = validation_steps
        self.validation_batches = validation_batches
        self.rebuild_train_dataloader_after_validation = rebuild_train_dataloader_after_validation
        self.rebuild_train_dataloader_every_n_validations = rebuild_train_dataloader_every_n_validations
        self.preserve_training_rng_during_validation = preserve_training_rng_during_validation
        self.replay_incomplete_validation_on_resume = replay_incomplete_validation_on_resume
        if self.rebuild_train_dataloader_every_n_validations < 1:
            raise ValueError("trainer.rebuild_train_dataloader_every_n_validations must be at least 1")
        if self.rebuild_train_dataloader_after_validation and self.data_module.train_loader_mode == "sample_parallel":
            raise ValueError(
                "trainer.rebuild_train_dataloader_after_validation=true supports only "
                "data.train_loader_mode=batched or bounded_reusable; sample_parallel has a separate "
                "background assembly lifecycle."
            )
        self.ckpt_dir = ckpt_dir
        self.pretrained_load_strict = pretrained_load_strict
        self.validation_recurrent_depths = _normalize_validation_recurrent_depths(validation_recurrent_depths)
        self.validation_dataset_groups = _normalize_validation_dataset_groups(validation_dataset_groups)
        self.single_batch_overfit = single_batch_overfit
        self.sanity_check = sanity_check
        self.find_unused_parameters = find_unused_parameters
        self.static_graph = static_graph
        self.checkpointing_steps = checkpointing_steps
        self.checkpoints_total_limit = checkpoints_total_limit
        self.resume_from_checkpoint = resume_from_checkpoint
        self.gradient_accumulation_steps = gradient_accumulation_steps
        if (
            getattr(self.data_module, "dynamic_memory_token_accounting", False)
            and self.gradient_accumulation_steps != 1
        ):
            raise ValueError("dynamic_memory_token_accounting supports only trainer.gradient_accumulation_steps=1")
        self.gradient_checkpointing = gradient_checkpointing
        self.gradient_bucket_view = gradient_bucket_view
        self.allow_tf32 = allow_tf32
        self.cudnn_deterministic = cudnn_deterministic
        self.cudnn_benchmark = cudnn_benchmark
        self.mixed_precision = mixed_precision
        self.attn_backend = attn_backend
        self.set_grads_to_none = set_grads_to_none
        self.learning_rate = learning_rate
        self.lr_scheduler = lr_scheduler
        self.lr_warmup_steps = lr_warmup_steps
        self.lr_num_cycles = lr_num_cycles
        self.lr_power = lr_power
        self.lr_min_ratio = lr_min_ratio
        self.lr_param_group_multipliers = lr_param_group_multipliers
        self.scale_lr = scale_lr
        self.adam_beta1 = adam_beta1
        self.adam_beta2 = adam_beta2
        self.adam_weight_decay = adam_weight_decay
        self.adam_epsilon = adam_epsilon
        self.max_grad_norm = max_grad_norm
        self.profiler_mode = profiler
        self.profiler_dir = profiler_dir
        self.profiler_profile_memory = pytorch_profile_memory
        self.profiler_with_stack = pytorch_with_stack
        self.profiler_record_shapes = pytorch_record_shapes

        # Accelerate retains every prepared dataloader. Build validation
        # loaders once per Trainer so repeated validation does not accumulate
        # prepared loader objects for the lifetime of the run.
        self._prepared_test_dataloaders = None
        self._recurrent_depth_tensorboard_purge_steps = {}
        self._resume_incomplete_recurrent_depths = ()

        # Validate configuration
        assert self.mixed_precision in ["no", "fp16", "bf16"]
        assert self.lr_scheduler in [e.value for e in SchedulerType]
        assert all(logger in ["wandb", "tensorboard"] for logger in self.experiment_logger)
        if self.metric_log_interval < 1:
            raise ValueError("metric_log_interval must be at least 1.")
        if self.metric_log_interval > 1 and not self.batched_metric_sync:
            raise ValueError("metric_log_interval > 1 requires batched_metric_sync=true.")
        if self.metric_log_interval > 1 and self.profiler_mode != "minimal":
            raise ValueError("Windowed metric logging currently requires trainer.profiler=minimal.")
        if self.replay_incomplete_validation_on_resume and self.validation_recurrent_depths is None:
            raise ValueError(
                "trainer.replay_incomplete_validation_on_resume=true requires a configured validation sweep"
            )
        self.accelerator = None
        self.wandb_id = None

    def setup(self, mode: str = "train", config: Optional[Config] = None):
        """
        Setup the trainer.

        Args:
            mode: Mode to run the trainer in. Determines the name of the log file. One of "train", "test".
            config: Configuration used to initialize trainer, model, data.
        """
        # set paths to absolute paths
        if self.sanity_check:
            # Use temporary directory for sanity check mode
            self.output_dir = Path(tempfile.mkdtemp(prefix="sanity_check_"))
            # Use standard logging since accelerate logger isn't ready yet
            print(f"[SANITY CHECK] Using temporary output directory: {self.output_dir}")
        else:
            self.output_dir = Path(self.output_dir, self.experiment_name, self.timestamp)
        self.logging_dir = Path(self.output_dir, self.logging_dir)
        os.makedirs(self.output_dir, exist_ok=True)

        # setup accelerator
        accelerator_project_config = ProjectConfiguration(project_dir=self.output_dir, logging_dir=self.logging_dir)
        ddp_kwargs = DistributedDataParallelKwargs(
            find_unused_parameters=self.find_unused_parameters,
            gradient_as_bucket_view=self.gradient_bucket_view,
            static_graph=self.static_graph,
        )
        init_kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=1200))

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=self.mixed_precision,
            log_with=list(self.experiment_logger),
            project_config=accelerator_project_config,
            kwargs_handlers=[ddp_kwargs, init_kwargs],
        )
        self._prepared_test_dataloaders = None
        self.output_dir = broadcast_object_list([self.output_dir])[0]

        # save the full configuration as yaml file in the output directory
        if config is not None and self.accelerator.is_main_process:
            if mode == "train" or not (self.output_dir / "config.yaml").exists():
                config.trainer.timestamp = self.timestamp
                with open(self.output_dir / "config.yaml", "w") as f:
                    OmegaConf.save(config, f)

        # store current git commit hash
        if mode == "train" and self.accelerator.is_main_process:
            commit_sha_file = self.output_dir / "git_sha.txt"
            if commit_sha_file.exists():
                with open(commit_sha_file, "r") as f:
                    git_sha = f.read().strip()
                if not git_sha == get_git_sha():
                    logger.warning(
                        f"Git commit hash mismatch: {git_sha} != {get_git_sha()}. You're resuming training from a different commit."
                    )
            else:
                git_sha = get_git_sha()
                with open(commit_sha_file, "w") as f:
                    f.write(git_sha)

        # Disable AMP for MPS.
        if torch.backends.mps.is_available():
            self.accelerator.native_amp = False

        # Make one log on every process with the configuration for debugging.
        logging.basicConfig(
            format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            level=logging.INFO,
        )
        # setup logging to file in the output directory
        logger.info(f"Saving outputs to: {self.output_dir}")
        if self.accelerator.is_main_process:
            log_file = os.path.join(self.output_dir, f"{mode}.log")
            file_handler = logging.FileHandler(log_file)
            formatter = logging.Formatter(
                "[%(asctime)s][%(name)s][%(levelname)s] - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
            )
            file_handler.setFormatter(formatter)
            logging.getLogger().addHandler(file_handler)

        # print accelerator state
        logger.info(self.accelerator.state, main_process_only=False)

        # If passed along, set the training seed now.
        if self.seed is not None:
            set_seed(self.seed + self.accelerator.process_index)
            logger.info(f"Set seed to: {self.seed}")

        # Print environment info
        if mode == "train":
            logger.info("***** Environment Info *****", main_process_only=True)
            logger.info(get_pretty_env_info(), main_process_only=True)

            # Check CUDA memory allocator config
            cuda_alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "not set")
            logger.info(f"PYTORCH_CUDA_ALLOC_CONF: {cuda_alloc_conf}", main_process_only=True)

        # Enable TF32 for faster training on Ampere GPUs,
        # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
        torch.backends.cuda.matmul.allow_tf32 = self.allow_tf32
        torch.backends.cudnn.deterministic = self.cudnn_deterministic
        torch.backends.cudnn.benchmark = self.cudnn_benchmark

        # Create profiler
        profile_dir = os.path.join(self.output_dir, self.profiler_dir)
        os.makedirs(profile_dir, exist_ok=True)

        self.profiler = Profiler(
            mode=self.profiler_mode,
            output_dir=profile_dir,
            profile_memory=self.profiler_profile_memory,
            with_stack=self.profiler_with_stack,
            record_shapes=self.profiler_record_shapes,
        )

    def fit(self):
        # Override settings for sanity check mode
        if self.sanity_check:
            logger.info("[SANITY CHECK] Running in sanity check mode")
            # Override parameters to test all functions quickly
            self.max_train_steps = 11  # Run 11 steps to trigger step 10 visualization
            self.validation_steps = 11  # Run validation after 11 steps
            self.validation_batches = 2  # Use only 2 validation batches
            self.model.log_every_n_steps = 1  # Enable log_train visualization at step 10

            logger.info(
                "[SANITY CHECK] Overriding: max_train_steps=11, validation_steps=11, validation_batches=2, log_every_n_steps=1"
            )

        learning_rate = self.learning_rate
        if self.scale_lr is not None:
            total_batch_size = (
                self.gradient_accumulation_steps * self.data_module.images_per_batch * self.accelerator.num_processes
            )
            if self.scale_lr == "linear":
                scale_factor = total_batch_size
            elif self.scale_lr == "sqrt":
                scale_factor = math.sqrt(total_batch_size)
            else:
                raise ValueError(f"Invalid LR scaling method {self.scale_lr}")
            learning_rate = learning_rate * scale_factor

        optimizer_class = torch.optim.AdamW

        logger.info(f"Initializing optimizer {str(optimizer_class)}")
        lr_param_group_multipliers = self.lr_param_group_multipliers or {}

        # Build id(param) -> group-name map from the model-provided groups so we
        # can preserve LR multipliers while splitting each group into decay /
        # no-decay sub-groups. 1D params (LayerNorm gamma/beta, LayerScale gamma)
        # and biases are excluded from weight decay (MAE / DINOv2 / Pi3 convention).
        # Note: ``self.model`` is the ``Module`` wrapper; iterate the underlying
        # ``nn.Module`` via ``self.model.model`` to get ``named_parameters()``.
        param_to_group: Dict[int, str] = {}
        for group_name, params in self.model.get_param_groups().items():
            for p in params:
                param_to_group[id(p)] = group_name

        buckets: Dict[Tuple[str, bool], List[nn.Parameter]] = {}
        for name, p in self.model.model.named_parameters():
            group_name = param_to_group.get(id(p))
            if group_name is None:
                continue  # not in any trainable group (e.g., frozen in finetune)
            is_decay = (p.ndim > 1) and (not name.endswith(".bias"))
            buckets.setdefault((group_name, is_decay), []).append(p)

        param_groups = []
        n_decay = n_no_decay = 0
        for (group_name, is_decay), ps in buckets.items():
            lr_multiplier = lr_param_group_multipliers.get(group_name, 1.0)
            wd = self.adam_weight_decay if is_decay else 0.0
            param_groups.append(
                {
                    "params": ps,
                    "lr": learning_rate * lr_multiplier,
                    "weight_decay": wd,
                }
            )
            n = sum(p.numel() for p in ps)
            if is_decay:
                n_decay += n
            else:
                n_no_decay += n
        logger.info(
            f"Optimizer param split: decay={n_decay:,} no_decay={n_no_decay:,} "
            f"(WD={self.adam_weight_decay} applied to >1D non-bias params)"
        )

        optimizer = optimizer_class(
            param_groups,
            betas=(self.adam_beta1, self.adam_beta2),
            eps=self.adam_epsilon,
        )

        # The model owns the memory-capacity sampling distribution. Hand the normalized
        # spec to the DataModule before constructing its logical batch sampler,
        # so Capacity-aware packing and the recurrent rollout use the same step draw.
        self._configure_memory_train_sampler()
        # Initialize data module if not provided in init
        train_dataloader = self.data_module.train_dataloader(accelerator=self.accelerator)

        lr_scheduler = get_scheduler(
            self.lr_scheduler,
            optimizer=optimizer,
            num_warmup_steps=self.lr_warmup_steps * self.accelerator.num_processes,
            num_training_steps=self.max_train_steps * self.accelerator.num_processes,
            num_cycles=self.lr_num_cycles,
            power=self.lr_power,
            min_lr_ratio=self.lr_min_ratio,
        )

        # load pre-trained weights if any
        if self.ckpt_dir != "":
            self.model.load_pretrained(self.ckpt_dir, strict=self.pretrained_load_strict)

        logger.info("***** Model summary *****")
        self.model.print_summary()

        # Move model to device, prepare for training
        self.model.setup_train(self.accelerator, gradient_checkpointing=self.gradient_checkpointing)

        # Set attention backend globally for all Attention modules
        set_attn_backend(self.attn_backend)
        logger.info(f"  Attention backend: {self.attn_backend}")

        # Prepare everything with accelerator
        optimizer, lr_scheduler = self.accelerator.prepare(optimizer, lr_scheduler)

        resume_path = None
        resume_step = None
        if self.resume_from_checkpoint:
            resume_path = resolve_resume_checkpoint(self.output_dir, self.resume_from_checkpoint)
            if resume_path is not None and os.path.exists(resume_path):
                resume_step = _checkpoint_step(resume_path)
            elif self.tensorboard_purge_on_resume or self.replay_incomplete_validation_on_resume:
                raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_path}")
        replay_resume_validation = self._resume_validation_replay_required(resume_step)

        # We need to initialize the trackers we use, and also store our configuration.
        # The trackers initializes automatically on the main process.
        if self.sanity_check:
            # Use mock trackers for sanity check mode (override accelerator's empty trackers)
            self.accelerator.trackers = MockAcceleratorTrackers()
            logger.info("[SANITY CHECK] Using mock trackers")
        elif self.accelerator.is_main_process:
            job_name = f"{self.experiment_name}_{time.strftime('%Y-%m-%d-%H_%M_%S')}"
            config_path = os.path.join(self.output_dir, "config.yaml")
            if os.path.exists(config_path):
                config = OmegaConf.load(config_path)
                config_dict = OmegaConf.to_container(config, resolve=True)
            else:
                config_dict = {}

            # If we're resuming from a checkpoint but don't yet have a wandb_id,
            # try to extract it from the checkpoint directory's wandb logs
            if self.resume_from_checkpoint and not self.wandb_id:
                self.wandb_id = self._extract_wandb_id_from_output_dir()
            tensorboard_init_kwargs = {}
            if self.tensorboard_purge_on_resume and resume_step is not None:
                primary_depth_incomplete = (
                    self.validation_recurrent_depths is not None
                    and self.validation_recurrent_depths[0] in self._resume_incomplete_recurrent_depths
                )
                tensorboard_init_kwargs["purge_step"] = resume_step if primary_depth_incomplete else resume_step + 1
            self.accelerator.init_trackers(
                self.wandb_project_name,
                init_kwargs={
                    "wandb": {
                        "name": job_name,
                        "config": config_dict,
                        "dir": str(self.logging_dir),
                        "id": self.wandb_id,
                    },
                    "tensorboard": tensorboard_init_kwargs,
                },
            )
        # For non-main processes in regular mode, ensure empty trackers list exists
        elif not hasattr(self.accelerator, "trackers"):
            self.accelerator.trackers = []
        self._configure_resume_tensorboard_purge_steps(resume_step, replay_resume_validation)

        # Train!
        total_batch_size = (
            self.data_module.images_per_batch * self.accelerator.num_processes * self.gradient_accumulation_steps
        )
        total_params = sum(p.numel() for p in self.model.get_params())
        trainable_params = sum(p.numel() for p in self.model.get_trainable_params())
        logger.info("***** Running training *****")
        logger.info(f"  Instantaneous batch size per device = {self.data_module.images_per_batch}")
        logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
        logger.info(f"  Gradient Accumulation steps = {self.gradient_accumulation_steps}")
        logger.info(f"  Total optimization steps = {self.max_train_steps}")
        logger.info(f"  Total parameters: {total_params:,}")
        logger.info(f"  Trainable parameters: {trainable_params:,}")

        global_step = 0
        # Potentially load in the weights and states from a previous save
        if self.resume_from_checkpoint:
            if resume_path is None or not os.path.exists(resume_path):
                logger.warning(f"Checkpoint '{resume_path}' does not exist. Starting a new training run.")
            else:
                logger.info(f"Resuming from checkpoint {resume_path}")
                self.accelerator.load_state(resume_path)
                global_step = resume_step
                logger.info(f"Resuming from global step {global_step}")

        if replay_resume_validation:
            logger.info(f"Replaying incomplete validation sweep at resumed global step {global_step}")
            if self.validation_recurrent_depths is not None:
                self._run_validation_cycle(
                    global_step,
                    recurrent_depths_override=self._resume_incomplete_recurrent_depths,
                )
            else:
                self._run_validation_cycle(global_step)

        assert_sampler_step = getattr(self.data_module, "assert_memory_sampler_step", None)
        if assert_sampler_step is not None:
            assert_sampler_step(global_step)
        self._train_loop(train_dataloader, optimizer, lr_scheduler, global_step, self.max_train_steps)

        # Sanity runs validate one or a few optimizer steps without writing a
        # full model artifact. Regular training still saves the final pipeline.
        if not self.sanity_check:
            os.makedirs(os.path.join(self.output_dir, "final_model"), exist_ok=True)
            self.model.save_pretrained(self.accelerator, os.path.join(self.output_dir, "final_model"))

        self.accelerator.end_training()

        # Cleanup for sanity check mode
        if self.sanity_check:
            logger.info(f"[SANITY CHECK] Cleaning up temporary directory: {self.output_dir}")
            shutil.rmtree(self.output_dir, ignore_errors=True)
            logger.info("[SANITY CHECK] Sanity check completed successfully!")

    def _configure_memory_train_sampler(self) -> None:
        """Pass the model-owned memory-capacity sampler specification to the DataModule."""

        core_model = getattr(self.model, "model", None)
        memory_sampler_spec = getattr(core_model, "memory_capacity_train_sampler_spec", None)
        configure_sampler = getattr(self.data_module, "configure_memory_train_sampler", None)
        if memory_sampler_spec is not None and configure_sampler is not None:
            configure_sampler(memory_sampler_spec)

    def _make_recurrent_depth_validation_trackers(self, recurrent_depth: int) -> list:
        if not self.accelerator.is_main_process:
            return []
        purge_step = self._recurrent_depth_tensorboard_purge_steps.pop(recurrent_depth, None)
        return [
            TensorBoardEventTracker(
                self.logging_dir / f"recurrent_depth_{recurrent_depth}",
                purge_step=purge_step,
            )
        ]

    def _memory_training_capacity_histogram_values(self) -> tuple[int, ...]:
        core_model = self.accelerator.unwrap_model(self.model.model)
        spec = getattr(core_model, "memory_capacity_train_sampler_spec", None)
        if spec is None or not getattr(spec, "is_dynamic", False):
            return ()
        if spec.mode == "indexed_beta":
            return tuple(spec.memory_capacities)
        return ()

    def _recurrent_depth_training_histogram_values(self) -> tuple[int, ...]:
        core_model = self.accelerator.unwrap_model(self.model.model)
        spec = getattr(core_model, "recurrent_depth_train_sampler_spec", None)
        if spec is None or not getattr(spec, "is_dynamic", False):
            return ()
        if spec.mode in ("indexed_beta", "weighted_categorical"):
            return tuple(spec.depths)
        return ()

    def _resume_validation_replay_required(self, resume_step: Optional[int]) -> bool:
        if (
            not self.replay_incomplete_validation_on_resume
            or resume_step is None
            or resume_step % self.validation_steps != 0
            or self.validation_recurrent_depths is None
        ):
            return False
        incomplete = []
        if self.accelerator.is_main_process:
            primary_steps = self.validation_recurrent_depths[0]
            for recurrent_depth in self.validation_recurrent_depths:
                suffix = "" if recurrent_depth == primary_steps else f"-recurrent_depth_{recurrent_depth}"
                summary = self.output_dir / f"validation{suffix}-{resume_step}" / "summary_metrics.json"
                if not summary.is_file():
                    incomplete.append(recurrent_depth)
        self._resume_incomplete_recurrent_depths = tuple(broadcast_object_list([tuple(incomplete)])[0])
        return bool(self._resume_incomplete_recurrent_depths)

    def _configure_resume_tensorboard_purge_steps(
        self,
        resume_step: Optional[int],
        replay_validation: bool,
    ) -> None:
        if (
            not self.tensorboard_purge_on_resume
            or resume_step is None
            or not self.accelerator.is_main_process
            or self.validation_recurrent_depths is None
        ):
            return
        incomplete = set(self._resume_incomplete_recurrent_depths) if replay_validation else set()
        self._recurrent_depth_tensorboard_purge_steps = {
            recurrent_depth: resume_step if recurrent_depth in incomplete else resume_step + 1
            for recurrent_depth in self.validation_recurrent_depths[1:]
        }

    def _run_validation_cycle(
        self,
        step: int,
        recurrent_depths_override: Optional[tuple[int, ...]] = None,
    ) -> None:
        """Run all configured validation passes while optionally isolating training RNG."""

        rng_state = None
        if self.preserve_training_rng_during_validation:
            rng_state = _capture_training_rng_state(self.accelerator.device)
        try:
            self.model.setup_test(self.accelerator)
            torch.cuda.empty_cache()
            if self.accelerator.is_main_process:
                if recurrent_depths_override is None:
                    self.remove_validation_result()
                else:
                    primary_steps = self.validation_recurrent_depths[0]
                    for recurrent_depth in recurrent_depths_override:
                        suffix = "" if recurrent_depth == primary_steps else f"-recurrent_depth_{recurrent_depth}"
                        shutil.rmtree(self.output_dir / f"validation{suffix}-{step}", ignore_errors=True)
            self.accelerator.wait_for_everyone()

            if self.validation_recurrent_depths is not None:
                self._run_recurrent_depth_validation_sweep(step, selected_steps=recurrent_depths_override)
            else:
                save_path = os.path.join(self.output_dir, f"validation-{step}")
                if self.accelerator.is_main_process:
                    os.makedirs(save_path, exist_ok=True)
                self.accelerator.wait_for_everyone()
                self._test_loop(mode="val", step=step, output_dir=save_path)

        finally:
            try:
                self.model.setup_train(
                    self.accelerator,
                    gradient_checkpointing=self.gradient_checkpointing,
                )
                torch.cuda.empty_cache()
            finally:
                if rng_state is not None:
                    _restore_training_rng_state(rng_state, self.accelerator.device)

    def _recurrent_depth_validation_model(self):
        model = self.accelerator.unwrap_model(self.model.model)
        if not hasattr(model, "recurrent_depth"):
            raise ValueError("trainer.validation_recurrent_depths requires a model with recurrent_depth")
        if getattr(model, "interval_sampling", None) != "linspace":
            raise ValueError("trainer.validation_recurrent_depths requires a model with interval_sampling='linspace'")
        primary_steps = self.validation_recurrent_depths[0]
        if model.recurrent_depth != primary_steps:
            raise ValueError(
                "the first trainer.validation_recurrent_depths value must equal model.recurrent_depth, "
                f"got {primary_steps} != {model.recurrent_depth}"
            )
        return model

    @staticmethod
    def _set_validation_recurrent_depth(model, recurrent_depth: int) -> int:
        setter = getattr(model, "set_recurrent_depth", None)
        if setter is not None:
            return setter(recurrent_depth)
        previous = model.recurrent_depth
        model.recurrent_depth = recurrent_depth
        return previous

    def _run_recurrent_depth_validation_sweep(
        self, step: int, selected_steps: Optional[tuple[int, ...]] = None
    ) -> None:
        model = self._recurrent_depth_validation_model()
        previous_recurrent_depth = model.recurrent_depth
        selected = self.validation_recurrent_depths if selected_steps is None else selected_steps
        try:
            for recurrent_depth in selected:
                self._set_validation_recurrent_depth(model, recurrent_depth)
                is_primary = recurrent_depth == self.validation_recurrent_depths[0]
                suffix = "" if is_primary else f"-recurrent_depth_{recurrent_depth}"
                save_path = os.path.join(self.output_dir, f"validation{suffix}-{step}")
                if self.accelerator.is_main_process:
                    os.makedirs(save_path, exist_ok=True)
                self.accelerator.wait_for_everyone()
                trackers = None if is_primary else self._make_recurrent_depth_validation_trackers(recurrent_depth)
                logger.info(f"Running validation with R={recurrent_depth}")
                try:
                    self._test_loop(
                        mode="val",
                        step=step,
                        output_dir=save_path,
                        trackers_override=trackers,
                    )
                finally:
                    if trackers is not None:
                        self._close_trackers(trackers)
                self.accelerator.wait_for_everyone()
                torch.cuda.empty_cache()
        finally:
            self._set_validation_recurrent_depth(model, previous_recurrent_depth)

    @staticmethod
    def _close_trackers(trackers) -> None:
        for tracker in trackers:
            close = getattr(tracker, "close", None)
            if close is not None:
                close()

    def _get_test_dataloaders(self):
        if self._prepared_test_dataloaders is None:
            self._prepared_test_dataloaders = self.data_module.test_dataloaders(accelerator=self.accelerator)
        return self._prepared_test_dataloaders

    def _train_loop(self, train_dataloader, optimizer, lr_scheduler, global_step, max_train_steps):
        # For profiling modes, limit the number of steps
        if self.profiler.step_limit is not None:
            logger.info(f"Profiling mode '{self.profiler_mode}' active - limiting to {self.profiler.step_limit} steps")
            max_train_steps = min(max_train_steps, global_step + self.profiler.step_limit)

        # Handle single batch overfit mode
        single_batch = None
        if self.single_batch_overfit:
            logger.info("Running in single batch overfit mode")
            # Get a single batch and use it repeatedly
            single_batch = next(iter(train_dataloader))

            # Make sure all processes use the same batch in distributed training
            if self.accelerator.num_processes > 1:
                single_batch = broadcast_object_list([single_batch])[0]
                # Keep the batch on CPU for efficient copying, device transfer happens in iterator
            train_dataloader = SingleBatchIterator(single_batch, 1_000_000, self.accelerator.device)

        progress_bar = ProgressBar(
            range(0, max_train_steps),
            initial=global_step,
            desc="Steps",
            # Only show the progress bar once on each machine.
            disable=not self.accelerator.is_local_main_process,
            use_tqdm=self.tqdm,
            print_step_interval=self.print_step_interval,
        )

        dataloader_iter = iter(train_dataloader)
        batched_metric_keys = None
        windowed_metric_logging = self.metric_log_interval > 1
        memory_capacity_histogram_values = self._memory_training_capacity_histogram_values()
        recurrent_depth_histogram_values = self._recurrent_depth_training_histogram_values()
        metric_window = (
            _MetricWindowAccumulator(
                memory_capacity_histogram_values,
                recurrent_depth_histogram_values,
            )
            if windowed_metric_logging
            else None
        )
        timing_window = _TimingWindowAccumulator() if windowed_metric_logging else None
        while global_step < max_train_steps:
            self.profiler.start_step(global_step)
            self.profiler.start_data_loading()

            try:
                batch = next(dataloader_iter)
            except StopIteration:
                # Restart the dataloader if it's exhausted but we haven't reached max_train_steps
                dataloader_iter = iter(train_dataloader)
                batch = next(dataloader_iter)

            self.profiler.stop_data_loading()
            assert_sampler_step = getattr(self.data_module, "assert_memory_sampler_step", None)
            if assert_sampler_step is not None:
                assert_sampler_step(global_step + 1)

            with self.accelerator.accumulate(self.model.model):
                # NOTE: You could add autocast context manager here to keep using mixed precision outside of
                # model.forward, e.g. for complex loss calculations.
                # See https://huggingface.co/docs/accelerate/main/en/basic_tutorials/migration#mixed-precision
                self.profiler.start_forward()
                loss, pbar_logs, tracker_logs, predictions = self.model.train_step(batch, global_step, self.accelerator)
                core_model = self.accelerator.unwrap_model(self.model.model)
                sampled_memory_capacity = getattr(core_model, "last_train_memory_capacity", None)
                training_metrics = getattr(self.data_module, "memory_training_metrics", None)
                if training_metrics is not None:
                    tracker_logs.update(
                        {
                            key: (
                                value.detach().to(device=loss.device, dtype=torch.float32)
                                if torch.is_tensor(value)
                                else torch.tensor(value, device=loss.device, dtype=torch.float32)
                            )
                            for key, value in training_metrics(
                                batch,
                                sampled_memory_capacity,
                            ).items()
                        }
                    )
                self.profiler.stop_forward()

                if not torch.isfinite(loss):
                    raise ValueError(f"Train Loss is not finite: {loss}, {pbar_logs}.")

                self.profiler.start_backward()
                self.accelerator.backward(loss)
                self.profiler.stop_backward()

                # Call callbacks for logging (visualization, parameter stats, etc.)
                if self.callbacks:
                    for callback in self.callbacks.values():
                        callback.on_train_batch(batch, predictions, global_step, self)

                del batch, predictions

                # Time the optimizer operations
                self.profiler.start_optimizer()
                if self.accelerator.sync_gradients:
                    self.accelerator.clip_grad_norm_(self.model.get_trainable_params(), self.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=self.set_grads_to_none)
                self.profiler.stop_optimizer()

            if windowed_metric_logging:
                metric_window.add(loss, pbar_logs, tracker_logs)
                log_due = _metric_log_due(
                    global_step,
                    max_train_steps,
                    self.metric_log_interval,
                    self.accelerator.sync_gradients,
                )
            else:
                log_due = True

            metrics_sync_time = 0.0
            if log_due:
                metrics_sync_start = time.perf_counter()
                if windowed_metric_logging:
                    local_loss, local_pbar, local_tracker, local_error = metric_window.means()
                    local_extrema = metric_window.extrema()
                    total_loss, reduced_pbar, reduced_tracker, batched_metric_keys = _reduce_batched_metric_means(
                        self.accelerator,
                        local_loss,
                        local_pbar,
                        local_tracker,
                        batched_metric_keys,
                        local_error=local_error,
                    )
                    reduced_tracker.update(_reduce_metric_extrema(self.accelerator, local_extrema))
                elif self.batched_metric_sync:
                    total_loss, reduced_pbar, reduced_tracker, batched_metric_keys = _reduce_batched_metric_means(
                        self.accelerator,
                        loss,
                        pbar_logs,
                        tracker_logs,
                        batched_metric_keys,
                    )
                else:
                    total_loss, reduced_pbar, reduced_tracker = _gather_metric_means(
                        self.accelerator,
                        loss,
                        pbar_logs,
                        tracker_logs,
                    )
                metrics_sync_time = time.perf_counter() - metrics_sync_start

            timing_metrics = self.profiler.end_step(global_step)
            timing_metrics["metrics_sync_time"] = metrics_sync_time
            if windowed_metric_logging:
                timing_window.add(timing_metrics)
                if log_due:
                    timing_metrics = _gather_timing_window_statistics(self.accelerator, timing_window)
            else:
                timing_metrics.update(_gather_timing_metric_maxima(self.accelerator, timing_metrics))

            if log_due:
                current_lr = min(lr_scheduler.get_last_lr(), key=lambda x: abs(x - self.learning_rate))
                progress_bar.set_postfix(
                    **{
                        "loss": total_loss,
                        **reduced_pbar,
                        **timing_metrics,
                        "lr": current_lr,
                    }
                )
                self.accelerator.log(
                    {
                        "train/loss": total_loss,
                        **{"train/" + k: v for k, v in reduced_tracker.items()},
                        **timing_metrics,
                        "lr": current_lr,
                    },
                    step=global_step,
                )
                if windowed_metric_logging:
                    metric_window.reset()
                    timing_window.reset()
            del loss, pbar_logs, tracker_logs

            # Checks if the accelerator has performed an optimization step behind the scenes
            if self.accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                checkpoint_due = global_step % self.checkpointing_steps == 0
                validation_due = global_step % self.validation_steps == 0 and not self.single_batch_overfit
                train_loader_rebuild_due = _train_loader_rebuild_due(
                    self.rebuild_train_dataloader_after_validation,
                    global_step,
                    self.validation_steps,
                    self.single_batch_overfit,
                    self.rebuild_train_dataloader_every_n_validations,
                )
                if checkpoint_due or validation_due:
                    progress_bar.pause_timing()
                    try:
                        if checkpoint_due:
                            assert_sampler_step = getattr(self.data_module, "assert_memory_sampler_step", None)
                            if assert_sampler_step is not None:
                                assert_sampler_step(global_step)
                            # save checkpoint first, then remove old ones only after successful save
                            save_path = os.path.join(self.output_dir, f"checkpoint-{global_step}")
                            # ALL processes must call save_state for distributed training
                            self.accelerator.save_state(save_path)
                            if self.accelerator.is_main_process:
                                logger.info(f"Saved state to {save_path}")
                                # only remove old checkpoints after successful save
                                self.remove_checkpoints()

                        if validation_due:
                            rebuild_old_worker_pids = ()
                            rebuild_time = 0.0
                            if train_loader_rebuild_due:
                                # The checkpoint above observes the committed sampler
                                # state. Start teardown only after every rank has
                                # finished that save and reached the same boundary.
                                self.accelerator.wait_for_everyone()
                                rebuild_started_at = time.perf_counter()
                                rebuild_old_worker_pids = train_dataloader.close_for_rebuild(dataloader_iter)
                                rebuild_time += time.perf_counter() - rebuild_started_at

                            self._run_validation_cycle(global_step)

                            if train_loader_rebuild_due:
                                rebuild_started_at = time.perf_counter()
                                train_dataloader = train_dataloader.rebuild()
                                dataloader_iter = iter(train_dataloader)
                                rebuild_new_worker_pids = train_dataloader.worker_pids(timeout=10.0)
                                rebuild_time += time.perf_counter() - rebuild_started_at
                                rebuild_sync_started_at = time.perf_counter()
                                rebuild_time_max = _gather_train_loader_rebuild_time_max(
                                    self.accelerator,
                                    rebuild_time,
                                )
                                self.accelerator.wait_for_everyone()
                                rebuild_time += time.perf_counter() - rebuild_sync_started_at

                                if self.accelerator.is_main_process:
                                    loader_mode = self.data_module.train_loader_mode
                                    validation_ordinal = global_step // self.validation_steps
                                    logger.info(
                                        "Rebuilt training DataLoader workers at "
                                        f"global_step={global_step}, validation_ordinal={validation_ordinal}, "
                                        f"loader_mode={loader_mode}, "
                                        f"generation={train_dataloader.worker_generation}, "
                                        f"old_worker_pids={rebuild_old_worker_pids}, "
                                        f"new_worker_pids={rebuild_new_worker_pids}, "
                                        f"rebuild_time={rebuild_time:.3f}s, "
                                        f"rebuild_time_max={rebuild_time_max['train_loader_rebuild_time_max']:.3f}s, "
                                        "rebuild_time_max_rank="
                                        f"{rebuild_time_max['train_loader_rebuild_time_max_rank']}"
                                    )
                                    self.accelerator.log(
                                        {
                                            "train_loader_worker_generation": train_dataloader.worker_generation,
                                            "train_loader_rebuild_time": rebuild_time,
                                            **rebuild_time_max,
                                        },
                                        step=global_step,
                                    )
                    finally:
                        progress_bar.resume_timing()

        close_dataloader_iter = getattr(dataloader_iter, "close", None)
        if close_dataloader_iter is not None:
            close_dataloader_iter()

        # For profiling modes, print a clear completion message
        if self.profiler.step_limit is not None and self.accelerator.is_main_process:
            logger.info(f"Profiling data saved to {os.path.join(self.output_dir, self.profiler_dir)}")
            # Print viewing instructions
            if self.profiler_mode == "pytorch":
                Profiler.print_viewing_instructions(os.path.join(self.output_dir, self.profiler_dir))
            elif self.profiler_mode == "memory" and getattr(self.profiler, "memory_snapshot_path", None):
                Profiler.print_memory_viewing_instructions(
                    self.profiler.memory_snapshot_path,
                    getattr(self.profiler, "memory_html_path", None),
                )

        progress_bar.close()

    def test(self):
        """Test the model."""
        if self.sanity_check:
            logger.info("[SANITY CHECK] Running test in sanity check mode")
            # Override validation_batches for sanity check
            self.validation_batches = 2

        test_results_dir = "test_results"
        if self.ckpt_dir:
            ckpt = self.ckpt_dir
            logger.info(f"Using explicitly provided trainer.ckpt_dir={ckpt}")
            # Extract step number from checkpoint dir name (e.g. "checkpoint-60000" -> "60000")
            ckpt_basename = os.path.basename(ckpt.rstrip("/"))
            if ckpt_basename.startswith("checkpoint-"):
                step_suffix = ckpt_basename.split("checkpoint-", 1)[1]
                test_results_dir = f"test_results-{step_suffix}"
        else:
            ckpt = get_checkpoint_dir(self.output_dir)
            if ckpt is None:
                raise ValueError(
                    "No checkpoint found in output_dir and ckpt_dir is empty. Please provide a checkpoint."
                )
        self.model.load_pretrained(ckpt, strict=True)
        self.model.setup_test(self.accelerator)
        self._test_loop(mode="test", output_dir=os.path.join(self.output_dir, test_results_dir))
        self.accelerator.end_training()

        # Cleanup for sanity check mode
        if self.sanity_check:
            logger.info(f"[SANITY CHECK] Cleaning up temporary directory: {self.output_dir}")
            shutil.rmtree(self.output_dir, ignore_errors=True)
            logger.info("[SANITY CHECK] Test sanity check completed successfully!")

    @torch.no_grad()
    def _test_loop(
        self,
        mode: Literal["test", "val"] = "test",
        step=None,
        output_dir=None,
        trackers_override=None,
    ):
        """Loop for validation or testing."""
        test_dataloaders = self._get_test_dataloaders()
        distributed_eval = getattr(self.data_module, "distributed_eval", True)
        dataset_metrics_for_macro = {}

        logger.info(f"***** Running {mode} *****")
        for dataset_name, test_dataloader in test_dataloaders.items():
            current_output_dir = os.path.join(output_dir, dataset_name)
            os.makedirs(current_output_dir, exist_ok=True)

            # Call callback hooks at dataset start
            for callback in self.callbacks.values():
                callback.on_test_dataset_start(self, dataset_name)

            logger.info(f"  Test Dataset {dataset_name}")
            logger.info(f"  Num examples = {len(test_dataloader)}")

            max_eval_steps = len(test_dataloader)
            if self.validation_batches > 0 and (mode == "val" or self.sanity_check):
                max_eval_steps = min(max_eval_steps, self.validation_batches)

            # For profiling modes, limit the number of steps
            if self.profiler.step_limit is not None and mode == "test":
                logger.info(f"PyTorch profiler active - limiting evaluation to {self.profiler.step_limit} steps")
                max_eval_steps = min(max_eval_steps, self.profiler.step_limit)

            if mode == "val":
                if self.sanity_check:
                    # Ensure mock trackers are available for validation
                    if not hasattr(self.accelerator, "trackers") or not self.accelerator.trackers:
                        self.accelerator.trackers = MockAcceleratorTrackers()
                trackers = self.accelerator.trackers if trackers_override is None else trackers_override
                log_idx = random.randint(0, max_eval_steps - 1)
            else:
                trackers = None
                log_idx = None

            progress_bar = ProgressBar(
                range(0, max_eval_steps),
                desc=f"{mode} steps",
                disable=not self.accelerator.is_local_main_process,
                use_tqdm=self.tqdm,
                print_step_interval=self.print_step_interval,
            )

            # Initialize profiler for first iteration
            self.profiler.start_step(0)
            self.profiler.start_data_loading()

            for idx, test_example in enumerate(test_dataloader):
                self.profiler.stop_data_loading()
                self.profiler.start_forward()

                # When distributed_eval is False, dataloader is not prepared,
                # so we need to manually move batch to device
                if not distributed_eval:
                    test_example = to_device(test_example, self.accelerator.device, non_blocking=True)

                # Try to load cached predictions if enabled
                predictions = None
                seq_name = (
                    test_example.get(DataField.SEQ_NAME, [f"batch_{idx:05d}"])[0]
                    if isinstance(test_example.get(DataField.SEQ_NAME), list)
                    else test_example.get(DataField.SEQ_NAME, f"batch_{idx:05d}")
                )
                cache_path = os.path.join(current_output_dir, f"{seq_name}.pth")

                if self.load_cached_predictions and os.path.exists(cache_path):
                    logger.info(f"Loading cached predictions for {seq_name}")
                    with open(cache_path, "rb") as f:
                        predictions = torch.load(f, map_location=self.accelerator.device)
                    self.profiler.stop_forward()
                else:
                    # Run the test step and collect predictions.
                    with self.accelerator.autocast():
                        predictions = self.model.test_step(test_example, self.accelerator)
                    self.profiler.stop_forward()

                    # Write predictions to cache if enabled
                    if self.write_predictions and self.accelerator.is_main_process:
                        with open(cache_path, "wb") as f:
                            torch.save(predictions, f)
                timing_metrics = self.profiler.end_step(idx)

                # Call callbacks (including visualization and evaluators)
                callback_logs = {}
                for callback_name, callback in self.callbacks.items():
                    callback_metrics = callback.on_test_batch(
                        test_example,
                        predictions,
                        current_output_dir,
                        idx,
                        self,  # Pass trainer instance
                        trackers=(trackers if idx == log_idx and self.accelerator.is_main_process else []),
                        global_step=step,
                        dataset_name=dataset_name,
                    )
                    # Prefix metrics with callback name
                    callback_logs.update(
                        {f"{callback_name}_{k}": v for k, v in callback_metrics.items() if not math.isnan(v)}
                    )

                logs = {
                    **callback_logs,
                    **timing_metrics,
                }
                progress_bar.set_postfix(**logs)
                progress_bar.update(1)

                if idx >= max_eval_steps - 1:
                    if self.profiler.step_limit is not None and mode == "test" and self.accelerator.is_main_process:
                        logger.info(f"Profiling data saved to {os.path.join(self.output_dir, self.profiler_dir)}")
                        # Print viewing instructions if using PyTorch profiler
                        if self.profiler_mode == "pytorch":
                            Profiler.print_viewing_instructions(os.path.join(self.output_dir, self.profiler_dir))
                        elif self.profiler_mode == "memory" and getattr(self.profiler, "memory_snapshot_path", None):
                            Profiler.print_memory_viewing_instructions(
                                self.profiler.memory_snapshot_path,
                                getattr(self.profiler, "memory_html_path", None),
                            )
                    break

                self.profiler.start_step(idx + 1)
                self.profiler.start_data_loading()

            # End the final profiler step (we started one at the end of the last iteration)
            if idx < len(test_dataloader) - 1:  # Only if we broke out of the loop early
                self.profiler.stop_data_loading()
                self.profiler.end_step()

            progress_bar.close()

            # Call callback hooks at dataset end
            all_metrics = {}
            for callback_name, callback in self.callbacks.items():
                metrics = callback.on_test_dataset_end(self, current_output_dir)
                if metrics:
                    all_metrics[callback_name] = metrics

            # Save metrics
            if self.accelerator.is_main_process and all_metrics:
                # log metrics to file/tensorboard/wandb
                with open(os.path.join(current_output_dir, "metrics.json"), "w") as f:
                    json.dump(all_metrics, f, indent=4, sort_keys=True)

                flat_metrics = _flatten_metrics_for_logging(all_metrics)
                if flat_metrics:
                    dataset_metrics_for_macro[dataset_name] = flat_metrics

                if trackers is not None:
                    for tracker in trackers:
                        tracker.log({f"{mode}/{dataset_name}/{k}": v for k, v in flat_metrics.items()}, step=step)

        if self.accelerator.is_main_process and dataset_metrics_for_macro:
            macro_metrics, macro_counts = _compute_macro_average_metrics(dataset_metrics_for_macro)
            group_summaries = _compute_validation_group_summaries(
                dataset_metrics_for_macro,
                self.validation_dataset_groups,
            )
            summary_metrics = {
                "macro_average": macro_metrics,
                "macro_counts": macro_counts,
                "datasets": dataset_metrics_for_macro,
                "groups": group_summaries,
            }
            with open(os.path.join(output_dir, "summary_metrics.json"), "w") as f:
                json.dump(summary_metrics, f, indent=4, sort_keys=True)

            logger.info(
                f"Macro-average validation summary written to {os.path.join(output_dir, 'summary_metrics.json')}"
            )

            if mode == "val" and macro_metrics:
                macro_trackers = self.accelerator.trackers if trackers_override is None else trackers_override
                for tracker in macro_trackers:
                    tracker.log({f"{mode}/macro/{k}": v for k, v in macro_metrics.items()}, step=step)
                    for group_name, group_summary in group_summaries.items():
                        tracker.log(
                            {
                                f"{mode}/group/{group_name}/{key}": value
                                for key, value in group_summary["macro_average"].items()
                            },
                            step=step,
                        )

    def get_checkpoints(self) -> list[str]:
        """Given an output directory, get all checkpoint dir names that exist."""
        checkpoints = os.listdir(self.output_dir)
        checkpoints = [d for d in checkpoints if d.startswith("checkpoint")]
        checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))
        return checkpoints

    def remove_validation_result(self):
        val_result = os.listdir(self.output_dir)
        val_result = [d for d in val_result if d.startswith("validation")]
        for result_dir in val_result:
            shutil.rmtree(os.path.join(self.output_dir, result_dir), ignore_errors=True)

    def remove_checkpoints(self):
        # after we save a new checkpoint, we need to have at _most_ `checkpoints_total_limit` checkpoints
        if self.checkpoints_total_limit < 0:
            return

        checkpoints = self.get_checkpoints()
        if len(checkpoints) > self.checkpoints_total_limit:
            num_to_remove = len(checkpoints) - self.checkpoints_total_limit
            removing_checkpoints = checkpoints[0:num_to_remove]

            logger.info(
                f"{len(checkpoints)} checkpoints already exist, removing {len(removing_checkpoints)} checkpoints"
            )
            logger.info(f"removing checkpoints: {', '.join(removing_checkpoints)}")

            for removing_checkpoint in removing_checkpoints:
                removing_checkpoint = os.path.join(self.output_dir, removing_checkpoint)
                shutil.rmtree(removing_checkpoint, ignore_errors=True)

    def _extract_wandb_id_from_output_dir(self) -> Optional[str]:
        """Extract wandb ID from a specific checkpoint path by looking at wandb run directories.

        Args:
            checkpoint_path: Path to the checkpoint directory

        Returns:
            The wandb ID if found, None otherwise.
        """
        # Look for wandb logs in the output directory
        wandb_logs_dir = os.path.join(self.output_dir, "logs", "wandb")
        if not os.path.exists(wandb_logs_dir):
            return None

        # Find wandb run directories
        run_dirs = [
            d
            for d in os.listdir(wandb_logs_dir)
            if d.startswith("run-") and os.path.isdir(os.path.join(wandb_logs_dir, d))
        ]

        if not run_dirs:
            return None

        # Sort by modification time to get the most recent run
        run_dirs.sort(key=lambda x: os.path.getmtime(os.path.join(wandb_logs_dir, x)), reverse=True)

        # Extract wandb ID from the most recent run directory name
        # Format is: run-{timestamp}-{wandb_id}
        latest_run_dir = run_dirs[0]
        parts = latest_run_dir.split("-")
        if len(parts) >= 3:
            wandb_id = parts[-1]  # Last part is the wandb ID
            logger.info(f"Extracted wandb run id '{wandb_id}' from checkpoint directory")
            return wandb_id
        else:
            return None


def get_checkpoint_dir(model_dir: str) -> str:
    if os.path.exists(os.path.join(model_dir, "final_model")):
        return os.path.join(model_dir, "final_model")
    ckpts = get_checkpoints(model_dir)
    if len(ckpts) > 0:
        return os.path.join(model_dir, ckpts[-1])
    return None


def resolve_resume_checkpoint(output_dir: str | os.PathLike[str], resume_from_checkpoint: str) -> Optional[str]:
    """Resolve ``latest``, a local checkpoint name, or an explicit checkpoint path."""
    output_dir = os.fspath(output_dir)
    if resume_from_checkpoint == "latest":
        if not os.path.isdir(output_dir):
            return None
        checkpoints = get_checkpoints(output_dir)
        return os.path.join(output_dir, checkpoints[-1]) if checkpoints else None
    if os.path.dirname(resume_from_checkpoint) == "":
        return os.path.join(output_dir, resume_from_checkpoint)
    return resume_from_checkpoint


def _as_finite_float(value: Any) -> Optional[float]:
    """Convert a scalar metric to a finite float, or return None."""
    if torch.is_tensor(value):
        if value.numel() != 1:
            return None
        value = value.detach().float().item()
    elif isinstance(value, Number):
        value = float(value)
    else:
        return None

    if not math.isfinite(value):
        return None
    return value


def _gather_timing_metric_maxima(accelerator, timing_metrics: Dict[str, Any]) -> Dict[str, float | int]:
    """Gather profiler timings once and report their slowest rank."""
    # ``other_time`` is thresholded independently on each rank, so it may not
    # exist everywhere. Explicit phase timings have a stable distributed shape.
    timing_keys = sorted(
        key
        for key, value in timing_metrics.items()
        if key.endswith("_time") and key != "other_time" and isinstance(value, Number)
    )
    if not timing_keys:
        return {}

    local_values = torch.tensor(
        [[float(timing_metrics[key]) for key in timing_keys]],
        device=accelerator.device,
        dtype=torch.float32,
    )
    gathered_values = accelerator.gather(local_values).reshape(-1, len(timing_keys))
    max_values, max_ranks = gathered_values.max(dim=0)

    maxima = {f"{key}_max": float(max_values[idx].item()) for idx, key in enumerate(timing_keys)}
    for key in ("data_time", "total_time"):
        if key in timing_keys:
            key_idx = timing_keys.index(key)
            maxima[f"{key}_max_rank"] = int(max_ranks[key_idx].item())
    return maxima


class _TimingWindowAccumulator:
    """Accumulate stable minimal-profiler timings without distributed work."""

    keys = ("data_time", "metrics_sync_time", "total_time")

    def __init__(self):
        self.reset()

    def add(self, timing_metrics: Dict[str, Any]) -> None:
        for key in self.keys:
            value = _as_finite_float(timing_metrics.get(key))
            if value is None:
                raise ValueError(f"Windowed metric logging requires a finite scalar timing metric: {key}.")
            self.sums[key] += value
            self.maxima[key] = max(self.maxima[key], value)
        self.count += 1

    def statistics(self) -> tuple[dict[str, float], dict[str, float]]:
        if self.count == 0:
            raise RuntimeError("Cannot summarize an empty timing window.")
        means = {key: self.sums[key] / self.count for key in self.keys}
        return means, dict(self.maxima)

    def reset(self) -> None:
        self.count = 0
        self.sums = {key: 0.0 for key in self.keys}
        self.maxima = {key: float("-inf") for key in self.keys}


def _gather_timing_window_statistics(
    accelerator,
    timing_window: _TimingWindowAccumulator,
) -> Dict[str, float | int]:
    """Gather one row per rank and summarize a complete logging window."""
    local_means, local_maxima = timing_window.statistics()
    timing_keys = timing_window.keys
    local_values = torch.tensor(
        [[*(local_means[key] for key in timing_keys), *(local_maxima[key] for key in timing_keys)]],
        device=accelerator.device,
        dtype=torch.float32,
    )
    gathered = accelerator.gather(local_values).reshape(-1, 2 * len(timing_keys)).detach().cpu()
    rank_means = gathered[:, : len(timing_keys)]
    rank_maxima = gathered[:, len(timing_keys) :]
    mean_values = rank_means.mean(dim=0)
    max_values, max_ranks = rank_maxima.max(dim=0)

    statistics = {key: float(mean_values[idx].item()) for idx, key in enumerate(timing_keys)}
    statistics.update({f"{key}_max": float(max_values[idx].item()) for idx, key in enumerate(timing_keys)})
    for key in ("data_time", "total_time"):
        key_idx = timing_keys.index(key)
        statistics[f"{key}_max_rank"] = int(max_ranks[key_idx].item())
    return statistics


def _flatten_metrics_for_logging(metrics: Dict[str, Any]) -> Dict[str, float]:
    """Flatten callback metrics into scalar tracker keys.

    Nested entries such as per-sequence metrics and ``*_std`` values are kept in
    ``metrics.json`` but skipped for TensorBoard/W&B scalar logging.
    """
    flat_metrics = {}
    for key, value in metrics.items():
        if isinstance(value, dict):
            for metric_name, metric_value in value.items():
                if isinstance(metric_value, dict) or metric_name.endswith("_std"):
                    continue
                scalar = _as_finite_float(metric_value)
                if scalar is not None:
                    flat_metrics[f"{key}_{metric_name}"] = scalar
        else:
            scalar = _as_finite_float(value)
            if scalar is not None:
                flat_metrics[key] = scalar
    return flat_metrics


def _compute_macro_average_metrics(
    dataset_metrics: Dict[str, Dict[str, float]],
) -> Tuple[Dict[str, float], Dict[str, int]]:
    """Average same-named scalar metrics across datasets with equal dataset weight."""
    sums = {}
    counts = {}
    for metrics in dataset_metrics.values():
        for key, value in metrics.items():
            scalar = _as_finite_float(value)
            if scalar is None:
                continue
            sums[key] = sums.get(key, 0.0) + scalar
            counts[key] = counts.get(key, 0) + 1

    macro_metrics = {key: sums[key] / counts[key] for key in sorted(sums)}
    macro_counts = {key: counts[key] for key in sorted(counts)}
    return macro_metrics, macro_counts


def _compute_validation_group_summaries(
    dataset_metrics: Dict[str, Dict[str, float]],
    groups: Mapping[str, tuple[str, ...]],
) -> Dict[str, Dict[str, Any]]:
    """Compute configured group macros from already-collected per-dataset metrics."""

    summaries: Dict[str, Dict[str, Any]] = {}
    for group_name, dataset_names in groups.items():
        missing_datasets = sorted(set(dataset_names) - set(dataset_metrics))
        if missing_datasets:
            raise ValueError(
                f"Validation group {group_name!r} references datasets without metrics: {missing_datasets!r}"
            )
        grouped_metrics = {name: dataset_metrics[name] for name in dataset_names}
        group_macro, group_counts = _compute_macro_average_metrics(grouped_metrics)
        summaries[group_name] = {
            "macro_average": group_macro,
            "macro_counts": group_counts,
            "dataset_count": len(dataset_names),
            "datasets": list(dataset_names),
        }
    return summaries


def get_checkpoints(output_dir: str) -> list[str]:
    """Given an output directory, get all checkpoint dir names that exist."""
    checkpoints = os.listdir(output_dir)
    checkpoints = [d for d in checkpoints if d.startswith("checkpoint")]
    checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))
    return checkpoints


def get_git_sha() -> str:
    """Get the git commit hash."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("utf-8").strip("\n")
    except subprocess.CalledProcessError:
        warnings.warn("Could not get git commit sha.", stacklevel=2)
        return "unknown"


def cleanup_memory():
    """Cleanup GPU memory and run garbage collection."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


class _MetricWindowAccumulator:
    """Accumulate detached train metrics locally until a logging boundary."""

    def __init__(
        self,
        memory_capacity_histogram_values: tuple[int, ...] = (),
        recurrent_depth_histogram_values: tuple[int, ...] = (),
    ):
        self.memory_capacity_histogram_values = memory_capacity_histogram_values
        self.recurrent_depth_histogram_values = recurrent_depth_histogram_values
        self.reset()

    def add(self, loss: torch.Tensor, pbar_logs: dict, tracker_logs: dict) -> None:
        loss_scalar = loss.detach()
        if loss_scalar.numel() != 1:
            raise ValueError(f"Train loss must be scalar for metric accumulation, got shape={tuple(loss.shape)}.")
        loss_scalar = loss_scalar.reshape(())

        if self.metric_keys is None:
            self.metric_keys = (tuple(pbar_logs), tuple(tracker_logs))
            accumulation_dtype = torch.float64 if loss_scalar.dtype == torch.float64 else torch.float32
            self.loss_sum = torch.zeros((), device=loss_scalar.device, dtype=accumulation_dtype)
            self.pbar_sums = {key: torch.zeros_like(self.loss_sum) for key in self.metric_keys[0]}
            self.tracker_sums = {key: torch.zeros_like(self.loss_sum) for key in self.metric_keys[1]}
            workload_keys = set(self.metric_keys[1]).intersection(_MEMORY_WORKLOAD_METRICS)
            self.tracker_mins = {key: torch.full_like(self.loss_sum, float("inf")) for key in workload_keys}
            self.tracker_maxs = {key: torch.full_like(self.loss_sum, float("-inf")) for key in workload_keys}
            self.memory_capacity_histogram = {
                value: torch.zeros_like(self.loss_sum) for value in self.memory_capacity_histogram_values
            }
            self.recurrent_depth_histogram = {
                value: torch.zeros_like(self.loss_sum) for value in self.recurrent_depth_histogram_values
            }

        pbar_keys, tracker_keys = self.metric_keys
        self._record_key_mismatch("pbar", pbar_keys, pbar_logs)
        self._record_key_mismatch("tracker", tracker_keys, tracker_logs)

        self.loss_sum.add_(loss_scalar.to(device=self.loss_sum.device, dtype=self.loss_sum.dtype))
        self._add_scalars(self.pbar_sums, pbar_logs, "pbar")
        self._add_scalars(self.tracker_sums, tracker_logs, "tracker")
        self._add_workload_statistics(tracker_logs)
        self.count += 1

    def means(self) -> tuple[torch.Tensor, dict, dict, Optional[str]]:
        if self.count == 0:
            raise RuntimeError("Cannot summarize an empty metric window.")
        scale = 1.0 / self.count
        tracker_means = {key: value * scale for key, value in self.tracker_sums.items()}
        for value, count in self.memory_capacity_histogram.items():
            tracker_means[f"memory_capacity_fraction_{value}"] = count * scale
        for value, count in self.recurrent_depth_histogram.items():
            tracker_means[f"recurrent_depth_fraction_{value}"] = count * scale
        return (
            self.loss_sum * scale,
            {key: value * scale for key, value in self.pbar_sums.items()},
            tracker_means,
            self.local_error,
        )

    def extrema(self) -> dict[str, torch.Tensor]:
        if self.count == 0:
            raise RuntimeError("Cannot summarize an empty metric window.")
        return {
            **{f"{key}_min": value for key, value in self.tracker_mins.items()},
            **{f"{key}_max": value for key, value in self.tracker_maxs.items()},
        }

    def reset(self) -> None:
        self.count = 0
        self.metric_keys = None
        self.loss_sum = None
        self.pbar_sums = {}
        self.tracker_sums = {}
        self.tracker_mins = {}
        self.tracker_maxs = {}
        self.memory_capacity_histogram = {}
        self.recurrent_depth_histogram = {}
        self.local_error = None

    def _record_error(self, detail: str) -> None:
        if self.local_error is None:
            self.local_error = detail

    def _record_key_mismatch(self, group: str, expected_keys: tuple[str, ...], logs: dict) -> None:
        missing = [key for key in expected_keys if key not in logs]
        unexpected = [key for key in logs if key not in expected_keys]
        if missing or unexpected:
            self._record_error(f"{group} keys changed within metric window: missing={missing}, unexpected={unexpected}")

    def _add_scalars(self, sums: dict[str, torch.Tensor], logs: dict, group: str) -> None:
        for key, total in sums.items():
            value = logs.get(key)
            if not torch.is_tensor(value) or value.numel() != 1:
                if key in logs:
                    shape = tuple(value.shape) if torch.is_tensor(value) else type(value).__name__
                    self._record_error(f"{group}.{key} is not scalar: {shape}")
                continue
            total.add_(value.detach().reshape(()).to(device=total.device, dtype=total.dtype))

    def _add_workload_statistics(self, tracker_logs: dict) -> None:
        for key in self.tracker_mins:
            value = tracker_logs.get(key)
            if not torch.is_tensor(value) or value.numel() != 1:
                continue
            scalar = (
                value.detach()
                .reshape(())
                .to(
                    device=self.tracker_mins[key].device,
                    dtype=self.tracker_mins[key].dtype,
                )
            )
            self.tracker_mins[key] = torch.minimum(self.tracker_mins[key], scalar)
            self.tracker_maxs[key] = torch.maximum(self.tracker_maxs[key], scalar)

        memory_capacity = tracker_logs.get("memory_capacity")
        if torch.is_tensor(memory_capacity) and memory_capacity.numel() == 1:
            memory_capacity = memory_capacity.detach().reshape(())
            for value, count in self.memory_capacity_histogram.items():
                count.add_((memory_capacity == value).to(device=count.device, dtype=count.dtype))

        recurrent_depth = tracker_logs.get("recurrent_depth")
        if torch.is_tensor(recurrent_depth) and recurrent_depth.numel() == 1:
            recurrent_depth = recurrent_depth.detach().reshape(())
            for value, count in self.recurrent_depth_histogram.items():
                count.add_((recurrent_depth == value).to(device=count.device, dtype=count.dtype))


def _metric_log_due(
    global_step: int,
    max_train_steps: int,
    metric_log_interval: int,
    sync_gradients: bool,
) -> bool:
    """Return whether the current iteration closes a metric logging window."""
    if not sync_gradients:
        return False
    next_global_step = global_step + 1
    return next_global_step % metric_log_interval == 0 or next_global_step >= max_train_steps


def _gather_metric_means(accelerator, loss, pbar_logs: dict, tracker_logs: dict) -> tuple[float, dict, dict]:
    """Run the legacy per-scalar gather path, preserving its collective order."""
    total_loss = accelerator.gather(loss.detach()).mean().item()
    global_pbar_keys, global_tracker_keys = _sync_and_verify_metric_keys(pbar_logs, tracker_logs)
    pbar_means = {key: accelerator.gather(pbar_logs[key].detach()).mean().item() for key in global_pbar_keys}
    tracker_means = {key: accelerator.gather(tracker_logs[key].detach()).mean().item() for key in global_tracker_keys}
    return total_loss, pbar_means, tracker_means


def _reduce_metric_extrema(accelerator, local_extrema: dict[str, torch.Tensor]) -> dict[str, float]:
    """Reduce window workload minima/maxima across ranks at one logging boundary."""

    reduced = {}
    for suffix, reduction in (("_min", torch.distributed.ReduceOp.MIN), ("_max", torch.distributed.ReduceOp.MAX)):
        keys = sorted(key for key in local_extrema if key.endswith(suffix))
        if not keys:
            continue
        values = torch.stack([local_extrema[key] for key in keys])
        if accelerator.num_processes > 1:
            if not torch.distributed.is_available() or not torch.distributed.is_initialized():
                raise RuntimeError("distributed workload extrema reduction requires an initialized process group")
            torch.distributed.all_reduce(values, op=reduction)
        host_values = values.detach().cpu().tolist()
        reduced.update(dict(zip(keys, host_values, strict=True)))
    return reduced


def _reduce_batched_metric_means(
    accelerator,
    loss,
    pbar_logs: dict,
    tracker_logs: dict,
    metric_keys: Optional[tuple[tuple[str, ...], tuple[str, ...]]] = None,
    local_error: Optional[str] = None,
) -> tuple[float, dict, dict, tuple[tuple[str, ...], tuple[str, ...]]]:
    """Mean-reduce all train logging scalars in one tensor.

    Rank zero establishes the key order on the first call. A mismatch flag is
    reduced with the values so every rank completes the same collective before
    reporting a key or scalar-shape error.
    """
    if metric_keys is None:
        local_keys = [list(pbar_logs), list(tracker_logs)]
        global_pbar_keys, global_tracker_keys = broadcast_object_list(local_keys)
        metric_keys = (tuple(global_pbar_keys), tuple(global_tracker_keys))

    global_pbar_keys, global_tracker_keys = metric_keys
    missing_pbar = [key for key in global_pbar_keys if key not in pbar_logs]
    unexpected_pbar = [key for key in pbar_logs if key not in global_pbar_keys]
    missing_tracker = [key for key in global_tracker_keys if key not in tracker_logs]
    unexpected_tracker = [key for key in tracker_logs if key not in global_tracker_keys]

    loss_scalar = loss.detach()
    if loss_scalar.numel() != 1:
        raise ValueError(f"Train loss must be scalar for metric synchronization, got shape={tuple(loss.shape)}.")
    loss_scalar = loss_scalar.reshape(())
    zero = loss_scalar.new_zeros(())
    invalid_scalars = []

    def get_scalar(logs: dict, key: str, group: str) -> torch.Tensor:
        value = logs.get(key)
        if not torch.is_tensor(value) or value.numel() != 1:
            if key in logs:
                shape = tuple(value.shape) if torch.is_tensor(value) else type(value).__name__
                invalid_scalars.append(f"{group}.{key}={shape}")
            return zero
        return value.detach().reshape(())

    local_values = [loss_scalar]
    local_values.extend(get_scalar(pbar_logs, key, "pbar") for key in global_pbar_keys)
    local_values.extend(get_scalar(tracker_logs, key, "tracker") for key in global_tracker_keys)
    local_mismatch = bool(
        missing_pbar or unexpected_pbar or missing_tracker or unexpected_tracker or invalid_scalars or local_error
    )
    local_values.append(loss_scalar.new_tensor(float(local_mismatch)))

    reduced_values = accelerator.reduce(torch.stack(local_values), reduction="mean")
    host_values = reduced_values.detach().cpu().tolist()
    global_mismatch = host_values.pop()
    if global_mismatch > 0.0:
        if local_mismatch:
            local_detail = (
                f"missing pbar={missing_pbar}, unexpected pbar={unexpected_pbar}, "
                f"missing tracker={missing_tracker}, unexpected tracker={unexpected_tracker}, "
                f"invalid scalars={invalid_scalars}, local error={local_error!r}"
            )
        else:
            local_detail = "local keys/scalars match; at least one other rank differs"
        raise RuntimeError(
            "Metric key mismatch across ranks for batched synchronization: "
            f"{local_detail}. Cached pbar keys={list(global_pbar_keys)}, "
            f"cached tracker keys={list(global_tracker_keys)}."
        )

    total_loss = host_values[0]
    pbar_start = 1
    tracker_start = pbar_start + len(global_pbar_keys)
    pbar_means = dict(zip(global_pbar_keys, host_values[pbar_start:tracker_start], strict=True))
    tracker_means = dict(zip(global_tracker_keys, host_values[tracker_start:], strict=True))
    return total_loss, pbar_means, tracker_means, metric_keys


def _sync_and_verify_metric_keys(pbar_logs: dict, tracker_logs: dict) -> tuple[list[str], list[str]]:
    """Synchronize metric keys across ranks and verify local presence.

    Returns:
        Tuple of (global_pbar_keys, global_tracker_keys) to use for ordered gather.
    Raises:
        RuntimeError if this rank is missing any synchronized keys.
    """
    local_pbar_keys = list(pbar_logs.keys())
    local_tracker_keys = list(tracker_logs.keys())
    global_pbar_keys, global_tracker_keys = broadcast_object_list([local_pbar_keys, local_tracker_keys])

    missing_pbar = [k for k in global_pbar_keys if k not in pbar_logs]
    missing_tracker = [k for k in global_tracker_keys if k not in tracker_logs]
    if len(missing_pbar) > 0 or len(missing_tracker) > 0:
        raise RuntimeError(
            f"Metric key mismatch across ranks. Missing on this rank: "
            f"pbar_keys={missing_pbar}, tracker_keys={missing_tracker}. "
            f"Local pbar keys={sorted(local_pbar_keys)}, global pbar keys={sorted(global_pbar_keys)}; "
            f"Local tracker keys={sorted(local_tracker_keys)}, global tracker keys={sorted(global_tracker_keys)}."
        )

    return global_pbar_keys, global_tracker_keys
