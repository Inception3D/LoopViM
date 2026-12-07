"""Fixed training recipe contract, independent of GPU world size."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from dvlt.config.schema import register_configs


CONFIG_DIR = str(Path(__file__).parents[2] / "src/dvlt/config/experiments")
STAGES = {
    1: (288, 135360, 160, True, 3e-4, 0, 200000),
    2: (288, 110000, 160, True, 1e-5, 5000, 200000),
    3: (36, 20736, 0, False, 1e-4, 500, 100000),
    4: (108, 62208, 0, True, 1e-6, 2000, 100000),
}


@pytest.fixture
def environment(monkeypatch):
    paths = {
        "DVLT_CUT3R_ROOT": "/local/data/cut3r",
        "WAI_DATA": "/local/data/wai",
        "WAI_META": "/local/data/wai-meta",
        "DVLT_MAPANYTHING_UNREALSTEREO4K_ROOT": "/local/data/unreal-lowres",
        "DVLT_MAPANYTHING_UNREALSTEREO4K_COVISIBILITY_ROOT": "/local/data/unreal-fullres",
        "DVLT_TAV2_WB_COVISIBILITY_GRAPH_CACHE_PATH": "/local/cache/tav2.h5",
        "DVLT_SOURCE_ORIENTATION_MANIFEST": "/local/cache/orientation-v2.sqlite",
        "DVLT_VALIDATION_CACHE_ROOT": "/local/cache/validation",
        "DVLT_VALIDATION_CACHE_FINGERPRINT": "a" * 64,
        "DVLT_TRAIN_ASSET_CACHE_ROOT": "/local/cache/train",
        "DVLT_TRAIN_ASSET_CACHE_FINGERPRINT": "b" * 64,
        "DVLT_EXPERIMENT_OUTPUT": "/local/outputs/experiments",
        "OFFLINE_CKPTS": "/local/offline-ckpts",
    }
    for name, value in paths.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("DVLT_RECIPE_INIT_CKPT", raising=False)
    return paths


def composed(stage, overrides=()):
    register_configs()
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        config = compose(config_name=f"loopvim-final-recipe-stage{stage}", overrides=list(overrides))
    OmegaConf.to_container(config, resolve=True)
    return config


@pytest.mark.parametrize("stage", STAGES)
def test_exact_stage_recipe(environment, stage):
    config = composed(stage)
    images, tokens, overhead, gc, lr, warmup, steps = STAGES[stage]
    data, model, trainer = config.data, config.model, config.trainer
    assert (data.images_per_batch, data.tokens_per_batch, data.tokens_per_image_overhead) == (
        images,
        tokens,
        overhead,
    )
    assert trainer.gradient_checkpointing is gc
    assert (trainer.learning_rate, trainer.lr_warmup_steps, trainer.max_train_steps) == (lr, warmup, steps)
    assert trainer.gradient_accumulation_steps == 1
    assert trainer.scale_lr is None
    assert trainer.lr_scheduler == "cosine"
    assert trainer.lr_min_ratio == 0.01
    assert trainer.lr_param_group_multipliers == (None if stage == 3 else {"patch_embed": 0.1})
    assert trainer.ckpt_dir == ""
    assert trainer.resume_from_checkpoint is None
    assert trainer.pretrained_load_strict is True
    assert model.load_patch_embed_weights is (stage == 1)
    assert model.depth_head_type == ("linear" if stage <= 2 else "conv")
    assert model.decoder_head_type == "linear"
    assert model.finetune_mode == ("depth_decoder" if stage == 3 else None)
    assert model.freeze is None
    assert model.pretrained_depth_output_transition == ("linear_to_conv" if stage == 3 else None)
    assert model.gradient_checkpointing_config is None
    assert model.train_recurrent_depths == (None if stage == 1 else [8, 16, 24, 32])
    assert model.train_recurrent_depth_sampling == (None if stage == 1 else "indexed_beta")
    assert model.train_recurrent_depth_weights is None
    assert list(trainer.validation_recurrent_depths) == ([16] if stage == 1 else [16, 24, 32])
    loss = model.loss.losses
    assert model.loss.normalize is True
    assert loss.pmap.kwargs.grad_loss is None and loss.pmap.kwargs.disable_conf is True
    assert loss.depth.kwargs.grad_loss == "edge"
    assert loss.depth.kwargs.disable_conf is (stage <= 2)
    if stage >= 3:
        assert loss.depth.kwargs.alpha == 0.2
    for name in ("ray", "cam"):
        assert loss[name].get("enabled", True) is (stage != 3)
        assert loss[name].weight == 1.0


@pytest.mark.parametrize("stage", STAGES)
def test_shared_architecture_data_and_production_infra(environment, stage):
    config = composed(stage)
    data, model, trainer = config.data, config.model, config.trainer
    assert config.user.data_root == environment["DVLT_CUT3R_ROOT"]
    assert len(data.train_datasets) == 22 and len(data.test_datasets) == 13
    assert list(data.disabled_train_datasets) == list(data.disabled_test_datasets) == []
    assert (data.image_size, data.patch_size, list(data.images_per_element)) == (504, 14, [2, 18])
    assert data.train_target_orientation_mode == "match_source"
    assert data.train_orientation_manifest == environment["DVLT_SOURCE_ORIENTATION_MANIFEST"]
    assert data.portrait_probability == 0.0
    assert data.train_allow_orientation_swap is False
    assert data.train_loader_mode == "batched"
    assert data.train_worker_start_method == "forkserver"
    assert (data.train_num_workers, data.train_prefetch_factor) == (8, 2)
    assert data.enforce_images_per_batch_cap is data.infinite_sampling is True
    assert data.log_training_workload_metrics is True
    assert data.dynamic_memory_token_accounting is False
    assert data.dynamic_memory_min_accounted_capacity_per_image == 0
    assert data.train_asset_cache_mode == data.eval_cache_mode == "readonly"
    assert data.train_asset_cache_revision == data.eval_cache_revision == "v1"
    assert len(data.train_asset_cache_datasets) == 13
    assert data.train_asset_cache_fingerprint is None
    assert data.eval_cache_fingerprint is None
    assert model.global_attention_mode == "memory_dual_address"
    assert model.num_register_tokens == 4
    assert (model.train_recurrent_depth_max, model.train_recurrent_depth_min, model.recurrent_depth) == (16, 8, 16)
    assert (model.recurrence_mode, model.time_conditioning, model.interval_sampling) == (
        "gated",
        "interval",
        "linspace",
    )
    assert (model.train_recurrent_depth_beta_a, model.train_recurrent_depth_beta_b) == (2, 1)
    assert model.memory_init_train_seed_mode == "step_rank"
    assert (model.memory_capacity, model.memory_init_seed) == (64, 0)
    assert list(model.train_memory_capacities) == [16, 32, 64, 128]
    assert model.train_memory_capacity_sampling == "indexed_beta"
    assert (model.train_memory_capacity_beta_a, model.train_memory_capacity_beta_b) == (2.0, 1.0)
    assert trainer.seed == 42 and trainer.mixed_precision == "bf16"
    assert (trainer.adam_beta1, trainer.adam_beta2, trainer.adam_epsilon) == (0.9, 0.999, 1e-8)
    assert trainer.adam_weight_decay == 0.05 and trainer.max_grad_norm == 1.0
    assert trainer.validation_steps == trainer.checkpointing_steps == 2000
    assert trainer.checkpoints_total_limit == -1
    assert trainer.rebuild_train_dataloader_after_validation is True
    assert trainer.rebuild_train_dataloader_every_n_validations == 2
    assert trainer.preserve_training_rng_during_validation is True
    assert trainer.replay_incomplete_validation_on_resume is True
    assert trainer.tensorboard_purge_on_resume is True
    assert trainer.batched_metric_sync is True
    assert trainer.metric_log_interval == trainer.print_step_interval == 20
    assert trainer.profiler == "minimal"
    assert list(trainer.experiment_logger) == ["tensorboard"]
    assert trainer.wandb_project_name == "loopvim"
    assert len(trainer.experiment_name.encode()) < 255
