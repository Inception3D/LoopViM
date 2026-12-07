"""CPU-only training launch contracts with synthetic checkpoint metadata."""

import json
import os
import subprocess
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from dvlt.scripts import train_recipe as recipe


@pytest.fixture
def environment(tmp_path, monkeypatch):
    output = tmp_path / "outputs"
    monkeypatch.setenv("DVLT_EXPERIMENT_OUTPUT", str(output))
    for key in (
        "DVLT_CUT3R_ROOT",
        "WAI_DATA",
        "WAI_META",
        "DVLT_MAPANYTHING_UNREALSTEREO4K_ROOT",
        "DVLT_MAPANYTHING_UNREALSTEREO4K_COVISIBILITY_ROOT",
        "DVLT_SOURCE_ORIENTATION_MANIFEST",
        "DVLT_TRAIN_ASSET_CACHE_ROOT",
        "DVLT_VALIDATION_CACHE_ROOT",
        "DVLT_TAV2_WB_COVISIBILITY_GRAPH_CACHE_PATH",
    ):
        monkeypatch.setenv(key, str(tmp_path / key.lower()))
    monkeypatch.setattr(recipe, "check_assets", lambda *args, **kwargs: {"assets": "fixture"})
    return output


def checkpoint(path, *, stage=1, world=8, config=None, assets=None):
    path.mkdir(parents=True)
    for filename in recipe.REQUIRED_STATE:
        (path / filename).write_bytes(b"fixture")
    for rank in range(world):
        (path / f"random_states_{rank}.pkl").write_bytes(b"rng")
    OmegaConf.save(
        config if config is not None else recipe.compose_stage(stage), path.parent / "config.yaml", resolve=True
    )
    (path.parent / "training_stage.json").write_text(
        json.dumps({"stage": stage, "world_size": world, "assets": assets or {"assets": "fixture"}})
    )
    return path


@pytest.mark.parametrize("stage,step", [(2, 200000), (3, 200000), (4, 100000)])
@pytest.mark.parametrize("nodes,parent_world", [(1, 8), (1, 32), (4, 8), (4, 32)])
def test_model_only_transition_preserves_recipe(environment, stage, step, nodes, parent_world):
    parent = checkpoint(environment / "parent" / f"checkpoint-{step}", stage=stage - 1, world=parent_world)
    cfg, plan = recipe.prepare_run(stage, nodes, init=str(parent))
    assert cfg.trainer.ckpt_dir == str(parent)
    assert cfg.trainer.resume_from_checkpoint is None
    assert plan["world_size"] == nodes * 8
    assert plan["checkpoint"]["world_size"] == parent_world
    assert cfg.trainer.scale_lr is None and cfg.trainer.gradient_accumulation_steps == 1


def test_stage1_requires_dino_only(environment):
    cfg, plan = recipe.prepare_run(1, 4)
    assert cfg.model.load_patch_embed_weights and cfg.trainer.ckpt_dir == ""
    assert plan["checkpoint"] is None
    with pytest.raises(ValueError, match="DINO-only"):
        recipe.prepare_run(1, 4, init="checkpoint-200000")
    with pytest.raises(ValueError, match="requires --init-checkpoint"):
        recipe.prepare_run(2, 4)


def test_init_and_resume_conflict(environment):
    with pytest.raises(ValueError, match="conflicts"):
        recipe.prepare_run(2, 4, init="one", resume="two")


def test_parent_stage_and_completeness(environment):
    parent = checkpoint(environment / "parent" / "checkpoint-200000", stage=2)
    with pytest.raises(ValueError, match="stage 1"):
        recipe.prepare_run(2, 4, init=str(parent))
    (parent / "optimizer.bin").unlink()
    with pytest.raises(ValueError, match="missing"):
        recipe.validate_checkpoint(parent)


def test_endpoint_step_and_rng_rank_checks(environment):
    parent = checkpoint(environment / "parent" / "checkpoint-198000")
    with pytest.raises(ValueError, match="checkpoint-200000"):
        recipe.prepare_run(2, 4, init=str(parent))
    (parent / "random_states_0.pkl").rename(parent / "random_states_8.pkl")
    with pytest.raises(ValueError, match="contiguous"):
        recipe.validate_checkpoint(parent)


@pytest.mark.parametrize("stage", [1, 2, 3, 4])
@pytest.mark.parametrize("nodes", [1, 4])
def test_full_state_resume_preserves_stage(environment, stage, nodes):
    parent = checkpoint(
        environment / recipe._experiment_name(stage, nodes) / "run" / "checkpoint-1000",
        stage=stage,
        world=nodes * 8,
    )
    cfg, plan = recipe.prepare_run(stage, nodes, resume=str(parent))
    assert cfg.trainer.ckpt_dir == ""
    assert cfg.trainer.resume_from_checkpoint == str(parent)
    assert not cfg.model.load_patch_embed_weights
    assert cfg.model.pretrained_depth_output_transition is None
    assert plan["mode"] == "resume" and plan["timestamp"] == "run"
    incomplete = parent.parent / "checkpoint-2000"
    incomplete.mkdir()
    _, plan = recipe.prepare_run(stage, nodes, resume=str(parent))
    assert [item["path"] for item in plan["incomplete_checkpoints"]] == [str(incomplete)]
    assert incomplete.is_dir()
    with pytest.raises(ValueError, match="missing or empty"):
        recipe.prepare_run(stage, nodes, resume=str(incomplete))
    newer = checkpoint(parent.parent / "checkpoint-3000", stage=stage, world=nodes * 8)
    with pytest.raises(ValueError, match="highest complete checkpoint"):
        recipe.prepare_run(stage, nodes, resume=str(parent))
    _, plan = recipe.prepare_run(stage, nodes, resume=str(newer))
    assert plan["checkpoint"]["step"] == 3000


@pytest.mark.parametrize("world,nodes", [(8, 4), (32, 1)])
def test_resume_world_size_cannot_be_changed(environment, world, nodes):
    parent = checkpoint(environment / recipe._experiment_name(1, nodes) / "run" / "checkpoint-1000", world=world)
    with pytest.raises(ValueError, match="RNG world size"):
        recipe.prepare_run(1, nodes, resume=str(parent))


def test_latest_complete_scan_does_not_skip_a_different_world_size(environment):
    run = environment / recipe._experiment_name(1, 1) / "run"
    parent = checkpoint(run / "checkpoint-1000", world=8)
    checkpoint(run / "checkpoint-3000", world=32)
    # Keep the run metadata consistent with the requested original topology.
    (run / "training_stage.json").write_text(json.dumps({"stage": 1, "world_size": 8}))
    with pytest.raises(ValueError, match="highest complete checkpoint"):
        recipe.prepare_run(1, 1, resume=str(parent))


def test_legacy_tracker_project_on_resume_and_stage_transition(environment):
    cfg = recipe.compose_stage(1)
    cfg.trainer.wandb_project_name = "dvlt"
    run = environment / recipe._experiment_name(1, 1) / "run"
    parent = checkpoint(run / "checkpoint-200000", config=cfg)

    resumed, _ = recipe.prepare_run(1, 1, resume=str(parent))
    assert resumed.trainer.wandb_project_name == "dvlt"
    next_stage, _ = recipe.prepare_run(2, 1, init=str(parent))
    assert next_stage.trainer.wandb_project_name == "loopvim"


def test_resume_rejects_changed_training_semantics(environment):
    cfg = recipe.compose_stage(2)
    cfg.trainer.learning_rate = 0.1
    parent = checkpoint(
        environment / recipe._experiment_name(2, 1) / "run" / "checkpoint-1000",
        stage=2,
        config=cfg,
    )
    with pytest.raises(ValueError, match="configuration differs"):
        recipe.prepare_run(2, 1, resume=str(parent))


def test_resume_rejects_relocated_data_from_resolved_config(environment, monkeypatch):
    parent = checkpoint(environment / recipe._experiment_name(1, 1) / "run" / "checkpoint-1000")
    monkeypatch.setenv("WAI_DATA", "/different/wai-data")
    with pytest.raises(ValueError, match="configuration differs"):
        recipe.prepare_run(1, 1, resume=str(parent))


def test_recorded_assets_protect_unresolved_config_snapshots(environment, monkeypatch):
    saved_assets = {"dataset_roots": [os.environ["WAI_DATA"]]}
    parent = checkpoint(environment / recipe._experiment_name(1, 1) / "run" / "checkpoint-1000", assets=saved_assets)
    # An unresolved snapshot reads the current environment when loaded. The
    # independently recorded launch assets must still reject changed roots.
    OmegaConf.save(recipe.compose_stage(1), parent.parent / "config.yaml", resolve=False)
    monkeypatch.setenv("WAI_DATA", "/different/wai-data")
    monkeypatch.setattr(recipe, "check_assets", lambda *args, **kwargs: {"dataset_roots": [os.environ["WAI_DATA"]]})
    with pytest.raises(ValueError, match="asset identity differs"):
        recipe.prepare_run(1, 1, resume=str(parent))


@pytest.mark.parametrize("changed", ["manifest_sha256", "cache_fingerprint", "cache_manifest"])
def test_resume_rejects_changed_asset_identity(environment, monkeypatch, changed):
    assets = {
        "dataset_roots": ["fixture"],
        "manifest": "orientation.sqlite",
        "manifest_sha256": "original",
        "caches": {"train_asset": {"root": "cache", "fingerprint": "original", "manifest_sha256": "original"}},
        "dino": None,
        "dino_sha256": None,
    }
    parent = checkpoint(environment / recipe._experiment_name(1, 1) / "run" / "checkpoint-1000", assets=assets)
    current = deepcopy(assets)
    if changed == "manifest_sha256":
        current["manifest_sha256"] = "different"
    elif changed == "cache_fingerprint":
        current["caches"]["train_asset"]["fingerprint"] = "different"
    else:
        current["caches"]["train_asset"]["manifest_sha256"] = "different"
    monkeypatch.setattr(recipe, "check_assets", lambda *args, **kwargs: current)
    with pytest.raises(ValueError, match="asset identity differs"):
        recipe.prepare_run(1, 1, resume=str(parent))


def test_resume_requires_recorded_assets_but_not_dino_initialization_files(environment, monkeypatch):
    assets = {"dataset_roots": ["fixture"], "dino": "initial-dino.pth", "dino_sha256": "original"}
    parent = checkpoint(environment / recipe._experiment_name(1, 1) / "run" / "checkpoint-1000", assets=assets)
    monkeypatch.setattr(
        recipe,
        "check_assets",
        lambda *args, **kwargs: {"dataset_roots": ["fixture"], "dino": None, "dino_sha256": None},
    )
    recipe.prepare_run(1, 1, resume=str(parent))
    (parent.parent / "training_stage.json").write_text(json.dumps({"stage": 1, "world_size": 8}))
    with pytest.raises(ValueError, match="missing its recorded"):
        recipe.prepare_run(1, 1, resume=str(parent))


def test_training_entry_resolves_config_before_asset_preparation(tmp_path, monkeypatch):
    from dvlt.scripts import train

    monkeypatch.setenv("TRAIN_FIXTURE_ROOT", "original")
    config = OmegaConf.create({"model": {}, "data": {"root": "${oc.env:TRAIN_FIXTURE_ROOT}"}, "trainer": {}})
    events = []

    def prepare(data):
        assert not OmegaConf.is_interpolation(data, "root")
        assert data.root == "original"
        events.append("prepare")
        return None

    snapshot = tmp_path / "config.yaml"
    data = SimpleNamespace(configure_train_asset_cache=lambda value: None, configure_eval_cache=lambda value: None)

    def setup(*, mode, config):
        OmegaConf.save(config, snapshot)

    trainer = SimpleNamespace(setup=setup, fit=lambda: events.append("fit"))
    instances = iter([object(), data, trainer])
    monkeypatch.setattr(train, "prepare_readonly_eval_cache", prepare)
    monkeypatch.setattr(train, "prepare_readonly_train_asset_cache", prepare)
    monkeypatch.setattr(train, "instantiate", lambda *args, **kwargs: next(instances))
    train.main.__wrapped__(config)
    monkeypatch.setenv("TRAIN_FIXTURE_ROOT", "changed")
    assert OmegaConf.load(snapshot).data.root == "original"
    assert events == ["prepare", "prepare", "fit"]


def test_transition_allows_data_relocation_but_not_changed_sampling(environment):
    cfg = recipe.compose_stage(1)
    cfg.user.data_root = "/different/data-root"
    parent = checkpoint(environment / "parent" / "checkpoint-200000", config=cfg)
    recipe.prepare_run(2, 4, init=str(parent))
    cfg.data.train_datasets.dl3dv_wai.wai_kwargs.covisibility_thres = 0.5
    OmegaConf.save(cfg, parent.parent / "config.yaml")
    with pytest.raises(ValueError, match="not compatible"):
        recipe.prepare_run(2, 4, init=str(parent))


def test_cli_defaults_32_and_dry_run_has_no_scheduler_or_exec(environment, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("Dry run must not launch a subprocess or allocation")

    monkeypatch.setattr(recipe, "check_allocation", forbidden)
    monkeypatch.setattr(recipe, "_exec_accelerate", forbidden)
    monkeypatch.setattr(recipe.subprocess, "call", forbidden)
    recipe.main(["stage1", "--dry-run"])
    output = capsys.readouterr().out
    assert '"world_size": 32' in output
    assert output.count("--machine_rank") == 4
    assert not environment.exists()


@pytest.mark.parametrize("nodes", [1, 4])
def test_accelerate_topology(environment, nodes):
    _, plan = recipe.prepare_run(1, nodes)
    command = recipe.accelerate_command(plan, rank=nodes - 1, master="worker0")
    assert command[command.index("--num_processes") + 1] == str(nodes * 8)
    assert command[command.index("--num_machines") + 1] == str(nodes)
    assert command[command.index("--machine_rank") + 1] == str(nodes - 1)


def fake_allocation(nodes, *, hostname="node-a"):
    return {
        "job_id": "fixture",
        "nodes": ["node-a", "node-b", "node-c", "node-d"][:nodes],
        "hostname": hostname,
        "world_size": nodes * 8,
        "cpus_per_node": 16,
    }


@pytest.mark.parametrize("nodes", [1, 4])
def test_main_starts_exactly_one_coordinator(environment, monkeypatch, nodes):
    allocations, launched, executed = [], [], []

    def allocation(count):
        allocations.append(count)
        return fake_allocation(count)

    monkeypatch.setattr(recipe, "check_allocation", allocation)
    monkeypatch.setattr(recipe, "_exec_accelerate", lambda command: executed.append(command))
    monkeypatch.setattr(recipe.subprocess, "call", lambda command: launched.append(command) or 0)
    if nodes == 4:
        with pytest.raises(SystemExit) as result:
            recipe.main(["stage1", "--nodes", "4"])
        assert result.value.code == 0
        assert len(launched) == 1 and not executed
        command = launched[0]
        assert command[0] == "srun"
        assert all(arg in command for arg in ["--nodes=4", "--ntasks=4", "--ntasks-per-node=1", "--gpus-per-node=8"])
        assert command[command.index("-m") + 1] == "dvlt.scripts.train_recipe"
        payload = Path(command[command.index("--worker") + 1])
        assert payload.is_absolute()
        assert json.loads(payload.read_text())["world_size"] == 32
    else:
        recipe.main(["stage1", "--nodes", "1"])
        assert len(executed) == 1 and not launched
        assert executed[0][executed[0].index("--num_processes") + 1] == "8"
    assert allocations == [nodes]
    records = list(environment.glob("*/*/training_stage.json"))
    assert len(records) == 1
    assert json.loads(records[0].read_text())["world_size"] == nodes * 8


def worker_payload(environment, tmp_path):
    _, plan = recipe.prepare_run(1, 4)
    payload = tmp_path / "workers" / "plan.json"
    payload.parent.mkdir()
    payload.write_text(json.dumps(plan))
    return payload


@pytest.mark.parametrize("rank", range(4))
def test_worker_uses_actual_rank_zero_host(environment, tmp_path, monkeypatch, rank):
    payload = worker_payload(environment, tmp_path)
    hosts = ["node-c", "node-a", "node-d", "node-b"]
    for other in range(4):
        if other != rank:
            (payload.parent / f"ready-{other}.json").write_text(json.dumps({"rank": other, "hostname": hosts[other]}))
    monkeypatch.setenv("SLURM_PROCID", str(rank))
    monkeypatch.setattr(recipe, "check_allocation", lambda nodes: fake_allocation(nodes, hostname=hosts[rank]))
    launched = []
    monkeypatch.setattr(recipe, "_exec_accelerate", lambda command: launched.append(command))
    recipe._worker(payload)
    assert len(launched) == 1
    command = launched[0]
    assert command[command.index("--machine_rank") + 1] == str(rank)
    assert command[command.index("--main_process_ip") + 1] == "node-c"
    assert command[command.index("--num_processes") + 1] == "32"


def test_worker_refuses_duplicate_hosts_before_launch(environment, tmp_path, monkeypatch):
    payload = worker_payload(environment, tmp_path)
    for rank in range(1, 4):
        (payload.parent / f"ready-{rank}.json").write_text(json.dumps({"rank": rank, "hostname": "node-a"}))
    monkeypatch.setenv("SLURM_PROCID", "0")
    monkeypatch.setattr(recipe, "check_allocation", lambda nodes: fake_allocation(nodes))
    launched = []
    monkeypatch.setattr(recipe, "_exec_accelerate", lambda command: launched.append(command))
    with pytest.raises(ValueError, match="four distinct nodes"):
        recipe._worker(payload)
    assert not launched
    assert (payload.parent / "error-0.json").is_file()


def test_worker_waits_for_all_nodes_and_times_out_without_launch(environment, tmp_path, monkeypatch):
    payload = worker_payload(environment, tmp_path)
    monkeypatch.setenv("SLURM_PROCID", "0")
    monkeypatch.setattr(recipe, "check_allocation", lambda nodes: fake_allocation(nodes))
    times = iter([0.0, 181.0])
    monkeypatch.setattr(recipe.time, "monotonic", lambda: next(times))
    launched = []
    monkeypatch.setattr(recipe, "_exec_accelerate", lambda command: launched.append(command))
    with pytest.raises(TimeoutError, match="four-node preflight"):
        recipe._worker(payload)
    assert not launched


def test_exec_clears_inherited_rank_state_without_changing_python(monkeypatch):
    for key in [
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "TORCHELASTIC_RUN_ID",
        "ACCELERATE_USE_CPU",
    ]:
        monkeypatch.setenv(key, "stale")
    calls = []
    monkeypatch.setattr(recipe.os, "execvpe", lambda executable, command, env: calls.append((executable, command, env)))
    command = [recipe.sys.executable, "-m", "accelerate.commands.launch"]
    recipe._exec_accelerate(command)
    assert len(calls) == 1 and calls[0][0] == recipe.sys.executable
    assert calls[0][1] == command
    for key in [
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "TORCHELASTIC_RUN_ID",
        "ACCELERATE_USE_CPU",
    ]:
        assert key not in calls[0][2]


def test_shell_syntax():
    root = Path(__file__).resolve().parents[2]
    for name in ("train.sh", "prepare_data.sh"):
        subprocess.run(["bash", "-n", str(root / "scripts" / name)], check=True)
