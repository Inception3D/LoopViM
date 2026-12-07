"""Four-stage recipe with 8/32-rank launch and resume.

The command selects topology and validates the runtime contract; recipes remain
Hydra configs. No scheduler allocation is created or
released here, and DRY_RUN never launches srun, Accelerate, or CUDA.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from dvlt.config.schema import register_configs
from dvlt.data.eval_cache import EVAL_CACHE_SCHEMA_VERSION, build_eval_cache_spec
from dvlt.data.train_asset_cache import TRAIN_ASSET_CACHE_SCHEMA_VERSION, build_train_asset_cache_spec


CONFIG_DIR = Path(__file__).resolve().parents[1] / "config" / "experiments"
REQUIRED_STATE = ("model.safetensors", "optimizer.bin", "scheduler.bin", "custom_checkpoint_0.pkl")
PARENT_STEPS = {2: 200000, 3: 200000, 4: 100000}
STAGE_NAMES = {1: "linear-dino", 2: "linear-highr", 3: "depthconv-depthonly", 4: "depthconv-fullft"}


def _run(args: list[str]) -> str:
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, timeout=30).strip()


def _nonempty(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Required file is missing or empty: {path}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _config_value(config: Any, key: str, default: Any = None) -> Any:
    return OmegaConf.select(config, key, default=default)


def check_assets(config: DictConfig, *, require_dino: bool) -> dict[str, Any]:
    """CPU-only checks for all data roots, existing caches, and manifest.

    Dataset/cache signature validation remains in the existing readonly
    readers. No dataset is instantiated, downloaded, or prewarmed here.
    """
    checked: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {"ROOT", "data_root", "dataset_metadata_dir", "covisibility_root"} and item:
                    path = Path(str(item)).expanduser()
                    if not path.is_dir():
                        raise ValueError(f"Dataset directory does not exist: {path}")
                    checked.add(str(path.resolve()))
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(OmegaConf.to_container(config.data, resolve=True))
    manifest = Path(str(config.data.train_orientation_manifest)).expanduser()
    _nonempty(manifest)
    # Never copy a live WAL database into the shared training environment.
    if Path(f"{manifest}-wal").exists() and Path(f"{manifest}-wal").stat().st_size:
        raise ValueError(f"Source-orientation manifest has a live WAL: {manifest}")
    cache_info = {}
    for prefix in ("train_asset", "eval"):
        build_spec = build_train_asset_cache_spec if prefix == "train_asset" else build_eval_cache_spec
        spec = build_spec(config.data)
        root, fingerprint = spec.root, spec.fingerprint
        if not root.is_dir() or not (root / fingerprint).is_dir():
            raise ValueError(f"Missing readonly {prefix} cache namespace: {root / fingerprint}")
        cache_manifest = root / fingerprint / "manifest.json"
        _nonempty(cache_manifest)
        metadata = json.loads(cache_manifest.read_text())
        if not metadata.get("complete") or metadata.get("fingerprint") != fingerprint:
            raise ValueError(f"Incomplete or mismatched readonly {prefix} cache: {cache_manifest}")
        schema = TRAIN_ASSET_CACHE_SCHEMA_VERSION if prefix == "train_asset" else EVAL_CACHE_SCHEMA_VERSION
        revision = str(_config_value(config, f"data.{prefix}_cache_revision", "v1"))
        if metadata.get("schema_version") != schema or metadata.get("revision") != revision:
            raise ValueError(f"Readonly {prefix} cache schema/revision mismatch: {cache_manifest}")
        if prefix == "train_asset" and any(
            not entry.get("complete") for entry in metadata.get("datasets", {}).values()
        ):
            raise ValueError(f"Readonly training cache contains incomplete datasets: {cache_manifest}")
        cache_info[prefix] = {
            "root": str(root.resolve()),
            "fingerprint": fingerprint,
            "manifest_sha256": _sha256(cache_manifest),
        }
    tav2 = _config_value(config, "user.mapanything_tav2_wb_covisibility_graph_cache_path")
    if tav2:
        _nonempty(Path(tav2))
    dino = None
    if require_dino:
        offline = os.environ.get("OFFLINE_CKPTS")
        if not offline:
            raise ValueError("Stage 1 requires OFFLINE_CKPTS with an existing DINO checkpoint")
        model_name = str(config.model.patch_embed)
        if not re.fullmatch(r"dinov2_vit[slbg]14_reg", model_name):
            raise ValueError(f"Unsupported offline DINO model: {model_name}")
        dino = Path(offline) / "torch_hub" / "checkpoints" / f"{model_name}4_pretrain.pth"
        _nonempty(dino)
    return {
        "dataset_roots": sorted(checked),
        "manifest": str(manifest.resolve()),
        "manifest_sha256": _sha256(manifest),
        "caches": cache_info,
        "dino": str(dino.resolve()) if dino else None,
        "dino_sha256": _sha256(dino) if dino else None,
    }


def _slurm_job_id() -> str:
    cgroup = Path("/proc/self/cgroup").read_text()
    match = re.search(r"/job[_-]?(\d+)(?:/|$)", cgroup)
    if not match:
        raise ValueError("Refusing GPU launch outside a Slurm job cgroup")
    job = os.environ.get("SLURM_JOB_ID") or match.group(1)
    if job != match.group(1):
        raise ValueError("SLURM_JOB_ID does not match the current cgroup")
    return job


def check_allocation(expected_nodes: int, *, require_idle: bool = True) -> dict[str, Any]:
    """Require the user's running Slurm allocation and eight visible GPUs.

    Call once in a launcher parent before workers start. Smoke callers can
    reuse the same guard; do not invoke the idle check inside active ranks.
    """
    if expected_nodes not in (1, 4):
        raise ValueError("Supported allocation topologies are 1x8 and 4x8")
    job = _slurm_job_id()
    fields = dict(re.findall(r"(?:^|\s)([A-Za-z][A-Za-z0-9_]*)=(\S+)", _run(["scontrol", "show", "job", "-o", job])))
    if fields.get("JobState") != "RUNNING":
        raise ValueError("Slurm allocation is not RUNNING")
    user = fields.get("UserId", "")
    if not user.endswith(f"({os.getuid()})"):
        raise ValueError("Slurm allocation is not owned by the current user")
    if int(fields.get("NumNodes", "0")) != expected_nodes:
        raise ValueError(f"Expected exactly {expected_nodes} allocated nodes")
    nodes = _run(["scontrol", "show", "hostnames", fields["NodeList"]]).splitlines()
    hostname = socket.gethostname().split(".")[0]
    if len(nodes) != expected_nodes or hostname not in nodes:
        raise ValueError("Current node is not in the expected allocation")
    gpu_tres = fields.get("AllocTRES", "")
    match = re.search(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", gpu_tres)
    if not match or int(match.group(1)) != expected_nodes * 8:
        raise ValueError("Allocation must own exactly eight GPUs per node")
    per_node = fields.get("TresPerNode")
    if per_node and not re.search(r"(?:^|,)gres/gpu(?::[^:,]+)?:8(?:,|$)", per_node):
        raise ValueError("Slurm TresPerNode does not allocate eight GPUs on each node")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")
    if len(visible) != 8 or len(set(visible)) != 8 or any(not entry or entry.strip() != entry for entry in visible):
        raise ValueError("CUDA_VISIBLE_DEVICES must contain exactly eight distinct devices")
    physical = _run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"]).splitlines()
    identifiers = set()
    for line in physical:
        identifiers.update(part.strip() for part in line.split(","))
    if any(entry not in identifiers for entry in visible):
        raise ValueError("CUDA_VISIBLE_DEVICES refers to an unavailable GPU")
    if require_idle:
        processes = _run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"])
        if processes:
            raise ValueError("CUDA processes are active; refusing to launch or stop existing work")
    return {
        "job_id": job,
        "nodes": nodes,
        "hostname": hostname,
        "world_size": expected_nodes * 8,
        "cpus_per_node": max(1, int(fields.get("NumCPUs", "1")) // expected_nodes),
    }


def validate_checkpoint(path: str | Path, *, world_size: int | None = None, step: int | None = None) -> dict[str, Any]:
    checkpoint = Path(path).expanduser().resolve()
    match = re.fullmatch(r"checkpoint-(\d+)", checkpoint.name)
    if not checkpoint.is_dir() or not match:
        raise ValueError(f"Expected a checkpoint-N directory: {checkpoint}")
    number = int(match.group(1))
    if step is not None and number != step:
        raise ValueError(f"This stage requires checkpoint-{step}, got {checkpoint.name}")
    for filename in REQUIRED_STATE:
        _nonempty(checkpoint / filename)
    rng = sorted(checkpoint.glob("random_states_*.pkl"))
    actual_world = len(rng)
    if actual_world not in (8, 32) or (world_size is not None and actual_world != world_size):
        raise ValueError(f"Checkpoint RNG world size {actual_world} is invalid (expected {world_size or '8 or 32'})")
    if {path.name for path in rng} != {f"random_states_{rank}.pkl" for rank in range(actual_world)}:
        raise ValueError("Checkpoint RNG ranks are not contiguous from zero")
    for rng_path in rng:
        _nonempty(rng_path)
    return {"path": str(checkpoint), "step": number, "world_size": actual_world}


def _semantic_configuration(config: DictConfig, *, portable: bool = False) -> dict[str, Any]:
    """Training identity excluding only checkpoint loading and run location."""
    result = {}
    for section in ("model", "data", "loss", "trainer"):
        value = _config_value(config, section)
        result[section] = OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value
    for key in ("load_patch_embed_weights", "pretrained_depth_output_transition"):
        result["model"].pop(key, None)
    for key in ("output_dir", "experiment_name", "timestamp", "ckpt_dir", "resume_from_checkpoint"):
        result["trainer"].pop(key, None)
    # Older releases used the tracker project name "dvlt" for the same recipe.
    if result["trainer"].get("wandb_project_name") == "dvlt":
        result["trainer"]["wandb_project_name"] = "loopvim"
    if portable:
        # Model-only stage transitions may relocate data without changing the recipe.
        # Same-stage resume retains exact data/cache identity below.
        deployment_keys = {
            "ROOT",
            "data_root",
            "dataset_metadata_dir",
            "covisibility_root",
            "covisibility_fallback_root",
            "covisibility_graph_cache_path",
            "train_orientation_manifest",
            "train_asset_cache_root",
            "eval_cache_root",
            "train_asset_cache_fingerprint",
            "eval_cache_fingerprint",
        }

        def strip_paths(value):
            if isinstance(value, dict):
                return {key: strip_paths(item) for key, item in value.items() if key not in deployment_keys}
            if isinstance(value, list):
                return [strip_paths(item) for item in value]
            return value

        result["data"] = strip_paths(result["data"])
    return result


def _validate_lineage(checkpoint: Path, expected_stage: int, world_size: int) -> dict[str, Any]:
    path = checkpoint.parent / "training_stage.json"
    _nonempty(path)
    lineage = json.loads(path.read_text())
    if lineage.get("stage") != expected_stage or lineage.get("world_size") != world_size:
        raise ValueError(f"Checkpoint recipe lineage must identify stage {expected_stage} and world size {world_size}")
    return lineage


def _resume_asset_identity(assets: dict[str, Any]) -> dict[str, Any]:
    """Data identity for full-state continuation; DINO is initialization-only."""
    return {key: value for key, value in assets.items() if key not in {"dino", "dino_sha256"}}


def _validate_parent_stage(checkpoint: Path, expected_stage: int, world_size: int) -> None:
    _validate_lineage(checkpoint, expected_stage, world_size)
    saved = checkpoint.parent / "config.yaml"
    _nonempty(saved)
    config = OmegaConf.load(saved)
    if _semantic_configuration(config, portable=True) != _semantic_configuration(
        compose_stage(expected_stage), portable=True
    ):
        raise ValueError(f"Parent checkpoint configuration is not compatible with recipe stage {expected_stage}")


def _experiment_name(stage: int, nodes: int) -> str:
    return f"loopvim-final-recipe-stage{stage}-{STAGE_NAMES[stage]}-{nodes}n{nodes * 8}g"


def compose_stage(stage: int, overrides: list[str] | None = None) -> DictConfig:
    register_configs()
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name=f"loopvim-final-recipe-stage{stage}", overrides=overrides or [])


def prepare_run(
    stage: int,
    nodes: int,
    *,
    init: str | None = None,
    resume: str | None = None,
    output_dir: str | None = None,
    experiment_name: str | None = None,
) -> tuple[DictConfig, dict[str, Any]]:
    output = Path(output_dir or os.environ.get("DVLT_EXPERIMENT_OUTPUT", "outputs/experiments")).expanduser().resolve()
    name = experiment_name or _experiment_name(stage, nodes)
    if not name or name in {".", ".."} or "/" in name or len(name.encode()) > 255:
        raise ValueError("Experiment name must be a single nonempty component of at most 255 bytes")
    if init and resume:
        raise ValueError("--init-checkpoint conflicts with --resume-checkpoint")
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    checkpoint_info = None
    incomplete_checkpoints = []
    resume_lineage = None
    mode_overrides = []
    if resume:
        checkpoint_info = validate_checkpoint(resume, world_size=nodes * 8)
        checkpoint = Path(checkpoint_info["path"])
        if checkpoint.parent.parent != output / name:
            raise ValueError("Resume must belong to this experiment and output root")
        candidates = []
        for candidate in checkpoint.parent.iterdir():
            if not candidate.is_dir() or not re.fullmatch(r"checkpoint-\d+", candidate.name):
                continue
            try:
                # Scan completeness independently of the requested topology: a
                # complete newer checkpoint must never be bypassed by changing
                # --nodes. The selected checkpoint was already checked above.
                candidates.append(validate_checkpoint(candidate))
            except ValueError as error:
                incomplete_checkpoints.append({"path": str(candidate), "reason": str(error)})
        latest = max(candidates, key=lambda item: item["step"])
        if latest["path"] != str(checkpoint):
            raise ValueError(f"Resume must select the highest complete checkpoint: {latest['path']}")
        resume_lineage = _validate_lineage(checkpoint, stage, nodes * 8)
        timestamp = checkpoint.parent.name
        saved_config = checkpoint.parent / "config.yaml"
        if not saved_config.is_file():
            raise ValueError("Resume run config.yaml is missing")
        old = OmegaConf.load(saved_config)
        expected = compose_stage(stage)
        if _semantic_configuration(old) != _semantic_configuration(expected):
            raise ValueError(f"Resume configuration differs from stage {stage}")
        mode_overrides = [
            f"trainer.wandb_project_name={old.trainer.wandb_project_name}",
            "trainer.ckpt_dir=",
            f"trainer.resume_from_checkpoint={checkpoint}",
            "model.load_patch_embed_weights=false",
            "model.pretrained_depth_output_transition=null",
        ]
    elif stage == 1:
        if init:
            raise ValueError("Stage 1 is DINO-only and rejects --init-checkpoint")
        mode_overrides = ["trainer.ckpt_dir=", "trainer.resume_from_checkpoint=null"]
    else:
        if not init:
            raise ValueError(f"Stage {stage} requires --init-checkpoint from the previous stage")
        checkpoint_info = validate_checkpoint(init, step=PARENT_STEPS[stage])
        _validate_parent_stage(Path(checkpoint_info["path"]), stage - 1, checkpoint_info["world_size"])
        mode_overrides = [f"trainer.ckpt_dir={checkpoint_info['path']}", "trainer.resume_from_checkpoint=null"]
    overrides = [
        "user=default",
        f"trainer.output_dir={output}",
        f"trainer.experiment_name={name}",
        f"trainer.timestamp={timestamp}",
        *mode_overrides,
    ]
    config = compose_stage(stage, overrides)
    OmegaConf.resolve(config)
    assets = check_assets(config, require_dino=stage == 1 and not resume)
    if resume_lineage is not None:
        saved_assets = resume_lineage.get("assets")
        if not isinstance(saved_assets, dict) or not saved_assets:
            raise ValueError("Resume run is missing its recorded data/cache asset identity")
        if _resume_asset_identity(saved_assets) != _resume_asset_identity(assets):
            raise ValueError("Resume data/cache/orientation asset identity differs from the saved run")
    plan = {
        "stage": stage,
        "nodes": nodes,
        "world_size": nodes * 8,
        "experiment": name,
        "timestamp": timestamp,
        "output": str(output / name / timestamp),
        "mode": "resume" if resume else "fresh",
        "checkpoint": checkpoint_info,
        "incomplete_checkpoints": sorted(incomplete_checkpoints, key=lambda item: item["path"]),
        "config_name": f"loopvim-final-recipe-stage{stage}",
        "overrides": overrides,
        "config_sha256": hashlib.sha256(OmegaConf.to_yaml(config).encode()).hexdigest(),
        "assets": assets,
    }
    return config, plan


def accelerate_command(plan: dict[str, Any], rank: int = 0, master: str = "127.0.0.1") -> list[str]:
    port = os.environ.get("DVLT_RECIPE_MASTER_PORT", "29500")
    if not port.isdigit() or not 1024 <= int(port) <= 65535:
        raise ValueError("DVLT_RECIPE_MASTER_PORT must be an integer in 1024..65535")
    return [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
        "--multi_gpu",
        "--num_machines",
        str(plan["nodes"]),
        "--num_processes",
        str(plan["world_size"]),
        "--machine_rank",
        str(rank),
        "--main_process_ip",
        master,
        "--main_process_port",
        port,
        "--mixed_precision",
        "no",
        "--dynamo_backend",
        "no",
        "--rdzv_backend",
        "static",
        "--same_network",
        "-m",
        "dvlt.scripts.train",
        "--config-name",
        plan["config_name"],
        *plan["overrides"],
    ]


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _worker(payload: Path) -> None:
    plan = json.loads(payload.read_text())
    rank = int(os.environ["SLURM_PROCID"])
    state = payload.parent
    try:
        allocation = check_allocation(4)
        config = compose_stage(plan["stage"], plan["overrides"])
        OmegaConf.resolve(config)
        assets = check_assets(config, require_dino=plan["stage"] == 1 and plan["mode"] == "fresh")
        digest = hashlib.sha256(OmegaConf.to_yaml(config).encode()).hexdigest()
        if digest != plan["config_sha256"] or assets != plan["assets"]:
            raise ValueError("Worker data/cache/manifest or resolved configuration differs from coordinator")
        if plan["checkpoint"]:
            verified = validate_checkpoint(
                plan["checkpoint"]["path"],
                world_size=plan["world_size"] if plan["mode"] == "resume" else None,
                step=None if plan["mode"] == "resume" else PARENT_STEPS[plan["stage"]],
            )
            if verified != plan["checkpoint"]:
                raise ValueError("Worker checkpoint completeness differs from coordinator")
        weights = Path(plan["checkpoint"]["path"]) / "model.safetensors" if plan["checkpoint"] else None
        if weights and _sha256(weights) != plan["parent_model_sha256"]:
            raise ValueError("Worker parent model differs from coordinator")
        _write_json(state / f"ready-{rank}.json", {"rank": rank, "hostname": allocation["hostname"]})
        deadline = time.monotonic() + 180
        while True:
            errors = list(state.glob("error-*.json"))
            if errors:
                raise ValueError(f"Another node failed preflight: {errors}")
            records = [json.loads(path.read_text()) for path in state.glob("ready-*.json")]
            if len(records) == 4:
                if {item["rank"] for item in records} != set(range(4)) or len(
                    {item["hostname"] for item in records}
                ) != 4:
                    raise ValueError("Expected one launcher on each of four distinct nodes")
                # Slurm task ordering need not match the allocation's host list.
                # All workers rendezvous with the host actually assigned rank 0.
                master = next(item["hostname"] for item in records if item["rank"] == 0)
                break
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for four-node preflight")
            time.sleep(0.2)
    except Exception as error:
        _write_json(state / f"error-{rank}.json", {"error": str(error)})
        raise
    _exec_accelerate(accelerate_command(plan, rank, master))


def _exec_accelerate(command: list[str]) -> None:
    environment = os.environ.copy()
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        environment.pop(key, None)
    for key in list(environment):
        if key.startswith("TORCHELASTIC_") or key in {"ACCELERATE_USE_CPU", "ACCELERATE_MIXED_PRECISION"}:
            environment.pop(key)
    environment.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    environment.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.execvpe(command[0], command, environment)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=["1", "2", "3", "4", "stage1", "stage2", "stage3", "stage4"])
    parser.add_argument("--nodes", type=int, choices=[1, 4], default=4)
    parser.add_argument("--dry-run", action="store_true")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--init-checkpoint", help="Previous stage's complete endpoint checkpoint directory")
    initialization.add_argument("--resume-checkpoint", help="Latest complete checkpoint of the same stage")
    parser.add_argument(
        "--output-dir", help="Training output root (default: DVLT_EXPERIMENT_OUTPUT or outputs/experiments)"
    )
    parser.add_argument("--experiment-name", help="Run name; use the same name when resuming")
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        _worker(args.worker)
        return
    if args.stage is None:
        parser.error("stage (1, 2, 3, or 4) is required")
    stage = int(args.stage.removeprefix("stage"))
    os.environ["DVLT_RECIPE_MASTER_PORT"] = str(args.master_port)
    config, plan = prepare_run(
        stage,
        args.nodes,
        init=args.init_checkpoint,
        resume=args.resume_checkpoint,
        output_dir=args.output_dir,
        experiment_name=args.experiment_name,
    )
    dry = args.dry_run or os.environ.get("DRY_RUN") == "1"
    print(json.dumps(plan, indent=2), flush=True)
    print("--- RESOLVED CONFIG ---\n" + OmegaConf.to_yaml(config), flush=True)
    if dry:
        for rank in range(args.nodes):
            print(shlex.join(accelerate_command(plan, rank, "<allocation-rank0>" if args.nodes == 4 else "127.0.0.1")))
        return
    allocation = check_allocation(args.nodes)
    run = Path(plan["output"])
    run.parent.mkdir(parents=True, exist_ok=True)
    # Atomic creation refuses concurrent same-second fresh launches.
    run.mkdir(exist_ok=plan["mode"] == "resume")
    # Record the new run's stage and world size for transition/resume validation.
    # Keep this generated state outside version control.
    if plan["mode"] == "fresh":
        _write_json(run / "training_stage.json", plan)
    if args.nodes == 1:
        _exec_accelerate(accelerate_command(plan))
        return
    if plan["checkpoint"]:
        plan["parent_model_sha256"] = _sha256(Path(plan["checkpoint"]["path"]) / "model.safetensors")
    state = run / "launches" / uuid.uuid4().hex
    state.mkdir(parents=True)
    payload = state / "plan.json"
    _write_json(payload, plan)
    command = [
        "srun",
        "--jobid",
        allocation["job_id"],
        "--overlap",
        "--nodes=4",
        "--ntasks=4",
        "--ntasks-per-node=1",
        "--gpus-per-node=8",
        "--cpu-bind=none",
        f"--cpus-per-task={allocation['cpus_per_node']}",
        "--kill-on-bad-exit=1",
        "--export=ALL",
        sys.executable,
        "-m",
        "dvlt.scripts.train_recipe",
        "--worker",
        str(payload),
    ]
    raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"[training recipe] {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
