import json
from pathlib import Path

import pytest

from dvlt.evaluation.catalog import ACCURACY_VIEWS, accuracy_batch_size, build_catalog
from dvlt.evaluation.manifest import (
    deserialize_config,
    digest,
    fingerprint,
    save_json,
    serialize_config,
    validate_manifest,
)
from dvlt.evaluation.profiling import resource_failure, summarize
from dvlt.scripts.evaluate import execution_plan


def test_catalog_and_complete_plan(tmp_path):
    paths = [
        "hf/nvidia/dvlt",
        "hf/facebook/VGGT-1B",
        "hf/depth-anything/DA3-GIANT-1.1",
        "hf/depth-anything/DA3-LARGE-1.1",
        "hf/yyfz233/Pi3",
        "hf/yyfz233/Pi3X",
        "hf/facebook/map-anything",
    ]
    for path in paths + ["final"]:
        directory = tmp_path / path
        directory.mkdir(parents=True)
        (directory / "model.safetensors").write_bytes(b"test weight")
    omega = tmp_path / "local/vggt-omega/VGGT-Omega-1B-512/vggt_omega_1b_512.pt"
    omega.parent.mkdir(parents=True)
    omega.write_bytes(b"test weight")
    models = build_catalog(tmp_path / "final", tmp_path)
    assert len({model["id"] for model in models}) == 25
    loop = [model for model in models if model["family"] == "loopvim"]
    assert len(loop) == 16
    assert {(m["capacity"], m["depth"]) for m in loop} == {(c, r) for c in (16, 32, 64, 128) for r in (8, 16, 24, 32)}
    assert {m["checkpoint"] for m in loop} == {str(tmp_path / "final/model.safetensors")}
    mapa = next(m for m in models if m["family"] == "mapanything")
    assert mapa["inference_kwargs"] == {"memory_efficient_inference": True, "minibatch_size": 1}
    dvlt = next(m for m in models if m["family"] == "dvlt")
    assert dvlt["checkpoint"] != loop[0]["checkpoint"]
    assert [accuracy_batch_size(dvlt, v) for v in ACCURACY_VIEWS] == [10, 10, 10, 5, 4, 2, 1, 1]
    plan = execution_plan(
        dict(
            run_id="fixture",
            manifest_sha256="sha",
            models=models,
            datasets=["ETH3DWAI", "ScanNetPPWAI", "TartanAirV2WBWAI"],
            accuracy_views=ACCURACY_VIEWS,
            profile_views=[*ACCURACY_VIEWS, 1000],
        )
    )
    assert len(plan["accuracy"]) == 600
    assert len(plan["smoke"]) == 38
    assert len(plan["flops"]) == 225


def make_manifest(tmp_path):
    samples = tmp_path / "samples.json"
    samples.write_text("{}")
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"current replaceable weights")
    source = tmp_path / "implementation.py"
    source.write_text("x = 1\n")
    stat = weights.stat()
    manifest = dict(
        paths={"samples": "samples.json"},
        sampling_sha256=digest(samples),
        weights={str(weights): dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=digest(weights))},
        source_hashes={str(source): digest(source)},
    )
    manifest["manifest_sha256"] = fingerprint(manifest)
    path = tmp_path / "manifest.json"
    save_json(path, manifest)
    return path


@pytest.mark.parametrize("changed", ["model.safetensors", "samples.json", "implementation.py"])
def test_midrun_identity_changes_are_rejected(tmp_path, changed):
    path = make_manifest(tmp_path)
    validate_manifest(path)
    (tmp_path / changed).write_text("different contents")
    with pytest.raises(ValueError):
        validate_manifest(path)


def test_manifest_tampering_is_rejected(tmp_path):
    path = make_manifest(tmp_path)
    manifest = json.loads(path.read_text())
    manifest["seed"] = 42
    save_json(path, manifest)
    with pytest.raises(ValueError, match="manifest changed"):
        validate_manifest(path)


def test_formal_statistics_and_failure_classification():
    row = summarize([1, 2, 3, 4, 5], [2**30] * 5, [2**31] * 5)
    assert row["runtime_s"] == 3
    assert row["runtime_std_s"] == pytest.approx(2**0.5)
    assert row["peak_allocated_gib"] == 1
    with pytest.raises(ValueError):
        summarize([float("nan")], [1], [2])
    assert resource_failure(RuntimeError("CUDA out of memory")) == "oom"
    assert resource_failure(RuntimeError("Expected canUse32BitIndexMath(input)")) == "indexing_limit"
    assert resource_failure(IndexError("index out of range")) == "error"
    assert resource_failure(RuntimeError("CPU out of memory")) == "error"


def test_attention_flops_closed_form():
    import torch
    from dvlt.evaluation.flops import CounterMode

    counter = CounterMode()
    q = torch.empty(2, 3, 5, 7, device="meta")
    k = torch.empty(2, 3, 11, 7, device="meta")
    v = torch.empty(2, 3, 11, 13, device="meta")
    with counter:
        result = counter.sdpa(q, k, v)
    assert result.shape == (2, 3, 5, 13)
    assert counter.get_total_flops() == 2 * 2 * 3 * 5 * 11 * (7 + 13)


def test_configuration_infinite_bounds_and_exclusive_record(tmp_path):
    config = {"bounds": [-float("inf"), float("inf")], "value": 3}
    encoded = serialize_config(config)
    assert deserialize_config(json.loads(json.dumps(encoded, allow_nan=False))) == config
    with pytest.raises(ValueError):
        serialize_config(float("nan"))
    path = tmp_path / "result.json"
    save_json(path, {"measurement": 1}, exclusive=True)
    with pytest.raises(FileExistsError):
        save_json(path, {"measurement": 2}, exclusive=True)
    assert json.loads(path.read_text()) == {"measurement": 1}
    assert list(tmp_path.glob("*.tmp")) == []
