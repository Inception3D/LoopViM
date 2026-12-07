import torch
import pytest
from safetensors.torch import save_file

from dvlt.evaluation.models import recurrent_config, strict_load


def test_recurrent_adapter_registers_network_parameters_and_normalization_buffers(monkeypatch):
    from dvlt.evaluation.models import load_model

    # Meta construction exercises actual LoopViM ownership without allocating a
    # full checkpoint. DINO reads linspace scalar values while constructing.
    linspace = torch.linspace
    monkeypatch.setattr(torch, "linspace", lambda *a, **kw: linspace(*a, **dict(kw, device="cpu")))
    with torch.device("meta"):
        adapter = load_model(dict(family="loopvim", capacity=64, depth=8), device="meta", load_weights=False)
    assert adapter.network is adapter.model is adapter.method.model
    from dvlt.model.loopvim.model import LoopViM, LoopViMModel

    assert type(adapter.method) is LoopViM
    assert type(adapter.network) is LoopViMModel
    assert sum(parameter.numel() for parameter in adapter.parameters()) == 117081667
    assert not adapter.training and not adapter.network.training
    assert all(not parameter.requires_grad for parameter in adapter.parameters())
    assert all(parameter.device.type == "meta" for parameter in adapter.parameters())
    assert adapter.network._resnet_mean.device.type == "meta"
    assert adapter.network._resnet_std.device.type == "meta"


def test_final_and_baseline_architectures_are_separate():
    final = recurrent_config(dict(family="loopvim", capacity=32, depth=24, decode_chunk_size=8))
    baseline = recurrent_config(dict(family="dvlt", depth=8, decode_chunk_size=8))
    assert final["global_attention_mode"] == "memory_dual_address"
    assert final["memory_capacity"] == 32
    assert final["recurrent_depth"] == 24
    assert baseline["global_attention_mode"] == "full"
    assert "memory_capacity" not in baseline
    assert baseline["inference_steps"] == 8
    assert final["world_points_from_rays"] and baseline["world_points_from_rays"]
    assert final["decode_chunk_size"] == baseline["decode_chunk_size"] == 8


def test_structural_network_dispatch_uses_the_baseline_family(monkeypatch):
    from dvlt.evaluation.models import construct_network
    from dvlt.model.dvlt.model import DVLTModel

    linspace = torch.linspace
    monkeypatch.setattr(torch, "linspace", lambda *a, **kw: linspace(*a, **dict(kw, device="cpu")))
    with torch.device("meta"):
        baseline = construct_network(dict(family="dvlt", depth=8))
    assert type(baseline) is DVLTModel
    assert baseline.global_attention_mode == "full"
    assert baseline.inference_steps == 8


def test_strict_load_shared_aliases_and_manual_replacement(tmp_path):
    class Tied(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Linear(2, 2, bias=False)
            self.b = self.a

    model = Tied()
    weight = tmp_path / "model.safetensors"
    for value in (2.0, 4.0):
        save_file({"a.weight": torch.full((2, 2), value)}, str(weight))
        strict_load(model, dict(family="vggt", checkpoint=str(tmp_path)))
        assert torch.equal(model.b.weight, torch.full((2, 2), value))
    save_file({"a.weight": torch.zeros(3, 3)}, str(weight))
    with pytest.raises(ValueError, match="architecture mismatch"):
        strict_load(model, dict(family="vggt", checkpoint=str(tmp_path)))
    save_file({"unrelated": torch.zeros(2, 2)}, str(weight))
    with pytest.raises(ValueError, match="architecture mismatch"):
        strict_load(model, dict(family="vggt", checkpoint=str(tmp_path)))


def test_missing_checkpoint_never_falls_back(tmp_path):
    with pytest.raises(FileNotFoundError):
        strict_load(torch.nn.Linear(2, 2), dict(family="dvlt", checkpoint=str(tmp_path)))


def test_da3_namespace_is_strict(tmp_path):
    model = torch.nn.Linear(2, 2)
    weight = tmp_path / "model.safetensors"
    save_file({"model.weight": torch.ones(2, 2), "model.bias": torch.zeros(2)}, str(weight))
    strict_load(model, dict(family="da3", checkpoint=str(weight)))
    assert torch.equal(model.weight, torch.ones(2, 2))
    save_file({"weight": torch.ones(2, 2), "bias": torch.zeros(2)}, str(weight))
    with pytest.raises(ValueError, match="namespace"):
        strict_load(model, dict(family="da3", checkpoint=str(weight)))
