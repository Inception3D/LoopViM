import pytest
import torch

from dvlt.model.loopvim.model import LoopViMModel
from dvlt.model.dvlt.model import DVLTModel


@pytest.mark.parametrize("mode", ["full", "memory_dual_address"])
@pytest.mark.parametrize("head", ["linear", "conv"])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_forward_backward_heads_and_recurrence(tiny_model_kwargs, images, mode, head, checkpointing):
    model_class = DVLTModel if mode == "full" else LoopViMModel
    model = model_class(**{**tiny_model_kwargs, "global_attention_mode": mode}, depth_head_type=head)
    if checkpointing:
        model.enable_gradient_checkpointing()
    prediction = model.forward_train(images, step=43, return_features=True)
    assert prediction["depth"].shape == (1, 2, 28, 28, 1)
    assert prediction["rays"].shape == (1, 2, 28, 28, 6)
    assert prediction["pose_enc"].shape == (1, 2, 9)
    assert torch.isfinite(prediction["depth"]).all()
    assert (prediction["depth"] > 0).all()
    loss = prediction["depth"].mean() + prediction["rays"].square().mean() + prediction["pose_enc"].square().mean()
    loss.backward()
    for module in [model.patch_embed_encoder, model.recurrent_blocks, model.depth_decoder, model.ray_decoder]:
        gradients = [p.grad for p in module.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(grad).all() for grad in gradients)
        assert any(torch.count_nonzero(grad) for grad in gradients)
    if mode != "full":
        assert prediction["final_scene_memory"].shape == (1, 10, 32)


def test_checkpointing_preserves_outputs_and_gradients(tiny_model_kwargs, images):
    plain = LoopViMModel(**tiny_model_kwargs, depth_head_type="linear")
    checkpointed = LoopViMModel(**tiny_model_kwargs, depth_head_type="linear")
    checkpointed.load_state_dict(plain.state_dict(), strict=True)
    checkpointed.enable_gradient_checkpointing()
    first = plain.forward_train(images, step=23)
    second = checkpointed.forward_train(images, step=23)
    for key in first:
        torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
    first["depth"].mean().backward()
    second["depth"].mean().backward()
    for (name, one), (_, two) in zip(plain.named_parameters(), checkpointed.named_parameters(), strict=True):
        if one.grad is None:
            assert two.grad is None, name
        else:
            torch.testing.assert_close(one.grad, two.grad, rtol=0, atol=0, msg=name)


def test_sampling_is_step_keyed_and_inference_seed_is_independent(tiny_model_kwargs, images):
    model = LoopViMModel(
        **tiny_model_kwargs,
        train_recurrent_depths=[2, 3, 4],
        train_recurrent_depth_sampling="indexed_beta",
        train_memory_capacities=[1, 2, 4],
        train_memory_capacity_sampling="indexed_beta",
    )
    first = model.forward_train(images, step=29)
    sampled = (model.last_train_recurrent_depth, model.last_train_memory_capacity)
    torch.rand(1000)
    second = model.forward_train(images, step=29)
    assert sampled == (model.last_train_recurrent_depth, model.last_train_memory_capacity)
    assert sampled[0] in (2, 3, 4) and sampled[1] in (1, 2, 4)
    for key in first:
        torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
    assert model._sample_train_memory_init_seed(29, rank=0) != model._sample_train_memory_init_seed(29, rank=1)
    model.eval()
    inference = model.forward_inference(images, return_features=True)
    assert inference["final_scene_memory"].shape[1] == 10
    assert model._effective_memory_init_seed() == 17
    assert model.set_recurrent_depth(3) == 2
    updated = model.forward_inference(images)
    assert not torch.equal(inference["depth"], updated["depth"])


def test_invalid_attention_and_insufficient_patch_budget_are_rejected(tiny_model_kwargs, images):
    with pytest.raises(ValueError, match="Unsupported global_attention_mode"):
        LoopViMModel(**{**tiny_model_kwargs, "global_attention_mode": "unknown"})
    model = LoopViMModel(**{**tiny_model_kwargs, "memory_capacity": 5})
    model.eval()
    with pytest.raises(ValueError, match="without replacement"):
        model.forward_inference(images)


def test_model_families_have_distinct_attention_contracts(tiny_model_kwargs, images):
    with pytest.raises(ValueError, match="Unsupported global_attention_mode"):
        LoopViMModel(**{**tiny_model_kwargs, "global_attention_mode": "full"})
    with pytest.raises(ValueError, match="baseline requires"):
        DVLTModel(**tiny_model_kwargs)
    baseline = DVLTModel(**{**tiny_model_kwargs, "global_attention_mode": "full"}).eval()
    baseline.set_inference_steps(3)
    assert baseline.recurrent_depth == baseline.inference_steps == 3
    assert baseline.num_steps == 3 and baseline.min_steps == 2
    assert "final_scene_memory" not in baseline.forward_inference(images, return_features=True)


@pytest.mark.parametrize("capacity", [None, 0, -1, True, 1.5])
def test_memory_capacity_must_be_explicit_and_positive(tiny_model_kwargs, capacity):
    with pytest.raises(ValueError, match="memory_capacity"):
        LoopViMModel(**{**tiny_model_kwargs, "memory_capacity": capacity})


def test_native_baseline_default_depth_and_explicit_controls(tiny_model_kwargs):
    from dvlt.model.dvlt.model import DVLT

    architecture = {
        k: v
        for k, v in tiny_model_kwargs.items()
        if k
        not in {"train_recurrent_depth_max", "train_recurrent_depth_min", "recurrent_depth", "global_attention_mode"}
    }
    direct = DVLTModel(**architecture)
    assert direct.inference_steps == 16
    wrapper = DVLT(**architecture)
    assert wrapper.model.inference_steps == 12
    configured = DVLT(**architecture, num_steps=16, min_steps=8, inference_steps=None)
    assert configured.model.inference_steps == 16
    native = DVLTModel(**architecture, num_steps=4, min_steps=2, inference_steps=3)
    assert (native.num_steps, native.min_steps, native.inference_steps) == (4, 2, 3)
    canonical = DVLT(**architecture, recurrent_depth=24)
    assert canonical.model.recurrent_depth == 24
