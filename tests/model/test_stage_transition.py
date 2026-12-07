import pytest
import torch

from dvlt.model.loopvim.model import LoopViM


def make_stage3(kwargs):
    return LoopViM(
        **kwargs,
        depth_head_type="conv",
        finetune_mode="depth_decoder",
        pretrained_depth_output_transition="linear_to_conv",
    )


def test_linear_to_conv_preserves_all_shared_tensors_and_freezes_stage3(tiny_model_kwargs, images):
    stage2 = LoopViM(**tiny_model_kwargs, depth_head_type="linear")
    stage3 = make_stage3(tiny_model_kwargs)
    initial = {k: v.detach().clone() for k, v in stage3.model.state_dict().items()}
    converted = stage3._transform_state_dict(stage2.model.state_dict())
    stage3.model.load_state_dict(converted, strict=True)
    new_keys = {k for k in converted if k.startswith(("depth_decoder.upsample_blocks.", "depth_decoder.output_block."))}
    assert len(new_keys) == 64
    for key, tensor in converted.items():
        expected = initial[key] if key in new_keys else stage2.model.state_dict()[key]
        torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
    assert set(stage3._get_param_groups()) == {"depth_decoder"}
    stage3.model.enable_gradient_checkpointing()
    stage3.model.forward_train(images)["depth"].mean().backward()
    for name, parameter in stage3.model.named_parameters():
        assert parameter.requires_grad == name.startswith("depth_decoder.")
        if not parameter.requires_grad:
            assert parameter.grad is None
    assert any(p.grad is not None for p in stage3.model.depth_decoder.parameters())


def test_stage4_restores_training_for_the_complete_model(tiny_model_kwargs, images):
    stage3 = make_stage3(tiny_model_kwargs)
    stage4 = LoopViM(**tiny_model_kwargs, depth_head_type="conv")
    stage4.model.load_state_dict(stage3.model.state_dict(), strict=True)
    assert all(parameter.requires_grad for parameter in stage4.model.parameters())
    assert set(stage4._get_param_groups()) == {
        "patch_embed",
        "recurrent_blocks",
        "camera_token",
        "register_token",
        "ray_decoder",
        "depth_decoder",
        "camera_head",
    }
    predictions = stage4.model.forward_train(images)
    (predictions["depth"].mean() + predictions["rays"].square().mean()).backward()
    assert stage4.model.patch_embed_encoder.proj.weight.grad is not None
    assert stage4.model.recurrent_blocks[0].global_attn.attn.qkv.weight.grad is not None


@pytest.mark.parametrize("missing", ["depth_decoder.head.weight", "depth_decoder.head.bias"])
def test_transition_rejects_partial_linear_head(tiny_model_kwargs, missing):
    source = LoopViM(**tiny_model_kwargs, depth_head_type="linear").model.state_dict()
    del source[missing]
    with pytest.raises(ValueError, match="only part of the linear depth output"):
        make_stage3(tiny_model_kwargs)._transform_state_dict(source)


def test_transition_accepts_complete_conv_and_rejects_partial_or_mixed(tiny_model_kwargs):
    target = make_stage3(tiny_model_kwargs)
    state = target.model.state_dict()
    assert target._transform_state_dict(state).keys() == state.keys()
    conv_keys = [k for k in state if k.startswith(("depth_decoder.upsample_blocks.", "depth_decoder.output_block."))]
    partial = dict(state)
    del partial[conv_keys[0]]
    with pytest.raises(ValueError, match="only part of the convolutional depth output"):
        target._transform_state_dict(partial)
    linear = LoopViM(**tiny_model_kwargs, depth_head_type="linear").model.state_dict()
    mixed = {**linear, **{key: state[key] for key in conv_keys}}
    with pytest.raises(ValueError, match="mixes complete linear and convolutional"):
        target._transform_state_dict(mixed)


def test_transition_is_opt_in_and_other_shape_errors_stay_strict(tiny_model_kwargs):
    source = LoopViM(**tiny_model_kwargs, depth_head_type="linear").model.state_dict()
    target = make_stage3(tiny_model_kwargs)
    source["camera_token"] = source["camera_token"][:, :1]
    with pytest.raises(RuntimeError, match="size mismatch for camera_token"):
        target.model.load_state_dict(target._transform_state_dict(source), strict=True)
    with pytest.raises(AssertionError, match="finetune_mode"):
        LoopViM(**tiny_model_kwargs, depth_head_type="conv", pretrained_depth_output_transition="linear_to_conv")
