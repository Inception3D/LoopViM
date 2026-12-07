import pytest
import torch
from accelerate import PartialState
from torch import nn

from dvlt.model.recurrent import RecurrentModel


class TinyPatchEncoder(nn.Module):
    """Small differentiable patch encoder for tests of the recurrent model."""

    def __init__(self, embed_dim, patch_size):
        super().__init__()
        self.proj = nn.Conv2d(3, embed_dim, patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim, elementwise_affine=False)

    def forward(self, images, is_training=False):
        patches = self.proj(images).flatten(2).transpose(1, 2)
        return {"x_norm_patchtokens": self.norm(patches)}


@pytest.fixture
def tiny_model_kwargs(monkeypatch):
    PartialState(cpu=True)

    def build_patch_embed(model, patch_embed, img_size, patch_size, num_register_tokens, load_weights):
        model.patch_embed_encoder = TinyPatchEncoder(model.embed_dim, patch_size)

    monkeypatch.setattr(RecurrentModel, "_build_patch_embed", build_patch_embed)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    yield dict(
        img_size=28,
        patch_size=14,
        embed_dim=32,
        train_recurrent_depth_max=3,
        train_recurrent_depth_min=2,
        num_heads=4,
        mlp_ratio=2,
        num_register_tokens=2,
        load_patch_embed_weights=False,
        decoder_depth=1,
        decoder_embed_dim=32,
        decoder_num_heads=4,
        drop_path=0.0,
        recurrent_depth=2,
        memory_init_seed=17,
        memory_capacity=2,
        memory_init_train_seed_mode="step_rank",
        global_attention_mode="memory_dual_address",
    )
    torch.set_num_threads(previous_threads)


@pytest.fixture
def images():
    return torch.linspace(0, 1, 2 * 3 * 28 * 28).reshape(1, 2, 3, 28, 28)
