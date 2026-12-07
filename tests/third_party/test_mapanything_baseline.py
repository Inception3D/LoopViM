from types import SimpleNamespace

import pytest
import torch
from torch import nn

from dvlt.common.constants import DataField
from dvlt.model.mapanything.model import MapAnythingWrapper
from mapanything.models.mapanything import MapAnything


class RecordingEncoder(nn.Module):
    def __init__(self, return_registers):
        super().__init__()
        self.return_registers = return_registers
        self.received = None

    def forward(self, batch):
        self.received = batch
        # Encode a view's mean RGB values, making order and batch errors visible.
        features = batch.image.mean(dim=(-2, -1), keepdim=True)
        registers = features.flatten(2).expand(-1, -1, 2) if self.return_registers else None
        return SimpleNamespace(features=features, registers=registers)


@pytest.mark.parametrize("use_registers", [False, True])
@pytest.mark.parametrize("encoder_registers", [False, True])
def test_encode_multiple_views_preserves_view_and_batch_order(use_registers, encoder_registers):
    encoder = RecordingEncoder(encoder_registers)
    model = SimpleNamespace(encoder=encoder, use_register_tokens_from_encoder=use_registers)
    views = []
    for view_index in range(3):
        image = torch.stack([torch.full((3, 4, 4), float(10 * view_index + batch)) for batch in range(2)])
        views.append({"img": image, "data_norm_type": ["dinov2"] * 2})
    features, registers = MapAnything._encode_n_views(model, views)
    assert encoder.received.image.shape == (6, 3, 4, 4)
    assert encoder.received.data_norm_type == "dinov2"
    assert len(features) == 3
    for index, feature in enumerate(features):
        torch.testing.assert_close(feature[:, 0, 0, 0], torch.tensor([10.0 * index, 10.0 * index + 1]))
    if use_registers and encoder_registers:
        assert len(registers) == 3
        for feature, register in zip(features, registers, strict=True):
            torch.testing.assert_close(register[:, :, 0], feature[:, :, 0, 0])
    else:
        assert registers is None


def test_wrapper_preserves_calibration_and_normalizes_rgb():
    wrapper = MapAnythingWrapper()
    images = torch.zeros(2, 3, 3, 4, 6)
    images[:, 1] = 0.5
    images[:, 2] = 1.0
    intrinsics = torch.eye(3).expand(2, 3, 3, 3).clone()
    intrinsics[:, 1, 0, 0] = 2.0
    views = wrapper._batch_to_views({DataField.IMAGES: images, DataField.INTRINSICS: intrinsics})
    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])
    assert len(views) == 3
    for index, view in enumerate(views):
        assert view["img"].shape == (2, 3, 4, 6)
        assert view["true_shape"] == [(4, 6), (4, 6)]
        assert view["data_norm_type"] == ["dinov2", "dinov2"]
        torch.testing.assert_close(view["img"][0, :, 0, 0], (0.5 * index - mean) / std)
        torch.testing.assert_close(view["intrinsics"], intrinsics[:, index])


def test_package_exports_the_bundled_baseline():
    assert MapAnything.__module__ == "mapanything.models.mapanything.model"
    assert callable(MapAnything.infer)
