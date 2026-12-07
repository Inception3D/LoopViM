from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dvlt.common.constants import DataField, PredictionField
from dvlt.viz.glb import pointcloud_to_glb
from dvlt.viz.offline_render.config import SceneConfig
from dvlt.viz.offline_render.data import RenderSequence
from dvlt.viz.offline_render.scene import build_point_scene
from dvlt.viz.pointcloud import NON_SKY_MASK_FIELD, build_pointcloud_with_frame_ids


@pytest.mark.parametrize(
    ("scores", "sky_only", "percentile", "indices"),
    [
        ([1, 2, 3, np.nan], False, 10, [1, 2]),
        ([-np.inf, 2, 3, np.inf], False, 0, [1, 2]),
        ([np.nan] * 4, False, 10, []),
        ([1, 2, 3, 4], True, 10, []),
    ],
)
def test_preview_and_video_confidence_filter(scores, sky_only, percentile, indices, tmp_path):
    camera = SimpleNamespace(
        camera_to_worlds=torch.eye(4)[None, :3], get_intrinsics_matrices=lambda: torch.eye(3)[None]
    )
    predictions = {
        PredictionField.CAMERAS: [camera],
        PredictionField.DEPTHS: torch.ones(1, 1, 2, 2),
        PredictionField.DEPTHS_CONF: torch.tensor(scores).reshape(1, 1, 2, 2),
    }
    mask = np.full((1, 2, 2), not sky_only)
    batch = {DataField.IMAGES: torch.ones(1, 1, 3, 2, 2), NON_SKY_MASK_FIELD: mask}
    points, colors, frame_ids = build_pointcloud_with_frame_ids(predictions, batch, 0, percentile)
    expected = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]])[indices]
    np.testing.assert_array_equal(points, expected)
    np.testing.assert_array_equal(colors, np.full(expected.shape, 255))
    np.testing.assert_array_equal(frame_ids, np.zeros(len(indices)))
    sequence = RenderSequence.from_predictions(predictions, batch, non_sky_masks=mask)
    config = SceneConfig(downsample=1, confidence_percentile=percentile)
    if indices:
        np.testing.assert_array_equal(build_point_scene(sequence, config).points, expected)
    else:
        with pytest.raises(ValueError, match="no valid points"):
            build_point_scene(sequence, config)
        path = tmp_path / "empty.glb"
        with pytest.raises(ValueError, match="No valid 3D points"):
            pointcloud_to_glb(points, colors, output_path=path)
        assert not path.exists()
