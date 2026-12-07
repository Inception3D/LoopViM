import numpy as np
import pytest
import torch

from dvlt.evaluation.accuracy import aggregate_samples, batch_metrics, validate_predictions
from dvlt.evaluation.metrics import METRICS, evaluate_ate, m_rel_ae, thresh_inliers


def geometry_fixture():
    """Two translated three-view scenes with nonplanar, positive depths."""
    yy, xx = torch.meshgrid(torch.linspace(-0.3, 0.3, 4), torch.linspace(-0.4, 0.4, 5), indexing="ij")
    rays = torch.stack((xx, yy, torch.ones_like(xx)), -1)
    rays = torch.nn.functional.normalize(rays, dim=-1)[None].repeat(2, 1, 1, 1)
    batch, predictions = [], []
    for view in range(3):
        depth = 2 + xx.square() + yy.square() + 0.1 * view
        local = rays * depth[None, ..., None]
        pose = torch.eye(4)[None].repeat(2, 1, 1)
        pose[:, 0, 3] = view * 0.5
        points = local + pose[:, None, None, :3, 3]
        quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(2, 1)
        batch.append(
            dict(
                img=torch.zeros(2, 3, 4, 5),
                camera_pose=pose,
                pts3d=points,
                pts3d_cam=local,
                valid_mask=torch.ones(2, 4, 5, dtype=torch.bool),
                ray_directions_cam=rays,
                camera_pose_quats=quat,
                camera_pose_trans=pose[:, :3, 3],
                is_metric_scale=torch.ones(2, dtype=torch.bool),
            )
        )
        predictions.append(
            dict(
                pts3d=points.clone(),
                pts3d_cam=local.clone(),
                ray_directions=rays.clone(),
                cam_quats=quat.clone(),
                cam_trans=pose[:, :3, 3].clone(),
                depth_along_ray=depth[None, ..., None].repeat(2, 1, 1, 1),
            )
        )
    return batch, predictions


def test_perfect_geometry_metrics_and_view_means():
    batch, predictions = geometry_fixture()
    records = batch_metrics(batch, predictions)
    assert len(records) == 2
    for record in records:
        assert set(record) == set(METRICS)
        assert record["pointmaps_abs_rel"] == pytest.approx(0, abs=1e-6)
        assert record["z_depth_abs_rel"] == pytest.approx(0, abs=1e-6)
        assert record["pose_ate_rmse"] == pytest.approx(0, abs=1e-6)
        assert record["pointmaps_inlier_thres_103"] == 1
        assert record["z_depth_inlier_thres_103"] == 1
        assert record["pose_auc_5"] == 100


def test_point_metric_uses_vector_norm_not_coordinatewise_relative_error():
    gt = np.array([[[3.0, 4.0, 0.0]]])
    pred = np.array([[[3.0, 5.0, 0.0]]])
    assert m_rel_ae(gt, pred) == pytest.approx(0.2)
    assert thresh_inliers(gt, gt, thresh=1.03) == 1
    assert thresh_inliers(gt, pred, thresh=1.03) == 0


def test_ate_reports_mean_aligned_translation_distance():
    centers = torch.cat((torch.eye(3, dtype=torch.float64), -torch.eye(3, dtype=torch.float64)))
    predicted = centers.clone()
    predicted[:, 0] *= 3
    rotation = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    predicted = predicted @ rotation.T + torch.tensor([3.0, -2.0, 5.0], dtype=torch.float64)
    gt = torch.eye(4, dtype=torch.float64).repeat(6, 1, 1)
    est = gt.clone()
    gt[:, :3, 3], est[:, :3, 3] = centers, predicted
    # Rigid alignment removes the global transform: two centers have error 2,
    # and the other four have zero error. Their mean and RMSE differ.
    actual = evaluate_ate(list(gt), list(est))
    assert actual == pytest.approx(4 / 6, abs=1e-12)
    assert actual != pytest.approx(np.sqrt(8 / 6))


def test_perturbed_geometry_reference_metrics():
    batch, predictions = geometry_fixture()
    for index, prediction in enumerate(predictions):
        prediction["pts3d"] *= 1.02 + index * 0.01
        prediction["pts3d_cam"] *= 1.03
        prediction["cam_trans"] += torch.tensor([[0.0, 0.01 * index, 0.0], [0.0, -0.02 * index, 0.0]])
    actual = batch_metrics(batch, predictions)
    for index, record in enumerate(actual):
        assert record["pointmaps_abs_rel"] == pytest.approx(0.006652825977653265, abs=1e-7)
        assert record["z_depth_abs_rel"] == pytest.approx(0.0005517418030649424, abs=1e-7)
        assert record["pose_ate_rmse"] == pytest.approx([0.004248334789858391, 0.004164441487564751][index])
        assert record["pose_auc_5"] == [80.0, 60.0][index]
        assert record["pointmaps_inlier_thres_103"] == record["z_depth_inlier_thres_103"] == 1


def test_aggregation_preserves_all_samples_and_rejects_nan():
    samples = [
        dict(scene=scene, metrics={name: value for name in METRICS})
        for scene, value in [("a", 1.0), ("a", 3.0), ("b", 8.0)]
    ]
    means, scenes = aggregate_samples(samples)
    assert means[METRICS[0]] == 4
    assert scenes["a"][METRICS[0]] == 2
    samples[0]["metrics"][METRICS[0]] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        aggregate_samples(samples)


def test_nonfinite_predictions_or_missing_depth_fail():
    batch, predictions = geometry_fixture()
    predictions[0]["pts3d"][0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite prediction"):
        validate_predictions(predictions, 3)
    batch, predictions = geometry_fixture()
    batch[1]["valid_mask"].zero_()
    with pytest.raises(ValueError, match="no valid depth"):
        batch_metrics(batch, predictions)
