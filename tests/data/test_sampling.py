import pytest
from accelerate import PartialState

from dvlt.data.sampler import AdaptiveBatchSampler, DistributedAdaptiveBatchSampler
from dvlt.data.source_orientation import LANDSCAPE, PORTRAIT
from dvlt.util.memory_sampling import (
    build_memory_capacity_train_sampler_spec,
    sample_memory_capacity,
)


@pytest.fixture(autouse=True)
def cpu_state():
    PartialState(cpu=True)


class _SourceOrientationDataset:
    def __init__(self, orientations):
        self.orientations = tuple(orientations)
        self.has_source_orientations = True
        self.source_orientation_manifest_fingerprint = "a" * 64

    def __len__(self):
        return len(self.orientations)

    def source_orientation(self, index):
        return self.orientations[index]


class TestSourceOrientationSampler:

    def test_match_source_batches_are_homogeneous_and_keep_all_resolved_exposure(self):
        orientations = [LANDSCAPE] * 14 + [PORTRAIT] * 5
        dataset = _SourceOrientationDataset(orientations)
        sampler = AdaptiveBatchSampler(
            dataset,
            aspect_ratio_bounds=(0.75, 0.75),
            frames_per_sample_range=(1, 1),
            max_frames_per_gpu=4,
            image_size=504,
            patch_size=14,
            shuffle=True,
            infinite=False,
            target_orientation_mode="match_source",
        )

        seen = []
        for batch in sampler:
            batch_orientations = {dataset.source_orientation(item[0]) for item in batch}
            assert len(batch_orientations) == 1
            source_orientation = next(iter(batch_orientations))
            expected_hw = (504, 378) if source_orientation == PORTRAIT else (378, 504)
            assert {item[2] for item in batch} == {expected_hw}
            seen.extend(item[0] for item in batch)

        assert len(seen) == 19
        assert sum(orientations[index] == PORTRAIT for index in seen) == 5

    def test_match_source_sampler_checkpoint_round_trip(self):
        dataset = _SourceOrientationDataset([LANDSCAPE] * 30 + [PORTRAIT] * 20)
        config = {
            "aspect_ratio_bounds": (0.33, 1.0),
            "frames_per_sample_range": (2, 4),
            "max_frames_per_gpu": 12,
            "image_size": 504,
            "patch_size": 14,
            "infinite": False,
            "target_orientation_mode": "match_source",
        }
        original = AdaptiveBatchSampler(dataset, **config)
        iterator = iter(original)
        for _ in range(3):
            next(iterator)
            original.commit_batch()
        state = original.state_dict()
        expected = [next(iterator) for _ in range(3)]

        restored = AdaptiveBatchSampler(dataset, **config)
        restored.load_state_dict(state)
        actual_iterator = iter(restored)
        actual = [next(actual_iterator) for _ in range(3)]

        assert state["orientation_mode"] == "match_source"
        assert state["orientation_manifest_fingerprint"] == "a" * 64
        assert actual == expected

    def test_match_source_distributed_ranks_share_shape_and_direction(self):
        dataset = _SourceOrientationDataset([LANDSCAPE] * 24 + [PORTRAIT] * 16)
        config = {
            "aspect_ratio_bounds": (0.5, 0.5),
            "frames_per_sample_range": (1, 1),
            "max_frames_per_gpu": 4,
            "image_size": 504,
            "patch_size": 14,
            "infinite": False,
            "target_orientation_mode": "match_source",
            "num_replicas": 2,
        }
        rank0 = DistributedAdaptiveBatchSampler(dataset, rank=0, **config)
        rank1 = DistributedAdaptiveBatchSampler(dataset, rank=1, **config)

        for batch0, batch1 in zip(rank0, rank1, strict=True):
            assert batch0[0][2] == batch1[0][2]
            orientation0 = {dataset.source_orientation(item[0]) for item in batch0}
            orientation1 = {dataset.source_orientation(item[0]) for item in batch1}
            assert orientation0 == orientation1
            assert len(orientation0) == 1


def test_memory_token_budget_and_resume():
    spec = build_memory_capacity_train_sampler_spec(
        memory_capacity=64,
        memory_capacities=[16, 32, 64, 128],
        sampling="indexed_beta",
        beta_a=2.0,
        beta_b=1.0,
    )
    kwargs = dict(
        aspect_ratio_bounds=(1.0, 1.0),
        frames_per_sample_range=(2, 2),
        max_frames_per_gpu=40,
        max_tokens_per_gpu=1024,
        image_size=56,
        patch_size=14,
        tokens_per_image_overhead=32,
        enforce_max_frames_per_gpu=True,
        dynamic_memory_token_accounting=True,
        memory_train_sampler_spec=spec,
    )
    sampler = AdaptiveBatchSampler(list(range(100)), **kwargs)
    iterator = iter(sampler)
    for step in range(3):
        batch = next(iterator)
        capacity = sample_memory_capacity(spec, step)
        assert sampler.last_memory_capacity == capacity
        assert len(batch) * 2 * (16 + 32 + capacity) <= 1024
        sampler.commit_batch()
    state = sampler.state_dict()
    expected = next(iterator)
    restored = AdaptiveBatchSampler(list(range(100)), **kwargs)
    restored.load_state_dict(state)
    assert next(iter(restored)) == expected
