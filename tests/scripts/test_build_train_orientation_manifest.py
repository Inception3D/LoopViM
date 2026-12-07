import sqlite3
from types import SimpleNamespace

import pytest
from PIL import Image

from dvlt.data.datasets.parser.dataverse import DataverseTrainDataset
from dvlt.data.source_orientation import (
    LANDSCAPE,
    MIXED,
    PORTRAIT,
    SQUARE,
    SourceOrientationManifestError,
    build_source_orientation_manifest,
    classify_image_sizes_for_sampling,
    load_source_orientation_manifest,
)
from dvlt.data.sources.datasets import DatasetMetadata, DataSource


class _OrientationDataset:
    def __init__(self, records):
        self.records = list(records)
        self.size_requests = []

    def __len__(self):
        return len(self.records)

    def get_sequence_key(self, index):
        return self.records[index][0]

    def get_sequence_image_sizes(self, index):
        self.size_requests.append(index)
        return iter(self.records[index][1])


def _write_v1_manifest(path, rows, *, cache_revision="test-v1"):
    with sqlite3.connect(path) as connection:
        connection.executescript(
            """
            CREATE TABLE manifest_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE sequence_orientation (
                dataset_name TEXT NOT NULL,
                sequence_index INTEGER NOT NULL,
                sequence_key TEXT NOT NULL,
                orientation TEXT NOT NULL,
                first_height INTEGER NOT NULL,
                first_width INTEGER NOT NULL,
                frame_count INTEGER NOT NULL,
                PRIMARY KEY (dataset_name, sequence_index)
            );
            """
        )
        connection.executemany(
            "INSERT INTO manifest_meta(key, value) VALUES (?, ?)",
            [("schema_version", "1"), ("status", "ready"), ("cache_revision", cache_revision)],
        )
        connection.executemany(
            "INSERT INTO sequence_orientation VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )


def test_dataverse_fixed_size_metadata_reads_only_one_rgb_header(tmp_path):
    first_rgb = tmp_path / "first.jpg"
    Image.new("RGB", (640, 480)).save(first_rgb)
    source = SimpleNamespace(
        _train_asset_cache=None,
        _sequence_frames=lambda _index: (
            SimpleNamespace(rgb_path=first_rgb, metadata=None),
            SimpleNamespace(rgb_path=tmp_path / "must-not-be-opened.jpg", metadata=None),
        ),
        get_dataset_metadata=lambda: DatasetMetadata(
            has_ordered_frames=True,
            fps=None,
            has_variable_size_images=False,
            is_metric_scale=None,
            depth_type=None,
            data_origin=DataSource.REAL,
        ),
    )
    dataset = DataverseTrainDataset(dataverse_cfg={})
    dataset._ds = source

    assert list(dataset.get_sequence_image_sizes(0)) == [(480, 640), (480, 640)]


@pytest.mark.parametrize(
    "sizes,raw_orientation,sampling_orientation",
    [
        ([(480, 640), (640, 480), (720, 1280)], MIXED, LANDSCAPE),
        ([(640, 480), (480, 640), (1280, 720)], MIXED, PORTRAIT),
        ([(480, 640), (640, 480)], MIXED, LANDSCAPE),
        ([(640, 480), (480, 640)], MIXED, PORTRAIT),
        ([(512, 512), (640, 480), (480, 640)], MIXED, PORTRAIT),
        ([(512, 512), (256, 256)], SQUARE, LANDSCAPE),
    ],
)
def test_sampling_orientation_uses_non_square_majority_then_first_non_square_tie_break(
    sizes,
    raw_orientation,
    sampling_orientation,
):
    classification = classify_image_sizes_for_sampling(sizes)

    assert classification.raw_orientation == raw_orientation
    assert classification.sampling_orientation == sampling_orientation


def test_build_load_and_resume_source_orientation_manifest(tmp_path):
    path = tmp_path / "orientation.sqlite"
    dataset = _OrientationDataset(
        [
            ("landscape", [(480, 640), (720, 1280)]),
            ("portrait", [(640, 480), (1280, 720)]),
            ("square", [(512, 512)]),
            ("mixed_tie", [(480, 640), (640, 480)]),
            ("mixed_portrait_majority", [(480, 640), (640, 480), (1280, 720)]),
        ]
    )
    datasets = {"dummy": dataset}

    built = build_source_orientation_manifest(
        datasets,
        path,
        cache_revision="test-v1",
        repeat_factors={"dummy": 2.0},
        workers=2,
    )

    assert built.raw_orientations["dummy"] == (LANDSCAPE, PORTRAIT, SQUARE, MIXED, MIXED)
    assert built.sampling_orientations["dummy"] == (LANDSCAPE, PORTRAIT, LANDSCAPE, LANDSCAPE, PORTRAIT)
    assert built.counts["dummy"] == {LANDSCAPE: 1, MIXED: 2, PORTRAIT: 1, SQUARE: 1}
    assert built.sampling_counts["dummy"] == {LANDSCAPE: 3, PORTRAIT: 2}
    assert built.mixed_sampling_counts["dummy"] == {LANDSCAPE: 1, PORTRAIT: 1}

    with sqlite3.connect(path) as connection:
        connection.execute("DELETE FROM sequence_orientation WHERE dataset_name = 'dummy' AND sequence_index = 2")
        connection.execute("UPDATE manifest_meta SET value = 'building' WHERE key = 'status'")
        connection.commit()

    resumed = build_source_orientation_manifest(datasets, path, cache_revision="test-v1", workers=1)
    assert resumed.fingerprint == built.fingerprint
    assert load_source_orientation_manifest(datasets, path, cache_revision="test-v1") == resumed


def test_manifest_rejects_stale_dataset_and_unreadable_dimensions(tmp_path):
    path = tmp_path / "orientation.sqlite"
    original = {"dummy": _OrientationDataset([("one", [(10, 20)])])}
    build_source_orientation_manifest(original, path, cache_revision="test-v1", workers=1)

    changed = {"dummy": _OrientationDataset([("changed", [(10, 20)])])}
    with pytest.raises(SourceOrientationManifestError, match="does not match"):
        load_source_orientation_manifest(changed, path, cache_revision="test-v1")

    unreadable = {"dummy": _OrientationDataset([("empty", [])])}
    with pytest.raises(SourceOrientationManifestError, match="no readable image dimensions"):
        build_source_orientation_manifest(unreadable, tmp_path / "bad.sqlite", workers=1)


def test_loader_rejects_v1_manifest(tmp_path):
    path = tmp_path / "v1.sqlite"
    _write_v1_manifest(path, [], cache_revision="v1")

    datasets = {"dummy": _OrientationDataset([("one", [(10, 20)])])}
    with pytest.raises(SourceOrientationManifestError, match="Unsupported source-orientation manifest schema"):
        load_source_orientation_manifest(datasets, path)
