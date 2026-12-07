import json

import numpy as np
import pytest

from dvlt.data.preparation.protocol import (
    list_selections,
    load_selection,
    materialize_selection,
    selection_identity,
    validate_selection_file,
)


@pytest.mark.parametrize("key", list(list_selections()))
def test_frozen_selection_round_trip_and_non_destructive_reuse(tmp_path, key):
    dataset_id, split = key.split("/")
    path = materialize_selection(dataset_id, split, tmp_path)
    stat = path.stat()
    validate_selection_file(dataset_id, split, path)
    assert materialize_selection(dataset_id, split, tmp_path) == path
    assert path.stat().st_mtime_ns == stat.st_mtime_ns
    assert path.stat().st_ino == stat.st_ino
    identity = selection_identity(dataset_id, split)
    value = load_selection(dataset_id, split)
    if identity["kind"] == "scene_list":
        assert np.load(path, allow_pickle=True).tolist() == value
        assert len(value) == identity["count"]
    else:
        assert json.loads(path.read_text()) == value
        assert sum(len(items) for items in value.values()) == identity["count"]


def test_changed_scene_order_is_rejected_without_rewriting(tmp_path):
    path = materialize_selection("eth3d_benchmark", "test", tmp_path)
    values = np.load(path, allow_pickle=True)
    np.save(path, values[::-1])
    previous = path.read_bytes()
    with pytest.raises(ValueError, match="differs"):
        materialize_selection("eth3d_benchmark", "test", tmp_path)
    assert path.read_bytes() == previous


def test_changed_frame_order_is_rejected_without_rewriting(tmp_path):
    path = materialize_selection("wildrgbd_stream3r", "train", tmp_path)
    values = json.loads(path.read_text())
    category = next(iter(values))
    sequence = next(iter(values[category]))
    values[category][sequence].reverse()
    path.write_text(json.dumps(values))
    previous = path.read_bytes()
    with pytest.raises(ValueError, match="differs"):
        materialize_selection("wildrgbd_stream3r", "train", tmp_path)
    assert path.read_bytes() == previous


def test_release_counts_and_benchmark_scene_identity():
    selections = list_selections()
    assert len(selections) == 31
    assert sum(key.endswith("/val") for key in selections) == 13
    assert len(load_selection("eth3d_benchmark", "test")) == 13
    assert len(load_selection("scannetpp_benchmark", "test")) == 30
    assert len(load_selection("tav2_wb_benchmark", "test")) == 5
    assert load_selection("eth3d_benchmark", "test")[:2] == ["courtyard", "delivery_area"]
    assert selection_identity("co3d_stream3r")["frame_count"] == 251745
    assert selection_identity("wildrgbd_stream3r")["frame_count"] == 189400


def test_unknown_split_does_not_synthesize_a_selection():
    with pytest.raises(ValueError, match="No frozen"):
        load_selection("ase_wai", "test")


def test_resource_tampering_rejected(monkeypatch, tmp_path):
    from dvlt.data.preparation import protocol

    resource = tmp_path / "corrupt.txt"
    resource.write_text("other\n")
    original = protocol._resource
    monkeypatch.setattr(protocol, "_resource", lambda name: original(name) if name == "manifest.json" else resource)
    with pytest.raises(ValueError, match="checksum"):
        load_selection("ase_wai", "train")
