import hashlib
import json

import numpy as np
import pytest
from PIL import Image

from dvlt.data.preparation.protocol import load_selection, materialize_selection
from dvlt.data.preparation.verify import verify_covisibility_graph, verify_dataset


def wai_scene(root, *, name="0", frames=3):
    from mapanything.utils.wai.core import store_data

    scene = root / name
    (scene / "images").mkdir(parents=True)
    (scene / "depth").mkdir()
    (scene / "covisibility/v0").mkdir(parents=True)
    np.save(scene / "covisibility/v0/matrix.npy", np.ones((frames, frames), dtype=np.float32))
    matrix = scene / "covisibility/v0/matrix.npy"
    matrix.with_name(matrix.name + ".frames.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "frame_names": [str(index) for index in range(frames)],
                "matrix_sha256": hashlib.sha256(matrix.read_bytes()).hexdigest(),
            }
        )
    )
    metadata = dict(
        scene_name=name,
        dataset_name="ase",
        camera_model="PINHOLE",
        w=56,
        h=42,
        fl_x=50,
        fl_y=50,
        cx=28,
        cy=21,
        frame_modalities={
            "image": {"format": "image", "file": "image_path"},
            "depth": {"format": "depth", "file": "depth_path"},
        },
        frames=[],
    )
    for index in range(frames):
        Image.new("RGB", (56, 42), (20, 40, 60)).save(scene / f"images/{index}.png")
        store_data(scene / f"depth/{index}.exr", np.full((42, 56), 2, np.float32), "depth")
        metadata["frames"].append(
            dict(
                frame_name=str(index),
                image_path=f"images/{index}.png",
                depth_path=f"depth/{index}.exr",
                transform_matrix=np.eye(4).tolist(),
            )
        )
    (scene / "scene_meta.json").write_text(json.dumps(metadata))
    return scene


def scannet_scene(root):
    scene = root / "scans_train/scene0000_00"
    for name in ("color", "depth", "cam"):
        (scene / name).mkdir(parents=True)
    for index in range(3):
        Image.new("RGB", (56, 42), (10, 20, 30)).save(scene / f"color/{index:05d}.jpg")
        Image.fromarray(np.full((42, 56), 1000, np.uint16)).save(scene / f"depth/{index:05d}.png")
        np.savez(
            scene / f"cam/{index:05d}.npz", intrinsics=np.array([[50, 0, 28], [0, 50, 21], [0, 0, 1]]), pose=np.eye(4)
        )
    return scene


def test_wai_actual_reader_bounded_and_no_scene_substitution(tmp_path):
    scene = wai_scene(tmp_path / "data")
    metadata = tmp_path / "metadata"
    materialize_selection("ase_wai", "train", metadata)
    # A later bad frame must not be silently declared verified by a bounded pass.
    (scene / "depth/2.exr").write_bytes(b"corrupt")
    result = verify_dataset("ase_wai", tmp_path / "data", metadata)
    assert result["ok"], result
    assert result["coverage"] == "bounded" and result["checked_frames"] == 2
    assert not result["full_integrity_verified"] and not result["training_cache_ready"]
    assert result["reader"].endswith("ase.ASEWAI")
    assert not verify_dataset("ase_wai", tmp_path / "data", metadata, max_frames=3)["ok"]
    assert not verify_dataset("ase_wai", tmp_path / "data", metadata, scenes=["1"])["ok"]


@pytest.mark.parametrize("failure", ["missing_depth", "wrong_camera", "bad_matrix", "different_split"])
def test_wai_contract_failures(tmp_path, failure):
    scene = wai_scene(tmp_path / "data")
    metadata = tmp_path / "metadata"
    split = materialize_selection("ase_wai", "train", metadata)
    if failure == "missing_depth":
        (scene / "depth/0.exr").unlink()
    elif failure == "wrong_camera":
        path = scene / "scene_meta.json"
        value = json.loads(path.read_text())
        value["frames"][0]["transform_matrix"][3][3] = 0
        path.write_text(json.dumps(value))
    elif failure == "bad_matrix":
        np.save(scene / "covisibility/v0/matrix.npy", np.ones((4, 4), np.float32))
    else:
        np.save(split, np.array(["0"]))
    result = verify_dataset("ase_wai", tmp_path / "data", metadata)
    assert not result["ok"] and result["errors"]


def test_scannet_real_reader_units_and_missing_selected_frame(tmp_path):
    scene = scannet_scene(tmp_path)
    result = verify_dataset("scannet_stream3r", tmp_path)
    assert result["ok"], result
    assert result["scenes"][0]["frames"][0]["positive_depth_median"] == 1
    assert result["scenes"][0]["frames"][0]["reader_depth_scale"] == 0.001
    (scene / "depth/00000.png").unlink()
    assert not verify_dataset("scannet_stream3r", tmp_path)["ok"]


def test_arkit_requires_covisibility_pairs(tmp_path):
    scene = tmp_path / "Training/scene"
    (scene / "vga_wide").mkdir(parents=True)
    (scene / "lowres_depth").mkdir()
    np.savez(scene / "new_scene_metadata.npz", images=["frame.png"])
    result = verify_dataset("arkitscenes_stream3r", tmp_path)
    assert not result["ok"] and "pairs" in result["errors"][0]


def test_missing_predicted_modalities_are_not_replaced_by_depth(tmp_path):
    name = load_selection("dl3dv_wai", "train")[0]
    wai_scene(tmp_path / "data", name=name)
    metadata = tmp_path / "metadata"
    materialize_selection("dl3dv_wai", "train", metadata)
    result = verify_dataset("dl3dv_wai", tmp_path / "data", metadata)
    assert not result["ok"] and result["errors"]


def test_benchmark_requires_declared_matrix(tmp_path):
    name = load_selection("eth3d_benchmark", "test")[0]
    wai_scene(tmp_path / "data", name=name)
    metadata = tmp_path / "metadata"
    materialize_selection("eth3d_benchmark", "test", metadata)
    result = verify_dataset("eth3d_benchmark", tmp_path / "data", metadata, split="test")
    assert not result["ok"] and "explicit pairwise" in result["errors"][0]


def test_explicit_scene_cannot_bypass_training_split(tmp_path):
    scene = scannet_scene(tmp_path)
    result = verify_dataset("scannet_stream3r", tmp_path, scenes=["scans_test/scene0000_00"])
    assert not result["ok"] and "training split" in result["errors"][0]
    assert scene.is_dir()


def mapfree_scene(root):
    import pickle

    import h5py

    scene = root / "s00000/dense0"
    for name in ("rgb", "depth", "cam", "sky_mask"):
        (scene / name).mkdir(parents=True)
    for index in range(2):
        Image.new("RGB", (56, 42), (10, 20, 30)).save(scene / f"rgb/frame_{index:05d}.jpg")
        Image.new("L", (56, 42), 0).save(scene / f"sky_mask/frame_{index:05d}.jpg")
        np.save(scene / f"depth/frame_{index:05d}.npy", np.full((42, 56), 2, np.float32))
        np.savez(
            scene / f"cam/frame_{index:05d}.npz",
            intrinsic=np.array([[50, 0, 28], [0, 50, 21], [0, 0, 1]]),
            pose=np.eye(4),
        )
    with (scene.parent / "metadata.pkl").open("wb") as stream:
        pickle.dump({(0, 0): [((0, 1), 0.8)], (0, 1): [((0, 0), 0.8)]}, stream)
    with h5py.File(root / "cached_metadata_50_col_only.h5", "w") as handle:
        handle["scenes"] = np.asarray([b"s00000"])
        handle["sceneids"] = [0, 0]
        handle["scope"] = [0, 2]
        handle["images"] = [[0, 0], [0, 1]]
        handle["id_ranges"] = [[0, 2], [0, 2]]
        handle["groups"] = [[0, 0, 1], [0, 1, 0.8], [0, 1, 1], [0, 0, 0.8]]
    return scene


def test_mapfree_hdf5_edges_verified_against_scene_metadata(tmp_path):
    import h5py

    mapfree_scene(tmp_path)
    result = verify_dataset("mapfree_stream3r", tmp_path)
    assert result["ok"], result
    covis = result["scenes"][0]["covisibility"]
    assert covis["active_format"] == "hdf5"
    assert all(row["hdf5_edges_match_pickle"] for row in covis["anchors"])
    with h5py.File(tmp_path / "cached_metadata_50_col_only.h5", "r+") as handle:
        handle["groups"][1, 2] = 0.2
    result = verify_dataset("mapfree_stream3r", tmp_path)
    assert not result["ok"] and "disagrees" in result["errors"][0]


def test_mapfree_missing_graph_is_not_silently_accepted(tmp_path):
    scene = mapfree_scene(tmp_path)
    (tmp_path / "cached_metadata_50_col_only.h5").unlink()
    (scene.parent / "metadata.pkl").unlink()
    result = verify_dataset("mapfree_stream3r", tmp_path)
    assert not result["ok"] and "both missing" in result["errors"][0]


def test_graph_validates_header_and_actual_neighbors(tmp_path):
    from dvlt.scripts.preprocess.tav2_wb_covisibility_graph_cache import build_cache

    root = tmp_path / "data"
    wai_scene(root)
    output = tmp_path / "graph.h5"
    build_cache(
        root=root,
        output=output,
        scene_names=["0"],
        threshold=0.25,
        covisibility_version="v0",
        block_rows=2,
        store_scores=False,
        score_dtype=np.dtype("float32"),
        overwrite=False,
        compression=None,
        progress=False,
    )
    assert verify_covisibility_graph(output, root, scenes=["0"])["ok"]
    with pytest.raises(ValueError, match="threshold"):
        verify_covisibility_graph(output, root, scenes=["0"], threshold=0.5)
    matrix = np.ones((3, 3), np.float32)
    matrix[0, 1] = matrix[1, 0] = 0
    np.save(root / "0/covisibility/v0/matrix.npy", matrix)
    with pytest.raises(ValueError, match="neighbors"):
        verify_covisibility_graph(output, root, scenes=["0"])


def test_invalid_request_and_missing_root(tmp_path):
    with pytest.raises(ValueError, match="bounds"):
        verify_dataset("ase_wai", tmp_path, max_frames=0)
    with pytest.raises(ValueError, match="Unknown"):
        verify_dataset("unknown", tmp_path)
    assert not verify_dataset("eth3d_benchmark", tmp_path, split="train")["ok"]
    assert not verify_dataset("ase_wai", tmp_path / "missing")["ok"]
