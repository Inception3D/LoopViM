"""Small raw fixtures exercise conversion and the release's real dataset readers."""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path
import pickle
import struct
import sys
import tarfile
import zlib

import h5py
import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party" / "cut3r-preparation"))
from cut3r_preparation.prepare import main, validate
from cut3r_preparation.io import sha256
from dvlt.data.sources.datasets import stream3r_cut3r as readers


def image(path, value=96, *, depth=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    shape = (6, 8) if depth else (6, 8, 3)
    Image.fromarray(np.full(shape, value, dtype=np.uint16 if depth else np.uint8)).save(path)


def json_file(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def run(dataset, raw, output, *extra, stage="preprocess"):
    return main(
        [
            "--dataset",
            dataset,
            "--stage",
            stage,
            "--raw-root",
            str(raw),
            "--output-root",
            str(output),
            "--workers",
            "1",
            *map(str, extra),
        ]
    )


def camera_k():
    return np.array([[6, 0, 4], [0, 6, 3], [0, 0, 1]], dtype=np.float32)


@pytest.mark.parametrize("bounded", [False, True])
def test_co3d_preserves_explicit_frame_order_and_depth(tmp_path, bounded):
    raw, out = tmp_path / "raw", tmp_path / "out"
    category = raw / "apple"
    annotations, split = [], []
    for index in (1, 2):
        name = f"frame{index:06d}"
        relative = f"apple/sequence/images/{name}.jpg"
        image(raw / relative)
        image(category / "sequence" / "masks" / f"{name}.png", 255, depth=True)
        depth_path = f"apple/sequence/depths/{name}.jpg.geometric.png"
        path = raw / depth_path
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((6, 8), 2, dtype=np.float16).view(np.uint16)).save(path)
        split.append(["sequence", index, relative])
        annotations.append(
            {
                "sequence_name": "sequence",
                "frame_number": index,
                "viewpoint": {
                    "R": np.eye(3).tolist(),
                    "T": [0, 0, 0],
                    "focal_length": [2, 2],
                    "principal_point": [0, 0],
                },
                "image": {"size": [6, 8]},
                "depth": {"path": depth_path, "scale_adjustment": 1.0},
            }
        )
    json_file(category / "set_lists" / "fewview_train_0.json", {"train": split})
    for name, value in (
        ("frame_annotations.jgz", annotations),
        ("sequence_annotations.jgz", [{"sequence_name": "sequence", "viewpoint_quality_score": 1}]),
    ):
        with gzip.open(category / name, "wt") as handle:
            json.dump(value, handle)
    selection = tmp_path / "selection.json"
    full_selection = {"apple": {"sequence": [2, 1]}}
    if bounded:
        full_selection["apple"]["other_sequence"] = [1, 2]
    json_file(selection, full_selection)
    extra = ("--scene", "apple/sequence") if bounded else ()
    run("co3d", raw, out, "--selection-file", selection, "--img-size", "8", *extra)
    source = readers.Stream3RCo3D(str(out))
    assert source._sequence_frames(0)[0].rgb_path.name == "frame000002.jpg"
    np.testing.assert_array_equal(source._load_depth(source._sequence_frames(0)[0]), 2)
    assert json.loads((out / "selected_seqs_train.json").read_text()) == json.loads(selection.read_text())
    if bounded:
        assert not (out / "apple/other_sequence").exists()
        _check_bounded_selection("co3d", raw, out, selection, "apple/sequence", "apple/other_sequence")


@pytest.mark.parametrize("bounded", [False, True])
def test_wildrgbd_exact_selection_and_mm_scale(tmp_path, bounded):
    raw, out = tmp_path / "raw", tmp_path / "out"
    category, sequence = raw / "apple", raw / "apple" / "scenes" / "seq"
    sequence.mkdir(parents=True)
    for name in ("camera_eval_list.json", "nvs_list.json"):
        json_file(category / name, {"train": ["scenes/seq"], "val": []})
    json_file(sequence / "metadata", {"K": camera_k().T.reshape(-1).tolist(), "w": 8, "h": 6})
    np.savetxt(sequence / "cam_poses.txt", np.column_stack([np.arange(3), np.tile(np.eye(4).reshape(1, -1), (3, 1))]))
    for index in range(3):
        image(sequence / "rgb" / f"{index:05d}.png")
        image(sequence / "depth" / f"{index:05d}.png", 2000, depth=True)
        image(sequence / "masks" / f"{index:05d}.png", 255, depth=True)
    selection = tmp_path / "selection.json"
    full_selection = {"apple": {"scenes/seq": [2, 0]}}
    if bounded:
        full_selection["apple"]["scenes/other_seq"] = [0, 1]
    json_file(selection, full_selection)
    extra = ("--scene", "apple/scenes/seq") if bounded else ()
    run("wildrgbd", raw, out, "--selection-file", selection, "--img-size", "8", *extra)
    source = readers.Stream3RWildRGBD(str(out))
    assert source.num_frames(0) == 2
    assert source._sequence_frames(0)[0].rgb_path.name == "00002.jpg"
    np.testing.assert_array_equal(source._load_depth(source._sequence_frames(0)[0]), 2)
    assert json.loads((out / "selected_seqs_train.json").read_text()) == full_selection
    if bounded:
        assert not (out / "apple/scenes/other_seq").exists()
        _check_bounded_selection("wildrgbd", raw, out, selection, "apple/scenes/seq", "apple/scenes/other_seq")


def _check_bounded_selection(dataset, raw, out, selection, scene, missing):
    receipt = json.loads((out / ".preparation-complete.json").read_text())
    assert receipt["specification"]["coverage"] == "bounded"
    assert receipt["specification"]["scene"] == [scene]
    assert validate(dataset, out, scenes=[scene]) == {"sequences": 1, "frames": 2}
    with pytest.raises(FileNotFoundError):
        validate(dataset, out)
    with pytest.raises(FileNotFoundError):
        validate(dataset, out, scenes=[missing])
    run(dataset, raw, out, "--selection-file", selection, "--img-size", "8", "--scene", scene, "--resume")
    with pytest.raises(ValueError, match="inputs or options changed"):
        run(dataset, raw, out, "--selection-file", selection, "--img-size", "8", "--scene", missing, "--resume")
    changed = json.loads(selection.read_text())
    category, instance = missing.split("/", 1)
    changed[category][instance] = [42]
    json_file(selection, changed)
    with pytest.raises(ValueError, match="inputs or options changed"):
        run(dataset, raw, out, "--selection-file", selection, "--img-size", "8", "--scene", scene, "--resume")


def test_tartanair_without_unused_flow_preserves_camera(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    sequence = raw / "house" / "Easy" / "P000"
    for index in range(2):
        image(sequence / "image_left" / f"{index:06d}_left.png")
        depth = sequence / "depth_left" / f"{index:06d}_left_depth.npy"
        depth.parent.mkdir(parents=True, exist_ok=True)
        np.save(depth, np.full((6, 8), 2, dtype=np.float32))
    np.savetxt(sequence / "pose_left.txt", [[0, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0, 1]])
    run("tartanair", raw, out)
    source = readers.Stream3RTartanAir(str(out))
    frame = source._sequence_frames(0)[1]
    intrinsic, pose = source._load_camera(frame)
    np.testing.assert_array_equal(pose[:3, 3], [1, 0, 0])
    np.testing.assert_array_equal(pose[:3, :3], np.eye(3)[:, [1, 2, 0]])
    assert sha256(frame.rgb_path) == sha256(sequence / "image_left" / "000001_left.png")
    assert intrinsic[0, 0] == 320


def test_sensor_export_and_scannet_preprocessing(tmp_path):
    raw, extracted, out = tmp_path / "raw", tmp_path / "extracted", tmp_path / "out"
    raw.mkdir()
    source = raw / "scene0000_00.sens"
    jpeg = io.BytesIO()
    Image.new("RGB", (8, 6), (40, 70, 90)).save(jpeg, format="JPEG")
    matrix = np.eye(4, dtype="<f4")
    matrix[:3, :3] = camera_k()
    with source.open("wb") as handle:
        handle.write(struct.pack("<IQ", 4, 4) + b"test")
        for value in (matrix, np.eye(4, dtype="<f4"), matrix, np.eye(4, dtype="<f4")):
            handle.write(value.tobytes())
        handle.write(struct.pack("<iiIIIIfQ", 2, 1, 8, 6, 8, 6, 1000.0, 2))
        for _ in range(2):
            depth = zlib.compress(np.full((6, 8), 3000, dtype="<u2").tobytes())
            handle.write(np.eye(4, dtype="<f4").tobytes())
            handle.write(struct.pack("<QQQQ", 0, 0, len(jpeg.getvalue()), len(depth)))
            handle.write(jpeg.getvalue() + depth)
    before = sha256(source)
    run("scannet", raw, extracted, stage="extract")
    assert (extracted / "scans_train/scene0000_00/color/0.jpg").read_bytes() == jpeg.getvalue()
    run("scannet", extracted, out)
    data = readers.Stream3RScanNet(str(out))
    np.testing.assert_array_equal(data._load_depth(data._sequence_frames(0)[0]), np.float32(3000) * np.float32(0.001))
    assert sha256(source) == before


def test_arkitscenes_raw_conversion_and_pair_reindex(tmp_path):
    pytest.importorskip("quaternion")
    from cut3r_preparation.vendor.preprocess_arkitscenes import find_scene_orientation

    raw, pairs, out = tmp_path / "raw", tmp_path / "pairs", tmp_path / "out"
    scene = raw / "Training" / "100"
    scene.mkdir(parents=True)
    (scene / "lowres_wide.traj").write_text("".join(f"{i}.000 0 0 0 0 0 0\n" for i in range(4)))
    names = ["100_2.000.png", "100_1.000.png"]
    for name in names:
        image(scene / "vga_wide" / name)
        image(scene / "lowres_depth" / name, 2000, depth=True)
        path = scene / "vga_wide_intrinsics" / name.replace(".png", ".pincam")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("8 6 6 6 4 3\n")
    json_file(pairs / "Training" / "scene_list.json", ["100"])
    (pairs / "Training" / "100").mkdir()
    sky, _ = find_scene_orientation([np.eye(4)] * 4)
    np.savez(
        pairs / "Training" / "100" / "selected_pairs.npz",
        selection=names,
        pairs=np.asarray([[0, 1, 0.75]], dtype=np.float32),
        sky_direction_scene=[sky],
    )
    run("arkitscenes", raw, out, "--pairs-root", pairs)
    source = readers.Stream3RARKitScenes(str(out))
    assert source._sequence_frames(0)[0].rgb_path.name == "100_1.000.jpg"
    np.testing.assert_array_equal(source._load_depth(source._sequence_frames(0)[0]), 2)
    np.testing.assert_array_equal(source._covisibility_neighbors(0, 0), [[1, 0.75]])


def test_hypersim_tonemap_camera_and_ray_depth(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    scene = raw / "ai_001_001"
    detail = scene / "_detail"
    detail.mkdir(parents=True)
    (detail / "metadata_scene.csv").write_text("parameter_name,value\nmeters_per_asset_unit,2\n")
    (detail / "metadata_cameras.csv").write_text("camera_name\ncam_00\n")
    projection = np.eye(4)
    header = ["scene_name", "settings_output_img_width", "settings_output_img_height"]
    row = ["ai_001_001", "8", "6"]
    for i in range(4):
        for j in range(4):
            header.append(f"M_proj_{i}{j}")
            row.append(str(projection[i, j]))
    (raw / "metadata_camera_parameters.csv").write_text(",".join(header) + "\n" + ",".join(row) + "\n")

    def h5(path, values):
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            handle["dataset"] = values

    h5(detail / "cam_00/camera_keyframe_positions.hdf5", [[1.0, 0, 0]])
    h5(detail / "cam_00/camera_keyframe_orientations.hdf5", np.eye(3)[None])
    h5(scene / "images/scene_cam_00_final_hdf5/frame.0000.color.hdf5", np.ones((6, 8, 3)))
    h5(scene / "images/scene_cam_00_geometry_hdf5/frame.0000.depth_meters.hdf5", np.ones((6, 8)) * 2)
    h5(scene / "images/scene_cam_00_geometry_hdf5/frame.0000.render_entity_id.hdf5", np.ones((6, 8), dtype=int))
    run("hypersim", raw, out)
    source = readers.Stream3RHyperSim(str(out))
    frame = source._sequence_frames(0)[0]
    _, pose = source._load_camera(frame)
    np.testing.assert_array_equal(pose[:3, 3], [2, 0, 0])
    np.testing.assert_array_equal(pose[:3, :3], np.diag([1, -1, -1]))
    depth = source._load_depth(frame)
    assert np.all(depth > 0) and np.all(depth <= 2)


def archive(path, members):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as handle:
        for name, content in members.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(content)
            handle.addfile(entry, io.BytesIO(content))


def test_omniworld_extracts_native_bytes_and_invalid_frame_policy(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    png = io.BytesIO()
    Image.fromarray(np.full((6, 8), 10000, dtype=np.uint16)).save(png, format="PNG")
    rgb = io.BytesIO()
    Image.new("RGB", (8, 6), (10, 20, 30)).save(rgb, format="PNG")
    uid = "game1"
    archive(
        raw / f"videos/OmniWorld-Game/{uid}/{uid}_rgb_000.tar.gz",
        {f"color/{i:06d}.png": rgb.getvalue() for i in range(2)},
    )
    archive(
        raw / f"annotations/OmniWorld-Game/{uid}/{uid}_depth_000.tar.gz",
        {f"depth/{i:06d}.png": png.getvalue() for i in range(2)},
    )
    camera = {
        "focals": [6, 6],
        "input_size": 1,
        "cx": 4,
        "cy": 3,
        "quats": [[1, 0, 0, 0]] * 2,
        "trans": [[0, 0, 0], [1, 0, 0]],
        "invalid_frame": [],
    }
    archive(
        raw / f"annotations/OmniWorld-Game/{uid}/{uid}_others.tar.gz",
        {
            "split_info.json": json.dumps({"split": [[0, 1]]}).encode(),
            "camera/split_0.json": json.dumps(camera).encode(),
        },
    )
    run("omniworld", raw, out, stage="extract")
    assert (out / uid / "color/000000.png").read_bytes() == rgb.getvalue()
    assert (out / uid / "depth/000000.png").read_bytes() == png.getvalue()
    source = readers.Stream3ROmniWorldGame(str(out))
    frame = source._sequence_frames(0)[1]
    _, pose = source._load_camera(frame)
    np.testing.assert_array_equal(pose[:3, 3], [-1, 0, 0])
    np.testing.assert_allclose(
        source._load_depth(frame), readers._decode_omniworld_depth(np.full((6, 8), 10000, dtype=np.float32))
    )


def test_vkitti_archive_native_split_and_centimeter_depth(tmp_path):
    processed = tmp_path / "processed_vkitti"
    for scene in ("Scene01", "Scene02", "Scene06", "Scene18", "Scene20"):
        root = processed / scene / "clone" / "Camera_0"
        image(root / "00000_rgb.jpg")
        image(root / "00000_depth.png", 200, depth=True)
        np.savez(root / "00000_cam.npz", camera_intrinsics=camera_k(), camera_pose=np.eye(4))
    archive_file = tmp_path / "vkitti.tar.gz"
    archive(archive_file, {str(p.relative_to(tmp_path)): p.read_bytes() for p in processed.rglob("*") if p.is_file()})
    out = tmp_path / "out"
    run("vkitti", archive_file, out, stage="extract")
    source = readers.Stream3RVKITTI2(str(out))
    assert source.num_videos() == 4 and source.sequences[0].key.startswith("Scene01/")
    np.testing.assert_array_equal(source._load_depth(source._sequence_frames(0)[0]), 2)


def test_mapfree_streamed_metadata_matches_reader(tmp_path):
    raw, metadata, out = tmp_path / "raw", tmp_path / "metadata", tmp_path / "out"
    dense = raw / "s00000" / "dense0"
    for i in range(3):
        name = f"frame_{i:05d}"
        image(dense / "rgb" / f"{name}.jpg")
        image(dense / "sky_mask" / f"{name}.jpg", 0)
        (dense / "depth").mkdir(exist_ok=True)
        (dense / "cam").mkdir(exist_ok=True)
        np.save(dense / "depth" / f"{name}.npy", np.ones((6, 8), dtype=np.float32) * 2)
        np.savez(dense / "cam" / f"{name}.npz", intrinsic=camera_k(), pose=np.eye(4))
    (metadata / "s00000").mkdir(parents=True)
    pairs = {
        (np.uint32(0), np.uint32(i)): [((np.uint32(0), np.uint32(j)), 0.75) for j in range(3) if j != i]
        for i in range(3)
    }
    with (metadata / "s00000/metadata.pkl").open("wb") as handle:
        pickle.dump(pairs, handle)
    run("mapfree", raw, out, "--metadata-root", metadata, "--min-group-size", "3", stage="metadata")
    import shutil

    shutil.copyfile(out / "cached_metadata_50_col_only.h5", raw / "cached_metadata_50_col_only.h5")
    source = readers.Stream3RMapFree(str(raw))
    np.testing.assert_array_equal(source._covisibility_neighbors(0, 0), [[1, 0.75], [2, 0.75]])
    assert validate("mapfree", raw)["frames"] == 3
    copy = tmp_path / "copy"
    run("mapfree", raw, copy, "--h5-source", out / "cached_metadata_50_col_only.h5", stage="metadata")
    assert sha256(copy / "cached_metadata_50_col_only.h5") == sha256(out / "cached_metadata_50_col_only.h5")
    assert (copy / "cached_metadata_50_col_only.h5").stat().st_ino != (
        out / "cached_metadata_50_col_only.h5"
    ).stat().st_ino


def test_mapfree_conversion_from_colmap_and_released_assets(tmp_path, monkeypatch):
    from cut3r_preparation.vendor import preprocess_mapfree, read_write_model as colmap_io

    raw, models, assets, metadata, out = [tmp_path / name for name in ("raw", "models", "assets", "metadata", "out")]
    sparse = models / "s00000" / "seq0"
    sparse.mkdir(parents=True)
    cameras = {1: colmap_io.Camera(id=1, model="PINHOLE", width=8, height=6, params=np.array([6, 6, 4, 3]))}
    images = {}
    for i in range(2):
        name = f"frame_{i:05d}"
        image(raw / "s00000/seq0" / f"{name}.jpg")
        image(assets / "s00000/dense0/sky_mask" / f"{name}.jpg", 0)
        (assets / "s00000/dense0/depth").mkdir(exist_ok=True)
        np.save(assets / "s00000/dense0/depth" / f"{name}.npy", np.full((6, 8), 2, dtype=np.float32))
        images[i + 1] = colmap_io.Image(
            id=i + 1,
            qvec=np.array([1.0, 0, 0, 0]),
            tvec=np.array([float(i), 0, 0]),
            camera_id=1,
            name=f"seq0/{name}.jpg",
            xys=np.empty((0, 2)),
            point3D_ids=np.empty(0, dtype=int),
        )
    colmap_io.write_model(cameras, images, {}, str(sparse), ext=".bin")
    before = {path: sha256(path) for root in (raw, models, assets) for path in root.rglob("*") if path.is_file()}
    (metadata / "s00000").mkdir(parents=True)
    with (metadata / "s00000/metadata.pkl").open("wb") as handle:
        pickle.dump({(0, 0): [((0, 1), 0.8)], (0, 1): [((0, 0), 0.8)]}, handle)

    def fake_undistorter(argv, check):
        assert check
        target = Path(argv[argv.index("--output_path") + 1])
        (target / "sparse").mkdir(parents=True)
        (target / "images").mkdir()

    monkeypatch.setattr(preprocess_mapfree.subprocess, "run", fake_undistorter)
    run(
        "mapfree",
        raw,
        out,
        "--colmap-root",
        models,
        "--assets-root",
        assets,
        "--metadata-root",
        metadata,
        "--min-group-size",
        "2",
    )
    source = readers.Stream3RMapFree(str(out))
    assert source.num_frames(0) == 2
    _, pose = source._load_camera(source._sequence_frames(0)[1])
    np.testing.assert_array_equal(pose[:3, 3], [-1, 0, 0])
    for path, digest in before.items():
        assert sha256(path) == digest
    assert not (sparse / "cameras.txt").exists()
