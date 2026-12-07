"""Portable WAI preprocessing: geometry, bad frames, commands and restart guards."""

import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party/map-anything"))
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

from wai_processing.metadata import (
    align_covisibility,
    alignment_indices,
    materialize_split,
)
from wai_processing.prepare import STAGES, main, parser, stage_command
from wai_processing.public_ase import build_compat_scene
from wai_processing.utils.mapper import DistanceToDepthConverter
from wai_processing.utils.state import SceneProcessLock, set_processing_state
from wai_processing.utils.wrapper import convert_scenes_wrapper


@pytest.mark.parametrize(
    "dataset,stage",
    [(d, stage) for stage, datasets in STAGES.items() for d in sorted(datasets)],
)
def test_stage_dry_run_is_explicit_and_nonmutating(tmp_path, capsys, dataset, stage):
    args = [
        "--dataset",
        dataset,
        "--stage",
        stage,
        "--raw-root",
        str(tmp_path / "raw"),
        "--output-root",
        str(tmp_path / "output"),
        "--dry-run",
        "--scene",
        "10",
        "--mvsanywhere-root",
        str(tmp_path / "mvsa"),
        "--mvsanywhere-checkpoint",
        str(tmp_path / "model.ckpt"),
    ]
    main(args)
    record = json.loads(capsys.readouterr().out)
    assert record["dataset"] == dataset
    assert record["argv"][1] == "-m"
    assert not list(tmp_path.iterdir())


def test_invalid_pipeline_and_nested_roots(tmp_path):
    args = parser().parse_args(["--dataset", "ase", "--stage", "moge", "--output-root", str(tmp_path)])
    with pytest.raises(ValueError, match="not part"):
        stage_command(args)
    args.stage = "convert"
    args.raw_root = tmp_path
    with pytest.raises(ValueError, match="non-nested"):
        stage_command(args)


def test_overwrite_removes_finished_filter_only(tmp_path):
    args = parser().parse_args(
        [
            "--dataset",
            "scannetppv2",
            "--stage",
            "render",
            "--output-root",
            str(tmp_path),
            "--overwrite",
        ]
    )
    command = stage_command(args)
    filters = json.loads(next(x.split("=", 1)[1] for x in command if x.startswith("scene_filters=")))
    assert {"process_state": ["undistortion", "finished"]} in filters
    assert not any("process_state_not" in x for x in filters)


def test_ase_compat_links_and_rejects_missing_depth(tmp_path):
    raw, compat = tmp_path / "raw", tmp_path / "compat"
    scene = raw / "4"
    (scene / "rgb").mkdir(parents=True)
    (scene / "depth").mkdir()
    (scene / "trajectory.csv").write_text("header\n")
    Image.new("RGB", (2, 2)).save(scene / "rgb/vignette00001.jpg")
    with pytest.raises(ValueError, match="incomplete"):
        build_compat_scene(raw, compat, "4")
    Image.fromarray(np.ones((2, 2), dtype=np.uint16)).save(scene / "depth/depth00001.png")
    target = build_compat_scene(raw, compat, "4")
    assert (target / "render/images/2/rgb00001.jpg").resolve() == scene / "rgb/vignette00001.jpg"
    assert build_compat_scene(raw, compat, "4") == target
    assert json.loads((target / "scene_config.json").read_text()) == {}


def test_ase_range_to_z_depth_preserves_center_ray():
    converter = DistanceToDepthConverter(3, 3, 2, 2, 1, 1, "PINHOLE")
    depth = converter.distance_to_depth(np.full((3, 3), 2.0))
    assert depth[1, 1] == 2.0
    np.testing.assert_allclose(depth[0, 0], 2 / np.sqrt(1.5))


def test_covisibility_frame_alignment_and_source_immutability(tmp_path):
    from mapanything.utils.wai.core import load_data

    source = tmp_path / "source.npy"
    matrix = np.arange(16, dtype=np.float32).reshape(4, 4)
    np.save(source, matrix)
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / "scene_meta.json").write_text(json.dumps({"frames": [{"frame_name": x} for x in ["d", "b"]]}))
    target = align_covisibility(source, ["a", "b", "c", "d"], scene)
    np.testing.assert_array_equal(load_data(target, "mmap"), matrix[np.ix_([3, 1], [3, 1])])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == checksum
    assert len(list(target.parent.glob("*.npy"))) == 1
    with pytest.raises(FileExistsError):
        align_covisibility(source, ["a", "b", "c", "d"], scene)
    for before, after in [(["a", "a"], ["a"]), (["a"], ["b"]), (["a"], ["a", "a"])]:
        with pytest.raises(ValueError):
            alignment_indices(before, after)


def test_fixed_split_never_repartitions_or_silently_filters(tmp_path):
    for name in ["4", "1"]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "scene_meta.json").write_text("{}")
    destination = tmp_path / "meta/train.npy"
    materialize_split(["4", "1"], tmp_path, destination)
    assert np.load(destination, allow_pickle=True).tolist() == ["4", "1"]
    materialize_split(["4", "1"], tmp_path, destination)
    with pytest.raises(FileExistsError):
        materialize_split(["1", "4"], tmp_path, destination)
    with pytest.raises(FileNotFoundError):
        materialize_split(["4", "missing"], tmp_path, tmp_path / "new.npy")


def test_conversion_resume_requires_complete_scene(tmp_path):
    cfg = OmegaConf.create({"root": str(tmp_path), "overwrite": False})

    def converter(config, name):
        (Path(config.root) / name / "scene_meta.json").write_text("{}")

    convert_scenes_wrapper(converter, cfg, lambda _: ["scene"])
    convert_scenes_wrapper(lambda *_: pytest.fail("finished scene rerun"), cfg, lambda _: ["scene"])
    (tmp_path / "scene/scene_meta.json").unlink()
    with pytest.raises(FileExistsError):
        convert_scenes_wrapper(converter, cfg, lambda _: ["scene"])
    cfg.overwrite = True
    convert_scenes_wrapper(converter, cfg, lambda _: ["scene"])


def test_failure_propagates_and_lock_blocks_concurrent_writer(tmp_path):
    cfg = OmegaConf.create({"root": str(tmp_path), "overwrite": False})

    def fails(*_):
        raise RuntimeError("bad source")

    with pytest.raises(RuntimeError, match="conversions failed"):
        convert_scenes_wrapper(fails, cfg, lambda _: ["scene"])
    assert json.loads((tmp_path / "scene/_process_log.json").read_text())["conversion"]["state"] == "failed"
    with SceneProcessLock(tmp_path / "lock"):
        with pytest.raises(TimeoutError):
            with SceneProcessLock(tmp_path / "lock", timeout=0):
                pass
    set_processing_state(tmp_path / "scene", "other", "finished")
    assert "conversion" in json.loads((tmp_path / "scene/_process_log.json").read_text())


def test_dl3dv_images4_intrinsics_and_anisotropic_rejection(tmp_path):
    from wai_processing.scripts.conversion.dl3dv import convert_scene

    raw = tmp_path / "raw/1K/abc"
    (raw / "images_4").mkdir(parents=True)
    (raw / "colmap").mkdir()
    Image.new("RGB", (8, 4)).save(raw / "images_4/frame.png")
    original = {
        "w": 32,
        "h": 16,
        "fl_x": 20.0,
        "fl_y": 24.0,
        "cx": 16.0,
        "cy": 8.0,
        "camera_model": "OPENCV",
        "frames": [{"file_path": "images/frame.png", "transform_matrix": np.eye(4).tolist()}],
        "applied_transform": np.eye(4)[:3].tolist(),
    }
    (raw / "transforms.json").write_text(json.dumps(original))
    output = tmp_path / "out/1K_abc"
    output.mkdir(parents=True)
    cfg = OmegaConf.create({"root": str(output.parent), "original_root": str(tmp_path / "raw")})
    convert_scene(cfg, "1K_abc")
    meta = json.loads((output / "scene_meta_distorted.json").read_text())
    assert (meta["w"], meta["h"], meta["fl_x"], meta["fl_y"]) == (8, 4, 5.0, 6.0)
    Image.new("RGB", (8, 8)).save(raw / "images_4/frame.png")
    with pytest.raises(ValueError, match="uniform scaling"):
        convert_scene(cfg, "1K_abc")


def test_tav2_drops_empty_rgb_and_records_original_frame_order(tmp_path):
    from wai_processing.scripts.conversion.tav2_wb import process_tav2_wb_scene

    raw = tmp_path / "raw/town"
    for directory in ["images", "depth", "poses", "camera_params"]:
        (raw / directory).mkdir(parents=True)
    for name in ["0001", "0002"]:
        Image.new("RGB", (4, 4)).save(raw / "images" / f"{name}.png")
        (raw / "depth" / f"{name}.exr").write_bytes(b"depth")
        np.save(raw / "camera_params" / f"{name}.npy", np.eye(3))
        np.save(raw / "poses" / f"{name}.npy", np.eye(4))
    (raw / "images/0002.png").write_bytes(b"")
    output = tmp_path / "out/town"
    output.mkdir(parents=True)
    cfg = OmegaConf.create(
        {
            "root": str(output.parent),
            "original_root": str(raw.parent),
            "dataset_name": "tav2_wb",
            "version": "0.1",
        }
    )
    process_tav2_wb_scene(cfg, "town")
    meta = json.loads((output / "scene_meta.json").read_text())
    assert [x["frame_name"] for x in meta["frames"]] == ["0001"]
    assert json.loads((output / "source_frame_names.json").read_text()) == [
        "0001",
        "0002",
    ]
    assert not (output / "images/0002.png").exists()


def test_blendedmvs_download_is_lowres_only():
    from wai_processing.download_scripts.download_bmvs import get_all_urls_to_download

    urls = get_all_urls_to_download()
    assert len(urls) == 16
    assert all("v1.0.0" in url for url in urls)


def test_paralleldomain_paths_relative_and_camera_values_unchanged(tmp_path):
    from wai_processing.scripts.conversion.paralleldomain4d import (
        process_paralleldomain4d_scene,
    )

    raw = tmp_path / "raw/scene_000000"
    for folder in ["rgb/camera0", "depth/camera0", "calibration"]:
        (raw / folder).mkdir(parents=True)
    Image.new("RGB", (3, 2)).save(raw / "rgb/camera0/frame.png")
    np.savez(
        raw / "depth/camera0/frame.npz",
        data=np.asarray([[1, 2, 500], [3, 4, 501]], dtype=np.float32),
    )
    (raw / "calibration/camera.json").write_text(
        json.dumps(
            {
                "names": ["camera0"],
                "intrinsics": [{"fx": 10.0, "fy": 12.0, "cx": 1.0, "cy": 1.0}],
            }
        )
    )
    entry = {
        "data": [
            {
                "datum": {
                    "image": {
                        "filename": "rgb/camera0/frame.png",
                        "annotations": {"6": "depth/camera0/frame.npz"},
                        "pose": {
                            "translation": {"x": 1.0, "y": 2.0, "z": 3.0},
                            "rotation": {"qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0},
                        },
                    }
                }
            }
        ]
    }
    (raw / "scene_data.json").write_text(json.dumps(entry))
    output = tmp_path / "out/scene_000000"
    output.mkdir(parents=True)
    cfg = OmegaConf.create(
        {
            "root": str(output.parent),
            "original_root": str(raw.parent),
            "dataset_name": "paralleldomain4d",
            "version": "0.1",
        }
    )
    process_paralleldomain4d_scene(cfg, "scene_000000")
    frame = json.loads((output / "scene_meta.json").read_text())["frames"][0]
    assert frame["image"] == "images/frame_camera0.png"
    assert frame["depth"] == "depth/frame_camera0.exr"
    assert (frame["fl_x"], frame["fl_y"]) == (10.0, 12.0)
    from mapanything.utils.wai.core import load_data

    depth = load_data(output / frame["depth"], "depth").numpy()
    np.testing.assert_array_equal(depth, [[1, 2, 0], [3, 4, 0]])


def test_archive_escape_rejected_and_volume_assembly_preserves_sources(tmp_path):
    import zipfile
    from wai_processing.utils.download import extract_single_zip_archive
    from wai_processing.utils.files import link_preserving_source

    source = tmp_path / "original"
    source.mkdir()
    (source / "data.bin").write_bytes(b"source")
    target = tmp_path / "assembled/data"
    link_preserving_source(source, target)
    link_preserving_source(source, target)
    assert (source / "data.bin").read_bytes() == (target / "data.bin").read_bytes()
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("../escaped", b"bad")
    with pytest.raises(ValueError, match="escapes"):
        extract_single_zip_archive(archive, tmp_path / "extract")
    assert not (tmp_path / "escaped").exists()


def test_stage_detects_zero_exit_with_failed_scene(tmp_path, monkeypatch):
    scene = tmp_path / "out/scene"
    scene.mkdir(parents=True)
    (scene / "_process_log.json").write_text(json.dumps({"covisibility": {"state": "failed"}}))
    (scene / "scene_meta.json").write_text("{}")
    monkeypatch.setattr("wai_processing.prepare.subprocess.run", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="incomplete covisibility"):
        main(
            [
                "--dataset",
                "ase",
                "--stage",
                "covisibility",
                "--output-root",
                str(scene.parent),
                "--scene",
                "scene",
                "--overwrite",
            ]
        )


def test_tav2_default_revision_is_immutable():
    from wai_processing.download_scripts.download_tav2_wb_hf import setup_parser

    args = setup_parser().parse_args(["--root_dir", "/data/raw/tav2"])
    assert args.revision == "f04225615e3a642baf27ddb5c1dc51f7b3719301"


def test_tav2_hdf5_raw_reader_and_path_guard(tmp_path):
    import h5py
    from wai_processing.utils.distributed_h5 import DistributedH5Reader

    values = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    with h5py.File(tmp_path / "data.h5", "w") as stream:
        stream.create_dataset("depth0", data=values)
    (tmp_path / "index.json").write_text(json.dumps({"0": ["data.h5", 0], "1": ["data.h5", 1]}))
    reader = DistributedH5Reader(str(tmp_path))
    np.testing.assert_array_equal(reader.read(1)["depth0"].numpy(), values[1])
    reader.index_to_file_map[2] = ["../data.h5", 0]
    with pytest.raises(ValueError, match="escapes"):
        reader.read(2)
    (tmp_path / "second.json").write_text(json.dumps({"0": ["data.h5", 1]}))
    with pytest.raises(ValueError, match="Conflicting"):
        DistributedH5Reader(str(tmp_path))


def test_split_archive_reader_and_required_sail_modalities(tmp_path):
    from wai_processing.download_scripts.download_sailvos3d import (
        ConcatenatedFiles,
        LINKS,
    )

    paths = [tmp_path / str(index) for index in range(3)]
    for path, content in zip(paths, [b"abc", b"defg", b"h"]):
        path.write_bytes(content)
    with ConcatenatedFiles(paths) as stream:
        assert stream.read(5) == b"abcde"
        assert stream.read(5) == b"fgh"
        assert stream.read(5) == b""
    assert all(any(word in name for word in ("_images.", "_depth.", "_camera.", "_rage_matrices.")) for name in LINKS)


def test_dense_receipt_binds_matrix_to_order(tmp_path):
    from wai_processing.metadata import write_covisibility_identity

    matrix = tmp_path / "matrix.npy"
    np.save(matrix, np.eye(2, dtype=np.float32))
    write_covisibility_identity(matrix, ["b", "a"])
    receipt = json.loads(matrix.with_name(matrix.name + ".frames.json").read_text())
    assert receipt == {
        "schema_version": 1,
        "frame_names": ["b", "a"],
        "matrix_sha256": hashlib.sha256(matrix.read_bytes()).hexdigest(),
    }
    with pytest.raises(ValueError):
        write_covisibility_identity(matrix, ["a"])


def test_selection_file_is_ordered_and_not_expanded_into_argv(tmp_path, monkeypatch):
    from wai_processing.cli import argconf_parse, read_selection

    selection = tmp_path / "selection.txt"
    selection.write_text("b\na\n")
    assert read_selection(selection) == ["b", "a"]
    args = parser().parse_args(
        [
            "--dataset",
            "dl3dv",
            "--stage",
            "convert",
            "--raw-root",
            str(tmp_path / "raw"),
            "--output-root",
            str(tmp_path / "output"),
            "--selection-file",
            str(selection),
        ]
    )
    command = stage_command(args)
    assert not any(x.startswith("scene_filters=") and '"b"' in x for x in command)
    monkeypatch.setattr(sys, "argv", command[2:])
    cfg = argconf_parse()
    assert list(cfg.scene_filters[-1]) == ["b", "a"]
    selection.write_text("a\na\n")
    with pytest.raises(ValueError, match="unique"):
        read_selection(selection)


def test_selection_missing_scene_rejected_before_gpu_stage(tmp_path, monkeypatch):
    selection = tmp_path / "selection.txt"
    selection.write_text("missing\n")
    monkeypatch.setattr(
        "wai_processing.prepare.subprocess.run",
        lambda *args, **kw: pytest.fail("must not launch"),
    )
    with pytest.raises(FileNotFoundError, match="Selected scenes"):
        main(
            [
                "--dataset",
                "spring",
                "--stage",
                "moge",
                "--output-root",
                str(tmp_path),
                "--selection-file",
                str(selection),
            ]
        )


def test_dataset_specific_covisibility_configs(tmp_path):
    expected = {
        "ase": "covisibility_gt_depth_224x224.yaml",
        "blendedmvs": "covisibility_gt_depth_mvs.yaml",
        "mpsd": "covisibility_gt_depth_mvs_126x224.yaml",
        "dl3dv": "covisibility_pred_depth_mvsa.yaml",
        "tav2_wb": "covisibility_gt_depth.yaml",
    }
    for dataset, config in expected.items():
        args = parser().parse_args(
            [
                "--dataset",
                dataset,
                "--stage",
                "covisibility",
                "--output-root",
                str(tmp_path),
            ]
        )
        assert Path(stage_command(args)[3]).name == config


def test_download_rejects_unreceipted_complete_or_partial_files(tmp_path):
    from wai_processing.utils.download import download

    (tmp_path / "archive.zip").write_bytes(b"incomplete")
    with pytest.raises(FileExistsError, match="identity"):
        download(tmp_path, "archive.zip", "https://example.invalid/archive.zip")
    (tmp_path / "second.zip.part").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="different URL"):
        download(tmp_path, "second.zip", "https://example.invalid/second.zip")


def test_download_network_failure_propagates_from_worker(tmp_path, monkeypatch):
    from wai_processing.utils.download import parallel_download

    def fail(*args, **kwargs):
        raise OSError("network interrupted")

    monkeypatch.setattr("urllib.request.urlopen", fail)
    with pytest.raises(OSError, match="network interrupted"):
        parallel_download(tmp_path, {"data.zip": "https://example.invalid/data.zip"}, n_workers=2)
    assert not (tmp_path / "data.zip").exists()


def test_extraction_receipt_reuse_and_conflict(tmp_path):
    import zipfile
    from wai_processing.utils.download import extract_single_zip_archive

    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("scene/data.bin", b"complete")
    output = tmp_path / "out"
    assert extract_single_zip_archive(archive, output)
    assert extract_single_zip_archive(archive, output)
    (output / "scene/data.bin").write_bytes(b"partial")
    with pytest.raises(ValueError, match="changed"):
        extract_single_zip_archive(archive, output)
    assert (output / "scene/data.bin").read_bytes() == b"partial"


def test_split_tar_stream_reuses_and_rejects_conflicts(tmp_path):
    import io
    import tarfile
    from wai_processing.download_scripts.download_sailvos3d import ConcatenatedFiles
    from wai_processing.utils.download import extract_split_tar

    memory = io.BytesIO()
    with tarfile.open(fileobj=memory, mode="w") as archive:
        entry = tarfile.TarInfo("nested.zip")
        entry.size = 5
        archive.addfile(entry, io.BytesIO(b"bytes"))
    content = memory.getvalue()
    parts = [tmp_path / "one", tmp_path / "two"]
    parts[0].write_bytes(content[:17])
    parts[1].write_bytes(content[17:])
    output = tmp_path / "out"
    for _ in range(2):
        with ConcatenatedFiles(parts) as stream:
            extract_split_tar(parts, stream, output)
    assert (output / "nested.zip").read_bytes() == b"bytes"
    (output / "nested.zip").write_bytes(b"partial")
    with ConcatenatedFiles(parts) as stream, pytest.raises(ValueError, match="changed"):
        extract_split_tar(parts, stream, output)


def test_blended_combination_rejects_unreceipted_output(tmp_path):
    from wai_processing.download_scripts.download_bmvs import combine_split_zip

    for filename in ("part.z01", "part.zip", "combined.zip"):
        (tmp_path / filename).write_bytes(b"partial")
    with pytest.raises(FileExistsError, match="receipt"):
        combine_split_zip(
            tmp_path,
            {"prefix": "part", "num_files": 1, "combined_name": "combined.zip"},
        )


def test_incomplete_heavy_stage_rejected_before_model_loading(tmp_path, monkeypatch):
    scene = tmp_path / "scene"
    (scene / "moge/v0").mkdir(parents=True)
    (scene / "scene_meta.json").write_text("{}")
    monkeypatch.setattr("wai_processing.prepare.subprocess.run", lambda *args, **kw: pytest.fail("must not launch"))
    with pytest.raises(FileExistsError, match="Incomplete moge"):
        main(["--dataset", "spring", "--stage", "moge", "--output-root", str(tmp_path), "--scene", "scene"])


def test_compute_covisibility_cpu_binds_actual_loaded_order(tmp_path):
    from mapanything.utils.wai.core import store_data
    from wai_processing.scripts.covisibility import compute_covisibility

    scene = tmp_path / "scene"
    scene.mkdir()
    frames = []
    for name in ["b", "a"]:
        store_data(scene / f"depth/{name}.exr", np.ones((3, 3), dtype=np.float32), "depth")
        frames.append({"frame_name": name, "depth": f"depth/{name}.exr", "transform_matrix": np.eye(4).tolist()})
    meta = {
        "scene_name": "scene",
        "w": 3,
        "h": 3,
        "fl_x": 2,
        "fl_y": 2,
        "cx": 1,
        "cy": 1,
        "camera_model": "PINHOLE",
        "frames": frames,
        "scene_modalities": {},
        "frame_modalities": {"depth": {"frame_key": "depth", "format": "depth"}},
    }
    store_data(scene / "scene_meta.json", meta, "scene_meta")
    cfg = OmegaConf.create(
        {
            "root": str(tmp_path),
            "out_path": "covisibility/v0",
            "frame_modalities": ["depth"],
            "device": "cpu",
            "batch_size": 1,
            "num_workers": 0,
            "target_size": None,
            "depth_assoc_error_thres": 0.1,
            "depth_assoc_error_temp": 0.1,
            "depth_assoc_rel_error_thres": 0.005,
            "denominator_mode": "full",
            "perform_frustum_check": False,
            "empty_cache_every": 0,
        }
    )
    compute_covisibility(cfg, "scene")
    matrix = next((scene / "covisibility/v0").glob("*.npy"))
    receipt = json.loads(Path(str(matrix) + ".frames.json").read_text())
    assert receipt["frame_names"] == ["b", "a"]
    assert receipt["matrix_sha256"] == hashlib.sha256(matrix.read_bytes()).hexdigest()
    assert np.isfinite(np.load(matrix)).all()
    with pytest.raises(FileExistsError, match="explicit overwrite"):
        compute_covisibility(cfg, "scene")
    compute_covisibility(cfg, "scene", overwrite=True)


def test_tav2_pair_receipts_reject_partial_and_changed_output(tmp_path):
    import pandas as pd
    from wai_processing.download_scripts.download_tav2_wb_hf import process_pair

    class Pair:
        split = "train"
        cross_env_terms = []
        pair_metadata = pd.DataFrame([{"img1_env": "town", "img2_env": "town"}])

        def __getitem__(self, index):
            return [
                {
                    "label": "town",
                    "instance": f"{index:08}_{view}",
                    "img": np.zeros((2, 2, 3), dtype=np.uint8),
                    "depthmap": np.ones((2, 2), dtype=np.float32),
                    "camera_intrinsics": np.eye(3),
                    "camera_pose": np.eye(4),
                }
                for view in range(2)
            ]

    dataset = Pair()
    process_pair(dataset, 0, tmp_path)
    process_pair(dataset, 0, tmp_path)
    path = tmp_path / "town/images/00000000_0.png"
    path.write_bytes(b"partial")
    with pytest.raises(ValueError, match="changed"):
        process_pair(dataset, 0, tmp_path)
    receipt = tmp_path / ".preparation/tav2/train/00000000.json"
    receipt.unlink()
    with pytest.raises(FileExistsError, match="unreceipted"):
        process_pair(dataset, 0, tmp_path)


def test_ase_portrait_rotation_preserves_world_points_with_stubbed_sdk(tmp_path, monkeypatch):
    """Exercise converter math; distortion is identity and does not test Project Aria SDK."""
    import importlib.util
    import types

    calibration = types.ModuleType("projectaria_tools.core.calibration")
    calibration.DeviceCalibration = object
    calibration.device_calibration_from_json_string = lambda *_: None
    pinhole = types.SimpleNamespace(
        get_focal_lengths=lambda: np.array([2.0, 3.0]),
        get_principal_point=lambda: np.array([0.5, 1.0]),
        get_image_size=lambda: np.array([3, 3]),
    )
    calibration.get_linear_camera_calibration = lambda **kwargs: pinhole
    calibration.distort_by_calibration = lambda array, *args: array.copy()
    core = types.ModuleType("projectaria_tools.core")
    core.calibration = calibration
    image = types.ModuleType("projectaria_tools.core.image")
    image.InterpolationMethod = types.SimpleNamespace(BILINEAR=1, NEAREST_NEIGHBOR=0)
    for name, module in {
        "projectaria_tools": types.ModuleType("projectaria_tools"),
        "projectaria_tools.core": core,
        "projectaria_tools.core.calibration": calibration,
        "projectaria_tools.core.image": image,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    source = Path(__file__).resolve().parents[2] / "third_party/map-anything/wai_processing/scripts/conversion/ase.py"
    spec = importlib.util.spec_from_file_location("ase_math_fixture", source)
    ase = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ase)
    ase.RGB_IMAGE_SIZE = 3
    sensor = types.SimpleNamespace(
        get_transform_device_camera=lambda: types.SimpleNamespace(to_matrix=lambda: np.eye(4)),
        get_focal_lengths=lambda: np.array([2.0, 3.0]),
    )
    sensors = types.SimpleNamespace(get_camera_calib=lambda _: sensor)
    render = tmp_path / "render/2"
    render.mkdir(parents=True)
    Image.fromarray(np.arange(27, dtype=np.uint8).reshape(3, 3, 3)).save(render / "rgb00001.png")
    Image.fromarray(np.array([[1000, 2000, 3000], [4000, 5000, 6000], [7000, 8000, 9000]], dtype=np.uint16)).save(
        render / "depth00001.png"
    )
    world = np.eye(4)
    world[:3, 3] = [2.0, 3.0, 4.0]
    trajectory = {"Ts_world_from_device": [world]}
    saved = {}
    ase.store_data = lambda path, value, *args, **kwargs: saved.__setitem__(str(path), np.asarray(value))
    normal = ase.process_sensor(trajectory, sensors, "camera-rgb", render.parent, False, tmp_path / "normal")[0]
    portrait = ase.process_sensor(trajectory, sensors, "camera-rgb", render.parent, True, tmp_path / "portrait")[0]
    depth = saved[str(tmp_path / "normal/depth/rgb_00001.exr")]
    rotated = saved[str(tmp_path / "portrait/depth/rgb_00001.exr")]
    np.testing.assert_array_equal(rotated, np.rot90(depth, axes=(1, 0)))
    np.testing.assert_array_equal(
        saved[str(tmp_path / "portrait/images/rgb_00001.jpg")],
        np.rot90(saved[str(tmp_path / "normal/images/rgb_00001.jpg")], axes=(1, 0)),
    )
    assert (portrait["fl_x"], portrait["fl_y"], portrait["cx"], portrait["cy"]) == (3.0, 2.0, 1.0, 0.5)
    expected = world.copy()
    expected[:3, :3] = ase.rot90
    np.testing.assert_array_equal(portrait["transform_matrix"], expected)
    for y, x in [(0, 0), (1, 2), (2, 1)]:
        old = np.array([(x - normal["cx"]) / normal["fl_x"], (y - normal["cy"]) / normal["fl_y"], 1.0]) * depth[y, x]
        nx, ny = 2 - y, x
        new = (
            np.array([(nx - portrait["cx"]) / portrait["fl_x"], (ny - portrait["cy"]) / portrait["fl_y"], 1.0])
            * rotated[ny, nx]
        )
        np.testing.assert_allclose(
            world[:3, :3] @ old + world[:3, 3], expected[:3, :3] @ new + expected[:3, 3], atol=1e-12
        )
