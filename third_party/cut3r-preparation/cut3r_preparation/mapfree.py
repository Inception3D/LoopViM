"""Compact MapFree metadata adapted from R3's CUT3R-format loader.

See the distributed R3-NOTICE.txt. The neighbor-group threshold is explicit:
the historical cache filename does not specify this preprocessing parameter.
"""

from __future__ import annotations

import builtins
import pickle
from pathlib import Path
import shutil

import h5py
import numpy as np

NAME = "cached_metadata_50_col_only.h5"
FIELDS = ("scenes", "sceneids", "scope", "video_flags", "groups", "id_ranges", "images")


class _MetadataUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ("numpy", "numpy.core.multiarray", "numpy._core.multiarray") and name in (
            "scalar",
            "dtype",
            "_reconstruct",
            "ndarray",
        ):
            return super().find_class(module, name)
        if module == "builtins" and name in ("set", "frozenset"):
            return getattr(builtins, name)
        raise pickle.UnpicklingError(f"Unsupported metadata object: {module}.{name}")


def validate_h5(path):
    with h5py.File(path, "r") as data:
        if any(name not in data for name in FIELDS):
            raise ValueError("Incomplete MapFree H5 schema")
        anchors = len(data["sceneids"])
        scenes = len(data["scenes"])
        if anchors < 1 or scenes < 1 or data["groups"].shape[1:] != (3,) or data["images"].shape[1:] != (2,):
            raise ValueError("Empty or malformed MapFree H5")
        if data["id_ranges"].shape != (anchors, 2) or any(
            len(data[name]) != anchors for name in ("scope", "video_flags")
        ):
            raise ValueError("MapFree H5 anchor arrays disagree")
        previous = -1
        for start in range(0, anchors, 65536):
            scope = np.asarray(data["scope"][start : start + 65536])
            ids = np.asarray(data["sceneids"][start : start + 65536])
            ranges = np.asarray(data["id_ranges"][start : start + 65536])
            if scope.dtype.kind not in "iu" or ids.dtype.kind not in "iu" or ranges.dtype.kind not in "iu":
                raise ValueError("MapFree index arrays must use integer dtypes")
            if scope[0] <= previous or np.any(np.diff(scope) <= 0) or scope[-1] >= len(data["groups"]):
                raise ValueError("MapFree H5 scope is invalid")
            if start == 0 and scope[0] != 0:
                raise ValueError("MapFree H5 first scope must start at zero")
            if (
                np.any(ids < 0)
                or np.any(ids >= scenes)
                or np.any(ranges[:, 0] < 0)
                or np.any(ranges[:, 1] > len(data["images"]))
                or np.any(ranges[:, 0] >= ranges[:, 1])
            ):
                raise ValueError("MapFree H5 index is out of range")
            previous = int(scope[-1])
        for start in range(0, len(data["groups"]), 1 << 20):
            groups = np.asarray(data["groups"][start : start + (1 << 20)])
            if not np.isfinite(groups).all() or (groups < 0).any() or np.any(groups[:, :2] != np.floor(groups[:, :2])):
                raise ValueError("Invalid MapFree covisibility entries")
    return {"scenes": scenes, "anchors": anchors}


def copy_h5(source, output):
    result = validate_h5(source)
    shutil.copyfile(source, Path(output) / NAME)
    return result


def build_h5(processed_root, metadata_root, output, *, min_group_size, selected_scenes=None):
    if min_group_size is None or min_group_size < 2:
        raise ValueError("An explicit --min-group-size >= 2 is required; it is not inferred from the filename")
    root, metadata_root, output = Path(processed_root), Path(metadata_root), Path(output)
    scenes = sorted(p.name for p in root.iterdir() if p.is_dir() and any(p.glob("dense*")))
    if selected_scenes:
        missing = set(selected_scenes) - set(scenes)
        if missing:
            raise ValueError(f"Unknown MapFree scenes: {sorted(missing)}")
        scenes = [name for name in scenes if name in selected_scenes]
    images, scopes, ids, ranges, offset = [], [], [], [], 0
    with h5py.File(output / NAME, "w") as data:
        groups = data.create_dataset(
            "groups", shape=(0, 3), maxshape=(None, 3), dtype="f8", chunks=(32768, 3), compression="lzf"
        )
        for scene_index, scene in enumerate(scenes):
            id_ranges = {}
            valid_keys = set()
            for dense in sorted((root / scene).glob("dense*")):
                dense_id = int(dense.name[5:])
                frame_ids = [int(path.stem.removeprefix("frame_")) for path in sorted((dense / "rgb").glob("*.jpg"))]
                if not frame_ids:
                    raise ValueError(f"Empty MapFree RGB directory: {dense}")
                id_ranges[dense_id] = (offset, offset + len(frame_ids))
                images.extend((dense_id, frame) for frame in frame_ids)
                valid_keys.update((dense_id, frame) for frame in frame_ids)
                offset += len(frame_ids)
            with (metadata_root / scene / "metadata.pkl").open("rb") as handle:
                metadata = _MetadataUnpickler(handle).load()
            if not isinstance(metadata, dict):
                raise ValueError("MapFree metadata must be an anchor-to-neighbors dictionary")
            for reference, neighbors in metadata.items():
                reference = tuple(map(int, reference))
                if reference not in valid_keys:
                    raise ValueError(f"MapFree metadata anchor has no RGB: {scene}/{reference}")
                if len(neighbors) + 1 < min_group_size:
                    continue
                group = np.asarray([(*reference, 1.0)] + [(*key, score) for key, score in neighbors], dtype=np.float64)
                if any(tuple(map(int, row[:2])) not in valid_keys for row in group):
                    raise ValueError(f"MapFree neighbor has no RGB: {scene}")
                start = len(groups)
                groups.resize(start + len(group), axis=0)
                groups[start:] = group
                scopes.append(start)
                ids.append(scene_index)
                ranges.append(id_ranges[reference[0]])
        data.create_dataset("scenes", data=np.asarray(scenes, dtype=object), dtype=h5py.string_dtype())
        for name, value in (
            ("sceneids", np.asarray(ids, dtype=np.int64)),
            ("scope", np.asarray(scopes, dtype=np.int64)),
            ("id_ranges", np.asarray(ranges, dtype=np.int64).reshape(-1, 2)),
            ("images", np.asarray(images, dtype=np.int64).reshape(-1, 2)),
            ("video_flags", np.zeros(len(ids), dtype=bool)),
        ):
            data.create_dataset(name, data=value, compression="lzf")
        data.attrs["min_group_size"] = min_group_size
        data.attrs["schema"] = "cut3r-mapfree-groups-v1"
    return validate_h5(output / NAME)
