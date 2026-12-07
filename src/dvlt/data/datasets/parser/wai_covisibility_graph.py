# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sparse WAI covisibility graph caches.

The cache stores the adjacency relation used by MapAnything WAI's connected
random-walk sampler, without storing the full NxN pairwise covisibility matrix.
Sampling semantics stay in the dataloader; the graph only answers neighbor
queries for a source frame.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import h5py
import numpy as np


FORMAT_VERSION = 1
DATASET_NAME = "tav2_wb_wai"
DEFAULT_COVISIBILITY_VERSION = "v0"
DEFAULT_COVISIBILITY_THRESHOLD = 0.25
EDGE_SEMANTICS = "((C[i,j]+C[j,i])/2)/(C[i,i]+1e-8) > threshold"
NORMALIZATION = "source_self_covisibility"


@dataclass(frozen=True)
class SceneGraphArrays:
    indptr: np.ndarray
    indices: np.ndarray
    scores: np.ndarray | None = None

    @property
    def num_frames(self) -> int:
        return int(len(self.indptr) - 1)

    @property
    def num_edges(self) -> int:
        return int(len(self.indices))


def build_scene_graph_arrays(
    pairwise_covisibility: np.ndarray,
    *,
    threshold: float = DEFAULT_COVISIBILITY_THRESHOLD,
    block_rows: int = 256,
    store_scores: bool = False,
    score_dtype: np.dtype = np.float16,
) -> SceneGraphArrays:
    """Build directed source-normalized WAI adjacency arrays.

    For each source row ``i``, an outgoing edge ``i -> j`` is stored when it
    matches MapAnything WAI's default bidirectional covisibility semantics:

    ``((C[i, j] + C[j, i]) / 2) / (C[i, i] + 1e-8) > threshold``.
    """

    covis = np.asarray(pairwise_covisibility)
    if covis.ndim != 2 or covis.shape[0] != covis.shape[1]:
        raise ValueError(f"Expected a square pairwise covisibility matrix, got shape {covis.shape}")
    if block_rows <= 0:
        raise ValueError(f"block_rows must be positive, got {block_rows}")

    num_frames = int(covis.shape[0])
    diag = np.asarray(np.diag(covis), dtype=np.float32)

    indptr = np.zeros(num_frames + 1, dtype=np.int64)
    all_indices: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    edge_count = 0

    for row_start in range(0, num_frames, block_rows):
        row_end = min(row_start + block_rows, num_frames)
        rows = np.asarray(covis[row_start:row_end, :], dtype=np.float32)
        cols = np.asarray(covis[:, row_start:row_end].T, dtype=np.float32)
        scores = ((rows + cols) * 0.5) / (diag[row_start:row_end, None] + 1e-8)
        local_count = row_end - row_start
        scores[np.arange(local_count), np.arange(row_start, row_end)] = 0.0

        for local_idx, source_idx in enumerate(range(row_start, row_end)):
            neighbor_idxs = np.flatnonzero(scores[local_idx] > threshold).astype(np.int32, copy=False)
            all_indices.append(neighbor_idxs)
            if store_scores:
                all_scores.append(scores[local_idx, neighbor_idxs].astype(score_dtype, copy=False))
            edge_count += int(len(neighbor_idxs))
            indptr[source_idx + 1] = edge_count

    indices = np.concatenate(all_indices).astype(np.int32, copy=False) if all_indices else np.empty(0, dtype=np.int32)
    score_array = None
    if store_scores:
        score_array = (
            np.concatenate(all_scores).astype(score_dtype, copy=False) if all_scores else np.empty(0, dtype=score_dtype)
        )
    return SceneGraphArrays(indptr=indptr, indices=indices, scores=score_array)


def _scene_group_name(scene_name: str) -> str:
    if "/" in scene_name:
        raise ValueError(f"HDF5 scene names must not contain '/', got {scene_name!r}")
    return scene_name


def write_graph_cache(
    cache_path: str | Path,
    scenes: Mapping[str, SceneGraphArrays] | Iterable[tuple[str, SceneGraphArrays]],
    *,
    threshold: float = DEFAULT_COVISIBILITY_THRESHOLD,
    covisibility_version: str = DEFAULT_COVISIBILITY_VERSION,
    overwrite: bool = False,
    compression: str | None = "lzf",
) -> None:
    """Write a complete graph cache file."""

    path = Path(cache_path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Cache already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    try:
        with h5py.File(tmp_path, "w") as h5f:
            h5f.attrs["format_version"] = FORMAT_VERSION
            h5f.attrs["dataset"] = DATASET_NAME
            h5f.attrs["covisibility_version"] = covisibility_version
            h5f.attrs["covisibility_thres"] = float(threshold)
            h5f.attrs["use_bidirectional_covis"] = True
            h5f.attrs["normalization"] = NORMALIZATION
            h5f.attrs["edge_semantics"] = EDGE_SEMANTICS

            root = h5f.create_group("scenes")
            scene_items = scenes.items() if isinstance(scenes, Mapping) else scenes
            for scene_name, graph in scene_items:
                group = root.create_group(_scene_group_name(scene_name))
                group.attrs["num_frames"] = graph.num_frames
                group.attrs["num_edges"] = graph.num_edges
                group.create_dataset("indptr", data=graph.indptr, compression=compression)
                group.create_dataset("indices", data=graph.indices, compression=compression)
                if graph.scores is not None:
                    group.create_dataset("scores", data=graph.scores, compression=compression)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def find_tav2_covisibility_matrix(scene_root: Path, *, covisibility_version: str) -> Path:
    covis_dir = scene_root / "covisibility" / covisibility_version
    if not covis_dir.is_dir():
        raise FileNotFoundError(f"Missing covisibility directory: {covis_dir}")
    candidates = sorted(covis_dir.glob("*.npy"))
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected exactly one .npy file in {covis_dir}, found {len(candidates)}")
    return candidates[0]


def iter_tav2_scene_roots(root: str | Path, scene_names: list[str] | None = None) -> Iterator[tuple[str, Path]]:
    root_path = Path(root)
    if scene_names:
        for scene_name in scene_names:
            yield scene_name, root_path / scene_name
        return
    for scene_root in sorted(root_path.iterdir()):
        if scene_root.is_dir() and (scene_root / "scene_meta.json").is_file():
            yield scene_root.name, scene_root


class WAICovisibilityGraphCache:
    """Lazy reader for a WAI covisibility graph HDF5 cache."""

    def __init__(self, cache_path: str | Path):
        self.cache_path = Path(cache_path).expanduser()
        if not self.cache_path.is_file():
            raise FileNotFoundError(f"WAI covisibility graph cache does not exist: {self.cache_path}")
        self._h5: h5py.File | None = None
        self._h5_pid: int | None = None
        self._indptr_cache: dict[str, np.ndarray] = {}
        self._num_frames_cache: dict[str, int] = {}
        self._validate_root_metadata()

    def _h5_file(self) -> h5py.File:
        pid = os.getpid()
        if self._h5 is None or self._h5_pid != pid:
            if self._h5 is not None:
                self._h5.close()
            self._h5 = h5py.File(self.cache_path, "r")
            self._h5_pid = pid
        return self._h5

    def __getstate__(self):
        """Never serialize an open HDF5 handle into a DataLoader worker."""
        state = self.__dict__.copy()
        state["_h5"] = None
        state["_h5_pid"] = None
        state["_indptr_cache"] = {}
        state["_num_frames_cache"] = {}
        return state

    def close(self) -> None:
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None
            self._h5_pid = None

    def _validate_root_metadata(self) -> None:
        with h5py.File(self.cache_path, "r") as h5f:
            version = int(h5f.attrs.get("format_version", -1))
            if version != FORMAT_VERSION:
                raise ValueError(f"Unsupported WAI covisibility graph cache version {version}")
            if "scenes" not in h5f:
                raise ValueError(f"WAI covisibility graph cache has no /scenes group: {self.cache_path}")
            if bool(h5f.attrs.get("use_bidirectional_covis", False)) is not True:
                raise ValueError("Cache must use bidirectional covisibility")
            normalization = h5f.attrs.get("normalization", "")
            if isinstance(normalization, bytes):
                normalization = normalization.decode("utf-8")
            if normalization != NORMALIZATION:
                raise ValueError(f"Cache normalization must be {NORMALIZATION!r}, got {normalization!r}")

    @property
    def threshold(self) -> float:
        return float(self._h5_file().attrs["covisibility_thres"])

    def validate_sampler_settings(self, *, covisibility_thres: float, use_bidirectional_covis: bool) -> None:
        if not use_bidirectional_covis:
            raise ValueError("WAI covisibility graph cache only supports use_bidirectional_covis=True")
        if not np.isclose(float(covisibility_thres), self.threshold, rtol=0.0, atol=1e-7):
            raise ValueError(
                "WAI covisibility graph cache threshold does not match the active sampler: "
                f"cache={self.threshold}, sampler={covisibility_thres}"
            )

    def _scene_group(self, scene_name: str) -> h5py.Group:
        scenes = self._h5_file()["scenes"]
        group_name = _scene_group_name(scene_name)
        if group_name not in scenes:
            raise KeyError(f"Scene {scene_name!r} is missing from WAI covisibility graph cache {self.cache_path}")
        return scenes[group_name]

    def num_frames(self, scene_name: str) -> int:
        if scene_name not in self._num_frames_cache:
            self._num_frames_cache[scene_name] = int(self._scene_group(scene_name).attrs["num_frames"])
        return self._num_frames_cache[scene_name]

    def _indptr(self, scene_name: str) -> np.ndarray:
        if scene_name not in self._indptr_cache:
            self._indptr_cache[scene_name] = np.asarray(self._scene_group(scene_name)["indptr"][:], dtype=np.int64)
        return self._indptr_cache[scene_name]

    def neighbors(self, scene_name: str, source_idx: int, *, expected_num_frames: int | None = None) -> np.ndarray:
        num_frames = self.num_frames(scene_name)
        if expected_num_frames is not None and int(expected_num_frames) != num_frames:
            raise ValueError(
                f"Cache scene {scene_name!r} has {num_frames} frames, but WAI reader requested {expected_num_frames}"
            )
        if source_idx < 0 or source_idx >= num_frames:
            raise IndexError(
                f"source_idx={source_idx} is out of range for scene {scene_name!r} with {num_frames} frames"
            )
        indptr = self._indptr(scene_name)
        start = int(indptr[source_idx])
        end = int(indptr[source_idx + 1])
        return np.asarray(self._scene_group(scene_name)["indices"][start:end], dtype=np.int64)


def random_walk_connected_indices_from_graph(
    graph: WAICovisibilityGraphCache,
    *,
    scene_name: str,
    num_views_to_sample: int,
    num_views_in_scene: int,
    rng: np.random.Generator,
    max_retries: int = 4,
) -> np.ndarray:
    """MapAnything WAI connected random walk using graph-neighbor queries."""

    excluded_nodes: set[int] = set()
    best_walk: list[int] = []
    for _ in range(max_retries):
        visited: set[int] = set()
        walk: list[int] = []
        stack: list[int] = []

        all_nodes = set(range(num_views_in_scene))
        available_nodes = list(all_nodes - excluded_nodes)
        if not available_nodes:
            break
        start = int(rng.choice(available_nodes))
        walk.append(start)
        visited.add(start)
        stack.append(start)

        while len(walk) < num_views_to_sample and stack:
            current = stack[-1]
            adjacency = graph.neighbors(scene_name, current, expected_num_frames=num_views_in_scene)
            candidates = [int(idx) for idx in adjacency if int(idx) not in visited]
            if candidates:
                next_node = int(rng.choice(candidates))
                walk.append(next_node)
                visited.add(next_node)
                stack.append(next_node)
            else:
                stack.pop()

        if len(walk) > len(best_walk):
            best_walk = walk
        if len(walk) >= num_views_to_sample:
            return np.asarray(walk, dtype=np.int64)
        excluded_nodes.update(visited)

    return np.asarray(best_walk, dtype=np.int64)


def sample_view_indices_from_graph(
    graph: WAICovisibilityGraphCache,
    *,
    scene_name: str,
    num_views_to_sample: int,
    num_views_in_scene: int,
    rng: np.random.Generator,
    covisibility_thres: float,
    use_bidirectional_covis: bool = True,
) -> np.ndarray:
    """Drop-in replacement for MapAnything WAI ``_sample_view_indices``."""

    graph.validate_sampler_settings(
        covisibility_thres=covisibility_thres,
        use_bidirectional_covis=use_bidirectional_covis,
    )
    cache_frames = graph.num_frames(scene_name)
    if cache_frames != num_views_in_scene:
        raise ValueError(
            f"Cache scene {scene_name!r} has {cache_frames} frames, but WAI reader requested {num_views_in_scene}"
        )

    if num_views_to_sample == num_views_in_scene:
        return np.asarray(rng.permutation(num_views_in_scene), dtype=np.int64)
    if num_views_to_sample > num_views_in_scene:
        return np.asarray(rng.choice(num_views_in_scene, size=num_views_to_sample, replace=True), dtype=np.int64)

    view_indices = random_walk_connected_indices_from_graph(
        graph,
        scene_name=scene_name,
        num_views_to_sample=num_views_to_sample,
        num_views_in_scene=num_views_in_scene,
        rng=rng,
    )
    if len(view_indices) < num_views_to_sample:
        view_indices = np.asarray(rng.choice(view_indices, size=num_views_to_sample, replace=True), dtype=np.int64)
    return view_indices
