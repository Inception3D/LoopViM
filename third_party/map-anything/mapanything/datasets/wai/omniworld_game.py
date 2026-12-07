# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.
# Modified for Dual-Address DVLT integration.

"""
OmniWorld-Game Dataset using WAI format data.
"""

import os

import cv2
import numpy as np

from mapanything.datasets.base.base_dataset import BaseDataset
from mapanything.utils.wai.core import load_data, load_frame


class OmniWorldGameWAI(BaseDataset):
    """
    OmniWorld-Game dataset containing in-the-wild game-rendered metric-scale scenes.
    """

    def __init__(
        self,
        *args,
        ROOT,
        dataset_metadata_dir,
        split,
        overfit_num_sets=None,
        sample_specific_scene: bool = False,
        specific_scene_name: str = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.ROOT = ROOT
        self.dataset_metadata_dir = dataset_metadata_dir
        self.split = split
        self.overfit_num_sets = overfit_num_sets
        self.sample_specific_scene = sample_specific_scene
        self.specific_scene_name = specific_scene_name
        self._load_data()

        self.is_metric_scale = True
        # Depth is game-rendered GT (after metric-scale mapping), while poses are high-quality
        # optimization-based annotations. For loss routing, this dataset should follow synthetic data.
        self.is_synthetic = True

    def _load_data(self):
        split_metadata_path = os.path.join(
            self.dataset_metadata_dir,
            self.split,
            f"omniworld_game_scene_list_{self.split}.npy",
        )
        split_scene_list = np.load(split_metadata_path, allow_pickle=True)

        if not self.sample_specific_scene:
            self.scenes = list(split_scene_list)
        else:
            self.scenes = [self.specific_scene_name]
        self.num_of_scenes = len(self.scenes)

    def _get_views(self, sampled_idx, num_views_to_sample, resolution):
        scene_name = self.scenes[sampled_idx]
        scene_root = os.path.join(self.ROOT, scene_name)
        scene_meta = load_data(
            os.path.join(scene_root, "scene_meta.json"), "scene_meta"
        )
        frame_modalities = scene_meta.get("frame_modalities", {})
        has_moge_mask = (
            isinstance(frame_modalities.get("pred_mask"), dict)
            and ("moge2" in frame_modalities["pred_mask"])
        )
        scene_file_names = list(scene_meta["frame_names"].keys())
        num_views_in_scene = len(scene_file_names)

        covisibility_version_key = "v0"
        covisibility_map_dir = os.path.join(
            scene_root, "covisibility", covisibility_version_key
        )
        covisibility_map_name = next(
            f for f in os.listdir(covisibility_map_dir) if f.endswith(".npy")
        )
        covisibility_map_path = os.path.join(
            scene_root, "covisibility", covisibility_version_key, covisibility_map_name
        )
        pairwise_covisibility = load_data(covisibility_map_path, "mmap")

        view_indices = self._sample_view_indices(
            num_views_to_sample, num_views_in_scene, pairwise_covisibility
        )

        views = []
        for view_index in view_indices:
            view_file_name = scene_file_names[view_index]
            modalities = ["image", "depth"]
            if has_moge_mask:
                modalities.append("pred_mask/moge2")
            view_data = load_frame(
                scene_root,
                view_file_name,
                modalities=modalities,
                scene_meta=scene_meta,
            )

            image = view_data["image"].permute(1, 2, 0).numpy()
            image = (image * 255).astype(np.uint8)
            depthmap = view_data["depth"].numpy().astype(np.float32)
            intrinsics = view_data["intrinsics"].numpy().astype(np.float32)
            c2w_pose = view_data["extrinsics"].numpy().astype(np.float32)

            depthmap = np.nan_to_num(depthmap, nan=0.0, posinf=0.0, neginf=0.0)

            if has_moge_mask:
                non_ambiguous_mask = view_data["pred_mask/moge2"].numpy().astype(int)
                non_ambiguous_mask = cv2.resize(
                    non_ambiguous_mask,
                    (image.shape[1], image.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                depthmap = np.where(non_ambiguous_mask, depthmap, 0)

                additional_quantities_to_resize = [non_ambiguous_mask]
                image, depthmap, intrinsics, additional_quantities_to_resize = (
                    self._crop_resize_if_necessary(
                        image=image,
                        resolution=resolution,
                        depthmap=depthmap,
                        intrinsics=intrinsics,
                        additional_quantities=additional_quantities_to_resize,
                    )
                )
                non_ambiguous_mask = additional_quantities_to_resize[0]
            else:
                image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    image=image,
                    resolution=resolution,
                    depthmap=depthmap,
                    intrinsics=intrinsics,
                    additional_quantities=None,
                )

            view_entry = dict(
                img=image,
                depthmap=depthmap,
                camera_pose=c2w_pose,
                camera_intrinsics=intrinsics,
                dataset="OmniWorld-Game",
                label=scene_name,
                instance=os.path.join("images", str(view_file_name)),
            )
            if has_moge_mask:
                view_entry["non_ambiguous_mask"] = non_ambiguous_mask

            views.append(view_entry)

        return views
