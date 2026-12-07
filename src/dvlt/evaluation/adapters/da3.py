# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0.
# Adapted from MapAnything for the portable LoopViM benchmark.

import torch
from mapanything.models.external.vggt.utils.rotation import mat_to_quat
from mapanything.models.external.vggt.utils.geometry import closed_form_inverse_se3
from mapanything.models.external.vggt.utils.pose_enc import pose_encoding_to_extri_intri
from mapanything.utils.geometry import (
    convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap,
    convert_z_depth_to_depth_along_ray,
    depthmap_to_camera_frame,
    get_rays_in_camera_frame,
)

from .base import InferenceAdapter


class DA3Wrapper(InferenceAdapter):
    def forward(self, views):
        """
        Forward pass wrapper for DA3

        Assumption:
        - All the input views have the same image shape.

        Args:
            views (List[dict]): List of dictionaries containing the input views' images and instance information.
                                Each dictionary should contain the following keys:
                                    "img" (tensor): Image tensor of shape (B, C, H, W).
                                    "data_norm_type" (list): ["dinov2"]

        Returns:
            List[dict]: A list containing the final outputs for all N views.
        """
        # Get input shape of the images, number of views, and batch size per view
        batch_size_per_view, _, height, width = views[0]["img"].shape
        device = views[0]["img"].device
        num_views = len(views)

        # Check the data norm type
        data_norm_type = views[0]["data_norm_type"][0]
        assert data_norm_type == "dinov2", "DA3 expects DINOv2 normalization for the input images"

        # Concatenate the images to create a single (B, V, C, H, W) tensor
        img_list = [view["img"] for view in views]
        images = torch.stack(img_list, dim=1)

        # Decide if we need to use the geometric inputs
        conditions = {}
        if torch.rand(1, device=device) < self.geometric_input_config["overall_prob"]:
            # Decide if we need to use the camera intrinsics
            if torch.rand(1, device=device) < self.geometric_input_config["ray_dirs_prob"]:
                intrinsics_list = [view["camera_intrinsics"].to(device) for view in views]
                intrinsics = torch.stack(intrinsics_list, dim=1)
                conditions["intrinsics"] = intrinsics

            # Decide if we need to use the camera poses
            if torch.rand(1, device=device) < self.geometric_input_config["cam_prob"]:
                # 1. Get all W2C poses
                poses_list = [closed_form_inverse_se3(view["camera_pose"].to(device)) for view in views]
                poses = torch.stack(poses_list, dim=1)  # [B, N, 4, 4]

                # 2. Get the first frame's original C2W pose
                # This is equivalent to your inverse_first_frame_pose
                first_frame_c2w = views[0]["camera_pose"].to(device).unsqueeze(1)

                # 3. Apply relative transform: W2C_i @ C2W_0
                poses = poses @ first_frame_c2w
                conditions["extrinsics"] = poses

        # Run the DA3 model
        with torch.autocast(views[0]["img"].device.type, dtype=self.dtype):
            results = self.model(
                images,
                export_feat_layers=[],
                use_ray_pose=True,
                **conditions,
            )

        # Need high precision for transformations
        with torch.autocast(views[0]["img"].device.type, enabled=False):
            res = []
            for view_idx in range(num_views):
                # Get the extrinsics, intrinsics, depth map for the current view
                curr_view_extrinsic = results["extrinsics"][:, view_idx, ...]
                curr_view_extrinsic = closed_form_inverse_se3(curr_view_extrinsic)  # Convert to cam2world
                curr_view_intrinsic = results["intrinsics"][:, view_idx, ...]
                curr_view_depth_z = results["depth"][:, view_idx, ...]
                curr_view_depth_z = curr_view_depth_z.squeeze(-1)
                curr_view_confidence = results["depth_conf"][:, view_idx, ...]

                # Get the camera frame pointmaps
                curr_view_pts3d_cam, _ = depthmap_to_camera_frame(curr_view_depth_z, curr_view_intrinsic)

                # Convert the extrinsics to quaternions and translations
                curr_view_cam_translations = curr_view_extrinsic[..., :3, 3]
                curr_view_cam_quats = mat_to_quat(curr_view_extrinsic[..., :3, :3])

                # Convert the z depth to depth along ray
                curr_view_depth_along_ray = convert_z_depth_to_depth_along_ray(curr_view_depth_z, curr_view_intrinsic)
                curr_view_depth_along_ray = curr_view_depth_along_ray.unsqueeze(-1)

                # Get the ray directions on the unit sphere in the camera frame
                _, curr_view_ray_dirs = get_rays_in_camera_frame(
                    curr_view_intrinsic, height, width, normalize_to_unit_sphere=True
                )

                # Get the pointmaps
                curr_view_pts3d = convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap(
                    curr_view_ray_dirs,
                    curr_view_depth_along_ray,
                    curr_view_cam_translations,
                    curr_view_cam_quats,
                )

                # Append the outputs to the result list
                res.append(
                    {
                        "pts3d": curr_view_pts3d,
                        "pts3d_cam": curr_view_pts3d_cam,
                        "ray_directions": curr_view_ray_dirs,
                        "depth_along_ray": curr_view_depth_along_ray,
                        "cam_trans": curr_view_cam_translations,
                        "cam_quats": curr_view_cam_quats,
                        "conf": curr_view_confidence,
                    }
                )

        return res
