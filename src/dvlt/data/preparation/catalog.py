"""Acquisition and preparation contracts for the released data mixture."""

from dataclasses import asdict, dataclass


UPSTREAMS = {
    "mapanything": "https://github.com/facebookresearch/map-anything/tree/c845b8f4f6cde0c20aecd87573656c3f69f5b2b0",
    "cut3r": "https://github.com/CUT3R/CUT3R/tree/8bc15dc92a6d7fd92920b4ec81540d3dec7d3ecf",
    "r3": "https://github.com/KevinXu02/R3/tree/e345f1112fbc9c451d44c9c5aa22d9bfec2a954d",
}


@dataclass(frozen=True)
class Dataset:
    dataset_id: str
    family: str
    source_name: str
    name: str
    version: str
    acquisition: str
    required_downloads: str
    output_subdir: str
    stages: tuple[str, ...]
    modalities: str
    notes: str = ""

    def describe(self):
        result = asdict(self)
        result["splits"] = (
            ["train", "val"] if self.family == "wai" else ["test" if self.family == "benchmark" else "train"]
        )
        result["source_code"] = UPSTREAMS["mapanything" if self.family in {"wai", "benchmark"} else "cut3r"]
        if self.source_name in {"mapfree", "omniworld"}:
            result["additional_source_code"] = UPSTREAMS["r3"]
        return result


def _wai(key, name, version, url, downloads, stages, modalities, notes="", source=None):
    source = source or key
    return Dataset(
        f"{key}_wai", "wai", source, name, version, url, downloads, source, tuple(stages.split()), modalities, notes
    )


def _cut(key, name, version, url, downloads, output, stages, modalities, notes=""):
    return Dataset(
        f"{key}_stream3r", "cut3r", key, name, version, url, downloads, output, tuple(stages.split()), modalities, notes
    )


DATASETS = (
    _wai(
        "ase",
        "Aria Synthetic Environments",
        "public V1",
        "https://www.projectaria.com/datasets/ase/",
        "Public V1 RGB, depth and camera/trajectory data",
        "convert covisibility metadata",
        "RGB; metric Z-depth; calibration",
        "Use the public V1 adapter and the packaged ordered scene lists; do not use internal ASE metadata.",
    ),
    _wai(
        "blendedmvs",
        "BlendedMVS",
        "low-resolution release",
        "https://github.com/YoYo000/BlendedMVS",
        "Low-resolution images, cameras and rendered depths",
        "convert moge covisibility metadata",
        "RGB; depth; MoGe2 mask",
    ),
    _wai(
        "dl3dv",
        "DL3DV-10K",
        "valid scene list, 1K–11K subsets",
        "https://github.com/DL3DV-10K/Dataset",
        "Valid scene list, images_4 and transforms/calibration",
        "convert undistort moge mvsanywhere covisibility confidence metadata",
        "RGB; MVSAnywhere depth/confidence; MoGe2 mask",
        "Only uniform images_4 scaling is supported. Keep the packaged split and MVSAnywhere processing options.",
    ),
    _wai(
        "dynamicreplica",
        "Dynamic Replica",
        "released train/validation data",
        "https://dynamic-stereo.github.io/",
        "Image/depth archives and camera annotations",
        "convert covisibility metadata",
        "RGB; depth; calibration",
    ),
    _wai(
        "megadepth",
        "MegaDepth",
        "MegaDepth_v1",
        "https://www.cs.cornell.edu/projects/megadepth/",
        "Images, depth maps and SfM reconstructions merged in the original layout",
        "convert moge covisibility metadata",
        "RGB; depth; MoGe2 mask",
    ),
    _wai(
        "mpsd",
        "Mapillary Planet Scale Depth",
        "released reconstruction data",
        "https://www.mapillary.com/dataset/depth",
        "Image/depth/reconstruction volumes",
        "convert moge covisibility metadata",
        "RGB; depth; MoGe2 mask",
    ),
    _wai(
        "mvs_synth",
        "MVS-Synth",
        "GTAV_1080",
        "https://phuang17.github.io/DeepMVS/mvs-synth.html",
        "GTAV_1080 images, depth and cameras",
        "convert covisibility metadata",
        "RGB; depth; calibration",
    ),
    _wai(
        "paralleldomain4d",
        "Parallel Domain 4D",
        "public archive set",
        "https://gcd.cs.columbia.edu/",
        "Both public archive groups, extracted and merged",
        "convert covisibility metadata",
        "RGB; depth; calibration",
        "The frozen complete-scene selection is required; missing selected scenes are errors, not an implicit split change.",
    ),
    _wai(
        "sailvos3d",
        "SAIL-VOS 3D",
        "public release",
        "https://sailvos.web.illinois.edu/_site/_site/index.html",
        "Images, depth and camera archives",
        "convert covisibility metadata",
        "RGB; depth; calibration",
    ),
    _wai(
        "scannetpp",
        "ScanNet++",
        "v2",
        "https://kaldir.vc.in.tum.de/scannetpp/",
        "Approved v2 DSLR images/calibration and meshes",
        "convert undistort render covisibility metadata",
        "Undistorted RGB; rendered_depth; calibration",
        "Dataset access requires the official application.",
        source="scannetppv2",
    ),
    _wai(
        "spring",
        "Spring",
        "training release",
        "https://spring-benchmark.org/",
        "Training stereo images, disparity and camera data",
        "convert moge covisibility metadata",
        "RGB; depth; source sky mask; MoGe2 non-ambiguous mask",
    ),
    _wai(
        "tav2_wb",
        "TartanAirV2 Wide Baseline",
        "TA-WB-MapAnything",
        "https://huggingface.co/datasets/infinity1096/TA-WB-MapAnything",
        "Wide-baseline images, depth, poses and calibration",
        "convert moge covisibility metadata",
        "RGB; depth; MoGe2 mask; frame-aligned covisibility",
        "Distinct from CUT3R TartanAir V1.",
    ),
    _wai(
        "unrealstereo4k",
        "UnrealStereo4K",
        "SMD-Nets release; 1024px runtime variant",
        "https://github.com/fabiotosi92/SMD-Nets",
        "Full-resolution RGB, disparity/depth and calibration",
        "convert covisibility metadata lowres",
        "1024px RGB; HALF EXR depth; pixel-center intrinsics",
        "Keep full-resolution data for covisibility. The low-resolution destination is separate from the converted source.",
    ),
    _cut(
        "co3d",
        "CO3D",
        "v2",
        "https://github.com/facebookresearch/co3d",
        "RGB, depth, camera annotations and sequence annotations",
        "co3d_processed",
        "preprocess",
        "RGB; scaled uint16 depth; camera NPZ",
        "Preserve packaged selected sequences and frames; this source is nonmetric.",
    ),
    _cut(
        "wildrgbd",
        "WildRGB-D",
        "public release",
        UPSTREAMS["cut3r"] + "/docs/preprocess.md#wildrgbd",
        "RGB, depth and camera annotations",
        "wildrgbd_processed",
        "preprocess",
        "RGB; millimeter depth PNG; camera NPZ",
        "Preserve packaged selected sequences and frames.",
    ),
    _cut(
        "arkitscenes",
        "ARKitScenes",
        "raw low-resolution release",
        "https://github.com/apple/ARKitScenes",
        "Training raw scenes and DUSt3R pair metadata",
        "arkitscenes_processed",
        "preprocess",
        "vga_wide RGB; millimeter depth; images/intrinsics/trajectories/pairs NPZ",
        "High-resolution ARKitScenes is a different variant.",
    ),
    _cut(
        "scannet",
        "ScanNet",
        "v2",
        "https://github.com/ScanNet/ScanNet",
        "Approved .sens scans and train/test scene lists",
        "processed_scannet",
        "extract preprocess",
        "color/depth/cam directories; millimeter depth",
        "Extract RGB, depth, poses and both intrinsic matrices before conversion.",
    ),
    _cut(
        "mapfree",
        "MapFree",
        "training scenes with released MVS assets",
        "https://github.com/nianticlabs/map-free-reloc",
        "COLMAP scenes, released MVS depths and sky masks, plus compatible covisibility metadata",
        "processed_mapfree",
        "preprocess",
        "dense*/rgb,depth,cam,sky_mask; compact covisibility H5",
        "An existing compatible H5 is supported. Exact raw reconstruction of the supplied H5 is not established; a builder requires original pair metadata and an explicit minimum group size.",
    ),
    _cut(
        "tartanair",
        "TartanAir",
        "V1 Easy/Hard",
        "https://github.com/castacks/tartanair_tools",
        "Left RGB, left depth and left camera poses",
        "processed_tartanair",
        "preprocess",
        "RGB; metric depth NPY; camera NPZ",
        "Flow is not required by the released reader. Do not substitute TartanAirV2-WB.",
    ),
    _cut(
        "hypersim",
        "Hypersim",
        "public release",
        "https://github.com/apple/ml-hypersim",
        "Scene HDF5, camera metadata and metadata_camera_parameters.csv",
        "hypersim_processed",
        "preprocess",
        "Tone-mapped RGB; metric Z-depth; camera NPZ",
        "Preserve the reader's broken-scene exclusions.",
    ),
    _cut(
        "omniworld",
        "OmniWorld-Game",
        "native extracted release",
        "https://huggingface.co/datasets/InternRobotics/OmniWorld",
        "Original color, depth, camera and split_info archives",
        "../OmniWorld/extracted",
        "extract",
        "Original PNG bytes; camera/split_N.json; split_info.json",
        "Use native assets without the WAI conversion or its metric-scale transformation.",
    ),
    _cut(
        "vkitti",
        "Virtual KITTI",
        "v2, CUT3R preprocessed release",
        UPSTREAMS["cut3r"] + "/docs/preprocess.md#virtual-kitti-2",
        "CUT3R's preprocessed VKITTI2 archive",
        "processed_vkitti",
        "extract",
        "Scene/variant/Camera_{0,1}; centimeter depth; camera NPZ",
        "Check the official scene set before applying the reader's last-scene exclusion.",
    ),
    *(
        Dataset(
            f"{key}_benchmark",
            "benchmark",
            name,
            label,
            "MapAnything WAI benchmark release",
            "https://huggingface.co/datasets/facebook/map-anything-benchmarking",
            "Scene archives with dense pairwise covisibility and test metadata",
            name,
            ("extract", "metadata"),
            "RGB; depth; calibration; explicit dense mmap covisibility",
            "Keep this data separate from training sparse graph caches.",
        )
        for key, name, label in [
            ("eth3d", "eth3d", "ETH3D"),
            ("scannetpp", "scannetppv2", "ScanNet++ v2"),
            ("tav2_wb", "tav2_wb", "TartanAirV2 Wide Baseline"),
        ]
    ),
)


def get_dataset(dataset_id: str) -> Dataset:
    for dataset in DATASETS:
        if dataset.dataset_id == dataset_id:
            return dataset
    raise ValueError(f"Unknown dataset {dataset_id!r}; run prepare_dataset list for supported IDs")
