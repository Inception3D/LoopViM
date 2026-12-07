"""Independent-process forward timing and peak CUDA memory measurements."""

import math
import random
import statistics
import time
import traceback


def resource_failure(error):
    message = str(error).lower()
    if (
        ("out of memory" in message and ("cuda" in message or "cublas" in message))
        or "cublas_status_alloc_failed" in message
        or "cudnn_status_alloc_failed" in message
    ):
        return "oom"
    if "canuse32bitindexmath" in message or "32-bit index" in message or "32 bit index" in message:
        return "indexing_limit"
    return "error"


def synthetic_views(num_views, resolution, data_norm_type, device):
    import numpy as np
    import torch

    result = []
    for _ in range(num_views):
        image = torch.rand(1, 3, resolution, resolution, device=device)
        if data_norm_type == "dinov2":
            mean = image.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
            std = image.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
            image = (image - mean) / std
        elif data_norm_type == "dust3r":
            image = (image - 0.5) / 0.5
        elif data_norm_type != "identity":
            raise ValueError(f"Unknown image normalization: {data_norm_type}")
        result.append(
            dict(
                img=image,
                true_shape=np.array([[resolution, resolution]]),
                idx=[0],
                instance=["synthetic"],
                data_norm_type=[data_norm_type],
            )
        )
    return result


def summarize(timings, allocated, reserved):
    if not timings or len(timings) != len(allocated) or len(timings) != len(reserved):
        raise ValueError("Incomplete measurement arrays")
    if any(not math.isfinite(t) or t <= 0 for t in timings) or any(x <= 0 for x in allocated + reserved):
        raise ValueError("Non-finite or nonpositive measurement")
    return dict(
        runtime_s=statistics.mean(timings),
        runtime_std_s=statistics.pstdev(timings),
        peak_allocated_gib=max(allocated) / 2**30,
        peak_reserved_gib=max(reserved) / 2**30,
        timings_s=timings,
        allocated_bytes=allocated,
        reserved_bytes=reserved,
    )


def initialize_cuda_linalg():
    """Create the solver handle before DA3's high-memory ray-pose forward."""
    import torch

    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        torch.linalg.svd(torch.eye(3, device="cuda", dtype=torch.float32))
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def measure(spec, views, *, warmup=3, iterations=5, seed=0, progress=None):
    """Time the same wrapper used by accuracy, excluding construction and inputs."""
    import numpy as np
    import torch

    from .models import load_model

    record = dict(
        model_id=spec["id"],
        views=views,
        warmup=warmup,
        iterations=iterations,
        protocol="formal" if (warmup, iterations) == (3, 5) else "pilot",
        status="error",
        started_unix=time.time(),
        inference_kwargs=spec["inference_kwargs"],
    )
    stage = "load_model"
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 support is required")
        torch.backends.cudnn.benchmark = False
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        properties = torch.cuda.get_device_properties(0)
        record.update(
            gpu_name=properties.name,
            gpu_total_memory_bytes=properties.total_memory,
            gpu_uuid=str(properties.uuid),
            torch_version=torch.__version__,
            cuda_version=torch.version.cuda,
            cudnn_benchmark=False,
            tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
            tf32_cudnn=torch.backends.cudnn.allow_tf32,
        )
        if spec["family"] == "da3":
            stage = "cuda_linalg_init"
            initialize_cuda_linalg()
            record["cuda_linalg_initialization"] = "float32_svd_3x3_before_model_load"
        stage = "load_model"
        model = load_model(spec, device="cuda")
        record["parameters"] = sum(p.numel() for p in model.parameters())
        stage = "synthetic_input"
        torch.manual_seed(seed)
        inputs = synthetic_views(views, spec["resolution"], spec["data_norm_type"], "cuda")
        record["input_first16"] = inputs[0]["img"].flatten()[:16].float().cpu().tolist()
        torch.cuda.synchronize()

        def infer():
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                model(inputs, **spec["inference_kwargs"])

        stage = "warmup"
        warmup_times = []
        for _ in range(warmup):
            start = time.perf_counter()
            infer()
            torch.cuda.synchronize()
            warmup_times.append(time.perf_counter() - start)
        torch.cuda.empty_cache()
        stage = "timed"
        timings, allocated, reserved = [], [], []
        for index in range(iterations):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            infer()
            torch.cuda.synchronize()
            timings.append(time.perf_counter() - start)
            allocated.append(torch.cuda.max_memory_allocated())
            reserved.append(torch.cuda.max_memory_reserved())
            print(
                f"{spec['id']} views={views} timed={index + 1}/{iterations} "
                f"seconds={timings[-1]:.6f} peak_GiB={allocated[-1] / 2**30:.4f}",
                flush=True,
            )
            if progress:
                progress(dict(record, stage=stage, timings_s=timings))
        record.update(summarize(timings, allocated, reserved), status="ok", warmup_timings_s=warmup_times)
    except Exception as error:
        kind = resource_failure(error)
        accepted = kind != "error" and stage in {"synthetic_input", "warmup", "timed"}
        record.update(
            status=kind if accepted else "error",
            error_type=kind,
            failed_stage=stage,
            error=str(error),
            traceback=traceback.format_exc(),
        )
        traceback.print_exc()
    record["elapsed_s"] = time.time() - record["started_unix"]
    return record
