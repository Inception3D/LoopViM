"""Shape-only matmul, convolution and attention FLOPs (one MAC = two FLOPs)."""

from collections import Counter
from contextlib import ExitStack, nullcontext
import math
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode


def run_task(spec, views):
    """Count the exact benchmark neural branches without numerical weights or CUDA."""
    from .models import construct_network

    torch.set_num_threads(1)
    with ExitStack() as stack:
        for name in (
            "normal_",
            "uniform_",
            "trunc_normal_",
            "kaiming_uniform_",
            "kaiming_normal_",
            "xavier_uniform_",
            "xavier_normal_",
            "constant_",
            "zeros_",
            "ones_",
        ):
            stack.enter_context(patch.object(torch.nn.init, name, lambda tensor, *a, **kw: tensor))
        model = construct_network(spec).eval().requires_grad_(False).to("meta")
    entry = dict(
        name=spec["id"],
        base_model=spec["family"],
        weight_file=spec["checkpoint"],
        resolution=spec["resolution"],
        norm_type=spec["data_norm_type"],
        inference_kwargs=spec["inference_kwargs"],
    )
    architecture = audit_shapes(model, entry)
    result = measure(model, entry, views)
    result.pop("config", None)
    architecture.pop("checkpoint", None)
    result.update(
        model_id=spec["id"],
        status="ok",
        parameters=architecture["parameters"],
        architecture_audit=architecture,
        unsupported_major_ops=len(result["unsupported_major_ops"]),
        protocol="shape-only matmul/convolution/attention QK and AV; MAC=2; excludes pointwise operations",
    )
    return result


def audit_shapes(model, entry):
    """Compare every checkpoint key/shape without loading numerical weights."""
    weight = Path(entry["weight_file"])
    if weight.suffix == ".safetensors":
        from safetensors import safe_open

        with safe_open(weight, framework="pt", device="cpu") as f:
            saved = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
    else:
        ckpt = torch.load(weight, map_location="meta", weights_only=True, mmap=True)
        state = ckpt.get("model", ckpt.get("state_dict", ckpt))
        saved = {k: tuple(v.shape) for k, v in state.items()}
    prefix = "model." if entry["base_model"] in ("da3", "da3_large") else ""
    actual = {prefix + k: tuple(v.shape) for k, v in model.state_dict().items()}
    unmatched = {k: [shape, actual.get(k)] for k, shape in saved.items() if actual.get(k) != shape}
    missing = set(actual) - set(saved)
    # Safetensors intentionally omits tied aliases, such as DA3's shared norm.
    aliases = {}
    for name, p in [*model.named_parameters(remove_duplicate=False), *model.named_buffers(remove_duplicate=False)]:
        aliases.setdefault(id(p), []).append(prefix + name)
    tied = {k for group in aliases.values() if set(group) & set(saved) for k in group}
    if unmatched or missing - tied:
        raise ValueError(f"Checkpoint architecture mismatch: {unmatched}, missing={missing-tied}")
    return dict(
        checkpoint=str(weight),
        stored_tensors=len(saved),
        model_state_tensors=len(actual),
        tied_aliases_omitted=sorted(missing),
        shape_mismatches={},
        parameters=sum(p.numel() for p in model.parameters()),
    )


class CounterMode(FlopCounterMode):
    def __init__(self):
        super().__init__(display=False)
        self.operators = Counter()
        self.attention = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.operators[str(func)] += 1
        return super().__torch_dispatch__(func, types, args, kwargs)

    def sdpa(self, q, k, v, *args, **kwargs):
        shape = torch.broadcast_shapes(q.shape[:-2], k.shape[:-2], v.shape[:-2])
        flops = 2 * math.prod(shape) * q.shape[-2] * k.shape[-2] * (q.shape[-1] + v.shape[-1])
        for parent in self.mod_tracker.parents:
            self.flop_counts[parent]["shape_sdpa"] += flops
        self.attention.append(
            dict(
                q=list(q.shape), k=list(k.shape), v=list(v.shape), flops=flops, scopes=sorted(self.mod_tracker.parents)
            )
        )
        return q.new_empty((*shape, q.shape[-2], v.shape[-1]))

    def xformers(self, q, k, v, *args, **kwargs):
        if kwargs.get("attn_bias") is not None:
            raise ValueError("Masked xformers attention needs an explicit shape rule")
        return self.sdpa(q.transpose(-3, -2), k.transpose(-3, -2), v.transpose(-3, -2)).transpose(-3, -2)


def measure(model, entry, views):
    counter = CounterMode()
    sdpa_original = F.scaled_dot_product_attention
    model = model.eval()
    images = torch.empty(1, views, 3, entry["resolution"], entry["resolution"], device="meta")
    with ExitStack() as stack:
        shadow = Counter()
        before = {}

        def start_module(module, inputs):
            before.setdefault(id(module), []).append(counter.get_total_flops())

        def check_module(module, inputs, output):
            if isinstance(module, torch.nn.Linear):
                expected = 2 * output.numel() * module.in_features
                shadow["linear"] += expected
            else:
                tensor = inputs[0] if isinstance(module, torch.nn.ConvTranspose2d) else output
                expected = 2 * tensor.shape[0] * math.prod(tensor.shape[2:]) * module.weight.numel()
                shadow["convolution"] += expected
            observed = counter.get_total_flops() - before[id(module)].pop()
            assert observed == expected, f"{type(module).__name__}: {observed} != {expected}"
            shadow["verified_module_calls"] += 1

        for module in model.modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
                handle = module.register_forward_pre_hook(start_module)
                stack.callback(handle.remove)
                handle = module.register_forward_hook(check_module)
                stack.callback(handle.remove)
        # Replace kernels, not transformer blocks: all projections, MLPs and
        # heads execute their original shape paths and are counted by dispatch.
        targets = []
        for module_name, module in list(sys.modules.items()):
            if not module or not module_name.startswith(
                ("torch.nn.functional", "dvlt", "vggt", "pi3", "dinov2", "depth_anything_3", "mapanything")
            ):
                continue
            for attr, value in list(vars(module).items()):
                if value is sdpa_original:
                    targets.append((module, attr, counter.sdpa))
                elif attr == "memory_efficient_attention" and callable(value):
                    targets.append((module, attr, counter.xformers))
        for module, attr, fn in targets:
            stack.enter_context(patch.object(module, attr, fn))
        for module in model.modules():
            if type(module).__name__ in ("RotaryPositionEmbedding2D", "RoPE2D"):
                # RoPE has only pointwise arithmetic, outside this major-op count.
                stack.enter_context(patch.object(module, "forward", lambda x, *a, **kw: x))
        stack.enter_context(patch.object(torch, "autocast", lambda *a, **k: nullcontext()))
        stack.enter_context(patch.object(torch.amp, "autocast", lambda *a, **k: nullcontext()))
        stack.enter_context(patch.object(torch.cuda.amp, "autocast", lambda *a, **k: nullcontext()))
        if entry["base_model"] in ("da3", "da3_large"):
            # These are non-learned geometry/sky postprocessing, not neural FLOPs.
            stack.enter_context(patch.object(model, "_process_ray_pose_estimation", lambda output, *a: output))
            stack.enter_context(patch.object(model, "_process_mono_sky_estimation", lambda output: output))
        if entry["base_model"] == "pi3x":
            # The benchmark supplies RGB only. In the original encode() all
            # three prior masks are zero, so no prior network is executed.
            # Bypass its value-dependent zero-prior normalization, not any
            # learned module reachable for RGB-only inference.
            stack.enter_context(patch.object(model, "use_multimodal", False))
        stack.enter_context(patch.object(torch.cuda, "is_bf16_supported", lambda: True))
        with torch.no_grad(), counter:
            if entry["base_model"] in {"loopvim", "dvlt"}:
                from dvlt.common.constants import DataField

                outputs = model({DataField.IMAGES: images})
            elif entry["base_model"] == "mapanything":
                inputs = [{"img": images[:, i], "data_norm_type": [entry["norm_type"]]} for i in range(views)]
                outputs = model(inputs, **entry["inference_kwargs"])
            elif entry["base_model"] in ("da3", "da3_large"):
                outputs = model(images, export_feat_layers=[], use_ray_pose=True)
            elif entry["base_model"] == "vggt":
                # Exact active branches of VGGTWrapper.forward: neither the
                # direct-point head nor query-point tracking runs in profiling.
                tokens, patch_start = model.aggregator(images)
                pose = model.camera_head(tokens)[-1]
                depth, confidence = model.depth_head(tokens, images, patch_start)
                outputs = dict(pose_enc=pose, depth=depth, depth_conf=confidence)
            else:
                outputs = model(images)
    counts = {k: {str(op): int(v) for op, v in value.items()} for k, value in counter.get_flop_counts().items()}
    global_counts = counts["Global"]
    assert shadow["convolution"] == global_counts.get("aten.convolution", 0), "Convolution count mismatch"
    # Non-contiguous batched Linear inputs can lower to bmm, not only mm/addmm.
    assert shadow["linear"] <= sum(
        global_counts.get(op, 0) for op in ("aten.mm", "aten.addmm", "aten.bmm", "aten.baddbmm")
    ), f"Missing linear work: {shadow}, {global_counts}"
    unsupported = [
        op
        for op in counter.operators
        if any(token in op for token in ("attention", "gemm", "swiglu", "conv", "linear"))
        and not op.startswith(("aten.convolution.", "aten.upsample_"))
    ]
    if unsupported:
        raise ValueError(f"Uncounted major op: {unsupported}")
    return dict(
        model=entry["name"],
        views=views,
        flops=counter.get_total_flops(),
        tflops=counter.get_total_flops() / 1e12,
        scope_counts=counts,
        attention_calls=counter.attention,
        operators=dict(counter.operators),
        independent_module_counts=dict(shadow),
        unsupported_major_ops=unsupported,
        output_keys=list(outputs) if isinstance(outputs, dict) else list(outputs[0]),
        config=entry,
    )
