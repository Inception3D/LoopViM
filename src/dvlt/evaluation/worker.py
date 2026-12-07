"""One isolated evaluation task; invoked by the coordinator."""

import argparse
import os
from pathlib import Path
import time
import traceback

from .catalog import accuracy_batch_size
from .manifest import receipt, save_json, validate_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--phase", choices=("accuracy", "smoke", "profile", "pilot", "flops"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--views", type=int, required=True)
    parser.add_argument("--dataset")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = validate_manifest(args.manifest, full=False)
    spec = next(s for s in manifest["models"] if s["id"] == args.model)
    root = args.manifest.resolve().parent
    common = dict(
        receipt(manifest, spec),
        model_id=spec["id"],
        views=args.views,
        worker_pid=os.getpid(),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    )
    if args.dataset is not None:
        common.update(dataset=args.dataset, batch_size=accuracy_batch_size(spec, args.views))
    started = time.time()
    try:
        if args.phase in {"accuracy", "smoke"}:
            from .accuracy import run_task

            result = run_task(
                spec,
                root / manifest["paths"]["samples"],
                manifest["data_root"],
                None,
                args.views,
                args.dataset,
                accuracy_batch_size(spec, args.views),
                manifest["num_workers"],
                seed=manifest["seed"],
                max_samples=accuracy_batch_size(spec, args.views) if args.phase == "smoke" else None,
            )
        elif args.phase in {"profile", "pilot"}:
            from .profiling import measure

            result = measure(
                spec,
                args.views,
                warmup=1 if args.phase == "pilot" else 3,
                iterations=1 if args.phase == "pilot" else 5,
                seed=manifest["seed"],
                progress=lambda value: save_json(args.output.with_suffix(".progress.json"), value),
            )
        else:
            from .flops import run_task

            result = run_task(spec, args.views)
        result.update(common)
    except Exception as error:
        traceback.print_exc()
        result = dict(common, status="error", error=str(error), traceback=traceback.format_exc())
    result["wall_time_s"] = time.time() - started
    save_json(args.output, result, exclusive=True)
    return 0 if result["status"] in {"ok", "oom", "indexing_limit"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
