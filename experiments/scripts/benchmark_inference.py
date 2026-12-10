#!/usr/bin/env python3
import csv
import json
import os
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

WORK = Path(os.environ.get("UNDERWATER_WORK", ".")).resolve()
sys.path.insert(0, str(WORK / "experiments" / "scripts"))

# Importing this module registers DCNv2/PFE/attention/ablation modules.
import run_revision_suite  # noqa: F401

OUT = WORK / "experiments" / "artifacts" / "efficiency"
OUT.mkdir(parents=True, exist_ok=True)


def first_existing(paths):
    for path in paths:
        if path.exists():
            return path
    return None


def discover_weights():
    specs = {
        "yolov8m": [WORK / "experiments" / "runs" / "main_multiseed" / "baseline" / "seed0" / "weights" / "best.pt"],
        "dcnv2": [WORK / "experiments" / "runs" / "main_multiseed" / "dcn" / "seed0" / "weights" / "best.pt"],
        "pfe": [WORK / "experiments" / "runs" / "main_multiseed" / "pfe" / "seed0" / "weights" / "best.pt"],
        "se": [WORK / "experiments" / "runs" / "revision_suite" / "attn_se" / "seed0" / "weights" / "best.pt"],
        "cbam": [WORK / "experiments" / "runs" / "revision_suite" / "attn_cbam" / "seed0" / "weights" / "best.pt"],
        "eca": [WORK / "experiments" / "runs" / "revision_suite" / "attn_eca" / "seed0" / "weights" / "best.pt"],
        "generic_residual": [
            WORK / "experiments" / "runs" / "revision_suite" / "res_generic" / "seed0" / "weights" / "best.pt"
        ],
        "scalar_residual": [
            WORK / "experiments" / "runs" / "revision_suite" / "res_scalar" / "seed0" / "weights" / "best.pt"
        ],
    }
    return {name: first_existing(paths) for name, paths in specs.items()}


def try_flops(model):
    try:
        from thop import profile

        dummy = torch.zeros(1, 3, 640, 640, device=next(model.parameters()).device)
        flops, params = profile(model, inputs=(dummy,), verbose=False)
        return {"flops": float(flops), "thop_params": float(params), "flops_error": None}
    except Exception as exc:
        return {"flops": None, "thop_params": None, "flops_error": str(exc)}


def measure(model, batch, repeats, warmup):
    x = torch.randn(batch, 3, 640, 640, device="cuda")
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            _ = model(x)
        end.record()
        torch.cuda.synchronize()
    total_ms = start.elapsed_time(end)
    per_batch_ms = total_ms / repeats
    return {
        f"batch{batch}_latency_ms": per_batch_ms,
        f"batch{batch}_fps": batch * 1000.0 / per_batch_ms,
        f"batch{batch}_repeats": repeats,
    }


def benchmark_one(name, weights):
    if weights is None:
        return {"name": name, "status": "missing_weights"}
    yolo = YOLO(str(weights))
    model = yolo.model.to("cuda").eval()
    params = int(sum(p.numel() for p in model.parameters()))
    row = {
        "name": name,
        "status": "ok",
        "weights": str(weights),
        "params": params,
        **try_flops(model),
        **measure(model, batch=1, repeats=200, warmup=30),
        **measure(model, batch=16, repeats=80, warmup=15),
    }
    print(json.dumps(row, indent=2))
    return row


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for GPU latency benchmark")
    rows = []
    for name, weights in discover_weights().items():
        rows.append(benchmark_one(name, weights))
    json.dump(rows, (OUT / "inference_benchmark.json").open("w"), indent=2)
    keys = sorted({k for row in rows for k in row})
    with (OUT / "inference_benchmark.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved={OUT}")


if __name__ == "__main__":
    main()
