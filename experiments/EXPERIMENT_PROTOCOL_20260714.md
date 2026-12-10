# Revision Experiment Protocol

Date: 2026-07-14

Remote workspace: `.`
GPU: NVIDIA GeForce RTX 5090

## Strict Split Protocol

- Training and early stopping use `train` and `val` only.
- `test` is evaluated only once after each run finishes, using the selected `best.pt`.
- No model, alpha setting, or table row is selected using test-set results.

## Main Paired Multi-Seed Design

Script:

- `./experiments/scripts/run_main_multiseed.py`

Seeds:

- `0, 1, 2, 3, 4`

For each seed, the paired sequence is:

1. `YOLOv8m baseline`
2. `YOLOv8m + DCNv2`, initialized from official YOLOv8m weights
3. `YOLOv8m + DCNv2 + PFE`, initialized from the same seed's DCNv2 `best.pt`

This preserves paired statistical testing for PFE vs DCNv2.

## Matched Enhancement Baseline

Script:

- `./experiments/scripts/run_matched_clahe.py`

Implemented reliable matched retraining baseline:

- `CLAHE + YOLOv8m-DCNv2`, seeds `0, 1, 2`

Protocol:

- Preprocess `train`, `val`, and `test`.
- Train detector on enhanced `train`.
- Early stop/select best epoch on enhanced `val`.
- Evaluate final `best.pt` on enhanced `test`.

Water-Net, UICE, and Sea-Thru require reliable pretrained implementations and protocol-compatible assumptions before inclusion. Sea-Thru is not used without depth/range assumptions.

## Attention Baselines

Script:

- `./experiments/scripts/run_revision_suite.py --suite attention`

Models:

- `DCNv2 + SE`
- `DCNv2 + CBAM`
- `DCNv2 + ECA`

Seeds:

- `0, 1, 2`

Initialization:

- Each run is initialized from the same seed's DCNv2 `best.pt`.

## Parameter-Control Baselines

Script:

- `./experiments/scripts/run_revision_suite.py --suite param`

Models:

- `DCNv2 + generic residual block`
- `DCNv2 + learnable scalar residual block`

Seeds:

- `0, 1, 2`

Initialization:

- Each run is initialized from the same seed's DCNv2 `best.pt`.

## PFE Ablation

Script:

- `./experiments/scripts/run_revision_suite.py --suite ablation_full`

Models:

- `Branch A only`
- `Branch B only`
- `No learnable alpha`
- `Positive-constrained alpha`
- `Fixed alpha = -0.666`
- `Fixed alpha = 0`
- `Fixed alpha = +0.666`

Seeds:

- `0, 1, 2`

Initialization:

- Each run is initialized from the same seed's DCNv2 `best.pt`.

## Efficiency Benchmark

Script:

- `./experiments/scripts/benchmark_inference.py`

Metrics:

- Params
- Batch=1 latency
- Batch=1 FPS
- Batch=16 throughput/FPS
- FLOPs attempted with THOP; profiler failures are logged as limitations.

## Active Queue

Script:

- `./experiments/scripts/run_after_main_queue.sh`

Order:

1. Wait for `main_multiseed` PID.
2. Record environment.
3. Aggregate main multi-seed results.
4. Run `CLAHE + DCNv2` matched retraining.
5. Run full revision suite.
6. Run inference benchmark.
