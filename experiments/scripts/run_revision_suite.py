#!/usr/bin/env python3
import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
from ultralytics import YOLO

WORK = Path(os.environ.get("UNDERWATER_WORK", ".")).resolve()
DATA = WORK / "data.yaml"
ART = WORK / "experiments" / "artifacts" / "revision_suite"
ART.mkdir(parents=True, exist_ok=True)
CORE4_IDX = [0, 1, 2, 3]
DEFAULT_SEEDS = [0, 1, 2]

sys.path.insert(0, str(WORK))
sys.path.insert(0, str(WORK / "experiments" / "scripts"))

from dcn_module import DCNv2
from pfe_module_v2 import PFEModule
from attention_modules import CBAMModule, ECAModule, SEModule
from custom_revision_modules import (
    GenericResidualBlock,
    PFEBranchAOnly,
    PFEBranchBOnly,
    PFEFixedAlpha,
    PFENoAlpha,
    PFEPositiveAlpha,
    ScalarResidualBlock,
)

import ultralytics.nn.modules as _nnm
import ultralytics.nn.tasks as _tasks
import ultralytics.utils.torch_utils as _tu

_tu.get_flops = lambda model, imgsz=640: 0.0

CUSTOM_CLASSES = (
    DCNv2,
    PFEModule,
    SEModule,
    CBAMModule,
    ECAModule,
    PFEBranchAOnly,
    PFEBranchBOnly,
    PFENoAlpha,
    PFEFixedAlpha,
    PFEPositiveAlpha,
    GenericResidualBlock,
    ScalarResidualBlock,
)


def patch_parse_model():
    import inspect

    for cls in CUSTOM_CLASSES:
        _tasks.parse_model.__globals__[cls.__name__] = cls
        setattr(_nnm, cls.__name__, cls)
        setattr(_tasks, cls.__name__, cls)

    src = inspect.getsource(_tasks.parse_model)
    marker = "            A2C2f,\n        }\n    )"
    insert = "".join(f"            {cls.__name__},\n" for cls in CUSTOM_CLASSES)
    if marker not in src:
        raise RuntimeError("parse_model patch marker not found")
    src = src.replace(marker, "            A2C2f,\n" + insert + "        }\n    )", 1)
    ns = _tasks.parse_model.__globals__
    for cls in CUSTOM_CLASSES:
        ns[cls.__name__] = cls
    exec(src, ns)
    _tasks.parse_model = ns["parse_model"]


patch_parse_model()


MODEL_SPECS = {
    "attn_se": {
        "suite": "attention",
        "yaml": WORK / "yolov8m-dcn-se-p4only.yaml",
        "insert_idx": 13,
    },
    "attn_cbam": {
        "suite": "attention",
        "yaml": WORK / "yolov8m-dcn-cbam-p4only.yaml",
        "insert_idx": 13,
    },
    "attn_eca": {
        "suite": "attention",
        "yaml": WORK / "yolov8m-dcn-eca-p4only.yaml",
        "insert_idx": 13,
    },
    "res_generic": {
        "suite": "param_residual",
        "yaml": WORK / "experiments" / "configs" / "yolov8m-dcn-generic-residual-p4only.yaml",
        "insert_idx": 13,
    },
    "res_scalar": {
        "suite": "param_residual",
        "yaml": WORK / "experiments" / "configs" / "yolov8m-dcn-scalar-residual-p4only.yaml",
        "insert_idx": 13,
    },
    "pfe_branch_a": {
        "suite": "pfe_ablation",
        "yaml": WORK / "experiments" / "configs" / "yolov8m-dcn-pfe-branch-a-p4only.yaml",
        "insert_idx": 13,
    },
    "pfe_branch_b": {
        "suite": "pfe_ablation",
        "yaml": WORK / "experiments" / "configs" / "yolov8m-dcn-pfe-branch-b-p4only.yaml",
        "insert_idx": 13,
    },
    "pfe_noalpha": {
        "suite": "pfe_ablation",
        "yaml": WORK / "experiments" / "configs" / "yolov8m-dcn-pfe-noalpha-p4only.yaml",
        "insert_idx": 13,
    },
    "pfe_positive_alpha": {
        "suite": "pfe_ablation",
        "yaml": WORK / "experiments" / "configs" / "yolov8m-dcn-pfe-positive-alpha-p4only.yaml",
        "insert_idx": 13,
    },
    "pfe_fixed_neg": {
        "suite": "pfe_ablation",
        "yaml": WORK / "experiments" / "configs" / "yolov8m-dcn-pfe-fixed-neg-p4only.yaml",
        "insert_idx": 13,
    },
    "pfe_fixed_zero": {
        "suite": "pfe_ablation",
        "yaml": WORK / "experiments" / "configs" / "yolov8m-dcn-pfe-fixed-zero-p4only.yaml",
        "insert_idx": 13,
    },
    "pfe_fixed_pos": {
        "suite": "pfe_ablation",
        "yaml": WORK / "experiments" / "configs" / "yolov8m-dcn-pfe-fixed-pos-p4only.yaml",
        "insert_idx": 13,
    },
}

SUITES = {
    "attention": ["attn_se", "attn_cbam", "attn_eca"],
    "param": ["res_generic", "res_scalar"],
    "ablation_min": [
        "pfe_branch_a",
        "pfe_branch_b",
        "pfe_noalpha",
        "pfe_positive_alpha",
        "pfe_fixed_neg",
    ],
    "ablation_full": [
        "pfe_branch_a",
        "pfe_branch_b",
        "pfe_noalpha",
        "pfe_positive_alpha",
        "pfe_fixed_neg",
        "pfe_fixed_zero",
        "pfe_fixed_pos",
    ],
}
SUITES["essential"] = SUITES["attention"] + SUITES["param"] + SUITES["ablation_min"]
SUITES["full"] = SUITES["attention"] + SUITES["param"] + SUITES["ablation_full"]


def row_float(row, *names, default=0.0):
    for name in names:
        if name in row and row[name] not in ("", None):
            try:
                return float(row[name])
            except Exception:
                pass
    return default


def read_best_epoch(run_dir):
    path = run_dir / "results.csv"
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    best_i, best_val = 0, -1.0
    for i, row in enumerate(rows):
        val = row_float(row, "metrics/mAP50(B)", "metrics/mAP50")
        if val > best_val:
            best_i, best_val = i, val
    row = rows[best_i]
    return {
        "best_epoch": best_i + 1,
        "val_precision": row_float(row, "metrics/precision(B)", "metrics/precision"),
        "val_recall": row_float(row, "metrics/recall(B)", "metrics/recall"),
        "val_map50": row_float(row, "metrics/mAP50(B)", "metrics/mAP50"),
        "val_map50_95": row_float(row, "metrics/mAP50-95(B)", "metrics/mAP50-95"),
    }


def list_float(x):
    return x.tolist() if hasattr(x, "tolist") else list(x)


def eval_test(weights, data=DATA):
    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data),
        split="test",
        imgsz=640,
        batch=16,
        workers=4,
        device="0",
        plots=False,
        save_json=False,
        verbose=False,
    )
    ap50 = [float(v) for v in list_float(metrics.box.ap50)]
    ap = [float(v) for v in list_float(metrics.box.ap)]
    core_vals = [ap50[i] for i in CORE4_IDX if i < len(ap50)]
    core4 = sum(core_vals) / len(core_vals) if core_vals else 0.0
    return {
        "test_precision": float(metrics.box.mp),
        "test_recall": float(metrics.box.mr),
        "test_map50": float(metrics.box.map50),
        "test_map50_95": float(metrics.box.map),
        "test_core4_map50": float(core4),
        "test_ap50_per_class": ap50,
        "test_ap50_95_per_class": ap,
        "class_names": metrics.names,
    }


def count_params(model):
    module = model.model if hasattr(model, "model") else model
    return int(sum(p.numel() for p in module.parameters()))


def load_inserted_from_dcn_seed(model, dcn_best, inserted_idx=13):
    new_sd = model.model.state_dict()
    ckpt = torch.load(dcn_best, map_location="cpu", weights_only=False)
    raw = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    old_sd = raw.state_dict() if hasattr(raw, "state_dict") else raw
    copied = shape = new = 0
    for key, val in new_sd.items():
        parts = key.split(".")
        if not (len(parts) >= 3 and parts[0] == "model" and parts[1].isdigit()):
            new += 1
            continue
        new_idx = int(parts[1])
        if new_idx == inserted_idx:
            new += 1
            continue
        old_idx = new_idx if new_idx < inserted_idx else new_idx - 1
        old_key = f"model.{old_idx}." + ".".join(parts[2:])
        if old_key in old_sd and old_sd[old_key].shape == val.shape:
            new_sd[key] = old_sd[old_key].clone()
            copied += 1
        else:
            shape += 1
    model.model.load_state_dict(new_sd, strict=True)
    return {"copied": copied, "shape_mismatch": shape, "new": new}


def extract_scalars(weights):
    try:
        ckpt = torch.load(weights, map_location="cpu", weights_only=False)
        raw = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        sd = raw.state_dict() if hasattr(raw, "state_dict") else raw
        out = {}
        for key, val in sd.items():
            if hasattr(val, "numel") and val.numel() == 1:
                low = key.lower()
                if "alpha" in low or "scalar" in low:
                    out[key] = float(val.item())
        return out
    except Exception as exc:
        return {"error": str(exc)}


def train_one(kind, seed, epochs, batch):
    if kind not in MODEL_SPECS:
        raise KeyError(kind)
    spec = MODEL_SPECS[kind]
    yaml_path = spec["yaml"]
    if not yaml_path.exists():
        raise FileNotFoundError(yaml_path)
    dcn_best = WORK / "experiments" / "runs" / "main_multiseed" / "dcn" / f"seed{seed}" / "weights" / "best.pt"
    if not dcn_best.exists():
        raise FileNotFoundError(f"Missing paired DCNv2 best for seed {seed}: {dcn_best}")

    suite = spec["suite"]
    run_dir = WORK / "experiments" / "runs" / "revision_suite" / kind / f"seed{seed}"
    summary_path = ART / f"{kind}_seed{seed}.json"
    if summary_path.exists() and (run_dir / "weights" / "best.pt").exists():
        print(f"[SKIP] {kind} seed={seed} summary exists")
        return json.load(summary_path.open())

    torch.manual_seed(seed)
    print(f"[TRAIN] kind={kind} suite={suite} seed={seed} yaml={yaml_path}")
    model = YOLO(str(yaml_path))
    params_before = count_params(model)
    transfer = load_inserted_from_dcn_seed(model, dcn_best, inserted_idx=spec["insert_idx"])

    start = time.time()
    model.train(
        data=str(DATA),
        epochs=epochs,
        imgsz=640,
        batch=batch,
        nbs=32,
        workers=4,
        device="0",
        seed=seed,
        project=str(WORK / "experiments" / "runs" / "revision_suite" / kind),
        name=f"seed{seed}",
        exist_ok=True,
        patience=20,
        amp=False,
        cache="disk",
        optimizer="SGD",
        lr0=0.01,
        momentum=0.937,
        cos_lr=True,
        pretrained=False,
    )
    elapsed = time.time() - start
    best = run_dir / "weights" / "best.pt"
    val = read_best_epoch(run_dir)
    test = eval_test(best)
    result = {
        "kind": kind,
        "suite": suite,
        "seed": seed,
        "epochs_requested": epochs,
        "batch": batch,
        "run_dir": str(run_dir),
        "weights": str(best),
        "elapsed_sec": elapsed,
        "params": params_before,
        "transfer": transfer,
        "scalars": extract_scalars(best),
        **val,
        **test,
    }
    json.dump(result, summary_path.open("w"), indent=2)
    print(
        f"[DONE] {kind} seed={seed}: "
        f"mAP50={result['test_map50']:.4f} "
        f"mAP50-95={result['test_map50_95']:.4f} "
        f"core4={result['test_core4_map50']:.4f}"
    )
    return result


def load_records():
    records = []
    for path in sorted(ART.glob("*_seed*.json")):
        records.append(json.load(path.open()))
    main_art = WORK / "experiments" / "artifacts" / "main_multiseed"
    for kind in ("baseline", "dcn", "pfe"):
        for path in sorted(main_art.glob(f"{kind}_seed*.json")):
            rec = json.load(path.open())
            rec = dict(rec)
            rec["suite"] = "main_multiseed"
            records.append(rec)
    return records


def paired_tests(records, lhs_kind, rhs_kind, fields):
    try:
        from scipy import stats
    except Exception:
        stats = None
    lhs = {r["seed"]: r for r in records if r.get("kind") == lhs_kind}
    rhs = {r["seed"]: r for r in records if r.get("kind") == rhs_kind}
    seeds = sorted(set(lhs) & set(rhs))
    out = {"paired_seeds": seeds}
    for field in fields:
        diffs = [lhs[s][field] - rhs[s][field] for s in seeds if field in lhs[s] and field in rhs[s]]
        out[field] = {"diff_lhs_minus_rhs": diffs}
        if stats is not None and len(diffs) >= 2:
            lhs_vals = [lhs[s][field] for s in seeds if field in lhs[s] and field in rhs[s]]
            rhs_vals = [rhs[s][field] for s in seeds if field in lhs[s] and field in rhs[s]]
            t = stats.ttest_rel(lhs_vals, rhs_vals)
            out[field]["paired_ttest"] = {"statistic": float(t.statistic), "pvalue": float(t.pvalue)}
            try:
                w = stats.wilcoxon(lhs_vals, rhs_vals, zero_method="wilcox", alternative="two-sided")
                out[field]["wilcoxon"] = {"statistic": float(w.statistic), "pvalue": float(w.pvalue)}
            except Exception as exc:
                out[field]["wilcoxon_error"] = str(exc)
    return out


def aggregate():
    records = load_records()
    fields = [
        "test_precision",
        "test_recall",
        "test_map50",
        "test_map50_95",
        "test_core4_map50",
        "val_map50",
        "val_map50_95",
    ]
    summary = {}
    for kind in sorted({r.get("kind") for r in records}):
        rs = [r for r in records if r.get("kind") == kind]
        summary[kind] = {"n": len(rs)}
        for field in fields:
            vals = [r[field] for r in rs if field in r]
            if vals:
                summary[kind][f"{field}_mean"] = statistics.mean(vals)
                summary[kind][f"{field}_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        params = [r["params"] for r in rs if "params" in r]
        if params:
            summary[kind]["params_mean"] = statistics.mean(params)

    tests = {}
    test_fields = ["test_precision", "test_recall", "test_map50", "test_map50_95", "test_core4_map50"]
    for kind in sorted(MODEL_SPECS):
        tests[f"{kind}_vs_dcn"] = paired_tests(records, kind, "dcn", test_fields)
        tests[f"{kind}_vs_pfe"] = paired_tests(records, kind, "pfe", test_fields)

    out = {"summary": summary, "paired_tests": tests}
    json.dump(out, (ART / "aggregate_summary.json").open("w"), indent=2)
    json.dump(records, (ART / "all_records.json").open("w"), indent=2)
    keys = sorted({k for r in records for k, v in r.items() if not isinstance(v, (list, dict))})
    with (ART / "all_records.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows([{k: r.get(k) for k in keys} for r in records])
    print(json.dumps(out, indent=2))


def parse_kinds(args):
    if args.kind:
        return args.kind
    if args.suite == "aggregate":
        return []
    if args.suite not in SUITES:
        raise KeyError(f"Unknown suite {args.suite}; choices={sorted(SUITES)}")
    return SUITES[args.suite]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=sorted(list(SUITES) + ["aggregate"]), default="essential")
    parser.add_argument("--kind", nargs="*", choices=sorted(MODEL_SPECS), default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    if args.suite == "aggregate":
        aggregate()
        return
    kinds = parse_kinds(args)
    for seed in args.seeds:
        for kind in kinds:
            train_one(kind, seed, args.epochs, args.batch)
            aggregate()
    aggregate()


if __name__ == "__main__":
    main()
