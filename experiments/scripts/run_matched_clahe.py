#!/usr/bin/env python3
import argparse
import csv
import json
import os
import shutil
import statistics
import sys
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

WORK = Path(os.environ.get("UNDERWATER_WORK", ".")).resolve()
SRC = WORK / "dataset"
DST = WORK / "experiments" / "datasets" / "clahe_urpc"
DATA = DST / "data.yaml"
ART = WORK / "experiments" / "artifacts" / "matched_enhancement"
ART.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2]
CORE4_IDX = [0, 1, 2, 3]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

sys.path.insert(0, str(WORK))
from dcn_module import DCNv2

import ultralytics.nn.modules as _nnm
import ultralytics.nn.tasks as _tasks
import ultralytics.utils.torch_utils as _tu

_tu.get_flops = lambda model, imgsz=640: 0.0


def patch_parse_model():
    import inspect

    _tasks.parse_model.__globals__["DCNv2"] = DCNv2
    setattr(_nnm, "DCNv2", DCNv2)
    setattr(_tasks, "DCNv2", DCNv2)
    src = inspect.getsource(_tasks.parse_model)
    marker = "            A2C2f,\n        }\n    )"
    if marker not in src:
        raise RuntimeError("parse_model patch marker not found")
    src = src.replace(marker, "            A2C2f,\n            DCNv2,\n        }\n    )", 1)
    ns = _tasks.parse_model.__globals__
    ns["DCNv2"] = DCNv2
    exec(src, ns)
    _tasks.parse_model = ns["parse_model"]


patch_parse_model()


def clahe_bgr(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l2 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l2, a, b)), cv2.COLOR_LAB2BGR)


def iter_images(path):
    return sorted(p for p in path.rglob("*") if p.suffix.lower() in IMG_EXT)


def link_or_copy_labels(src_labels, dst_labels):
    if dst_labels.exists() or dst_labels.is_symlink():
        return
    dst_labels.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(src_labels, dst_labels, target_is_directory=True)
    except Exception:
        shutil.copytree(src_labels, dst_labels)


def prepare_dataset(force=False):
    for split in ("train", "val", "test"):
        src_img_dir = SRC / split / "images"
        src_lab_dir = SRC / split / "labels"
        dst_img_dir = DST / split / "images"
        dst_lab_dir = DST / split / "labels"
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        link_or_copy_labels(src_lab_dir, dst_lab_dir)
        images = iter_images(src_img_dir)
        done = 0
        for src_img in images:
            rel = src_img.relative_to(src_img_dir)
            dst_img = dst_img_dir / rel
            if dst_img.exists() and not force:
                continue
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            img = cv2.imread(str(src_img), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Could not read image: {src_img}")
            out = clahe_bgr(img)
            if not cv2.imwrite(str(dst_img), out):
                raise RuntimeError(f"Could not write image: {dst_img}")
            done += 1
        print(f"[CLAHE] {split}: total={len(images)} processed={done}")

    DATA.write_text(
        "path: ./experiments/datasets/clahe_urpc\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n"
        "nc: 5\n"
        "names:\n"
        "  - holothurian\n"
        "  - echinus\n"
        "  - scallop\n"
        "  - starfish\n"
        "  - waterweeds\n",
        encoding="utf-8",
    )
    for cache in DST.rglob("*.cache"):
        try:
            cache.unlink()
        except Exception:
            pass
    print(f"[CLAHE] data yaml: {DATA}")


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
    rows = list(csv.DictReader(path.open(newline="")))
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


def eval_test(weights):
    model = YOLO(str(weights))
    metrics = model.val(
        data=str(DATA),
        split="test",
        imgsz=640,
        batch=16,
        workers=4,
        device="0",
        plots=False,
        save_json=False,
        verbose=False,
    )
    ap50 = metrics.box.ap50.tolist() if hasattr(metrics.box.ap50, "tolist") else list(metrics.box.ap50)
    ap = metrics.box.ap.tolist() if hasattr(metrics.box.ap, "tolist") else list(metrics.box.ap)
    core_vals = [float(ap50[i]) for i in CORE4_IDX if i < len(ap50)]
    return {
        "test_precision": float(metrics.box.mp),
        "test_recall": float(metrics.box.mr),
        "test_map50": float(metrics.box.map50),
        "test_map50_95": float(metrics.box.map),
        "test_core4_map50": sum(core_vals) / len(core_vals) if core_vals else 0.0,
        "test_ap50_per_class": [float(x) for x in ap50],
        "test_ap50_95_per_class": [float(x) for x in ap],
        "class_names": metrics.names,
    }


def register_dcn_weights_from_yolo(model):
    dcn_sd = model.model.state_dict()
    official = YOLO(str(WORK / "yolov8m.pt"))
    official_sd = official.model.state_dict()
    new_sd = {}
    copied = shape = new = 0
    for key, val in dcn_sd.items():
        old_key = key.replace(".dcn.weight", ".conv.weight").replace(".dcn.bias", ".conv.bias")
        if old_key in official_sd and official_sd[old_key].shape == val.shape:
            new_sd[key] = official_sd[old_key].clone()
            copied += 1
        elif old_key in official_sd:
            new_sd[key] = val
            shape += 1
        else:
            new_sd[key] = val
            new += 1
    model.model.load_state_dict(new_sd, strict=True)
    return {"copied": copied, "shape_mismatch": shape, "new": new}


def train_one(seed, epochs, batch):
    run_dir = WORK / "experiments" / "runs" / "matched_enhancement" / "clahe_dcn" / f"seed{seed}"
    summary_path = ART / f"clahe_dcn_seed{seed}.json"
    if summary_path.exists() and (run_dir / "weights" / "best.pt").exists():
        print(f"[SKIP] clahe_dcn seed={seed}")
        return json.load(summary_path.open())
    torch.manual_seed(seed)
    model = YOLO(str(WORK / "yolov8m-dcn.yaml"))
    transfer = register_dcn_weights_from_yolo(model)
    params = int(sum(p.numel() for p in model.model.parameters()))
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
        project=str(WORK / "experiments" / "runs" / "matched_enhancement" / "clahe_dcn"),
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
    best = run_dir / "weights" / "best.pt"
    result = {
        "kind": "clahe_dcn",
        "suite": "matched_enhancement",
        "seed": seed,
        "epochs_requested": epochs,
        "batch": batch,
        "run_dir": str(run_dir),
        "weights": str(best),
        "elapsed_sec": time.time() - start,
        "params": params,
        "transfer": transfer,
        **read_best_epoch(run_dir),
        **eval_test(best),
    }
    json.dump(result, summary_path.open("w"), indent=2)
    print(f"[DONE] clahe_dcn seed={seed}: mAP50={result['test_map50']:.4f} core4={result['test_core4_map50']:.4f}")
    return result


def aggregate():
    records = [json.load(p.open()) for p in sorted(ART.glob("clahe_dcn_seed*.json"))]
    fields = ["test_precision", "test_recall", "test_map50", "test_map50_95", "test_core4_map50"]
    summary = {"clahe_dcn": {"n": len(records)}}
    for field in fields:
        vals = [r[field] for r in records if field in r]
        if vals:
            summary["clahe_dcn"][f"{field}_mean"] = statistics.mean(vals)
            summary["clahe_dcn"][f"{field}_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
    out = {"summary": summary, "records": records}
    json.dump(out, (ART / "clahe_dcn_summary.json").open("w"), indent=2)
    with (ART / "clahe_dcn_records.csv").open("w", newline="") as f:
        keys = sorted({k for r in records for k, v in r.items() if not isinstance(v, (list, dict))})
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows([{k: r.get(k) for k in keys} for r in records])
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--force-prepare", action="store_true")
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    prepare_dataset(force=args.force_prepare)
    if args.prepare_only:
        return
    for seed in args.seeds:
        train_one(seed, args.epochs, args.batch)
        aggregate()
    aggregate()


if __name__ == "__main__":
    main()
