"""
B6: YOLOv10m baseline on URPC — modern SOTA comparison.
Trains YOLOv10m with identical hyper-parameters to the YOLOv8m baseline.
Reports Core-4 mAP@0.5 and Overall mAP@0.5.
"""
import sys, json, shutil
import numpy as np
from pathlib import Path

import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ultralytics import YOLO

ROOT    = Path(r'.')
OUT     = ROOT / 'exp_results' / 'b6_yolov10'
FIG_DIR = ROOT / 'Paper_Draft_LaTeX' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)

DATA_YAML = ROOT / 'data_local.yaml'
CLASS_NAMES = ['holothurian', 'echinus', 'scallop', 'starfish', 'waterweeds']

print('=== B6: YOLOv10m URPC training ===')
print(f'Data: {DATA_YAML}')

model = YOLO('yolov10m.pt')   # downloads pretrained COCO weights automatically

results = model.train(
    data       = str(DATA_YAML),
    epochs     = 100,
    imgsz      = 640,
    batch      = 16,
    lr0        = 0.01,
    lrf        = 0.01,
    momentum   = 0.937,
    weight_decay = 5e-4,
    warmup_epochs = 3,
    cos_lr     = True,
    augment    = True,
    mosaic     = 1.0,
    mixup      = 0.0,
    copy_paste = 0.0,
    degrees    = 0.0,
    translate  = 0.1,
    scale      = 0.5,
    flipud     = 0.0,
    fliplr     = 0.5,
    hsv_h      = 0.015,
    hsv_s      = 0.7,
    hsv_v      = 0.4,
    plots      = False,
    verbose    = False,
    project    = str(OUT),
    name       = 'yolov10m_urpc',
    exist_ok   = True,
    save       = True,
    patience   = 20,
    pretrained = True,
    device     = 0,
)

# ── Evaluate ─────────────────────────────────────────────────────────────────
best_weights = OUT / 'yolov10m_urpc' / 'weights' / 'best.pt'
model_eval   = YOLO(str(best_weights))
val_res = model_eval.val(data=str(DATA_YAML), imgsz=640, batch=8,
                          verbose=False, plots=False,
                          project=str(OUT/'val'), name='run', exist_ok=True)

maps = {}
if hasattr(val_res.box, 'maps'):
    for i, ap in enumerate(val_res.box.maps):
        maps[CLASS_NAMES[i]] = float(ap)
else:
    for i, cls_idx in enumerate(val_res.box.ap_class_index.tolist()):
        maps[CLASS_NAMES[cls_idx]] = float(val_res.box.ap[i])

core4   = np.mean([maps.get(c, 0.0) for c in CLASS_NAMES[:4]])
overall = float(val_res.box.map50)
print(f'\nYOLOv10m  Core-4 mAP@0.5: {core4*100:.2f}%')
print(f'YOLOv10m  Overall mAP@0.5: {overall*100:.2f}%')
print('Per-class:')
for c, v in maps.items():
    print(f'  {c}: {v*100:.2f}%')

out_json = OUT / 'yolov10_results.json'
out_json.write_text(json.dumps({'core4': core4, 'overall': overall,
                                 'per_class': maps}, indent=2))
print(f'Results saved: {out_json}')
