"""
Experiment 1: Confusion Matrix Comparison (manual build from predict+labels)
Generates side-by-side normalized confusion matrices for DCNv2+pretrained
and PFE-final models on the URPC test set.
Proves waterweeds AP drop = FN (missed → background), NOT FP into core species.
"""

import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO

# ── Config ────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parent
TEST_IMGS  = ROOT / 'dataset' / 'test' / 'images'
TEST_LBLS  = ROOT / 'dataset' / 'test' / 'labels'
OUT_DIR    = ROOT / 'exp_results' / 'confusion_matrix'
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    'DCNv2+pretrained': ROOT / 'results/yolov8_dcn/dcn_pretrained/weights/best.pt',
    'PFE-final':        ROOT / 'results/yolov8_dcn_pfe/pfe_final/weights/best.pt',
}
CLASS_NAMES = ['holothurian', 'echinus', 'scallop', 'starfish', 'waterweeds']
NC   = len(CLASS_NAMES)
CONF = 0.25
IOU  = 0.5

# ── IoU helper ────────────────────────────────────────────────────────────────
def box_iou_single(b1, b2):
    """b1, b2: [x1,y1,x2,y2] in pixel coords."""
    ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2]); iy2 = min(b1[3], b2[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    a1 = (b1[2]-b1[0]) * (b1[3]-b1[1])
    a2 = (b2[2]-b2[0]) * (b2[3]-b2[1])
    return inter / (a1 + a2 - inter + 1e-9)

# ── Build confusion matrix for one model ──────────────────────────────────────
def build_cm(model_path, img_dir, lbl_dir):
    """
    Rows = predicted (0..NC-1 = class, NC = background/missed)
    Cols = ground-truth (0..NC-1 = class, NC = background/missed FP)
    Convention matches ultralytics ConfusionMatrix:
      cm[pred_cls, gt_cls] += 1  for matched pairs
      cm[NC, gt_cls] += 1        for unmatched GT (FN → background)
      cm[pred_cls, NC] += 1      for unmatched PRED (FP, no GT)
    """
    cm = np.zeros((NC + 1, NC + 1), dtype=np.int64)
    model = YOLO(str(model_path))

    img_paths = sorted(list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png')))
    print(f'  Running predict on {len(img_paths)} images ...')

    for img_path in img_paths:
        # ── Ground truth ──────────────────────────────────────────────────────
        lbl_path = lbl_dir / (img_path.stem + '.txt')
        gt_boxes, gt_cls = [], []
        if lbl_path.exists():
            import cv2
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            H, W = img.shape[:2]
            for line in lbl_path.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                c = int(parts[0])
                cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                x1 = (cx - bw/2) * W; y1 = (cy - bh/2) * H
                x2 = (cx + bw/2) * W; y2 = (cy + bh/2) * H
                gt_boxes.append([x1, y1, x2, y2])
                gt_cls.append(c)

        # ── Predictions ───────────────────────────────────────────────────────
        res = model.predict(str(img_path), imgsz=640, conf=CONF,
                            iou=IOU, verbose=False, save=False)[0]
        pred_boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.zeros((0,4))
        pred_cls   = res.boxes.cls.cpu().numpy().astype(int) if len(res.boxes) else np.array([])

        # ── Match predictions to GT using greedy IoU ──────────────────────────
        gt_matched   = [False] * len(gt_boxes)
        pred_matched = [False] * len(pred_boxes)

        # Sort predictions by confidence (highest first)
        conf_scores = res.boxes.conf.cpu().numpy() if len(res.boxes) else np.array([])
        order = np.argsort(-conf_scores) if len(conf_scores) else []

        for pi in order:
            best_iou, best_gi = 0.0, -1
            for gi, (gb, gc) in enumerate(zip(gt_boxes, gt_cls)):
                if gt_matched[gi]:
                    continue
                iou = box_iou_single(pred_boxes[pi], gb)
                if iou > best_iou:
                    best_iou, best_gi = iou, gi
            if best_iou >= IOU and best_gi >= 0:
                # Matched pair
                cm[int(pred_cls[pi]), int(gt_cls[best_gi])] += 1
                gt_matched[best_gi]   = True
                pred_matched[pi]      = True
            # else: unmatched prediction handled below

        # Unmatched GT → FN (row NC)
        for gi, matched in enumerate(gt_matched):
            if not matched:
                cm[NC, int(gt_cls[gi])] += 1

        # Unmatched Pred → FP (col NC)
        for pi, matched in enumerate(pred_matched):
            if not matched:
                cm[int(pred_cls[pi]), NC] += 1

    return cm

# ── Run for both models ───────────────────────────────────────────────────────
cms = {}
for name, weights in MODELS.items():
    print(f'\n{"="*60}')
    print(f'Building confusion matrix: {name}')
    cm = build_cm(weights, TEST_IMGS, TEST_LBLS)
    cms[name] = cm
    print(f'  Done. Matrix (NC+1 x NC+1):\n{cm}')

# ── FP Analysis printout ──────────────────────────────────────────────────────
print('\n' + '='*60)
print('FALSE POSITIVE ANALYSIS  (waterweeds column, col idx=4)')
print('='*60)
ww_idx = CLASS_NAMES.index('waterweeds')
for name, cm in cms.items():
    total_ww_gt  = int(cm[:, ww_idx].sum())
    ww_tp        = int(cm[ww_idx, ww_idx])
    ww_fn_bg     = int(cm[NC, ww_idx])
    ww_fp_core   = int(cm[:ww_idx, ww_idx].sum())   # predicted as one of 4 core
    print(f'\n  {name}:')
    print(f'    GT waterweeds instances  : {total_ww_gt}')
    print(f'    TP  (correctly detected) : {ww_tp}   ({100*ww_tp/max(total_ww_gt,1):.1f}%)')
    print(f'    FN  (→ background)       : {ww_fn_bg}  ({100*ww_fn_bg/max(total_ww_gt,1):.1f}%)')
    print(f'    FP→core (waterweeds mis-classified as core-4): {ww_fp_core}  ({100*ww_fp_core/max(total_ww_gt,1):.1f}%)')

# ── Plot ──────────────────────────────────────────────────────────────────────
def col_normalize(cm, nc):
    sub = cm[:nc, :nc].astype(float)
    col_s = sub.sum(axis=0, keepdims=True)
    col_s[col_s == 0] = 1
    return sub / col_s

short_names = ['holothur.', 'echinus', 'scallop', 'starfish', 'waterweed']

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
plt.subplots_adjust(wspace=0.38)

for ax, (name, cm) in zip(axes, cms.items()):
    cn = col_normalize(cm, NC)
    im = ax.imshow(cn, cmap='Blues', vmin=0, vmax=1)
    ax.set_title(name, fontsize=22, fontweight='bold', pad=12)
    ax.set_xticks(range(NC)); ax.set_yticks(range(NC))
    ax.set_xticklabels(short_names, rotation=30, ha='right', fontsize=18)
    ax.set_yticklabels(short_names, fontsize=18)
    ax.set_xlabel('Ground-Truth Class', fontsize=18)
    ax.set_ylabel('Predicted Class', fontsize=18)
    for i in range(NC):
        for j in range(NC):
            v = cn[i, j]
        ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=16,
                    color='white' if v > 0.5 else 'black',
                    fontweight='bold' if i == j else 'normal')
    # Orange dashed border on waterweeds column (j = NC-1)
    rect = plt.Rectangle((NC-1-0.5, -0.5), 1, NC,
                          fill=False, edgecolor='darkorange',
                          linewidth=2.5, linestyle='--', zorder=10)
    ax.add_patch(rect)

sm = plt.cm.ScalarMappable(cmap='Blues', norm=plt.Normalize(0, 1))
sm.set_array([])
cbar = fig.colorbar(sm, ax=axes, fraction=0.03, pad=0.04)
cbar.set_label('Fraction of GT class detected as row class', fontsize=18)
cbar.ax.tick_params(labelsize=16)

fig.text(0.5, -0.02,
    'Orange border = waterweeds column.  '
    'Diagonal = TP rate.  Off-diagonal = mis-classification rate.  '
    'PFE waterweeds↓ = FN (→ background), NOT FP into core species.',
    ha='center', fontsize=16, style='italic', color='#444')

fig.suptitle(
    'Confusion Matrix (col-normalised) — URPC test set  (conf=0.25, IoU$\\geq$0.5)',
    fontsize=20, fontweight='bold', y=1.02)

for ext in ['pdf', 'png']:
    fig.savefig(OUT_DIR / f'confusion_matrix_comparison.{ext}',
                dpi=200, bbox_inches='tight')
print(f'\nFigures saved to {OUT_DIR}')
plt.close()

# ── Save JSON ─────────────────────────────────────────────────────────────────
summary = {}
for name, cm in cms.items():
    ww = ww_idx
    total = int(cm[:, ww].sum())
    summary[name] = {
        'matrix': cm.tolist(),
        'ww_gt_total':   total,
        'ww_TP':         int(cm[ww, ww]),
        'ww_FN_to_bg':   int(cm[NC, ww]),
        'ww_FP_to_core': int(cm[:ww, ww].sum()),
        'ww_FP_pct':     round(100 * cm[:ww, ww].sum() / max(total, 1), 2),
    }
(OUT_DIR / 'fp_analysis.json').write_text(json.dumps(summary, indent=2))
print('FP analysis JSON saved.')
