"""
B5: α-only calibration on DUO.
Freeze ALL network parameters except the single α scalar in PFEModule.
Calibrate on 50 randomly-sampled DUO images WITH labels.
Evaluate Core-4 mAP before vs after on remaining 1061 images.
"""
import sys, json, shutil, random
import numpy as np
from pathlib import Path

sys.path.insert(0, r'C:\path\to\dcn_files')
import dcn_module, pfe_module_v2
import ultralytics.nn.tasks as _t
_t.DCNv2     = dcn_module.DCNv2
_t.PFEModule = pfe_module_v2.PFEModule

import torch
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ultralytics import YOLO

ROOT     = Path(r'.')
DUO_DIR  = ROOT / 'duo_converted'
OUT      = ROOT / 'exp_results' / 'b5_alpha_cal'
FIG_DIR  = ROOT / 'Paper_Draft_LaTeX' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)

PFE_W    = ROOT / 'results/yolov8_dcn_pfe/pfe_final/weights/best.pt'

CAL_K    = 50    # calibration images
CAL_EPOCHS = 30
CAL_LR   = 5e-4

CLASS_NAMES = ['holothurian', 'echinus', 'scallop', 'starfish', 'waterweeds']
CORE4_IDX   = [0, 1, 2, 3]

# ── Step 1: split DUO test images into cal / eval ────────────────────────────
all_imgs = sorted((DUO_DIR / 'images' / 'test').glob('*.jpg'))
all_lbls = sorted((DUO_DIR / 'labels' / 'test').glob('*.txt'))
# keep only images with non-empty labels
valid = [(i, l) for i, l in zip(all_imgs, all_lbls) if l.stat().st_size > 0]
print(f'Valid labeled DUO images: {len(valid)}')

random.seed(42)
random.shuffle(valid)
cal_set  = valid[:CAL_K]
eval_set = valid[CAL_K:]
print(f'Calibration: {len(cal_set)}  |  Evaluation: {len(eval_set)}')

# ── Step 2: create calibration YAML ─────────────────────────────────────────
cal_img_dir = OUT / 'cal_images'
cal_lbl_dir = OUT / 'cal_labels'
eval_img_dir = OUT / 'eval_images'
eval_lbl_dir = OUT / 'eval_labels'
for d in [cal_img_dir, cal_lbl_dir, eval_img_dir, eval_lbl_dir]:
    d.mkdir(exist_ok=True)

import shutil as _sh
for img, lbl in cal_set:
    _sh.copy2(str(img), str(cal_img_dir / img.name))
    _sh.copy2(str(lbl), str(cal_lbl_dir / lbl.name))
for img, lbl in eval_set:
    _sh.copy2(str(img), str(eval_img_dir / img.name))
    _sh.copy2(str(lbl), str(eval_lbl_dir / lbl.name))

# Write YAMLs
cal_yaml = OUT / 'data_cal.yaml'
cal_yaml.write_text(
    f"path: {OUT}\ntrain: cal_images\nval:   cal_images\n"
    f"nc: 5\nnames: {CLASS_NAMES}\n", encoding='utf-8')

eval_yaml = OUT / 'data_eval.yaml'
eval_yaml.write_text(
    f"path: {OUT}\ntrain: eval_images\nval:   eval_images\n"
    f"nc: 5\nnames: {CLASS_NAMES}\n", encoding='utf-8')

# ── Step 3: zero-shot baseline (before calibration) ─────────────────────────
print('\n=== Before calibration (zero-shot) ===')
model_before = YOLO(str(PFE_W))
res_before = model_before.val(data=str(eval_yaml), imgsz=640, batch=8,
                               verbose=False, plots=False,
                               project=str(OUT/'val_before'), name='run', exist_ok=True)
ap_per_class_before = res_before.box.ap_class_index.tolist() if hasattr(res_before.box, 'ap_class_index') else []
# Extract per-class AP50
maps_before = {}
if hasattr(res_before.box, 'maps'):
    for i, ap in enumerate(res_before.box.maps):
        maps_before[CLASS_NAMES[i]] = float(ap)
else:
    for i, cls_idx in enumerate(res_before.box.ap_class_index.tolist()):
        maps_before[CLASS_NAMES[cls_idx]] = float(res_before.box.ap[i])

core4_before = np.mean([maps_before.get(c, 0.0) for c in CLASS_NAMES[:4]])
overall_before = float(res_before.box.map50)
print(f'Core-4 mAP@0.5 before: {core4_before*100:.2f}%')
print(f'Overall mAP@0.5 before: {overall_before*100:.2f}%')
alpha_before = None
for n, p in model_before.model.named_parameters():
    if 'alpha' in n:
        alpha_before = float(p.item())
        print(f'α before calibration: {alpha_before:.4f}')
del model_before

# ── Step 4: α-only calibration ───────────────────────────────────────────────
print('\n=== α-only calibration ===')
model_cal = YOLO(str(PFE_W))

# Freeze ALL parameters
for name, param in model_cal.model.named_parameters():
    param.requires_grad_(False)

# Unfreeze ONLY alpha in PFEModule
alpha_params = []
for name, param in model_cal.model.named_parameters():
    if 'alpha' in name:
        param.requires_grad_(True)
        alpha_params.append((name, param))
        print(f'  Unfrozen: {name}  shape={param.shape}  initial={param.item():.4f}')

if not alpha_params:
    print('ERROR: alpha parameter not found!')
    sys.exit(1)

print(f'Total trainable params: {sum(p.numel() for _, p in alpha_params)}  (should be 1)')

# Train (only α will be updated)
model_cal.train(
    data=str(cal_yaml),
    epochs=CAL_EPOCHS,
    imgsz=640,
    batch=4,
    lr0=CAL_LR,
    lrf=0.1,
    optimizer='Adam',
    weight_decay=0.0,
    warmup_epochs=0,
    plots=False,
    verbose=False,
    project=str(OUT / 'cal_run'),
    name='run',
    exist_ok=True,
    save=True,
    patience=0,
)

# Read α after calibration
alpha_after = None
for name, param in model_cal.model.named_parameters():
    if 'alpha' in name:
        alpha_after = float(param.item())
        print(f'α after calibration: {alpha_after:.4f}')

# ── Step 5: evaluate after calibration ──────────────────────────────────────
print('\n=== After calibration ===')
res_after = model_cal.val(data=str(eval_yaml), imgsz=640, batch=8,
                           verbose=False, plots=False,
                           project=str(OUT/'val_after'), name='run', exist_ok=True)
maps_after = {}
if hasattr(res_after.box, 'maps'):
    for i, ap in enumerate(res_after.box.maps):
        maps_after[CLASS_NAMES[i]] = float(ap)
else:
    for i, cls_idx in enumerate(res_after.box.ap_class_index.tolist()):
        maps_after[CLASS_NAMES[cls_idx]] = float(res_after.box.ap[i])

core4_after  = np.mean([maps_after.get(c, 0.0) for c in CLASS_NAMES[:4]])
overall_after = float(res_after.box.map50)
print(f'Core-4 mAP@0.5 after: {core4_after*100:.2f}%')
print(f'Overall mAP@0.5 after: {overall_after*100:.2f}%')

# ── Step 6: plot results ─────────────────────────────────────────────────────
results = {
    'alpha_before': alpha_before,
    'alpha_after': alpha_after,
    'core4_before': core4_before,
    'core4_after': core4_after,
    'overall_before': overall_before,
    'overall_after': overall_after,
    'maps_before': maps_before,
    'maps_after': maps_after,
    'cal_k': CAL_K,
    'cal_epochs': CAL_EPOCHS,
}
(OUT / 'alpha_cal_results.json').write_text(json.dumps(results, indent=2))
print('\n' + json.dumps(results, indent=2))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

# Left: bar chart Core-4 before/after
ax = axes[0]
cats = CLASS_NAMES[:4]
x = np.arange(len(cats))
w = 0.35
b_vals = [maps_before.get(c, 0.0)*100 for c in cats]
a_vals = [maps_after.get(c, 0.0)*100 for c in cats]
ax.bar(x - w/2, b_vals, w, label=f'Before (α={alpha_before:.3f})', color='#4393c3')
ax.bar(x + w/2, a_vals, w, label=f'After  (α={alpha_after:.3f})', color='#d6604d')
ax.set_xticks(x); ax.set_xticklabels(cats, rotation=15, ha='right', fontsize=9)
ax.set_ylabel('AP@0.5 (%)'); ax.set_ylim(0, 30)
ax.axhline(0, color='k', linewidth=0.5)
ax.legend(fontsize=8)
ax.set_title(f'Per-class AP on DUO eval ({len(eval_set)} images)', fontsize=9)

# Right: Core-4 comparison
ax2 = axes[1]
labels = [f'Zero-shot\n(α={alpha_before:.3f})', f'α-calibrated\n(α={alpha_after:.3f},\nK={CAL_K})']
vals   = [core4_before*100, core4_after*100]
colors = ['#4393c3', '#d6604d']
bars = ax2.bar(labels, vals, color=colors, width=0.4)
for bar, v in zip(bars, vals):
    ax2.text(bar.get_x()+bar.get_width()/2, v+0.2, f'{v:.2f}%', ha='center', va='bottom', fontsize=10)
ax2.set_ylabel('Core-4 mAP@0.5 (%)')
ax2.set_ylim(0, max(vals)*2 + 1)
ax2.set_title('Core-4 mAP: zero-shot vs α-calibration', fontsize=9)

plt.tight_layout()
out_fig = OUT / 'alpha_calibration_comparison.png'
fig.savefig(str(out_fig), dpi=150, bbox_inches='tight')
shutil.copy2(str(out_fig), str(FIG_DIR / 'alpha_calibration_comparison.png'))
print(f'\nFigure saved: {out_fig}')
plt.close()
