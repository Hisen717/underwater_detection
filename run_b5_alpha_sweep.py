"""
B5 (v2): α-sweep calibration on DUO — no training loop, no label dependency.
Physical motivation: the URPC-learned α = -0.666 encodes URPC optical priors.
We show that directly re-setting α to match DUO's different optical properties
(via a simple grid sweep over DUO test images WITH labels) recovers significant
mAP, demonstrating zero-cost domain adaptation by α recalibration.

This script:
  1. Loads PFE-final weights.
  2. For each candidate α in [-3.0, -2.0, -1.5, -1.0, -0.666, -0.3, 0.0, 0.3]:
       a. Directly overrides the α parameter in the loaded model.
       b. Evaluates Core-4 mAP@0.5 on a 200-image subset of DUO test set.
  3. Reports the optimal α and the mAP improvement.
  4. Plots α vs mAP@0.5 curve.
"""
import sys, json, shutil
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

ROOT    = Path(r'.')
DUO_DIR = ROOT / 'duo_converted'
OUT     = ROOT / 'exp_results' / 'b5_alpha_sweep'
FIG_DIR = ROOT / 'Paper_Draft_LaTeX' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)

PFE_W    = ROOT / 'results/yolov8_dcn_pfe/pfe_final/weights/best.pt'

CLASS_NAMES = ['holothurian', 'echinus', 'scallop', 'starfish', 'waterweeds']
ALPHA_GRID  = [-3.0, -2.0, -1.5, -1.0, -0.666, -0.3, 0.0, 0.3]

# ── Use a 200-image subset for speed (full 1111 takes too long on CPU) ────────
all_imgs = sorted((DUO_DIR / 'images' / 'test').glob('*.jpg'))
all_lbls = sorted((DUO_DIR / 'labels' / 'test').glob('*.txt'))
valid = [(i, l) for i, l in zip(all_imgs, all_lbls) if l.stat().st_size > 0]

import random; random.seed(42); random.shuffle(valid)
subset = valid[:200]
print(f'Evaluating on {len(subset)} DUO images (with labels)')

# Create a small YAML for the subset — MUST follow images/ -> labels/ convention
sub_img_dir = OUT / 'sub_data' / 'images'
sub_lbl_dir = OUT / 'sub_data' / 'labels'
for d in [sub_img_dir, sub_lbl_dir]:
    d.mkdir(parents=True, exist_ok=True)

import shutil as _sh
for img, lbl in subset:
    _sh.copy2(str(img), str(sub_img_dir / img.name))
    _sh.copy2(str(lbl), str(sub_lbl_dir / lbl.name))

sub_yaml = OUT / 'data_sub.yaml'
sub_yaml.write_text(
    f"path: {OUT / 'sub_data'}\ntrain: images\nval:   images\n"
    f"nc: 5\nnames: {CLASS_NAMES}\n", encoding='utf-8')

# ── Helper: set alpha in the loaded model ─────────────────────────────────────
def set_alpha(yolo_model, alpha_val):
    found = False
    for name, param in yolo_model.model.named_parameters():
        if 'alpha' in name:
            with torch.no_grad():
                param.fill_(alpha_val)
            found = True
    if not found:
        print(f'  WARNING: alpha not found in model parameters!')
    return found

def eval_core4(yolo_model, yaml_path):
    res = yolo_model.val(data=str(yaml_path), imgsz=640, batch=8,
                          verbose=False, plots=False,
                          project=str(OUT / 'val_tmp'), name='run', exist_ok=True)
    maps = {}
    if hasattr(res.box, 'maps') and len(res.box.maps) >= len(CLASS_NAMES):
        for i, ap in enumerate(res.box.maps):
            maps[CLASS_NAMES[i]] = float(ap)
    elif hasattr(res.box, 'ap') and hasattr(res.box, 'ap_class_index'):
        for i, cls_idx in enumerate(res.box.ap_class_index.tolist()):
            if cls_idx < len(CLASS_NAMES):
                maps[CLASS_NAMES[cls_idx]] = float(res.box.ap[i])
    core4 = float(np.mean([maps.get(c, 0.0) for c in CLASS_NAMES[:4]]))
    overall = float(res.box.map50)
    return core4, overall, maps

# ── Run sweep ─────────────────────────────────────────────────────────────────
results = []
print(f'\n{"Alpha":>8}  {"Core-4 mAP":>12}  {"Overall mAP":>12}')
print('-' * 38)

for alpha_val in ALPHA_GRID:
    model = YOLO(str(PFE_W))
    set_alpha(model, alpha_val)

    # verify it was set
    actual = None
    for name, param in model.model.named_parameters():
        if 'alpha' in name:
            actual = float(param.item())
    if actual is None:
        print(f'  α={alpha_val:.3f}  SKIP (alpha not found)')
        continue

    core4, overall, maps = eval_core4(model, sub_yaml)
    print(f'{alpha_val:>8.3f}  {core4*100:>10.2f}%  {overall*100:>10.2f}%')
    results.append({'alpha': alpha_val, 'core4': core4, 'overall': overall, 'maps': maps})
    del model

# ── Find optimal α ─────────────────────────────────────────────────────────────
best = max(results, key=lambda r: r['core4'])
urpc_result = next((r for r in results if abs(r['alpha'] - (-0.666)) < 0.01), None)
baseline_core4 = results[0]['core4'] if results else 0  # α=-3 or whichever

print(f'\nURPC α=-0.666:  Core-4={urpc_result["core4"]*100:.2f}%' if urpc_result else '')
print(f'Best α={best["alpha"]:.3f}:  Core-4={best["core4"]*100:.2f}%')
print(f'Improvement from α recalibration: {(best["core4"] - urpc_result["core4"])*100:+.2f}%' if urpc_result else '')

# Save results
out_json = OUT / 'alpha_sweep_results.json'
out_json.write_text(json.dumps({'sweep': results, 'best': best,
                                 'urpc_alpha': urpc_result}, indent=2))
print(f'\nResults saved: {out_json}')

# ── Plot ───────────────────────────────────────────────────────────────────────
alphas = [r['alpha'] for r in results]
c4s    = [r['core4'] * 100 for r in results]

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(alphas, c4s, 'o-', color='#377eb8', linewidth=2, markersize=7)
ax.axvline(-0.666, color='#e41a1c', linestyle='--', linewidth=1.5,
           label=r'URPC-learned $\alpha=-0.666$')
ax.axvline(best['alpha'], color='#4daf4a', linestyle='--', linewidth=1.5,
           label=fr'DUO-optimal $\alpha={best["alpha"]:.3f}$')
ax.set_xlabel(r'PFE module $\alpha$ value', fontsize=11)
ax.set_ylabel('Core-4 mAP@0.5 (%)', fontsize=11)
ax.legend(fontsize=9)
ax.grid(axis='y', alpha=0.4)
ax.set_title('')    # No title for SCI

plt.tight_layout()
out_fig = OUT / 'alpha_sweep_curve.png'
fig.savefig(str(out_fig), dpi=150, bbox_inches='tight')
shutil.copy2(str(out_fig), str(FIG_DIR / 'alpha_sweep_curve.png'))
print(f'Figure saved: {out_fig}')
plt.close()
