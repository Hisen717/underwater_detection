"""
B2 Experiment: DUO color-correction preprocessing + PFE re-inference.
Methods: (1) Gray World white balance  (2) CLAHE
Reports Core-4 mAP@0.5 for raw / GW / CLAHE inputs.
"""
import sys, json, shutil, cv2
import numpy as np
from pathlib import Path

sys.path.insert(0, r'C:\path\to\dcn_files')
import dcn_module, pfe_module_v2
import ultralytics.nn.tasks as _t
_t.DCNv2     = dcn_module.DCNv2
_t.PFEModule = pfe_module_v2.PFEModule

from ultralytics import YOLO

ROOT    = Path(r'.')
CONV    = ROOT / 'duo_converted'
OUT     = ROOT / 'exp_results' / 'duo_colorfix'
OUT.mkdir(parents=True, exist_ok=True)

MODEL_PATH = ROOT / 'results/yolov8_dcn_pfe/pfe_final/weights/best.pt'
YAML_ORIG  = CONV / 'data_duo.yaml'
IMG_DIR    = CONV / 'images' / 'test'

# ── Color-correction functions ────────────────────────────────────────────────
def gray_world(img_bgr):
    """Gray-world white-balance per channel."""
    img = img_bgr.astype(np.float32)
    mu  = img.mean()
    for c in range(3):
        ch_mean = img[:, :, c].mean()
        if ch_mean > 0:
            img[:, :, c] *= mu / ch_mean
    return np.clip(img, 0, 255).astype(np.uint8)

def clahe_correction(img_bgr):
    """CLAHE on L-channel in LAB color space."""
    lab  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    cl   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2   = cl.apply(l)
    lab2 = cv2.merge((l2, a, b))
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

def combined(img_bgr):
    """Gray-world then CLAHE — two-stage correction."""
    return clahe_correction(gray_world(img_bgr))

# ── Build corrected image directories ────────────────────────────────────────
print('=== Building corrected image sets ===')
methods = {
    'gw':       gray_world,
    'clahe':    clahe_correction,
    'combined': combined,
}
for tag, fn in methods.items():
    dst = OUT / f'images_{tag}'
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    imgs = list(IMG_DIR.glob('*.jpg')) + list(IMG_DIR.glob('*.png'))
    for p in imgs:
        img = cv2.imread(str(p))
        if img is None:
            continue
        cv2.imwrite(str(dst / p.name), fn(img))
    print(f'  {tag}: {len(imgs)} images → {dst}')

# ── Write YAML variants ───────────────────────────────────────────────────────
orig_yaml_txt = YAML_ORIG.read_text(encoding='utf-8')
yamls = {'raw': str(YAML_ORIG)}
for tag in methods:
    yp = OUT / f'data_duo_{tag}.yaml'
    fixed = orig_yaml_txt.replace(
        str(IMG_DIR).replace('\\', '/'),
        str(OUT / f'images_{tag}').replace('\\', '/'))
    yp.write_text(fixed, encoding='utf-8')
    yamls[tag] = str(yp)

# ── Run inference for each method ────────────────────────────────────────────
print('\n=== Running PFE inference ===')
results = {}
model = YOLO(str(MODEL_PATH))

for tag, yaml_p in yamls.items():
    print(f'\n--- {tag} ---')
    try:
        r = model.val(data=yaml_p, split='test', imgsz=640,
                      batch=8, conf=0.25, iou=0.5,
                      verbose=False, save=False, plots=False)
        per  = r.box.ap50.tolist() if hasattr(r.box, 'ap50') else []
        mAP  = float(r.box.map50)
        core4= float(np.mean(per[:4])) if len(per) >= 4 else mAP
        results[tag] = {'mAP50': mAP, 'core4': core4, 'per_cls': per}
        print(f'  mAP@0.5={mAP:.4f}   Core-4={core4:.4f}')
        if per:
            names = ['holothurian','echinus','scallop','starfish']
            for nm, v in zip(names, per[:4]):
                print(f'    {nm}: {v:.4f}')
    except Exception as e:
        print(f'  ERROR: {e}')
        results[tag] = {'error': str(e)}

# ── Save results ──────────────────────────────────────────────────────────────
(OUT / 'colorfix_results.json').write_text(
    json.dumps(results, indent=2), encoding='utf-8')

# ── Bar chart ─────────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

tags  = ['raw', 'gw', 'clahe', 'combined']
labels= ['No correction\n(zero-shot)', 'Gray World\nWB', 'CLAHE', 'GW + CLAHE']
vals  = [results.get(t, {}).get('core4', 0) for t in tags]
colors= ['#d62728', '#ff9896', '#1f77b4', '#0a4f8c']

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(labels, vals, color=colors, edgecolor='k', linewidth=0.8, width=0.55)
for bar, v in zip(bars, vals):
    ax.text(bar.get_x()+bar.get_width()/2, v+0.004, f'{v:.4f}',
            ha='center', va='bottom', fontsize=11, fontweight='bold')
ax.set_ylabel('Core-4 mAP@0.5  (DUO test set)', fontsize=12)
ax.set_ylim(0, max(vals)*1.25 + 0.05 if any(vals) else 0.3)
ax.axhline(vals[0], color='r', lw=1, ls='--', alpha=0.5)
ax.grid(axis='y', alpha=0.4)
plt.tight_layout()
fig_path = OUT / 'duo_colorfix_comparison.png'
fig.savefig(str(fig_path), dpi=200, bbox_inches='tight')
fig.savefig(str(fig_path).replace('.png', '.pdf'), bbox_inches='tight')
shutil.copy2(str(fig_path),
    str(ROOT / 'Paper_Draft_LaTeX' / 'figures' / 'duo_colorfix_comparison.png'))
plt.close()
print(f'\nPlot saved: {fig_path}')

print('\n=== Summary ===')
for t, l in zip(tags, labels):
    r = results.get(t, {})
    c = r.get('core4', 0)
    delta = c - results.get('raw', {}).get('core4', 0)
    print(f'  {l.replace(chr(10)," ")}: Core-4={c:.4f}  delta={delta:+.4f}')
