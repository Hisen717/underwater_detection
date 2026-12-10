"""
B2 inference only – images already built in exp_results/duo_colorfix/
Runs PFE model on raw / gw / clahe / combined image sets.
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

ROOT     = Path(r'.')
CONV     = ROOT / 'duo_converted'
OUT      = ROOT / 'exp_results' / 'duo_colorfix'
IMG_DIR  = CONV / 'images' / 'test'           # raw DUO test images
MODEL    = ROOT / 'results/yolov8_dcn_pfe/pfe_final/weights/best.pt'

# --- also build combined (gw + clahe) if missing ---
def clahe_correction(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab2 = cv2.merge((cl.apply(l), a, b))
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

def gray_world(img):
    f = img.astype(np.float32)
    mu = f.mean()
    for c in range(3):
        m = f[:, :, c].mean()
        if m > 0:
            f[:, :, c] *= mu / m
    return np.clip(f, 0, 255).astype(np.uint8)

combined_dir = OUT / 'images_combined'
if not combined_dir.exists():
    combined_dir.mkdir(parents=True)
    imgs = list(IMG_DIR.glob('*.jpg')) + list(IMG_DIR.glob('*.png'))
    for p in imgs:
        img = cv2.imread(str(p))
        if img is not None:
            cv2.imwrite(str(combined_dir / p.name), clahe_correction(gray_world(img)))
    print(f'Built combined: {len(imgs)} images')

# --- build YAML files pointing at each image folder ---
orig_yaml = (CONV / 'data_duo.yaml').read_text(encoding='utf-8')
raw_dir_str = str(IMG_DIR).replace('\\', '/')

def make_yaml(tag, folder):
    yp = OUT / f'data_duo_{tag}.yaml'
    yp.write_text(
        orig_yaml.replace(raw_dir_str, str(folder).replace('\\', '/')),
        encoding='utf-8')
    return str(yp)

yamls = {
    'raw':      str(CONV / 'data_duo.yaml'),
    'gw':       make_yaml('gw',       OUT / 'images_gw'),
    'clahe':    make_yaml('clahe',    OUT / 'images_clahe'),
    'combined': make_yaml('combined', OUT / 'images_combined'),
}

# --- run inference ---
model   = YOLO(str(MODEL))
results = {}

for tag, yaml_p in yamls.items():
    print(f'\n=== {tag} ===')
    try:
        r = model.val(data=yaml_p, split='test', imgsz=640,
                      batch=8, conf=0.25, iou=0.5,
                      verbose=False, save=False, plots=False)
        per   = r.box.ap50.tolist() if hasattr(r.box, 'ap50') else []
        mAP50 = float(r.box.map50)
        core4 = float(np.mean(per[:4])) if len(per) >= 4 else mAP50
        results[tag] = {'mAP50': mAP50, 'core4': core4, 'per_cls': per}
        print(f'  mAP50={mAP50:.4f}  Core-4={core4:.4f}')
    except Exception as e:
        print(f'  ERROR: {e}')
        results[tag] = {'error': str(e)}

(OUT / 'colorfix_results.json').write_text(json.dumps(results, indent=2))
print('\n=== FINAL SUMMARY ===')
for t in ['raw', 'gw', 'clahe', 'combined']:
    v = results.get(t, {})
    print(f'  {t}: core4={v.get("core4", "ERR")}')

# --- bar chart ---
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

tags   = ['raw', 'gw', 'clahe', 'combined']
labels = ['Zero-shot\n(no correction)', 'Gray World\nWB', 'CLAHE', 'GW + CLAHE']
vals   = [results.get(t, {}).get('core4', 0) for t in tags]
colors = ['#d62728', '#ff9896', '#1f77b4', '#0a4f8c']

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(labels, vals, color=colors, edgecolor='k', linewidth=0.8, width=0.55)
for bar, v in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.004,
            f'{v:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
ax.axhline(vals[0], color='r', lw=1.2, ls='--', alpha=0.6, label='Zero-shot baseline')
ax.set_ylabel('Core-4 mAP@0.5  (DUO test set)', fontsize=12)
ax.set_ylim(0, max(max(vals) * 1.3, 0.15))
ax.legend(fontsize=10)
ax.grid(axis='y', alpha=0.4)
plt.tight_layout()
p = OUT / 'duo_colorfix_comparison.png'
fig.savefig(str(p), dpi=200, bbox_inches='tight')
shutil.copy2(str(p),
    str(ROOT / 'Paper_Draft_LaTeX' / 'figures' / 'duo_colorfix_comparison.png'))
plt.close()
print(f'Figure saved.')
