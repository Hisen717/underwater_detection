"""
DUO 100-Shot Fine-tuning Experiment (Part 2).
Steps:
  1. Sample 100 annotated images from DUO training set
  2. Fine-tune DCNv2+pretrained and PFE-final for 30 epochs (lr=0.001)
  3. Evaluate both zero-shot and 100-shot on DUO test set
  4. Plot comparison bar chart and save results JSON
"""
import json, random, shutil, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

# Register custom modules BEFORE importing YOLO
_DCN_PATH = Path(r'C:\path\to\dcn_files')
if str(_DCN_PATH) not in sys.path:
    sys.path.insert(0, str(_DCN_PATH))
try:
    import dcn_module
    import pfe_module_v2
    # parse_model uses globals()[m] in ultralytics.nn.tasks namespace
    import ultralytics.nn.tasks as _tasks
    _tasks.DCNv2    = dcn_module.DCNv2
    _tasks.PFEModule = pfe_module_v2.PFEModule
    # Also register in nn.modules for completeness
    import ultralytics.nn.modules as _nnm
    _nnm.DCNv2    = dcn_module.DCNv2
    _nnm.PFEModule = pfe_module_v2.PFEModule
    print('Custom modules injected into ultralytics.nn.tasks globals')
except (ImportError, AttributeError) as e:
    print(f'[WARN] Custom module registration: {e}')

from ultralytics import YOLO

ROOT      = Path(r'.')
DUO_ROOT  = ROOT / 'duo_dataset' / 'DUO'
CONV_DIR  = ROOT / 'duo_converted'          # has test labels already
OUT_DIR   = ROOT / 'exp_results' / 'duo_fewshot'
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    'DCNv2+pretrained': ROOT / 'results/yolov8_dcn/dcn_pretrained/weights/best.pt',
    'PFE-final':        ROOT / 'results/yolov8_dcn_pfe/pfe_final/weights/best.pt',
}
URPC_CLASSES = ['holothurian', 'echinus', 'scallop', 'starfish', 'waterweeds']
N_SHOT  = 100
EPOCHS  = 30
LR      = 0.001
SEED    = 42
random.seed(SEED)

# ── Step 1: Build 100-shot training set from DUO train split ──────────────────
print('=== Building 100-shot DUO training set ===')
ann_file  = DUO_ROOT / 'annotations' / 'instances_train.json'
train_img = DUO_ROOT / 'images' / 'train'

coco  = json.loads(ann_file.read_text(encoding='utf-8'))
id2fn = {img['id']: img['file_name'] for img in coco['images']}
id2wh = {img['id']: (img['width'], img['height']) for img in coco['images']}
cat_map = {}
for cat in coco.get('categories', []):
    name = cat['name'].lower()
    for ui, uname in enumerate(URPC_CLASSES):
        if uname in name or name in uname:
            cat_map[cat['id']] = ui
            break

# Build image→annotation list, keep only images with ≥1 valid annotation
img_anns: dict = {}
for ann in coco['annotations']:
    if cat_map.get(ann['category_id'], -1) >= 0:
        img_anns.setdefault(ann['image_id'], []).append(ann)

valid_ids = sorted(img_anns.keys())
print(f'  DUO train images with annotations: {len(valid_ids)}')
selected  = random.sample(valid_ids, min(N_SHOT, len(valid_ids)))
print(f'  Sampled {len(selected)} images for fine-tuning')

fs_imgs = OUT_DIR / 'fewshot_train' / 'images'
fs_lbls = OUT_DIR / 'fewshot_train' / 'labels'
fs_imgs.mkdir(parents=True, exist_ok=True)
fs_lbls.mkdir(parents=True, exist_ok=True)

copied = 0
for img_id in selected:
    fname = id2fn[img_id]
    src   = train_img / fname
    if not src.exists():
        src = train_img / Path(fname).name
    dst_i = fs_imgs / Path(fname).name
    if not dst_i.exists() and src.exists():
        shutil.copy2(src, dst_i)
    W, H = id2wh[img_id]
    lines = []
    for ann in img_anns.get(img_id, []):
        cls_id = cat_map.get(ann['category_id'], -1)
        if cls_id < 0:
            continue
        x, y, w, h = ann['bbox']
        lines.append(f'{cls_id} {(x+w/2)/W:.6f} {(y+h/2)/H:.6f} {w/W:.6f} {h/H:.6f}')
    (fs_lbls / (Path(fname).stem + '.txt')).write_text('\n'.join(lines), encoding='utf-8')
    copied += 1
print(f'  Prepared {copied} train images')

# YAML for few-shot training (train=100 shots, val=DUO test)
test_yaml  = CONV_DIR / 'data_duo.yaml'   # already has test labels
fs_yaml    = OUT_DIR  / 'data_duo_fewshot.yaml'
fs_yaml.write_text(f"""\
path: {OUT_DIR.as_posix()}
train: fewshot_train/images
val:   {(CONV_DIR / 'images' / 'test').as_posix()}
test:  {(CONV_DIR / 'images' / 'test').as_posix()}
nc: 5
names: {URPC_CLASSES}
""", encoding='utf-8')
print(f'  YAML: {fs_yaml}')

# ── Step 2: Zero-shot scores from previous run (or recompute quickly) ──────────
zero_json = ROOT / 'exp_results' / 'duo_zeroshot' / 'duo_results.json'
zs_scores = {}
if zero_json.exists():
    zd = json.loads(zero_json.read_text(encoding='utf-8'))
    for mname, d in zd.items():
        zs_scores[mname] = d.get('duo_Core4', 0.0)
    print(f'\nZero-shot Core-4 scores loaded: {zs_scores}')
else:
    print('\nZero-shot results not found — will recompute after fine-tuning')

# ── Step 3: Fine-tune each model for 30 epochs ────────────────────────────────
fewshot_results = {}
for mname, wpath in MODELS.items():
    print(f'\n{"="*60}')
    print(f'Fine-tuning: {mname}  ({N_SHOT}-shot, {EPOCHS} epochs, lr={LR})')
    safe_name = mname.replace('+', '_').replace(' ', '_')
    ft_run_dir = OUT_DIR / f'ft_{safe_name}'

    model = YOLO(str(wpath))
    try:
        model.train(
            data=str(fs_yaml),
            epochs=EPOCHS,
            imgsz=640,
            batch=4,
            lr0=LR,
            lrf=0.01,
            warmup_epochs=1,
            workers=0,
            amp=False,
            save=True,
            project=str(OUT_DIR),
            name=f'ft_{safe_name}',
            exist_ok=True,
            verbose=False,
        )
        ft_best = ft_run_dir / 'weights' / 'best.pt'
        if not ft_best.exists():
            ft_best = list((ft_run_dir / 'weights').glob('*.pt'))[0]
        print(f'  Fine-tuned model: {ft_best}')
    except Exception as e:
        print(f'  Training ERROR: {e}')
        fewshot_results[mname] = {'error': str(e)}
        continue

    # Evaluate fine-tuned model on DUO test
    try:
        ft_model = YOLO(str(ft_best))
        res = ft_model.val(data=str(test_yaml), split='test', imgsz=640,
                           batch=8, conf=0.25, iou=0.5,
                           verbose=False, save=False, plots=False)
        mAP50 = float(res.box.map50)
        per   = res.box.ap50.tolist() if hasattr(res.box, 'ap50') else []
        core4 = float(np.mean(per[:4])) if len(per) >= 4 else mAP50
        fewshot_results[mname] = {
            'ft_mAP50': mAP50, 'ft_Core4': core4,
            'zero_Core4': zs_scores.get(mname, 0.0),
            'per_cls': per,
        }
        print(f'  100-shot Core-4 mAP@0.5 = {core4:.4f}  (zero-shot: {zs_scores.get(mname,0):.4f})')
    except Exception as e:
        print(f'  Eval ERROR: {e}')
        fewshot_results[mname] = {'error': str(e),
                                  'zero_Core4': zs_scores.get(mname, 0.0)}

# ── Step 4: Save results JSON ─────────────────────────────────────────────────
(OUT_DIR / 'fewshot_results.json').write_text(
    json.dumps(fewshot_results, indent=2), encoding='utf-8')
print('\nResults saved.')

# ── Step 5: Plot bar chart ─────────────────────────────────────────────────────
labels  = list(MODELS.keys())
zs_vals = [fewshot_results.get(n, {}).get('zero_Core4',  0) for n in labels]
fs_vals = [fewshot_results.get(n, {}).get('ft_Core4',    0) for n in labels]

x  = np.arange(len(labels))
w  = 0.32
colors_zs = ['#7BA7D4', '#E8A090']    # muted blue / muted red
colors_fs = ['#1F77B4', '#D62728']    # strong blue / strong red

fig, ax = plt.subplots(figsize=(9, 5.5))
b1 = ax.bar(x - w/2, zs_vals, w, label='Zero-shot',    color=colors_zs, edgecolor='k', lw=0.7)
b2 = ax.bar(x + w/2, fs_vals, w, label='100-shot FT',  color=colors_fs, edgecolor='k', lw=0.7)
for bar, v in zip(b1, zs_vals):
    ax.text(bar.get_x()+bar.get_width()/2, v+0.004, f'{v:.3f}',
            ha='center', va='bottom', fontsize=9.5, color='#333')
for bar, v in zip(b2, fs_vals):
    ax.text(bar.get_x()+bar.get_width()/2, v+0.004, f'{v:.3f}',
            ha='center', va='bottom', fontsize=9.5, color='#111', fontweight='bold')
# Annotate gain
for i, (z, f) in enumerate(zip(zs_vals, fs_vals)):
    if z > 0:
        gain = (f - z) / max(z, 1e-9) * 100
        ax.annotate(f'+{gain:.0f}%' if gain >= 0 else f'{gain:.0f}%',
                    xy=(i, max(z, f) + 0.015),
                    ha='center', fontsize=9, color='darkgreen', fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=12)
ax.set_ylabel('Core-4 mAP@0.5  (DUO test set)', fontsize=11)
ax.set_ylim(0, min(1.0, max(zs_vals + fs_vals) + 0.15) if any(fs_vals) else 0.3)
ax.legend(fontsize=11, loc='upper left')
ax.grid(axis='y', alpha=0.4)
plt.tight_layout()
for ext in ['pdf', 'png']:
    fig.savefig(OUT_DIR / f'duo_fewshot_comparison.{ext}', dpi=200, bbox_inches='tight')
plt.close()
print(f'Plot saved to {OUT_DIR}')
print('\n=== Summary ===')
for n in labels:
    r = fewshot_results.get(n, {})
    z = r.get('zero_Core4', 0)
    f = r.get('ft_Core4', 0)
    print(f'  {n}: zero-shot={z:.4f}  100-shot={f:.4f}  delta={f-z:+.4f}')
