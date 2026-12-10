"""
Experiment 2: Zero-Shot Cross-Dataset Generalisation (DUO dataset)
Extracts DUO.zip, aligns class labels to URPC schema, then runs
both DCNv2+pretrained and PFE-final in zero-shot inference on DUO test set.
Key claim: PFE drops less mAP vs Baseline => stronger cross-domain robustness.
"""

import os, json, shutil, zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ultralytics import YOLO

# ── Config ────────────────────────────────────────────────────────────────────
ROOT       = Path(r'.')
DUO_ZIP    = Path(r'C:\path\to\DUO.zip')
DUO_DIR    = ROOT / 'duo_dataset'
OUT_DIR    = ROOT / 'exp_results' / 'duo_zeroshot'
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    'DCNv2+pretrained': ROOT / 'results/yolov8_dcn/dcn_pretrained/weights/best.pt',
    'PFE-final':        ROOT / 'results/yolov8_dcn_pfe/pfe_final/weights/best.pt',
}

# URPC class ordering (must match model training)
URPC_CLASSES = ['holothurian', 'echinus', 'scallop', 'starfish', 'waterweeds']

# ── Step 1: Extract DUO ───────────────────────────────────────────────────────
if not DUO_DIR.exists():
    print(f'Extracting {DUO_ZIP} → {DUO_DIR} ...')
    DUO_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(DUO_ZIP, 'r') as zf:
        zf.extractall(DUO_DIR)
    print('Extraction complete.')
else:
    print(f'DUO already extracted at {DUO_DIR}')

# ── Step 2: Inspect DUO structure ────────────────────────────────────────────
print('\n=== DUO directory structure (top-level) ===')
for item in sorted(DUO_DIR.rglob('*'))[:40]:
    if item.is_file():
        print(f'  {item.relative_to(DUO_DIR)}')

# Find YAML / class definition files
yaml_files  = list(DUO_DIR.rglob('*.yaml')) + list(DUO_DIR.rglob('*.yml'))
print(f'\nYAML files found: {yaml_files}')

# Find annotation files to infer classes
label_files = list(DUO_DIR.rglob('*.txt'))
print(f'Label txt files : {len(label_files)}')
image_files  = list(DUO_DIR.rglob('*.jpg')) + list(DUO_DIR.rglob('*.png'))
print(f'Image files     : {len(image_files)}')

# ── Step 3: Load DUO YAML or infer class list ─────────────────────────────────
import yaml as pyyaml

duo_yaml_path = None
duo_classes   = None

for yf in yaml_files:
    try:
        with open(yf) as f:
            cfg = pyyaml.safe_load(f)
        if 'names' in cfg:
            duo_classes   = cfg['names']
            duo_yaml_path = yf
            print(f'\nFound DUO YAML: {yf}')
            print(f'DUO classes: {duo_classes}')
            break
    except Exception as e:
        print(f'  Could not parse {yf}: {e}')

if duo_classes is None:
    # Try to infer from label IDs
    class_ids = set()
    for lf in label_files[:200]:
        for line in lf.read_text(errors='ignore').splitlines():
            parts = line.strip().split()
            if parts:
                try:
                    class_ids.add(int(parts[0]))
                except ValueError:
                    pass
    max_id = max(class_ids) if class_ids else -1
    print(f'\nNo YAML found. Inferred class IDs from labels: {sorted(class_ids)}')
    # Common DUO class mapping (4-class version):
    # 0=holothurian, 1=echinus, 2=scallop, 3=starfish
    if max_id <= 3:
        duo_classes = ['holothurian', 'echinus', 'scallop', 'starfish']
    else:
        duo_classes = [f'class_{i}' for i in range(max_id + 1)]
    print(f'Assumed DUO classes: {duo_classes}')

# ── Step 4: Build class mapping DUO → URPC ────────────────────────────────────
# Map each DUO class index to URPC class index (-1 = skip/ignore)
duo_to_urpc = {}
for duo_idx, duo_name in enumerate(duo_classes):
    duo_name_lower = duo_name.lower().strip()
    # Direct match or partial match
    matched = -1
    for urpc_idx, urpc_name in enumerate(URPC_CLASSES):
        if duo_name_lower == urpc_name or urpc_name in duo_name_lower or duo_name_lower in urpc_name:
            matched = urpc_idx
            break
    duo_to_urpc[duo_idx] = matched
    status = URPC_CLASSES[matched] if matched >= 0 else '--- SKIPPED ---'
    print(f'  DUO class {duo_idx} ({duo_name}) → URPC class {matched} ({status})')

# ── Step 5: Convert DUO labels to URPC class IDs ─────────────────────────────
# Find test split (look for test/images or val/images folder)
test_img_dirs = (list(DUO_DIR.rglob('test/images')) +
                 list(DUO_DIR.rglob('val/images')) +
                 list(DUO_DIR.rglob('test')) +
                 list(DUO_DIR.rglob('valid/images')))

# Prefer dirs that actually contain images
test_img_dirs = [d for d in test_img_dirs if d.is_dir() and
                 (len(list(d.glob('*.jpg'))) + len(list(d.glob('*.png')))) > 0]

if not test_img_dirs:
    # If no explicit test split, use all images
    all_img = list(DUO_DIR.rglob('*.jpg')) + list(DUO_DIR.rglob('*.png'))
    print(f'\nNo test split found, using all {len(all_img)} images.')
    test_img_dir = DUO_DIR / '_all_images_'
    test_img_dir.mkdir(exist_ok=True)
    test_lbl_dir = DUO_DIR / '_all_labels_'
    test_lbl_dir.mkdir(exist_ok=True)
    for img in all_img:
        if not (test_img_dir / img.name).exists():
            shutil.copy2(img, test_img_dir / img.name)
else:
    test_img_dir = test_img_dirs[0]
    print(f'\nUsing test split: {test_img_dir}')

n_imgs = len(list(test_img_dir.glob('*.jpg'))) + len(list(test_img_dir.glob('*.png')))
print(f'Test images: {n_imgs}')

# Build converted label directory
conv_lbl_dir = ROOT / 'duo_dataset_converted' / 'labels' / 'test'
conv_img_dir = ROOT / 'duo_dataset_converted' / 'images' / 'test'
conv_lbl_dir.mkdir(parents=True, exist_ok=True)
conv_img_dir.mkdir(parents=True, exist_ok=True)

# Find label directory corresponding to test images
def find_label_dir(img_dir: Path) -> Path:
    """Locate label directory by replacing 'images' with 'labels' in path."""
    parts = list(img_dir.parts)
    for i, p in enumerate(parts):
        if p == 'images':
            parts[i] = 'labels'
            return Path(*parts)
    # Fallback: sibling 'labels' dir
    return img_dir.parent / 'labels'

orig_lbl_dir = find_label_dir(test_img_dir)
print(f'Label dir: {orig_lbl_dir}  (exists: {orig_lbl_dir.exists()})')

skipped_imgs = 0
converted = 0
for img_path in (list(test_img_dir.glob('*.jpg')) + list(test_img_dir.glob('*.png'))):
    # Symlink / copy image
    dst_img = conv_img_dir / img_path.name
    if not dst_img.exists():
        shutil.copy2(img_path, dst_img)

    # Convert label
    lbl_path = orig_lbl_dir / (img_path.stem + '.txt')
    dst_lbl  = conv_lbl_dir / (img_path.stem + '.txt')
    if dst_lbl.exists():
        converted += 1
        continue
    if not lbl_path.exists():
        dst_lbl.write_text('')   # no annotations → empty label
        skipped_imgs += 1
        continue

    new_lines = []
    for line in lbl_path.read_text(errors='ignore').splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        orig_cls = int(parts[0])
        urpc_cls = duo_to_urpc.get(orig_cls, -1)
        if urpc_cls < 0:
            continue   # skip unmapped class
        new_lines.append(f'{urpc_cls} ' + ' '.join(parts[1:]))
    dst_lbl.write_text('\n'.join(new_lines))
    converted += 1

print(f'Converted: {converted} label files  (skipped {skipped_imgs} without labels)')

# Write data YAML for converted DUO test set
duo_data_yaml = ROOT / 'duo_dataset_converted' / 'data_duo_test.yaml'
duo_data_yaml.write_text(f"""\
path: {(ROOT / 'duo_dataset_converted').as_posix()}
train: images/test
val:   images/test
test:  images/test
nc: {len(URPC_CLASSES)}
names: {URPC_CLASSES}
""")
print(f'DUO data YAML: {duo_data_yaml}')

# ── Step 6: Run validation on converted DUO ───────────────────────────────────
results_summary = {}
for name, weights in MODELS.items():
    print(f'\n{"="*60}')
    print(f'Zero-shot eval: {name}  on DUO test set')
    model = YOLO(str(weights))
    try:
        res = model.val(
            data=str(duo_data_yaml),
            split='test',
            imgsz=640,
            batch=8,
            conf=0.25,
            iou=0.5,
            verbose=True,
            save=False,
            plots=False,
        )
        mAP50     = float(res.box.map50)
        mAP50_95  = float(res.box.map)
        per_class = res.box.ap50.tolist() if hasattr(res.box, 'ap50') else []
        results_summary[name] = {
            'mAP50':    mAP50,
            'mAP50_95': mAP50_95,
            'per_class_AP50': per_class,
        }
        print(f'  mAP@0.5      : {mAP50:.4f}')
        print(f'  mAP@0.5:0.95 : {mAP50_95:.4f}')
        if per_class:
            for cls, ap in zip(URPC_CLASSES, per_class):
                print(f'    {cls:<20} AP@0.5 = {ap:.4f}')
    except Exception as e:
        print(f'  ERROR: {e}')
        results_summary[name] = {'error': str(e)}

# ── Step 7: Also get URPC test set results for comparison ─────────────────────
urpc_yaml = str(ROOT / 'data_local.yaml')
print('\n=== URPC in-domain results (for comparison) ===')
for name, weights in MODELS.items():
    model = YOLO(str(weights))
    res = model.val(data=urpc_yaml, split='test', imgsz=640, batch=16,
                    conf=0.25, iou=0.5, verbose=False, save=False, plots=False)
    results_summary[name]['urpc_mAP50']    = float(res.box.map50)
    results_summary[name]['urpc_mAP50_95'] = float(res.box.map)
    print(f'  {name}: URPC mAP@0.5 = {float(res.box.map50):.4f}')

# ── Step 8: Compute domain gap ────────────────────────────────────────────────
print('\n=== Domain Gap Analysis ===')
for name, r in results_summary.items():
    if 'mAP50' in r and 'urpc_mAP50' in r:
        gap = r['urpc_mAP50'] - r['mAP50']
        print(f'  {name}: URPC={r["urpc_mAP50"]:.4f}  DUO={r["mAP50"]:.4f}  Gap={gap:.4f}')

# ── Step 9: Save & plot ───────────────────────────────────────────────────────
out_json = OUT_DIR / 'duo_zeroshot_results.json'
out_json.write_text(json.dumps(results_summary, indent=2))
print(f'\nResults saved: {out_json}')

# Bar chart: URPC vs DUO mAP for each model
labels = list(results_summary.keys())
urpc_scores = [results_summary[n].get('urpc_mAP50', 0) for n in labels]
duo_scores  = [results_summary[n].get('mAP50', 0)      for n in labels]
gaps        = [u - d for u, d in zip(urpc_scores, duo_scores)]

x = np.arange(len(labels))
width = 0.32
fig, ax = plt.subplots(figsize=(8, 5))
bars1 = ax.bar(x - width/2, urpc_scores, width, label='URPC test (in-domain)',
               color='steelblue', edgecolor='k', linewidth=0.6)
bars2 = ax.bar(x + width/2, duo_scores,  width, label='DUO test (zero-shot)',
               color='coral',    edgecolor='k', linewidth=0.6)

# Annotate gap
for i, (u, d) in enumerate(zip(urpc_scores, duo_scores)):
    gap = u - d
    ax.annotate(f'gap={gap:.3f}', xy=(i, max(u, d) + 0.01),
                ha='center', va='bottom', fontsize=9, color='darkred',
                fontweight='bold')

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=11)
ax.set_ylabel('mAP@0.5', fontsize=11)
ax.set_ylim(0, min(1.0, max(urpc_scores + duo_scores) + 0.12))
ax.set_title('Zero-Shot Generalisation: URPC → DUO\n'
             'Smaller domain gap = stronger cross-domain robustness',
             fontsize=11, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(axis='y', alpha=0.4)

plt.tight_layout()
fig.savefig(OUT_DIR / 'duo_domain_gap.pdf', dpi=200, bbox_inches='tight')
fig.savefig(OUT_DIR / 'duo_domain_gap.png', dpi=200, bbox_inches='tight')
print(f"Saved: {OUT_DIR / 'duo_domain_gap.png'}")
plt.close()
