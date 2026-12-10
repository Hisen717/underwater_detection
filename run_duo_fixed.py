"""
DUO zero-shot test — fixed version.
Converts COCO JSON → YOLO txt, writes UTF-8 YAML, runs val on both models.
DUO classes: 0=holothurian, 1=echinus, 2=scallop, 3=starfish (same as URPC Core-4)
"""
import json, shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO

ROOT     = Path(r'.')
DUO_ROOT = ROOT / 'duo_dataset' / 'DUO'
CONV     = ROOT / 'duo_converted'
OUT_DIR  = ROOT / 'exp_results' / 'duo_zeroshot'
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    'DCNv2+pretrained': ROOT / 'results/yolov8_dcn/dcn_pretrained/weights/best.pt',
    'PFE-final':        ROOT / 'results/yolov8_dcn_pfe/pfe_final/weights/best.pt',
}
URPC_CLASSES = ['holothurian', 'echinus', 'scallop', 'starfish', 'waterweeds']
DUO_CLASSES  = ['holothurian', 'echinus', 'scallop', 'starfish']  # 4-class
# DUO id → URPC id (direct match for all 4)
DUO_TO_URPC = {1: 0, 2: 1, 3: 2, 4: 3}   # COCO ids are 1-based

# ── Step 1: Convert COCO JSON to YOLO txt ─────────────────────────────────────
ann_file  = DUO_ROOT / 'annotations' / 'instances_test.json'
img_src   = DUO_ROOT / 'images' / 'test'

conv_imgs = CONV / 'images' / 'test'
conv_lbls = CONV / 'labels' / 'test'
conv_imgs.mkdir(parents=True, exist_ok=True)
conv_lbls.mkdir(parents=True, exist_ok=True)

print('Loading DUO test annotations...')
coco = json.loads(ann_file.read_text(encoding='utf-8'))

# Build id→filename and id→size maps
id2file = {img['id']: img['file_name'] for img in coco['images']}
id2wh   = {img['id']: (img['width'], img['height']) for img in coco['images']}

# Build per-image annotation dict
img_anns: dict = {}
for ann in coco['annotations']:
    iid = ann['image_id']
    img_anns.setdefault(iid, []).append(ann)

print(f'  Images: {len(id2file)}   Annotations: {len(coco["annotations"])}')
print(f'  Categories: {[c["name"] for c in coco.get("categories", [])]}')

# Infer DUO category id → URPC class index
cat_map = {}
for cat in coco.get('categories', []):
    name = cat['name'].lower()
    for ui, uname in enumerate(URPC_CLASSES):
        if uname in name or name in uname:
            cat_map[cat['id']] = ui
            break
print(f'  Category map: {cat_map}')

converted = 0
for img_id, fname in id2file.items():
    # Copy image
    src_img = img_src / fname
    if not src_img.exists():
        src_img = img_src / Path(fname).name
    dst_img = conv_imgs / Path(fname).name
    if not dst_img.exists() and src_img.exists():
        shutil.copy2(src_img, dst_img)

    # Write label
    dst_lbl = conv_lbls / (Path(fname).stem + '.txt')
    if dst_lbl.exists():
        converted += 1
        continue
    W, H = id2wh[img_id]
    lines = []
    for ann in img_anns.get(img_id, []):
        cls_id = cat_map.get(ann['category_id'], -1)
        if cls_id < 0:
            continue
        x, y, w, h = ann['bbox']   # COCO: x,y = top-left, w,h
        cx = (x + w / 2) / W
        cy = (y + h / 2) / H
        bw = w / W
        bh = h / H
        lines.append(f'{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}')
    dst_lbl.write_text('\n'.join(lines), encoding='utf-8')
    converted += 1

print(f'Converted {converted} images.')

# ── Step 2: Write YAML with UTF-8 ─────────────────────────────────────────────
yaml_path = CONV / 'data_duo.yaml'
yaml_path.write_text(f"""\
path: {CONV.as_posix()}
train: images/test
val:   images/test
test:  images/test
nc: 5
names: {URPC_CLASSES}
""", encoding='utf-8')
print(f'YAML: {yaml_path}')

# ── Step 3: Also get URPC baseline for comparison ─────────────────────────────
urpc_yaml = str(ROOT / 'data_local.yaml')

results = {}
for mname, wpath in MODELS.items():
    print(f'\n{"="*60}\nZero-shot on DUO: {mname}')
    model = YOLO(str(wpath))
    try:
        res = model.val(data=str(yaml_path), split='test', imgsz=640,
                        batch=8, conf=0.25, iou=0.5,
                        verbose=True, save=False, plots=False)
        mAP50    = float(res.box.map50)
        per_cls  = res.box.ap50.tolist() if hasattr(res.box, 'ap50') else []
        core4    = float(np.mean(per_cls[:4])) if len(per_cls) >= 4 else mAP50
        results[mname] = {'duo_mAP50': mAP50, 'duo_Core4': core4,
                          'duo_per_cls': per_cls}
        print(f'  DUO mAP@0.5={mAP50:.4f}  Core-4={core4:.4f}')
        for cls, ap in zip(DUO_CLASSES, per_cls[:4]):
            print(f'    {cls:<20}: AP@0.5={ap:.4f}')
    except Exception as e:
        print(f'  ERROR: {e}')
        results[mname] = {'error': str(e)}

    # URPC in-domain score
    try:
        res2 = model.val(data=urpc_yaml, split='test', imgsz=640,
                         batch=16, conf=0.25, iou=0.5,
                         verbose=False, save=False, plots=False)
        results[mname]['urpc_mAP50']  = float(res2.box.map50)
        per2 = res2.box.ap50.tolist() if hasattr(res2.box, 'ap50') else []
        results[mname]['urpc_Core4']  = float(np.mean(per2[:4])) if len(per2)>=4 else float(res2.box.map50)
    except Exception as e:
        print(f'  URPC val ERROR: {e}')

# ── Step 4: Domain gap analysis ───────────────────────────────────────────────
print('\n=== Domain Gap (Core-4 mAP@0.5) ===')
for mname, r in results.items():
    if 'duo_Core4' in r and 'urpc_Core4' in r:
        gap = r['urpc_Core4'] - r['duo_Core4']
        rel = gap / max(r['urpc_Core4'], 1e-9) * 100
        print(f'  {mname}: URPC={r["urpc_Core4"]:.4f}  DUO={r["duo_Core4"]:.4f}  '
              f'Gap={gap:.4f} ({rel:.1f}%)')
        results[mname]['domain_gap']     = gap
        results[mname]['domain_gap_pct'] = rel

# ── Step 5: Save & plot ───────────────────────────────────────────────────────
(OUT_DIR / 'duo_results.json').write_text(
    json.dumps(results, indent=2), encoding='utf-8')

labels  = list(results.keys())
urpc_s  = [results[n].get('urpc_Core4', 0) for n in labels]
duo_s   = [results[n].get('duo_Core4',  0) for n in labels]
x = np.arange(len(labels))
w = 0.32

fig, ax = plt.subplots(figsize=(8, 5))
b1 = ax.bar(x - w/2, urpc_s, w, label='URPC (in-domain)',  color='steelblue', edgecolor='k', lw=0.6)
b2 = ax.bar(x + w/2, duo_s,  w, label='DUO (zero-shot)',   color='coral',     edgecolor='k', lw=0.6)
for bar in b1:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)
for bar in b2:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)
for i, (u, d) in enumerate(zip(urpc_s, duo_s)):
    gap = u - d
    ax.annotate(f'gap={gap:.3f}', xy=(i, max(u,d)+0.015),
                ha='center', fontsize=9, color='darkred', fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=11)
ax.set_ylabel('Core-4 mAP@0.5', fontsize=11)
ax.set_ylim(0, min(1.0, max(urpc_s+duo_s)+0.13))
ax.set_title('Zero-Shot Generalisation: URPC → DUO\n'
             'Smaller domain gap = stronger cross-domain robustness', fontsize=11, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(axis='y', alpha=0.4)
plt.tight_layout()
for ext in ['pdf', 'png']:
    fig.savefig(OUT_DIR / f'duo_domain_gap.{ext}', dpi=200, bbox_inches='tight')
plt.close()
print(f'\nSaved results to {OUT_DIR}')
