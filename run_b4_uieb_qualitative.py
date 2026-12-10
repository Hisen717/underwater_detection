"""
B4: Qualitative detection + feature-activation comparison on UIEB Challenging-60.
No labels available → pure visual analysis.
Feature viz: L2-norm of last C2f output (forward hook, no backward needed).
"""
import sys, shutil, cv2, json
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
import matplotlib.patches as mpatches
from ultralytics import YOLO

ROOT     = Path(r'.')
UIEB_DIR = ROOT / 'uieb_challenging60'
OUT      = ROOT / 'exp_results' / 'b4_uieb'
FIG_DIR  = ROOT / 'Paper_Draft_LaTeX' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)

BASELINE = ROOT / 'results/yolov8_dcn/dcn_pretrained/weights/best.pt'
PFE_W    = ROOT / 'results/yolov8_dcn_pfe/pfe_final/weights/best.pt'

CLASS_NAMES = ['holothurian', 'echinus', 'scallop', 'starfish', 'waterweeds']
COLORS      = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00']
CONF_THR    = 0.25

# ── Step 1: score images by turbidity (dark-channel depth) ───────────────────
def turbidity_score(img_path):
    """Approximates turbidity: mean of min-channel per patch (DCP proxy)."""
    img = cv2.imread(str(img_path)).astype(np.float32) / 255.0
    if img is None:
        return 0.0
    dark = img.min(axis=2)
    return float(dark.mean())          # higher = more veiling light = more turbid

imgs = sorted(UIEB_DIR.glob('*.png')) + sorted(UIEB_DIR.glob('*.jpg'))
scores = {p: turbidity_score(p) for p in imgs}
imgs_ranked = sorted(imgs, key=lambda p: scores[p], reverse=True)
selected = imgs_ranked[:8]            # 8 most turbid / challenging images
print('Selected images:')
for p in selected:
    print(f'  {p.name}  score={scores[p]:.4f}')

# ── Step 2: forward-hook feature activation map ──────────────────────────────
def get_last_c2f(yolo_model):
    net = yolo_model.model.model
    target = None
    for m in net:
        if 'C2f' in type(m).__name__:
            target = m
    return target

def extract_activation(yolo_model, img_path):
    """Returns L2-norm feature heatmap (H×W) and raw RGB (640×640).
    Hooks into model.predict() to avoid YOLOv8 Concat sequential issue."""
    layer = get_last_c2f(yolo_model)
    activation = {}
    def hook(module, inp, out):
        t = out[0] if isinstance(out, (list, tuple)) else out
        activation['feat'] = t.detach().cpu()
    h = layer.register_forward_hook(hook)
    yolo_model.predict(str(img_path), imgsz=640, verbose=False)  # drives forward pass
    h.remove()
    feat = activation.get('feat')
    img_bgr = cv2.imread(str(img_path))
    img_rgb = cv2.cvtColor(cv2.resize(img_bgr, (640, 640)), cv2.COLOR_BGR2RGB)
    if feat is None:
        return np.zeros((640, 640), np.float32), img_rgb
    hmap = feat.squeeze(0).norm(dim=0).numpy()
    hmap = (hmap - hmap.min()) / (hmap.max() - hmap.min() + 1e-6)
    hmap = cv2.resize(hmap, (640, 640))
    return hmap, img_rgb

def overlay_heatmap(rgb, hmap, alpha=0.45):
    import matplotlib.cm as cm
    heat_rgb = (cm.jet(hmap)[:, :, :3] * 255).astype(np.uint8)
    return (alpha * heat_rgb + (1-alpha) * rgb).astype(np.uint8)

# ── Step 3: run detection ─────────────────────────────────────────────────────
def run_det(yolo_model, img_path):
    res = yolo_model.predict(str(img_path), imgsz=640, conf=CONF_THR, verbose=False)[0]
    return res

def draw_boxes(img_rgb, result):
    out = img_rgb.copy()
    if result.boxes is None or len(result.boxes) == 0:
        return out
    for box in result.boxes:
        x1,y1,x2,y2 = box.xyxy[0].tolist()
        # scale to 640
        h0, w0 = result.orig_shape
        sx, sy = 640/w0, 640/h0
        x1,x2 = x1*sx, x2*sx
        y1,y2 = y1*sy, y2*sy
        cls  = int(box.cls[0])
        conf = float(box.conf[0])
        color_hex = COLORS[cls % len(COLORS)]
        r,g,b = int(color_hex[1:3],16),int(color_hex[3:5],16),int(color_hex[5:7],16)
        cv2.rectangle(out,(int(x1),int(y1)),(int(x2),int(y2)),(r,g,b),2)
        lbl = f'{CLASS_NAMES[cls]} {conf:.2f}'
        cv2.putText(out, lbl, (int(x1),max(int(y1)-4,0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (r,g,b), 1)
    return out

# ── Step 4: load models ───────────────────────────────────────────────────────
print('Loading models...')
model_b = YOLO(str(BASELINE))
model_p = YOLO(str(PFE_W))

# ── Step 5: generate figure ───────────────────────────────────────────────────
n = len(selected)
fig, axes = plt.subplots(n, 5, figsize=(20, 4*n + 0.5))
if n == 1:
    axes = axes[np.newaxis, :]

col_titles = ['Input', 'Baseline detections', 'PFE-final detections',
              'Baseline activation', 'PFE-final activation']
for ci, ct in enumerate(col_titles):
    axes[0, ci].set_title(ct, fontsize=9, pad=4)

det_counts = {'baseline': [], 'pfe': []}

for row, img_path in enumerate(selected):
    img_bgr = cv2.imread(str(img_path))
    img_rgb = cv2.cvtColor(cv2.resize(img_bgr, (640,640)), cv2.COLOR_BGR2RGB)

    print(f'  {img_path.name} ...')
    res_b  = run_det(model_b, img_path)
    res_p  = run_det(model_p, img_path)
    det_b  = draw_boxes(img_rgb, res_b)
    det_p  = draw_boxes(img_rgb, res_p)
    hmap_b, _ = extract_activation(model_b, img_path)
    hmap_p, _ = extract_activation(model_p, img_path)
    act_b  = overlay_heatmap(img_rgb, hmap_b)
    act_p  = overlay_heatmap(img_rgb, hmap_p)

    nb = len(res_b.boxes) if res_b.boxes is not None else 0
    np_ = len(res_p.boxes) if res_p.boxes is not None else 0
    det_counts['baseline'].append(nb)
    det_counts['pfe'].append(np_)

    for ci, arr in enumerate([img_rgb, det_b, det_p, act_b, act_p]):
        axes[row, ci].imshow(arr)
        axes[row, ci].axis('off')
    axes[row, 0].set_ylabel(img_path.stem[:12], fontsize=7,
                             rotation=0, labelpad=55, va='center')
    axes[row, 1].set_xlabel(f'n={nb}', fontsize=8)
    axes[row, 2].set_xlabel(f'n={np_}', fontsize=8)

plt.tight_layout()
out_p = OUT / 'uieb_qualitative_comparison.png'
fig.savefig(str(out_p), dpi=150, bbox_inches='tight')
shutil.copy2(str(out_p), str(FIG_DIR / 'uieb_qualitative_comparison.png'))
print(f'\nFigure saved: {out_p}')
plt.close()

# ── Step 6: save summary ──────────────────────────────────────────────────────
summary = {
    'n_images': n,
    'mean_detections_baseline': float(np.mean(det_counts['baseline'])),
    'mean_detections_pfe':      float(np.mean(det_counts['pfe'])),
    'per_image': {selected[i].name: {'baseline': det_counts['baseline'][i],
                                      'pfe': det_counts['pfe'][i]}
                  for i in range(n)}
}
json_p = OUT / 'uieb_qualitative_summary.json'
import json
json_p.write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
