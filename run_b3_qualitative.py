"""
B3 Experiment: Qualitative comparison on challenging real turbid DUO images.
- Picks 6 "most visually degraded" DUO test images (highest color shift)
- Runs DCNv2+pretrained (baseline) and PFE-final side by side
- Generates detection comparison figure
- Generates Grad-CAM comparison figure (last C2f neck block activation)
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
import matplotlib.patches as patches
from ultralytics import YOLO

ROOT      = Path(r'.')
DUO_DIR   = ROOT / 'duo_converted' / 'images' / 'test'
OUT       = ROOT / 'exp_results' / 'b3_qualitative'
OUT.mkdir(parents=True, exist_ok=True)

BASELINE  = ROOT / 'results/yolov8_dcn/dcn_pretrained/weights/best.pt'
PFE       = ROOT / 'results/yolov8_dcn_pfe/pfe_final/weights/best.pt'
FIG_DIR   = ROOT / 'Paper_Draft_LaTeX' / 'figures'

CLASS_NAMES = ['holothurian', 'echinus', 'scallop', 'starfish']
COLORS      = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3']

# ── Step 1: select 6 most "color-degraded" DUO images ────────────────────────
def color_shift_score(img_path):
    """Score = std of per-channel mean (how unbalanced the color is)."""
    img = cv2.imread(str(img_path))
    if img is None:
        return 0
    means = [img[:,:,c].mean() for c in range(3)]
    return float(np.std(means))

imgs = sorted(DUO_DIR.glob('*.jpg')) + sorted(DUO_DIR.glob('*.png'))
scores = [(p, color_shift_score(p)) for p in imgs]
scores.sort(key=lambda x: x[1], reverse=True)
selected = [p for p, _ in scores[:6]]
print(f'Selected {len(selected)} most turbid DUO images:')
for p, s in scores[:6]:
    print(f'  {p.name}  score={s:.2f}')

# ── Step 2: run inference with both models ────────────────────────────────────
model_b = YOLO(str(BASELINE))
model_p = YOLO(str(PFE))

def infer(model, img_path, conf=0.20):
    res = model.predict(str(img_path), imgsz=640, conf=conf,
                        verbose=False, save=False)[0]
    boxes, scores_arr, classes = [], [], []
    if res.boxes is not None and len(res.boxes):
        boxes      = res.boxes.xyxy.cpu().numpy()
        scores_arr = res.boxes.conf.cpu().numpy()
        classes    = res.boxes.cls.cpu().numpy().astype(int)
    return boxes, scores_arr, classes

# ── Step 3: detection comparison figure ──────────────────────────────────────
def draw_boxes(ax, img_rgb, boxes, scores_arr, classes, title=''):
    ax.imshow(img_rgb)
    ax.set_title(title, fontsize=9, pad=3)
    ax.axis('off')
    for box, sc, cl in zip(boxes, scores_arr, classes):
        if cl >= len(CLASS_NAMES):
            continue
        x1, y1, x2, y2 = box
        color = COLORS[cl % len(COLORS)]
        rect = patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                  linewidth=2, edgecolor=color, facecolor='none')
        ax.add_patch(rect)
        ax.text(x1, max(y1-4, 0), f'{CLASS_NAMES[cl]} {sc:.2f}',
                color='white', fontsize=6, fontweight='bold',
                bbox=dict(facecolor=color, alpha=0.7, pad=1, edgecolor='none'))

fig, axes = plt.subplots(6, 2, figsize=(12, 18))
fig.suptitle('Qualitative comparison on real DUO turbid images\n'
             'Left: DCNv2+pretrained (baseline)  |  Right: PFE-final',
             fontsize=11, y=1.01)

for row, img_path in enumerate(selected):
    img = cv2.imread(str(img_path))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    bb, bs, bc = infer(model_b, img_path)
    pb, ps, pc = infer(model_p, img_path)

    draw_boxes(axes[row, 0], img_rgb, bb, bs, bc,
               title=f'Baseline  [{img_path.name}]')
    draw_boxes(axes[row, 1], img_rgb, pb, ps, pc,
               title=f'PFE-final  [{img_path.name}]')

plt.tight_layout()
det_fig = OUT / 'duo_qualitative_detection.png'
fig.savefig(str(det_fig), dpi=150, bbox_inches='tight')
plt.close()
print(f'Detection figure saved: {det_fig}')

# ── Step 4: Grad-CAM figure ───────────────────────────────────────────────────
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

def get_cam_model(yolo_model):
    """Extract PyTorch module from YOLO and find last C2f in neck."""
    net = yolo_model.model.model
    # find last C2f-like block (index 21 in YOLOv8m is typically the neck)
    target_layer = None
    for m in reversed(list(net.children())):
        if hasattr(m, 'cv1'):
            target_layer = m
            break
    if target_layer is None:
        # fallback: use second-to-last module
        mods = list(net.children())
        target_layer = mods[-2] if len(mods) >= 2 else mods[-1]
    return net, [target_layer]

def run_gradcam(yolo_model, img_path):
    net, target_layers = get_cam_model(yolo_model)
    img = cv2.imread(str(img_path))
    img_resized = cv2.resize(img, (640, 640))
    rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    inp = torch.from_numpy(rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0

    try:
        cam = GradCAM(model=net, target_layers=target_layers)
        cam_map = cam(input_tensor=inp, targets=None)
        result = show_cam_on_image(rgb.astype(np.float32)/255., cam_map[0], use_rgb=True)
        return result, rgb
    except Exception as e:
        print(f'  Grad-CAM error: {e}')
        return rgb, rgb

try:
    import pytorch_grad_cam
    HAS_GRADCAM = True
except ImportError:
    HAS_GRADCAM = False
    print('pytorch-grad-cam not installed; skipping Grad-CAM figure')

if HAS_GRADCAM:
    fig2, axes2 = plt.subplots(3, 4, figsize=(16, 12))
    fig2.suptitle('Grad-CAM neck activations: DCNv2+pretrained vs PFE-final\n'
                  'on real DUO turbid images (columns: raw | baseline-CAM | raw | PFE-CAM)',
                  fontsize=10)
    for row, img_path in enumerate(selected[:3]):
        img = cv2.imread(str(img_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        cam_b, _ = run_gradcam(model_b, img_path)
        cam_p, _ = run_gradcam(model_p, img_path)

        img_small = cv2.resize(img_rgb, (640, 640))

        axes2[row, 0].imshow(img_small); axes2[row, 0].set_title('Raw input', fontsize=8)
        axes2[row, 1].imshow(cam_b);    axes2[row, 1].set_title('Baseline Grad-CAM', fontsize=8)
        axes2[row, 2].imshow(img_small); axes2[row, 2].set_title('Raw input', fontsize=8)
        axes2[row, 3].imshow(cam_p);    axes2[row, 3].set_title('PFE-final Grad-CAM', fontsize=8)
        for ax in axes2[row]:
            ax.axis('off')

    plt.tight_layout()
    cam_fig = OUT / 'duo_gradcam_comparison.png'
    fig2.savefig(str(cam_fig), dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Grad-CAM figure saved: {cam_fig}')
    shutil.copy2(str(cam_fig), str(FIG_DIR / 'duo_gradcam_comparison.png'))

shutil.copy2(str(det_fig), str(FIG_DIR / 'duo_qualitative_detection.png'))
print('Done.')
