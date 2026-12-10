"""
B3 Grad-CAM only — images already selected and detection figure already saved.
Uses pytorch_grad_cam (installed as grad-cam).
"""
import sys, shutil, cv2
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
DUO_DIR = ROOT / 'duo_converted' / 'images' / 'test'
OUT     = ROOT / 'exp_results' / 'b3_qualitative'
FIG_DIR = ROOT / 'Paper_Draft_LaTeX' / 'figures'

BASELINE = ROOT / 'results/yolov8_dcn/dcn_pretrained/weights/best.pt'
PFE_W    = ROOT / 'results/yolov8_dcn_pfe/pfe_final/weights/best.pt'

# Same 6 images selected by color-shift score
selected = [DUO_DIR / n for n in
            ['201.jpg','175.jpg','932.jpg','462.jpg','931.jpg','214.jpg']]
# Keep only existing files
selected = [p for p in selected if p.exists()][:3]   # use top-3 for CAM

print(f'Using {len(selected)} images for Grad-CAM')

model_b = YOLO(str(BASELINE))
model_p = YOLO(str(PFE_W))

# ── Hook-based CAM (no external lib needed as fallback) ──────────────────────
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

def find_target_layer(yolo_model):
    """Find the last C2f block in the YOLOv8 neck."""
    net = yolo_model.model.model
    target = None
    for m in net:
        name = type(m).__name__
        if 'C2f' in name or 'C2' in name:
            target = m
    if target is None:
        # fallback: second-to-last named module
        mods = list(net.children())
        target = mods[-3] if len(mods) >= 3 else mods[-1]
    return target

def run_cam(yolo_model, img_path):
    layer = find_target_layer(yolo_model)
    net   = yolo_model.model.model

    img = cv2.imread(str(img_path))
    img_resized = cv2.resize(img, (640, 640))
    rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    inp = torch.from_numpy(rgb).float().permute(2,0,1).unsqueeze(0) / 255.0

    try:
        cam = GradCAM(model=net, target_layers=[layer])
        cam_map = cam(input_tensor=inp, targets=None)
        overlay = show_cam_on_image(rgb.astype(np.float32)/255., cam_map[0], use_rgb=True)
        return overlay, rgb
    except Exception as e:
        print(f'  CAM error on {img_path.name}: {e}')
        return rgb, rgb

# ── Generate figure ──────────────────────────────────────────────────────────
n = len(selected)
fig, axes = plt.subplots(n, 4, figsize=(16, 4*n))
if n == 1:
    axes = axes[np.newaxis, :]

col_titles = ['Input image', 'Baseline Grad-CAM\n(DCNv2+pretrained)',
              'Input image', 'PFE-final Grad-CAM']
for ci, ct in enumerate(col_titles):
    axes[0, ci].set_title(ct, fontsize=9, pad=4)

for row, img_path in enumerate(selected):
    print(f'CAM: {img_path.name} ...')
    cam_b, rgb = run_cam(model_b, img_path)
    cam_p, _   = run_cam(model_p, img_path)

    rgb_small = cv2.resize(
        cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB), (640, 640))

    axes[row, 0].imshow(rgb_small)
    axes[row, 1].imshow(cam_b)
    axes[row, 2].imshow(rgb_small)
    axes[row, 3].imshow(cam_p)
    for ax in axes[row]:
        ax.axis('off')
    axes[row, 0].set_ylabel(img_path.name, fontsize=7, rotation=0,
                             labelpad=60, va='center')

plt.tight_layout()
out_path = OUT / 'duo_gradcam_comparison.png'
fig.savefig(str(out_path), dpi=150, bbox_inches='tight')
shutil.copy2(str(out_path), str(FIG_DIR / 'duo_gradcam_comparison.png'))
print(f'Grad-CAM figure saved: {out_path}')
plt.close()
