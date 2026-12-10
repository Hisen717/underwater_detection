"""
B3 Grad-CAM — pure PyTorch hooks, no external grad-cam library.
Hooks the last C2f block in the YOLOv8 neck.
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
import torch.nn.functional as F
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from ultralytics import YOLO

ROOT    = Path(r'.')
DUO_DIR = ROOT / 'duo_converted' / 'images' / 'test'
OUT     = ROOT / 'exp_results' / 'b3_qualitative'
FIG_DIR = ROOT / 'Paper_Draft_LaTeX' / 'figures'

BASELINE = ROOT / 'results/yolov8_dcn/dcn_pretrained/weights/best.pt'
PFE_W    = ROOT / 'results/yolov8_dcn_pfe/pfe_final/weights/best.pt'

selected = [DUO_DIR / n for n in
            ['201.jpg','175.jpg','932.jpg']]
selected = [p for p in selected if p.exists()]
print(f'Processing {len(selected)} images')

# ── Manual Grad-CAM ──────────────────────────────────────────────────────────
class GradCAMHook:
    def __init__(self, model, target_layer):
        self.gradients = None
        self.activations = None
        self._fwd = target_layer.register_forward_hook(self._save_activation)
        self._bwd = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        if isinstance(out, (list, tuple)):
            out = out[0]
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        if isinstance(grad_out, (list, tuple)):
            grad_out = grad_out[0]
        self.gradients = grad_out.detach()

    def remove(self):
        self._fwd.remove()
        self._bwd.remove()

    def compute_cam(self, input_size):
        if self.gradients is None or self.activations is None:
            return None
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # GAP over H,W
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_size, mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        return cam


def find_last_c2f(yolo_model):
    net = yolo_model.model.model
    target = None
    for m in net:
        cname = type(m).__name__
        if 'C2f' in cname or ('C2' in cname and 'C2f' not in cname):
            target = m
    if target is None:
        mods = list(net.children())
        target = mods[-3] if len(mods) >= 3 else mods[-1]
    print(f'  Target layer: {type(target).__name__}')
    return target


def run_gradcam(yolo_model, img_path):
    layer  = find_last_c2f(yolo_model)
    hook   = GradCAMHook(yolo_model.model.model, layer)

    img = cv2.imread(str(img_path))
    if img is None:
        hook.remove()
        return None, None
    img_rgb = cv2.cvtColor(cv2.resize(img, (640, 640)), cv2.COLOR_BGR2RGB)
    inp = torch.from_numpy(img_rgb).float().permute(2,0,1).unsqueeze(0) / 255.0
    inp.requires_grad_(True)

    # Forward + backward through the detection head sum
    yolo_model.model.model.train(False)
    preds = yolo_model.model.model(inp)
    if isinstance(preds, (list, tuple)):
        # sum all prediction tensors to get a scalar
        loss = sum(p.sum() for p in preds if isinstance(p, torch.Tensor))
    else:
        loss = preds.sum()

    yolo_model.model.model.zero_grad()
    loss.backward()

    cam = hook.compute_cam((640, 640))
    hook.remove()

    if cam is None:
        return img_rgb, img_rgb

    heatmap = (cm.jet(cam)[:, :, :3] * 255).astype(np.uint8)
    overlay = (0.55 * img_rgb.astype(np.float32) +
               0.45 * heatmap.astype(np.float32)).clip(0, 255).astype(np.uint8)
    return overlay, img_rgb


# ── Load models ──────────────────────────────────────────────────────────────
model_b = YOLO(str(BASELINE))
model_p = YOLO(str(PFE_W))

n   = len(selected)
fig, axes = plt.subplots(n, 4, figsize=(16, 4*n + 0.5))
if n == 1:
    axes = axes[np.newaxis, :]

headers = ['Input', 'Baseline Grad-CAM\n(DCNv2+pretrained)',
           'Input', 'PFE-final Grad-CAM']
for ci, ct in enumerate(headers):
    axes[0, ci].set_title(ct, fontsize=9, pad=4)

for row, img_path in enumerate(selected):
    print(f'\n--- {img_path.name} ---')
    print('  Baseline...')
    cam_b, rgb = run_gradcam(model_b, img_path)
    print('  PFE...')
    cam_p, _   = run_gradcam(model_p, img_path)

    raw = cv2.cvtColor(cv2.resize(cv2.imread(str(img_path)), (640, 640)),
                       cv2.COLOR_BGR2RGB)

    axes[row, 0].imshow(raw);   axes[row, 0].axis('off')
    axes[row, 1].imshow(cam_b); axes[row, 1].axis('off')
    axes[row, 2].imshow(raw);   axes[row, 2].axis('off')
    axes[row, 3].imshow(cam_p); axes[row, 3].axis('off')
    axes[row, 0].set_ylabel(img_path.stem, fontsize=7, rotation=0,
                             labelpad=55, va='center')

plt.tight_layout()
out_p = OUT / 'duo_gradcam_comparison.png'
fig.savefig(str(out_p), dpi=150, bbox_inches='tight')
shutil.copy2(str(out_p), str(FIG_DIR / 'duo_gradcam_comparison.png'))
print(f'\nSaved: {out_p}')
plt.close()
