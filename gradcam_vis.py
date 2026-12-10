"""
Grad-CAM heatmap visualization for paper figures.
Compares Baseline / DCN_pretrained / PFE_final on the same test images.
Run: python gradcam_vis.py

Dependencies: pip install grad-cam opencv-python ultralytics
"""
import sys, os, warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn.functional as F
import cv2
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT     = Path(__file__).parent
RESULTS  = ROOT / "results"
OUT_DIR  = ROOT / "figures" / "gradcam"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "Baseline":       ROOT / "baseline_best.pt",
    "DCNv2":          RESULTS / "yolov8_dcn" / "dcn_pretrained" / "weights" / "best.pt",
    "PFE-final":      RESULTS / "yolov8_dcn_pfe" / "pfe_final" / "weights" / "best.pt",
}

# ── Pick test images ───────────────────────────────────────────────────────────
TEST_IMG_DIR = ROOT / "dataset" / "test" / "images"
if not TEST_IMG_DIR.exists():
    TEST_IMG_DIR = ROOT / "test" / "images"

def pick_images(n=5):
    if not TEST_IMG_DIR.exists():
        print(f"[WARN] test image dir not found: {TEST_IMG_DIR}")
        return []
    imgs = sorted(TEST_IMG_DIR.glob("*.jpg")) + sorted(TEST_IMG_DIR.glob("*.png"))
    if not imgs:
        return []
    # Sample evenly across the sorted list for diversity
    step = max(1, len(imgs) // n)
    return [imgs[i * step] for i in range(min(n, len(imgs)))]

# ── Register custom modules so ultralytics can load checkpoints ───────────────
def _register_modules():
    import importlib
    try:
        from ultralytics.nn import tasks
        sys.path.insert(0, str(ROOT))

        import dcn_module
        import pfe_module_v2
        tasks.torch_safe_load.__globals__  # just to touch the module

        # Patch parse_model to allow custom modules
        _orig = tasks.attempt_load_weights if hasattr(tasks, "attempt_load_weights") else None

        # Register in ultralytics safe globals
        try:
            import ultralytics.nn.tasks as _t
            _t.__dict__["DCNv2"]    = dcn_module.DCNv2
            _t.__dict__["PFEModule"]= pfe_module_v2.PFEModule
        except Exception:
            pass
    except Exception as e:
        print(f"[WARN] module registration: {e}")

_register_modules()

# ── Load model ────────────────────────────────────────────────────────────────
def load_model(pt_path):
    pt_path = Path(pt_path)
    if not pt_path.exists():
        return None
    try:
        ckpt  = torch.load(pt_path, map_location="cpu", weights_only=False)
        model = ckpt.get("model", ckpt)
        if hasattr(model, "float"):
            model = model.float()
        model.eval()
        return model
    except Exception as e:
        print(f"[ERROR] loading {pt_path.name}: {e}")
        return None

# ── Grad-CAM implementation using manual hooks ────────────────────────────────
class GradCAM:
    def __init__(self, model, target_layer):
        self.model  = model
        self.grads  = None
        self.acts   = None
        self._hooks = []
        self._hooks.append(
            target_layer.register_forward_hook(self._save_act))
        self._hooks.append(
            target_layer.register_full_backward_hook(self._save_grad))

    def _save_act(self, module, inp, out):
        self.acts = out.detach()

    def _save_grad(self, module, grad_in, grad_out):
        self.grads = grad_out[0].detach()

    def __call__(self, img_tensor):
        """img_tensor: [1,3,H,W] float32"""
        img_tensor.requires_grad_(True)
        out = self.model(img_tensor)

        # Aggregate detection confidence as scalar target
        if isinstance(out, (list, tuple)):
            out = out[0]
        if out.dim() == 3:          # [1, num_preds, (4+nc)]
            scores = out[0, :, 4:]  # objectness / cls scores
        else:
            scores = out

        target = scores.max()
        self.model.zero_grad()
        target.backward()

        if self.grads is None or self.acts is None:
            return None

        weights = self.grads.mean(dim=(2, 3), keepdim=True)   # GAP over spatial
        cam     = (weights * self.acts).sum(dim=1).squeeze()
        cam     = F.relu(cam)
        cam     = cam - cam.min()
        if cam.max() > 1e-8:
            cam = cam / cam.max()
        return cam.numpy()

    def remove(self):
        for h in self._hooks:
            h.remove()

# ── Find a reasonable target layer ───────────────────────────────────────────
def get_target_layer(model):
    """Return last C2f or Conv before the head."""
    import torch.nn as nn
    layers = list(model.model) if hasattr(model, "model") else []
    for layer in reversed(layers):
        class_name = type(layer).__name__
        if class_name in ("C2f", "Conv") and hasattr(layer, "cv2"):
            return layer
    # Fallback: last module with weight
    for m in reversed(list(model.modules())):
        if isinstance(m, (nn.Conv2d,)) and m.weight.shape[0] >= 64:
            return m
    return None

# ── Preprocess image ──────────────────────────────────────────────────────────
def preprocess(img_path, size=640):
    img = cv2.imread(str(img_path))
    if img is None:
        return None, None
    orig = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(img, (size, size))
    tensor  = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
    return orig, tensor.unsqueeze(0)

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    images = pick_images(n=5)
    if not images:
        print(f"No test images found in {TEST_IMG_DIR}. Exiting.")
        sys.exit(1)
    print(f"Found {len(images)} test images")

    # Load all models
    models = {}
    for mname, mpath in MODELS.items():
        m = load_model(mpath)
        if m is not None:
            tgt = get_target_layer(m)
            if tgt:
                models[mname] = (m, tgt)
                print(f"  Loaded {mname}: target={type(tgt).__name__}")
            else:
                print(f"  [WARN] no target layer for {mname}")
        else:
            print(f"  [SKIP] {mname} not loaded")

    if not models:
        print("No models loaded. Check paths.")
        sys.exit(1)

    n_models = len(models)

    for img_path in images:
        orig, tensor = preprocess(img_path)
        if tensor is None:
            continue
        stem = img_path.stem[:30]
        print(f"\nProcessing: {stem}")

        fig, axes = plt.subplots(1, n_models + 1, figsize=(5 * (n_models + 1), 5))
        axes[0].imshow(orig)
        axes[0].set_title("Original", fontsize=11)
        axes[0].axis("off")

        for idx, (mname, (model, tgt_layer)) in enumerate(models.items()):
            cam_obj = GradCAM(model, tgt_layer)
            cam = cam_obj(tensor.clone())
            cam_obj.remove()

            ax = axes[idx + 1]
            ax.imshow(orig)
            if cam is not None:
                h, w = orig.shape[:2]
                cam_up = cv2.resize(cam, (w, h))
                heatmap = cv2.applyColorMap(
                    (cam_up * 255).astype(np.uint8), cv2.COLORMAP_JET)
                heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
                ax.imshow(heatmap, alpha=0.45)
            ax.set_title(mname, fontsize=11)
            ax.axis("off")

        plt.suptitle(stem, fontsize=12, y=1.01)
        fig.tight_layout()
        out_path = OUT_DIR / f"gradcam_{stem}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {out_path}")

    print(f"\nAll Grad-CAM figures saved to: {OUT_DIR}")

if __name__ == "__main__":
    main()
