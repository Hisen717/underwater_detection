"""
Experiment 3: Physics-based Turbidity Simulation via Jaffe-McGlamery Model
Implements: I_c = J_c * t_c + B_c * (1 - t_c)
  J_c = clean image (per channel)
  t_c = transmission map (depth-gradient, wavelength-dependent)
  B_c = background ambient light (blue-green bias for underwater)

Two degradation levels:
  L1 (mild):   t_min=0.5, fog-like depth gradient
  L2 (severe): t_min=0.2, strong scattering

Evaluates DCNv2+pretrained and PFE-final on JM-degraded test images.
"""

import numpy as np
import cv2
import json
import shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ultralytics import YOLO

# ── Config ────────────────────────────────────────────────────────────────────
ROOT       = Path(r'.')
TEST_IMG   = ROOT / 'dataset' / 'test' / 'images'
TEST_LBL   = ROOT / 'dataset' / 'test' / 'labels'
OUT_DIR    = ROOT / 'exp_results' / 'jm_turbidity'
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    'DCNv2+pretrained': ROOT / 'results/yolov8_dcn/dcn_pretrained/weights/best.pt',
    'PFE-final':        ROOT / 'results/yolov8_dcn_pfe/pfe_final/weights/best.pt',
}
URPC_CLASSES = ['holothurian', 'echinus', 'scallop', 'starfish', 'waterweeds']

# Jaffe-McGlamery background light B_c (blue-green tint, BGR order for OpenCV)
# Typical underwater: blue channel strongest, red absorbed most
B_BGR = np.array([0.82, 0.72, 0.25], dtype=np.float32)   # B, G, R

# Transmission levels
JM_LEVELS = {
    'clean': {'t_min': 1.0, 't_max': 1.0},  # no degradation
    'L1':    {'t_min': 0.45, 't_max': 0.85}, # mild turbidity
    'L2':    {'t_min': 0.10, 't_max': 0.50}, # severe turbidity
}

# Wavelength-dependent attenuation factors (red attenuates fastest)
# Applied as multiplier to t_c per channel (B, G, R)
WAVELENGTH_FACTOR = np.array([1.00, 0.85, 0.55], dtype=np.float32)  # B, G, R

# ── JM renderer ───────────────────────────────────────────────────────────────
def apply_jm_degradation(img_bgr: np.ndarray, t_min: float, t_max: float,
                          gradient_dir: str = 'top') -> np.ndarray:
    """
    Apply Jaffe-McGlamery model: I_c = J_c * t_c + B_c * (1 - t_c)

    Transmission map t_c is a spatial depth-gradient (simulating objects
    at varying distances). Wavelength-dependent attenuation is applied.

    Args:
        img_bgr: uint8 BGR image
        t_min: minimum transmission (deep water / far objects)
        t_max: maximum transmission (shallow / near objects)
        gradient_dir: direction of increasing depth ('top', 'bottom', 'random')
    Returns:
        degraded uint8 BGR image
    """
    H, W = img_bgr.shape[:2]
    J = img_bgr.astype(np.float32) / 255.0  # normalise to [0,1]

    # Build depth gradient (0=near, 1=far)
    if gradient_dir == 'top':
        depth = np.linspace(0.6, 1.0, H)[:, None] * np.ones((1, W))
    elif gradient_dir == 'bottom':
        depth = np.linspace(1.0, 0.6, H)[:, None] * np.ones((1, W))
    else:  # random: smooth Perlin-like via blurred random noise
        noise = np.random.rand(H // 8, W // 8).astype(np.float32)
        depth = cv2.resize(noise, (W, H), interpolation=cv2.INTER_CUBIC)
        depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        depth = 0.5 + 0.5 * depth   # shift to [0.5, 1.0]

    # Global transmission scalar from depth (spatially varying, t_min..t_max)
    t_scalar = t_max - (t_max - t_min) * depth   # H x W

    # Apply per-channel wavelength factor
    I = np.zeros_like(J)
    for ch in range(3):
        t_ch = (t_scalar * WAVELENGTH_FACTOR[ch]).clip(0.0, 1.0)  # H x W
        t_ch = t_ch[:, :, np.newaxis] if J.ndim == 3 else t_ch
        t_map = t_ch.reshape(H, W)
        I[:, :, ch] = J[:, :, ch] * t_map + B_BGR[ch] * (1.0 - t_map)

    I = np.clip(I, 0.0, 1.0)
    return (I * 255).astype(np.uint8)


# ── Create degraded test sets ─────────────────────────────────────────────────
img_paths = sorted(TEST_IMG.glob('*.jpg')) + sorted(TEST_IMG.glob('*.png'))
print(f'Test images: {len(img_paths)}')

deg_dirs = {}
for level, params in JM_LEVELS.items():
    img_out = OUT_DIR / f'test_{level}' / 'images'
    lbl_out = OUT_DIR / f'test_{level}' / 'labels'
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    deg_dirs[level] = (img_out, lbl_out)

    if level == 'clean':
        # Just copy original images
        for p in img_paths:
            dst = img_out / p.name
            if not dst.exists():
                shutil.copy2(p, dst)
    else:
        print(f'Generating JM {level} images (t_min={params["t_min"]})...')
        np.random.seed(42)
        for p in img_paths:
            dst = img_out / p.name
            if not dst.exists():
                img = cv2.imread(str(p))
                if img is None:
                    continue
                deg = apply_jm_degradation(
                    img, params['t_min'], params['t_max'],
                    gradient_dir='top')
                cv2.imwrite(str(dst), deg)

    # Symlink / copy labels
    for lf in TEST_LBL.glob('*.txt'):
        dst_lbl = lbl_out / lf.name
        if not dst_lbl.exists():
            shutil.copy2(lf, dst_lbl)

    print(f'  {level}: {len(list(img_out.glob("*.jpg")))} images ready')

# ── Write per-level YAML files ────────────────────────────────────────────────
yaml_paths = {}
for level, (img_out, lbl_out) in deg_dirs.items():
    base = img_out.parent.parent
    yp = base / f'data_jm_{level}.yaml'
    yp.write_text(f"""\
path: {img_out.parent.parent.as_posix()}
train: test_{level}/images
val:   test_{level}/images
test:  test_{level}/images
nc: 5
names: {URPC_CLASSES}
""")
    yaml_paths[level] = yp
    print(f'YAML: {yp}')

# ── Run validation ────────────────────────────────────────────────────────────
results = {name: {} for name in MODELS}

for level in ['clean', 'L1', 'L2']:
    print(f'\n{"="*60}')
    print(f'Level: {level}')
    for model_name, weights in MODELS.items():
        model = YOLO(str(weights))
        res = model.val(
            data=str(yaml_paths[level]),
            split='test',
            imgsz=640,
            batch=16,
            conf=0.25,
            iou=0.5,
            verbose=False,
            save=False,
            plots=False,
        )
        mAP50 = float(res.box.map50)
        per_cls = res.box.ap50.tolist() if hasattr(res.box, 'ap50') else []
        # Core-4 average (exclude waterweeds idx=4)
        core4 = float(np.mean(per_cls[:4])) if len(per_cls) >= 4 else mAP50

        results[model_name][level] = {
            'mAP50': mAP50,
            'Core4': core4,
            'per_class': per_cls,
        }
        print(f'  {model_name}: mAP@0.5={mAP50:.4f}  Core-4={core4:.4f}')

# ── Compute relative gains ────────────────────────────────────────────────────
print('\n=== Relative Gain (PFE vs DCNv2) per level ===')
for level in ['clean', 'L1', 'L2']:
    dcn = results['DCNv2+pretrained'][level]['Core4']
    pfe = results['PFE-final'][level]['Core4']
    if dcn > 0:
        rel = (pfe - dcn) / dcn * 100
        print(f'  {level}: DCN={dcn:.4f}  PFE={pfe:.4f}  Δ={pfe-dcn:+.4f}  Rel={rel:+.1f}%')

# ── Save JSON ─────────────────────────────────────────────────────────────────
out_json = OUT_DIR / 'jm_turbidity_results.json'
out_json.write_text(json.dumps(results, indent=2))
print(f'\nResults: {out_json}')

# ── Visualise: Core-4 mAP vs degradation level ───────────────────────────────
levels = ['clean', 'L1', 'L2']
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

colors  = {'DCNv2+pretrained': 'steelblue', 'PFE-final': 'firebrick'}
markers = {'DCNv2+pretrained': 'o',          'PFE-final': 's'}

for ax, metric in zip(axes, ['mAP50', 'Core4']):
    for mname in MODELS:
        vals = [results[mname][lv][metric] for lv in levels]
        ax.plot(levels, vals,
                color=colors[mname], marker=markers[mname],
                linewidth=2, markersize=8, label=mname)
        for x, y in zip(levels, vals):
            ax.annotate(f'{y:.3f}', (x, y), textcoords='offset points',
                        xytext=(0, 8), ha='center', fontsize=8.5,
                        color=colors[mname])
    ax.set_xlabel('Turbidity Level', fontsize=11)
    ax.set_ylabel('mAP@0.5', fontsize=11)
    title = 'Overall mAP@0.5' if metric == 'mAP50' else 'Core-4 mAP@0.5'
    ax.set_title(f'{title} vs JM Turbidity\n(Jaffe–McGlamery physics model)',
                 fontsize=10, fontweight='bold')
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.35)

plt.tight_layout()
fig.savefig(OUT_DIR / 'jm_turbidity_curves.pdf', dpi=200, bbox_inches='tight')
fig.savefig(OUT_DIR / 'jm_turbidity_curves.png', dpi=200, bbox_inches='tight')
print(f"Saved: {OUT_DIR / 'jm_turbidity_curves.png'}")
plt.close()

# ── Save sample degraded images for paper ────────────────────────────────────
print('\nSaving sample comparison images...')
sample = img_paths[0]
img_clean = cv2.imread(str(sample))
fig2, axes2 = plt.subplots(1, 3, figsize=(12, 4))
for ax, level, params in zip(axes2,
                              ['clean', 'L1', 'L2'],
                              [{'t_min':1.0,'t_max':1.0},
                               JM_LEVELS['L1'], JM_LEVELS['L2']]):
    if level == 'clean':
        img_show = img_clean
    else:
        np.random.seed(0)
        img_show = apply_jm_degradation(img_clean,
                                         params['t_min'], params['t_max'])
    ax.imshow(cv2.cvtColor(img_show, cv2.COLOR_BGR2RGB))
    ax.set_title(f'{level}  (t_min={params["t_min"]})', fontsize=11)
    ax.axis('off')
fig2.suptitle('Jaffe–McGlamery Turbidity Simulation  (I_c = J_c·t_c + B_c·(1−t_c))',
              fontsize=11, fontweight='bold')
fig2.tight_layout()
fig2.savefig(OUT_DIR / 'jm_sample_images.pdf', dpi=200, bbox_inches='tight')
fig2.savefig(OUT_DIR / 'jm_sample_images.png', dpi=200, bbox_inches='tight')
print(f"Saved: {OUT_DIR / 'jm_sample_images.png'}")
plt.close()
