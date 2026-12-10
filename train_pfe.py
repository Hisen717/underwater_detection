"""
Train YOLOv8m-DCN-PFE
  • Load backbone + DCN weights from dcn_pretrained/best.pt
  • PFEModule layers (new indices 5 & 8) stay at zero-init (α=0 → identity start)
  • Detect head class-output layers re-initialised (shape mismatch expected: none here)

Layer index mapping  DCN-pretrained → PFE model
  DCN 0-4   → PFE 0-4   (unchanged, before first PFE)
  DCN 5-6   → PFE 6-7   (+1 offset, PFEModule inserted at PFE idx 5)
  DCN 7-22  → PFE 9-24  (+2 offset, PFEModule inserted at PFE idx 8)
  PFE 5, 8  → new PFEModule layers (zero-init, α=0)
"""
import os, sys
os.environ['PYTHONUNBUFFERED'] = '1'
sys.path.insert(0, '.')

# ── 1. Register custom modules BEFORE any ultralytics import ────────────────
from dcn_module import DCNv2
from pfe_module  import PFEModule

import ultralytics.nn.tasks  as _tasks
import ultralytics.nn.modules as _nnm

for _cls in (DCNv2, PFEModule):
    _tasks.parse_model.__globals__[_cls.__name__] = _cls
    setattr(_nnm, _cls.__name__, _cls)
    setattr(_tasks, _cls.__name__, _cls)

import ultralytics.utils.torch_utils as _tu
_tu.get_flops = lambda model, imgsz=640: 0.0
# ────────────────────────────────────────────────────────────────────────────

import torch
from ultralytics import YOLO

# ── 2. Build PFE model (random init) ────────────────────────────────────────
print('Building PFE model from YAML...')
pfe = YOLO('./yolov8m-dcn-pfe.yaml')
pfe_sd = pfe.model.state_dict()

# ── 3. Load DCN-pretrained weights ──────────────────────────────────────────
DCN_BEST = ('./results/'
            'yolov8_dcn/dcn_pretrained/weights/best.pt')
print(f'Loading DCN weights from {DCN_BEST} ...')
ckpt = torch.load(DCN_BEST, map_location='cpu', weights_only=False)
raw  = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
old_sd = raw.state_dict() if hasattr(raw, 'state_dict') else raw

# ── 4. Compute remapped state dict ──────────────────────────────────────────
def dcn_to_pfe_idx(old_idx: int) -> int:
    """Map old DCN layer index to new PFE layer index."""
    if old_idx <= 4:
        return old_idx          # backbone layers 0-4 unchanged
    elif old_idx <= 6:
        return old_idx + 1      # Conv/C2f between the two PFEs (+1)
    else:
        return old_idx + 2      # everything after second PFE (+2)

copied = skipped_shape = kept_new = 0
new_sd = {}

for pfe_key, pfe_val in pfe_sd.items():
    parts = pfe_key.split('.')
    # Keys look like: model.<idx>.<sub-path>
    if len(parts) >= 3 and parts[0] == 'model' and parts[1].isdigit():
        pfe_idx = int(parts[1])
        # Reverse-map: which old DCN index would map to this pfe_idx?
        # PFE indices 5 and 8 are new (no old counterpart)
        if pfe_idx == 5 or pfe_idx == 8:
            new_sd[pfe_key] = pfe_val   # PFEModule: keep zero-init
            kept_new += 1
            continue
        # Find the corresponding old index
        if pfe_idx <= 4:
            old_idx = pfe_idx
        elif pfe_idx <= 7:          # PFE 6,7 ← DCN 5,6
            old_idx = pfe_idx - 1
        else:                        # PFE 9+ ← DCN 7+
            old_idx = pfe_idx - 2
        old_key = 'model.' + str(old_idx) + '.' + '.'.join(parts[2:])
        if old_key in old_sd and old_sd[old_key].shape == pfe_val.shape:
            new_sd[pfe_key] = old_sd[old_key].clone()
            copied += 1
            continue
        # Shape mismatch (e.g. Detect head anchors) → keep random init
        new_sd[pfe_key] = pfe_val
        skipped_shape += 1
    else:
        new_sd[pfe_key] = pfe_val   # non-indexed keys (e.g. model.stride)
        kept_new += 1

pfe.model.load_state_dict(new_sd, strict=True)

total = copied + skipped_shape + kept_new
print(f'\nWeight transfer summary  ({total} tensors total):')
print(f'  Copied  (shape match) : {copied}')
print(f'  Skipped (shape diff)  : {skipped_shape}   ← Detect head class layers, expected')
print(f'  New / zero-init       : {kept_new}    ← PFEModule layers (α=0 = identity)')

# ── 5. Train ─────────────────────────────────────────────────────────────────
print('\nStarting PFE training...\n')
pfe.train(
    data    = './data.yaml',
    epochs  = 100,
    imgsz   = 640,
    batch   = 16,
    workers = 4,
    device  = '0',
    project = './results/yolov8_dcn_pfe',
    name    = 'pfe_run1',
    exist_ok= True,
    patience= 20,
    amp     = False,
    cache   = True,
    pretrained = False,   # weights already loaded above
)
