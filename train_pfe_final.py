"""
Train YOLOv8m-DCN-PFE-P4only  ── Final experiment
Fixes vs all previous PFE runs:
  1. P3 PFE removed  – negative α every time, now gone
  2. DCN-pretrained weights loaded (transfer learning, not yolov8m.pt fresh)
  3. Gradient accumulation  nbs=32, batch=16  → effective batch 32
     (same as the best DCN run; fixes BatchNorm stat collapse from batch=16)
  4. No frozen warm-up  – avoids Phase-1→2 instability
  5. GroupNorm in PFEModule already ensures BN-size independence (double fix)

Weight mapping  DCN-pretrained (indices 0-22) → P4-only PFE (indices 0-23)
  DCN  0-12  → PFE  0-12   (backbone + neck C2f-P4, identical)
  PFE 13              NEW PFEModule [512], zero-init (α = 0)
  DCN 13-22  → PFE 14-23   (+1 offset: Upsample → Detect)
"""
import os, sys
os.environ['PYTHONUNBUFFERED'] = '1'
sys.path.insert(0, '.')

# ── 1. Register modules ──────────────────────────────────────────────────────
from dcn_module    import DCNv2
from pfe_module_v2 import PFEModule
import ultralytics.nn.tasks  as _tasks
import ultralytics.nn.modules as _nnm
for _cls in (DCNv2, PFEModule):
    _tasks.parse_model.__globals__[_cls.__name__] = _cls
    setattr(_nnm,   _cls.__name__, _cls)
    setattr(_tasks, _cls.__name__, _cls)
import ultralytics.utils.torch_utils as _tu
_tu.get_flops = lambda model, imgsz=640: 0.0
# ────────────────────────────────────────────────────────────────────────────

import torch
from ultralytics import YOLO

DCN_BEST = ('./results/'
            'yolov8_dcn/dcn_pretrained/weights/best.pt')
PFE_IDX  = {13}          # only PFE layer index in new model

# ── 2. Build P4-only PFE model ───────────────────────────────────────────────
print('Building DCN-PFE-P4only model ...')
model  = YOLO('./yolov8m-dcn-pfe-p4only.yaml')
new_sd = model.model.state_dict()

# ── 3. Load DCN-pretrained weights ──────────────────────────────────────────
print(f'Loading DCN pretrained from {DCN_BEST} ...')
ckpt   = torch.load(DCN_BEST, map_location='cpu', weights_only=False)
raw    = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
old_sd = raw.state_dict() if hasattr(raw, 'state_dict') else raw

# ── 4. Transfer weights with +1 offset after PFE insertion ──────────────────
copied = shape_diff = kept_new = 0

for key, val in new_sd.items():
    parts = key.split('.')
    if not (len(parts) >= 3 and parts[0] == 'model' and parts[1].isdigit()):
        kept_new += 1
        continue

    new_idx = int(parts[1])

    if new_idx in PFE_IDX:              # PFEModule → zero-init
        kept_new += 1
        continue

    # reverse map: new → old DCN index
    old_idx = new_idx if new_idx <= 12 else new_idx - 1
    old_key = f'model.{old_idx}.' + '.'.join(parts[2:])

    if old_key in old_sd and old_sd[old_key].shape == val.shape:
        new_sd[key] = old_sd[old_key].clone()
        copied += 1
    else:
        shape_diff += 1                 # shape diff (shouldn't happen here)

model.model.load_state_dict(new_sd, strict=True)
total = copied + shape_diff + kept_new
print(f'\nWeight transfer ({total} tensors):')
print(f'  Copied          : {copied}')
print(f'  Shape mismatch  : {shape_diff}   ← expected 0')
print(f'  New / zero-init : {kept_new}    ← PFEModule α=0')

# ── 5. Train  (effective batch=32 via gradient accumulation) ─────────────────
print('\nStarting final PFE training (nbs=32, batch=16 → effective batch=32)...\n')
model.train(
    data       = './data.yaml',
    epochs     = 100,
    imgsz      = 640,
    batch      = 16,
    nbs        = 32,          # nominal batch → accumulate=2 → effective batch=32
    workers    = 4,
    device     = '0',
    project    = './results/yolov8_dcn_pfe',
    name       = 'pfe_final',
    exist_ok   = True,
    patience   = 20,
    amp        = False,
    cache      = True,
    pretrained = False,
)
