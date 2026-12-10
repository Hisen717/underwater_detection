"""
Train YOLOv8m-DCN-PFE-Neck  (v2: neck placement + GroupNorm + frozen warm-up)

Weight transfer  DCN-pretrained → PFE-neck model
  DCN 0-12  → PFE 0-12   (backbone + first neck C2f, identical)
  PFE 13    → new PFEModule P4 (zero-init, α=0)
  DCN 13-15 → PFE 14-16  (+1: Upsample, Concat, C2f P3)
  PFE 17    → new PFEModule P3 (zero-init, α=0)
  DCN 16-22 → PFE 18-24  (+2: DCNv2, Concat, C2f, DCNv2, Concat, C2f, Detect)

Two-phase frozen warm-up
  Phase 1 (epochs 0 – WARMUP-1):
      Freeze backbone (layers 0-9) + DCNv2 (layers 18, 21)
      Only PFE layers (13, 17) + neck C2f (12, 16, 20, 23) + Detect (24) update.
      PFE learns from scratch without disrupting the pretrained distribution.
  Phase 2 (epoch WARMUP onward):
      All layers unfrozen; full fine-tuning with the same LR schedule.
"""
import os, sys
os.environ['PYTHONUNBUFFERED'] = '1'
sys.path.insert(0, '.')

# ── 1. Register custom modules ───────────────────────────────────────────────
from dcn_module   import DCNv2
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

WARMUP_EPOCHS = 15          # epochs with frozen backbone+DCN
DCN_BEST = ('./results/'
            'yolov8_dcn/dcn_pretrained/weights/best.pt')

# ── 2. Build model ───────────────────────────────────────────────────────────
print('Building DCN-PFE-neck model...')
model = YOLO('./yolov8m-dcn-pfe-neck.yaml')
pfe_sd = model.model.state_dict()

# ── 3. Load DCN-pretrained weights with index remapping ──────────────────────
print(f'Loading DCN weights from {DCN_BEST} ...')
ckpt   = torch.load(DCN_BEST, map_location='cpu', weights_only=False)
raw    = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
old_sd = raw.state_dict() if hasattr(raw, 'state_dict') else raw

PFE_NEW = {13, 17}          # brand-new layers, no old counterpart

def old_to_new(old_idx):
    """Map DCN-pretrained layer index → PFE-neck layer index."""
    if old_idx <= 12:   return old_idx          # backbone + C2f P4 unchanged
    elif old_idx <= 15: return old_idx + 1      # Upsample/Concat/C2f P3 (+1)
    else:               return old_idx + 2      # DCNv2 onwards (+2)

copied = skipped_shape = kept_new = 0
new_sd = {}

for key, val in pfe_sd.items():
    parts = key.split('.')
    if len(parts) >= 3 and parts[0] == 'model' and parts[1].isdigit():
        new_idx = int(parts[1])
        if new_idx in PFE_NEW:                  # PFEModule layer → zero-init
            new_sd[key] = val; kept_new += 1; continue
        # reverse-map new → old
        if   new_idx <= 12: old_idx = new_idx
        elif new_idx <= 16: old_idx = new_idx - 1   # was 14-16 → DCN 13-15
        else:               old_idx = new_idx - 2   # was 18+ → DCN 16+
        old_key = f'model.{old_idx}.' + '.'.join(parts[2:])
        if old_key in old_sd and old_sd[old_key].shape == val.shape:
            new_sd[key] = old_sd[old_key].clone(); copied += 1; continue
        new_sd[key] = val; skipped_shape += 1
    else:
        new_sd[key] = val; kept_new += 1

model.model.load_state_dict(new_sd, strict=True)
print(f'\nWeight transfer: copied={copied}  shape-diff={skipped_shape}'
      f'  new/zero-init={kept_new}')

# ── 4. Frozen warm-up callbacks ──────────────────────────────────────────────
FROZEN_LAYERS  = set(range(10)) | {18, 21}   # backbone 0-9 + DCNv2 18,21
PFE_LAYERS     = {13, 17}

def _on_train_start(trainer):
    frozen = trainable = 0
    for name, p in trainer.model.named_parameters():
        parts = name.split('.')
        if len(parts) >= 2 and parts[0] == 'model' and parts[1].isdigit():
            idx = int(parts[1])
            if idx in FROZEN_LAYERS:
                p.requires_grad_(False); frozen += 1
            else:
                p.requires_grad_(True);  trainable += 1
        else:
            p.requires_grad_(True); trainable += 1
    print(f'\nPhase-1 warm-up: {frozen} tensors frozen '
          f'(backbone+DCNv2), {trainable} trainable (PFE+neck+head)')

def _on_epoch_start(trainer):
    if trainer.epoch == WARMUP_EPOCHS:
        for p in trainer.model.parameters():
            p.requires_grad_(True)
        n = sum(p.requires_grad for p in trainer.model.parameters())
        print(f'\nEpoch {trainer.epoch}: Phase-2 – all {n} param tensors unfrozen.')

model.add_callback('on_train_start',       _on_train_start)
model.add_callback('on_train_epoch_start', _on_epoch_start)

# ── 5. Train ─────────────────────────────────────────────────────────────────
print('\nStarting two-phase training...\n')
model.train(
    data      = './data.yaml',
    epochs    = 100,
    imgsz     = 640,
    batch     = 16,
    workers   = 4,
    device    = '0',
    project   = './results/yolov8_dcn_pfe',
    name      = 'pfe_neck_v2',
    exist_ok  = True,
    patience  = 20,
    amp       = False,
    cache     = True,
    pretrained= False,
)
