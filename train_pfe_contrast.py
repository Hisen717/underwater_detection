"""
Innovation Point 3: Feature Contrast Loss (FC-Loss)
Combined experiment: DCNv2 + Transfer Learning + P4-only PFE Neck + FC-Loss

FC-Loss Design
──────────────
Goal: force the PFEModule's fused output to maintain high spatial contrast
(sharp edges, not blurry). This directly counteracts underwater haze/blur.

Formulation (Sobel gradient sharpness):
    For the PFE's enhanced feature map E ∈ R^(B,C,H,W):
        grad_x = |E[:,:,:,1:] - E[:,:,:,:-1]|
        grad_y = |E[:,:,1:,:] - E[:,:,:-1,:]|
        grad_mean = (grad_x.mean() + grad_y.mean()) / 2
        fc_loss = ReLU(THRESHOLD - grad_mean)

If grad_mean > THRESHOLD (sharp) → loss = 0 (no penalty)
If grad_mean < THRESHOLD (blurry) → penalty proportional to blurriness

Integration: on_before_backward callback reads PFEModule._enhanced and adds
FC_WEIGHT * fc_loss to trainer.loss before the backward pass.

Weight transfer: same as train_pfe_final.py (DCN-pretrained → P4-only PFE)
  DCN  0-12 → PFE  0-12  (backbone + neck C2f-P4)
  PFE 13    → PFEModule (zero-init, α=0)
  DCN 13-22 → PFE 14-23  (+1 offset)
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

DCN_BEST   = ('./results/'
              'yolov8_dcn/dcn_pretrained/weights/best.pt')
PFE_IDX    = {13}
FC_WEIGHT  = 0.005    # auxiliary loss weight – small enough not to crowd out detection
FC_THRESH  = 0.05     # gradient sharpness threshold; penalize if below this

# ── 2. Build model and transfer weights ─────────────────────────────────────
print('Building DCN-PFE-P4only model ...')
model  = YOLO('./yolov8m-dcn-pfe-p4only.yaml')
new_sd = model.model.state_dict()

print(f'Loading DCN-pretrained from {DCN_BEST} ...')
ckpt   = torch.load(DCN_BEST, map_location='cpu', weights_only=False)
raw    = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
old_sd = raw.state_dict() if hasattr(raw, 'state_dict') else raw

copied = shape_diff = kept_new = 0
for key, val in new_sd.items():
    parts = key.split('.')
    if not (len(parts) >= 3 and parts[0] == 'model' and parts[1].isdigit()):
        kept_new += 1; continue
    new_idx = int(parts[1])
    if new_idx in PFE_IDX:
        kept_new += 1; continue
    old_idx = new_idx if new_idx <= 12 else new_idx - 1
    old_key = f'model.{old_idx}.' + '.'.join(parts[2:])
    if old_key in old_sd and old_sd[old_key].shape == val.shape:
        new_sd[key] = old_sd[old_key].clone(); copied += 1
    else:
        shape_diff += 1

model.model.load_state_dict(new_sd, strict=True)
print(f'Weight transfer: copied={copied}  diff={shape_diff}  new={kept_new}')

# ── 3. Feature Contrast Loss callback ───────────────────────────────────────
_fc_log = {'count': 0, 'total': 0.0}

def _on_before_backward(trainer):
    fc_loss = None
    for m in trainer.model.modules():
        if isinstance(m, PFEModule) and m._enhanced is not None:
            feat = m._enhanced          # (B, C, H, W), connected to graph
            m._enhanced = None          # clear NOW – prevents deepcopy failure at save
            gx   = (feat[:, :, :, 1:] - feat[:, :, :, :-1]).abs().mean()
            gy   = (feat[:, :, 1:, :] - feat[:, :, :-1, :]).abs().mean()
            grad = (gx + gy) * 0.5
            term = torch.relu(torch.tensor(FC_THRESH, device=feat.device) - grad)
            fc_loss = term if fc_loss is None else fc_loss + term

    if fc_loss is not None and fc_loss.requires_grad:
        trainer.loss = trainer.loss + FC_WEIGHT * fc_loss
        _fc_log['count'] += 1
        _fc_log['total'] += fc_loss.item()

def _on_train_epoch_end(trainer):
    n = _fc_log['count']
    if n > 0:
        avg = _fc_log['total'] / n
        print(f'  [FC-Loss] epoch={trainer.epoch}  avg_raw={avg:.4f}  '
              f'weighted={avg * FC_WEIGHT:.5f}  batches={n}')
    _fc_log['count'] = 0
    _fc_log['total'] = 0.0

model.add_callback('on_before_backward',    _on_before_backward)
model.add_callback('on_train_epoch_end',    _on_train_epoch_end)

# ── 4. Train ─────────────────────────────────────────────────────────────────
print('\nStarting DCN + PFE-P4 + FC-Loss training '
      '(nbs=32, batch=16, effective batch=32)...\n')
model.train(
    data       = './data.yaml',
    epochs     = 100,
    imgsz      = 640,
    batch      = 16,
    nbs        = 32,
    workers    = 4,
    device     = '0',
    project    = './results/yolov8_dcn_pfe',
    name       = 'pfe_contrast',
    exist_ok   = True,
    patience   = 20,
    amp        = False,
    cache      = False,
    pretrained = False,
)
