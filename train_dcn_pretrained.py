import os, sys
os.environ['PYTHONUNBUFFERED'] = '1'
sys.path.insert(0, '.')

# ── 1. Register DCNv2 & patch thop before any ultralytics import ────────────
from dcn_module import DCNv2
import ultralytics.nn.tasks as _tasks
import ultralytics.nn.modules as _nnm
_tasks.parse_model.__globals__['DCNv2'] = DCNv2
_nnm.DCNv2 = DCNv2
_tasks.DCNv2 = DCNv2

import ultralytics.utils.torch_utils as _tu
_tu.get_flops = lambda model, imgsz=640: 0.0
# ────────────────────────────────────────────────────────────────────────────

from ultralytics import YOLO
import torch

# ── 2. Build DCN model (random init) ────────────────────────────────────────
print("Building DCN model from YAML...")
dcn = YOLO('./yolov8m-dcn.yaml')
dcn_sd = dcn.model.state_dict()

# ── 3. Load official yolov8m.pt weights ─────────────────────────────────────
print("Loading official yolov8m.pt...")
official = YOLO('yolov8m.pt')          # auto-downloads if not cached
official_sd = official.model.state_dict()
del official

# ── 4. Partial weight transfer ───────────────────────────────────────────────
# Strategy:
#   a) Direct match  : same key, same shape → copy as-is
#   b) DCNv2 remap   : model.X.dcn.weight ← model.X.conv.weight (same shape)
#                      model.X.bn.*       ← model.X.bn.*         (same shape)
#   c) New DCN params: offset_conv.*, mask_conv.* → keep zero init
#                      (zero offset = standard conv at training start)

copied = skipped_shape = skipped_new = 0
new_sd = {}

for dcn_key, dcn_val in dcn_sd.items():
    # Build candidate official key
    official_key = dcn_key.replace('.dcn.weight', '.conv.weight') \
                          .replace('.dcn.bias',   '.conv.bias')

    if official_key in official_sd:
        src = official_sd[official_key]
        if src.shape == dcn_val.shape:
            new_sd[dcn_key] = src.clone()
            copied += 1
        else:
            new_sd[dcn_key] = dcn_val   # keep random init, shape mismatch
            skipped_shape += 1
            print(f"  shape mismatch: {dcn_key}  {tuple(dcn_val.shape)} vs {tuple(src.shape)}")
    else:
        new_sd[dcn_key] = dcn_val       # no match → keep zero/random init
        skipped_new += 1

dcn.model.load_state_dict(new_sd, strict=True)

total = copied + skipped_shape + skipped_new
print(f"\nWeight transfer summary:")
print(f"  Copied (matching shape) : {copied:4d} / {total}")
print(f"  Skipped (shape mismatch): {skipped_shape:4d}  ← should be 0")
print(f"  New (DCNv2 offset/mask) : {skipped_new:4d}  ← zero-init, intended")

# ── 5. Save the initialised checkpoint so training can resume if needed ──────
ckpt_path = './dcn_pretrained_init.pt'
torch.save({'model': dcn.model, 'epoch': -1}, ckpt_path)
print(f"\nSaved init checkpoint → {ckpt_path}")

# ── 6. Train ─────────────────────────────────────────────────────────────────
print("\nStarting training with pretrained backbone...\n")
dcn.train(
    data='./data.yaml',
    epochs=100,
    imgsz=640,
    batch=32,
    workers=4,
    device='0',
    project='./results/yolov8_dcn',
    name='dcn_pretrained',
    exist_ok=True,
    patience=20,
    amp=False,
    cache=True,
    pretrained=False,   # weights already loaded above; skip ultralytics auto-load
)
