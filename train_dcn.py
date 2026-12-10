import os, sys
os.environ['PYTHONUNBUFFERED'] = '1'
sys.path.insert(0, '.')

# ── Register DCNv2 BEFORE ultralytics parses the YAML ──────────────────────
from dcn_module import DCNv2
import ultralytics.nn.tasks as _tasks
import ultralytics.nn.modules as _nnm

_tasks.parse_model.__globals__['DCNv2'] = DCNv2
_nnm.DCNv2 = DCNv2
_tasks.DCNv2 = DCNv2
# ───────────────────────────────────────────────────────────────────────────

# ── Bypass thop segfault: DeformConv2d causes SIGSEGV inside thop.profile ──
import ultralytics.utils.torch_utils as _tu
_tu.get_flops = lambda model, imgsz=640: 0.0
# ───────────────────────────────────────────────────────────────────────────

from ultralytics import YOLO

model = YOLO('./yolov8m-dcn.yaml')
model.train(
    data='./data.yaml',
    epochs=100,
    imgsz=640,
    batch=32,
    workers=4,
    device='0',
    project='./results/yolov8_dcn',
    name='dcn_run1',
    exist_ok=True,
    patience=20,
    amp=False,
    cache=True,
    pretrained=False,
)
