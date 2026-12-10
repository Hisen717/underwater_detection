import sys, os
os.environ['PYTHONUNBUFFERED'] = '1'
sys.path.insert(0, '.')

from dcn_module import DCNv2
import ultralytics.nn.tasks as _tasks
import ultralytics.nn.modules as _nnm
_tasks.parse_model.__globals__['DCNv2'] = DCNv2
_nnm.DCNv2 = DCNv2
_tasks.DCNv2 = DCNv2

import ultralytics.utils.torch_utils as _tu
_tu.get_flops = lambda model, imgsz=640: 0.0

from ultralytics import YOLO
import time

model = YOLO('./results/yolov8_dcn/dcn_pretrained/weights/best.pt')

t0 = time.time()
results = model.val(
    data='./data.yaml',
    imgsz=640,
    batch=32,
    device='0',
    split='test',
)
elapsed = time.time() - t0

print("\n========== DCN MODEL FINAL RESULTS ==========")
print(f"mAP50:     {results.box.map50:.4f}")
print(f"mAP50-95:  {results.box.map:.4f}")
print(f"Precision: {results.box.mp:.4f}")
print(f"Recall:    {results.box.mr:.4f}")
print(f"Val time:  {elapsed:.1f}s for {results.box.nc} classes")

names = ['holothurian', 'echinus', 'scallop', 'starfish', 'waterweeds']
print("\nPer-class mAP50:")
for i, (ap50, ap) in enumerate(zip(results.box.ap50, results.box.ap)):
    print(f"  {names[i]:15s}: mAP50={ap50:.4f}  mAP50-95={ap:.4f}")

# Params
print(f"\nParams: {sum(p.numel() for p in model.model.parameters()):,}")

# Speed
from ultralytics import YOLO as _Y2
import torch
dummy = torch.randn(1, 3, 640, 640).cuda()
model.model.eval().cuda()
# Warmup
for _ in range(10):
    with torch.no_grad(): model.model(dummy)
# Time
t1 = time.time()
for _ in range(100):
    with torch.no_grad(): model.model(dummy)
ms_per = (time.time() - t1) / 100 * 1000
print(f"Inference: {ms_per:.1f} ms/img  =>  {1000/ms_per:.0f} FPS (RTX 4090)")
