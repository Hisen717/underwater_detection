import sys, os
os.environ['PYTHONUNBUFFERED'] = '1'
sys.path.insert(0, '.')

from dcn_module import DCNv2
import ultralytics.nn.tasks as _tasks
import ultralytics.nn.modules as _nnm
_tasks.parse_model.__globals__['DCNv2'] = DCNv2
_nnm.DCNv2 = DCNv2
_tasks.DCNv2 = DCNv2

print("Step 1: importing YOLO")
from ultralytics import YOLO

print("Step 2: building model")
model = YOLO('./yolov8m-dcn.yaml')

print("Step 3: moving to GPU")
model = model.cuda()

print("Step 4: test forward pass")
import torch
x = torch.randn(1, 3, 640, 640).cuda()
with torch.no_grad():
    out = model.model(x)
print(f"Forward OK: {[o.shape for o in out]}")

print("Step 5: model.info()")
model.info()

print("All steps passed!")
