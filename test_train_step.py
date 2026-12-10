import sys, os
os.environ['PYTHONUNBUFFERED'] = '1'
sys.path.insert(0, '.')

from dcn_module import DCNv2
import ultralytics.nn.tasks as _tasks
import ultralytics.nn.modules as _nnm
_tasks.parse_model.__globals__['DCNv2'] = DCNv2
_nnm.DCNv2 = DCNv2
_tasks.DCNv2 = DCNv2

from ultralytics import YOLO
import torch

print("Building model from YAML...")
model = YOLO('./yolov8m-dcn.yaml')
print("Model built OK")

print("Calling model.info()...")
model.info()
print("model.info() OK")

print("Running trainer setup (no training)...")
from ultralytics.models.yolo.detect import DetectionTrainer
args = dict(
    model='./yolov8m-dcn.yaml',
    data='./data.yaml',
    epochs=1,
    imgsz=640,
    batch=2,
    workers=0,
    device='0',
    project='./results/test',
    name='step_test',
    exist_ok=True,
    amp=False,
    cache=False,
    pretrained=False,
    verbose=False,
)
print("Trainer args set")
trainer = DetectionTrainer(overrides=args)
print("Trainer created OK")
trainer.setup_model()
print("setup_model OK - all steps passed!")
