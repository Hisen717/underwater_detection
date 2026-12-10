"""
Fine-tune DCNv2+pretrained best.pt with very small LR for 20 more epochs.
Goal: squeeze out extra mAP50 above 0.816.
  lr0  = 5e-4   (50× smaller than default 0.01)
  lrf  = 0.01   (cosine decay to 5e-6)
  No architecture change – pure DCN model.
"""
import os, sys
os.environ['PYTHONUNBUFFERED'] = '1'
sys.path.insert(0, '.')

from dcn_module import DCNv2
import ultralytics.nn.tasks  as _tasks
import ultralytics.nn.modules as _nnm
_tasks.parse_model.__globals__['DCNv2'] = DCNv2
setattr(_nnm,   'DCNv2', DCNv2)
setattr(_tasks, 'DCNv2', DCNv2)

import ultralytics.utils.torch_utils as _tu
_tu.get_flops = lambda model, imgsz=640: 0.0

from ultralytics import YOLO

DCN_BEST = ('./results/'
            'yolov8_dcn/dcn_pretrained/weights/best.pt')

print(f'Loading {DCN_BEST} ...')
model = YOLO(DCN_BEST)

print('Starting fine-tune: 20 epochs, lr0=5e-4\n')
model.train(
    data       = './data.yaml',
    epochs     = 20,
    imgsz      = 640,
    batch      = 32,
    workers    = 4,
    device     = '0',
    lr0        = 5e-4,
    lrf        = 0.01,
    warmup_epochs = 0,
    project    = './results/yolov8_dcn',
    name       = 'dcn_finetune',
    exist_ok   = True,
    patience   = 10,
    amp        = False,
    cache      = True,
    pretrained = False,
)
