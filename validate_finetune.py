import sys, os, time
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
import torch, csv, glob

model = YOLO('./results/yolov8_dcn/dcn_finetune/weights/best.pt')

t0 = time.time()
results = model.val(data='./data.yaml',
                    imgsz=640, batch=32, device='0', split='test')
elapsed = time.time() - t0

names = ['holothurian','echinus','scallop','starfish','waterweeds']
print('\n========== DCN FINE-TUNE RESULTS ==========')
print(f'mAP50:     {results.box.map50:.4f}')
print(f'mAP50-95:  {results.box.map:.4f}')
print(f'Precision: {results.box.mp:.4f}')
print(f'Recall:    {results.box.mr:.4f}')
print(f'Val time:  {elapsed:.1f}s')
print('\nPer-class mAP50:')
for i,(ap50,ap) in enumerate(zip(results.box.ap50, results.box.ap)):
    print(f'  {names[i]:15s}: mAP50={ap50:.4f}  mAP50-95={ap:.4f}')

csvs = glob.glob('./results/yolov8_dcn/dcn_finetune/results.csv')
if csvs:
    with open(csvs[0]) as f: rows=list(csv.reader(f))
    hdr=[h.strip() for h in rows[0]]
    col=next((i for i,h in enumerate(hdr) if 'mAP50' in h and '95' not in h),None)
    if col:
        best=max(rows[1:], key=lambda r:float(r[col]))
        print(f'\nBest epoch: {best[0].strip()}  val mAP50={best[col].strip()}')
