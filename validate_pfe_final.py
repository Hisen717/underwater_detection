import sys, os, time
os.environ['PYTHONUNBUFFERED'] = '1'
sys.path.insert(0, '.')

from dcn_module    import DCNv2
from pfe_module_v2 import PFEModule
import ultralytics.nn.tasks  as _tasks
import ultralytics.nn.modules as _nnm
for _cls in (DCNv2, PFEModule):
    _tasks.parse_model.__globals__[_cls.__name__] = _cls
    setattr(_nnm, _cls.__name__, _cls)
    setattr(_tasks, _cls.__name__, _cls)
import ultralytics.utils.torch_utils as _tu
_tu.get_flops = lambda model, imgsz=640: 0.0

from ultralytics import YOLO
import torch

model = YOLO('./results/yolov8_dcn_pfe/pfe_final/weights/best.pt')

t0 = time.time()
results = model.val(
    data='./data.yaml',
    imgsz=640, batch=32, device='0', split='test',
)
elapsed = time.time() - t0

names = ['holothurian', 'echinus', 'scallop', 'starfish', 'waterweeds']

print('\n========== PFE-FINAL (P4-only Neck, eff.batch=32) ==========')
print(f'mAP50:     {results.box.map50:.4f}')
print(f'mAP50-95:  {results.box.map:.4f}')
print(f'Precision: {results.box.mp:.4f}')
print(f'Recall:    {results.box.mr:.4f}')
print(f'Val time:  {elapsed:.1f}s')

print('\nPer-class mAP50:')
for i, (ap50, ap) in enumerate(zip(results.box.ap50, results.box.ap)):
    print(f'  {names[i]:15s}: mAP50={ap50:.4f}  mAP50-95={ap:.4f}')

print(f'\nParams: {sum(p.numel() for p in model.model.parameters()):,}')

model.model.eval().cuda()
dummy = torch.randn(1, 3, 640, 640).cuda()
for _ in range(10):
    with torch.no_grad(): model.model(dummy)
t1 = time.time()
for _ in range(100):
    with torch.no_grad(): model.model(dummy)
ms = (time.time() - t1) / 100 * 1000
print(f'Inference: {ms:.1f} ms/img  =>  {1000/ms:.0f} FPS')

print('\nPFEModule alpha:')
for name, p in model.model.named_parameters():
    if 'alpha' in name:
        print(f'  {name}: {p.item():.4f}')

# Also check epochs / best epoch from results csv
import glob, csv
csvs = glob.glob('./results/yolov8_dcn_pfe/pfe_final/results.csv')
if csvs:
    with open(csvs[0]) as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    map50_col = next((i for i, h in enumerate(header) if 'mAP50' in h and '95' not in h), None)
    if map50_col:
        best_row  = max(rows[1:], key=lambda r: float(r[map50_col]))
        best_ep   = best_row[0].strip()
        best_map  = best_row[map50_col].strip()
        print(f'\nBest epoch: {best_ep}  val mAP50={best_map}')
        print(f'Total epochs trained: {len(rows)-1}')
