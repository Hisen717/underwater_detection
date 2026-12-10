"""
Local CPU validation for pfe_final model only.
Run: python validate_pfe_final_local.py
"""
import sys, os, time
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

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

DATA  = str(ROOT / "data_local.yaml")
NAMES = ["holothurian", "echinus", "scallop", "starfish", "waterweeds"]
CORE4 = ["holothurian", "echinus", "scallop", "starfish"]
WP    = ROOT / "results" / "yolov8_dcn_pfe" / "pfe_final" / "weights" / "best.pt"

print(f"Validating PFE-final (α=−0.666) on test set…")
model = YOLO(str(WP))
t0 = time.time()
res = model.val(data=DATA, imgsz=640, batch=8, device="cpu", split="test", verbose=False)
elapsed = time.time() - t0

ap50  = list(res.box.ap50)
ap    = list(res.box.ap)
pc    = {NAMES[i]: ap50[i] for i in range(len(NAMES))}
core4 = sum(pc[c] for c in CORE4) / 4

print(f"\n{'='*50}")
print(f"  PFE-final (α=−0.666)  –  Test Set Results")
print(f"{'='*50}")
print(f"  Overall mAP@0.5      : {res.box.map50:.4f}")
print(f"  Overall mAP@0.5:0.95 : {res.box.map:.4f}")
print(f"  Precision            : {res.box.mp:.4f}")
print(f"  Recall               : {res.box.mr:.4f}")
print(f"  Time                 : {elapsed:.1f}s\n")
print(f"  {'Class':<15} mAP@0.5")
print(f"  {'-'*30}")
for n in NAMES:
    marker = " ◄" if n in CORE4 else ""
    print(f"  {n:<15} {pc[n]:.4f}{marker}")
print(f"  {'-'*30}")
print(f"  Core-4 avg           : {core4:.4f}")

out = ROOT / "pfe_final_val_results.txt"
with open(out, "w") as f:
    f.write(f"map50_all={res.box.map50:.4f}\nmap50_95={res.box.map:.4f}\ncore4={core4:.4f}\n")
    for n in NAMES:
        f.write(f"{n}={pc[n]:.4f}\n")
print(f"\nSaved to: {out}")
