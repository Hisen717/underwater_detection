import csv, sys, os
sys.path.insert(0, '.')

csv_path = './results/yolov8_dcn/dcn_run1/results.csv'

with open(csv_path) as f:
    reader = csv.DictReader(f)
    rows = list(reader)

# Strip whitespace from keys
rows = [{k.strip(): v.strip() for k, v in r.items()} for r in rows]

# Find column names
print("Columns:", list(rows[0].keys()))

# Find best mAP50 epoch
map50_key = [k for k in rows[0].keys() if 'mAP50' in k and '95' not in k][0]
map5095_key = [k for k in rows[0].keys() if 'mAP50-95' in k][0]
p_key = [k for k in rows[0].keys() if 'precision' in k.lower() or 'B)' in k][0]
r_key = [k for k in rows[0].keys() if 'recall' in k.lower()][0]

best = max(rows, key=lambda r: float(r[map50_key]))
print(f"\nBest epoch: {best['                   epoch'].strip()}")
print(f"  mAP50:    {float(best[map50_key]):.4f}")
print(f"  mAP50-95: {float(best[map5095_key]):.4f}")
print(f"  Precision:{float(best[p_key]):.4f}")
print(f"  Recall:   {float(best[r_key]):.4f}")

# Last 5 epochs trend
print("\nLast 5 epochs mAP50:")
for r in rows[-5:]:
    ep = r['                   epoch'].strip()
    print(f"  epoch {ep}: mAP50={float(r[map50_key]):.4f}  mAP50-95={float(r[map5095_key]):.4f}")
