"""
Plot training comparison curves for paper figures.
Generates two publication-quality figures:
  Fig 1 – Architecture ablation: Baseline vs DCN variants
  Fig 2 – Module ablation: DCN_pretrained vs PFE variants
Run: python plot_training.py
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path

BASE   = Path(__file__).parent / "results"
OUT    = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

# ── Load CSVs ────────────────────────────────────────────────────────────────
def load(rel):
    p = BASE / rel
    if not p.exists():
        print(f"  [WARN] missing: {p}")
        return None
    df = pd.read_csv(p)
    df.columns = df.columns.str.strip()
    return df

runs = {
    "Baseline (YOLOv8m)":      None,                      # no CSV – flat reference line
    "DCNv2 (scratch)":         load("yolov8_dcn/dcn_run1/results.csv"),
    "DCNv2 (pretrained)":      load("yolov8_dcn/dcn_pretrained/results.csv"),
    "DCNv2 (fine-tuned)":      load("yolov8_dcn/dcn_finetune/results.csv"),
    "PFE-neck (v1)":           load("yolov8_dcn_pfe/pfe_run1/results.csv"),
    "PFE-neck (v2)":           load("yolov8_dcn_pfe/pfe_neck_v2/results.csv"),
    "PFE-final":               load("yolov8_dcn_pfe/pfe_final/results.csv"),
    "PFE + FC-Loss":           load("yolov8_dcn_pfe/pfe_contrast/results.csv"),
}

BASELINE_MAP50 = 0.816   # reference line from 3090 run

COL = "metrics/mAP50(B)"

STYLE = {
    "Baseline (YOLOv8m)":  dict(color="#2ca02c", lw=2,   ls="--", zorder=5),
    "DCNv2 (scratch)":     dict(color="#aec7e8", lw=1.5, ls="-"),
    "DCNv2 (pretrained)":  dict(color="#1f77b4", lw=2,   ls="-"),
    "DCNv2 (fine-tuned)":  dict(color="#ff7f0e", lw=2,   ls="-"),
    "PFE-neck (v1)":       dict(color="#c5b0d5", lw=1.5, ls="-"),
    "PFE-neck (v2)":       dict(color="#9467bd", lw=1.5, ls="-"),
    "PFE-final":           dict(color="#d62728", lw=2,   ls="-"),
    "PFE + FC-Loss":       dict(color="#e377c2", lw=2,   ls="-"),
}

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
})

# ─────────────────────────────────────────────────────────────────────────────
# Figure 1 – Architecture Contribution: Baseline / DCN scratch / DCN pretrained
# ─────────────────────────────────────────────────────────────────────────────
fig1_runs = ["DCNv2 (scratch)", "DCNv2 (pretrained)", "DCNv2 (fine-tuned)"]

fig, ax = plt.subplots(figsize=(8, 5))

# Baseline flat dashed line
ax.axhline(BASELINE_MAP50, label="Baseline (YOLOv8m)",
           **{k: v for k, v in STYLE["Baseline (YOLOv8m)"].items()})

for name in fig1_runs:
    df = runs[name]
    if df is None:
        continue
    epoch = df["epoch"]
    map50 = df[COL].clip(0, 1)
    ax.plot(epoch, map50, label=name, **STYLE[name])
    # Annotate peak
    best_e = epoch.iloc[map50.idxmax()]
    best_v = map50.max()
    ax.annotate(f"{best_v:.3f}", xy=(best_e, best_v),
                xytext=(best_e + 1, best_v + 0.005),
                fontsize=8, color=STYLE[name]["color"])

ax.set_xlabel("Epoch", fontsize=12)
ax.set_ylabel("mAP@0.5", fontsize=12)
# title removed for SCI publication (described in \caption{})
ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
ax.set_ylim(0, 0.90)
ax.legend(fontsize=10, loc="lower right")
fig.tight_layout()
p1 = OUT / "fig1_architecture_contribution.png"
fig.savefig(p1, dpi=200)
print(f"Saved: {p1}")

# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 – Module Ablation: DCN_pretrained / PFE variants / PFE+FC-Loss
# ─────────────────────────────────────────────────────────────────────────────
fig2_runs = ["DCNv2 (pretrained)", "PFE-neck (v2)", "PFE-final"]

fig, ax = plt.subplots(figsize=(8, 5))

ax.axhline(BASELINE_MAP50, label="Baseline (YOLOv8m)",
           **{k: v for k, v in STYLE["Baseline (YOLOv8m)"].items()})

for name in fig2_runs:
    df = runs[name]
    if df is None:
        continue
    epoch = df["epoch"]
    map50 = df[COL].clip(0, 1)
    ax.plot(epoch, map50, label=name, **STYLE[name])
    best_e = epoch.iloc[map50.idxmax()]
    best_v = map50.max()
    ax.annotate(f"{best_v:.3f}", xy=(best_e, best_v),
                xytext=(best_e + 1, best_v + 0.004),
                fontsize=8, color=STYLE[name]["color"])

ax.set_xlabel("Epoch", fontsize=12)
ax.set_ylabel("mAP@0.5", fontsize=12)
# title removed for SCI publication (described in \caption{})
ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
ax.set_ylim(0, 0.90)
ax.legend(fontsize=10, loc="lower right")
fig.tight_layout()
p2 = OUT / "fig2_module_ablation.png"
fig.savefig(p2, dpi=200)
print(f"Saved: {p2}")

# ─────────────────────────────────────────────────────────────────────────────
# Summary Table
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print(f"{'Model':<25} {'Best mAP50':>10} {'Best epoch':>12}")
print("=" * 55)
print(f"{'Baseline (YOLOv8m)':<25} {BASELINE_MAP50:>10.3f} {'reference':>12}")
for name, df in runs.items():
    if df is None:
        continue
    best_v = df[COL].clip(0, 1).max()
    best_e = int(df["epoch"].iloc[df[COL].clip(0, 1).idxmax()])
    print(f"{name:<25} {best_v:>10.3f} {best_e:>12}")
print("=" * 55)
