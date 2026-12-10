"""
Robustness validation across Clean / L1 (mild) / L2 (severe) noise levels.
Runs 4 validations: 2 models × 2 noise levels, then plots Core-4 trend chart.
Run: python validate_robustness.py
"""
import sys, time, json
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

# ── Register custom modules ───────────────────────────────────────────────────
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

NAMES = ["holothurian", "echinus", "scallop", "starfish", "waterweeds"]
CORE4 = ["holothurian", "echinus", "scallop", "starfish"]

MODELS = {
    "DCNv2+pretrained": ROOT / "results" / "yolov8_dcn" / "dcn_pretrained" / "weights" / "best.pt",
    "PFE-final":        ROOT / "results" / "yolov8_dcn_pfe" / "pfe_final" / "weights" / "best.pt",
}

CONDITIONS = {
    "Clean":  str(ROOT / "data_local.yaml"),
    "L1 (mild,  70% brightness, noise σ=15)": str(ROOT / "data_local_l1.yaml"),
    "L2 (severe, 40% brightness, noise σ=35)": str(ROOT / "data_local_l2.yaml"),
}

# Pre-load Clean results from previous run to save time
CLEAN_RESULTS = {
    "DCNv2+pretrained": {
        "map50_all": 0.8157, "map50_95": 0.4675,
        "per_class": {"holothurian": 0.9214, "echinus": 0.8908,
                      "scallop": 0.7582, "starfish": 0.8686, "waterweeds": 0.6394},
        "core4": 0.8598,
    },
    "PFE-final": {
        "map50_all": 0.7934, "map50_95": 0.4614,
        "per_class": {"holothurian": 0.9274, "echinus": 0.8906,
                      "scallop": 0.7798, "starfish": 0.8746, "waterweeds": 0.4947},
        "core4": 0.8681,
    },
}

all_results = {mname: {"Clean": CLEAN_RESULTS[mname]} for mname in MODELS}

# ── Run 4 validations (L1 + L2 for each model) ───────────────────────────────
noise_conditions = {k: v for k, v in CONDITIONS.items() if k != "Clean"}

for mname, wpath in MODELS.items():
    print(f"\n{'='*60}")
    print(f"  Model: {mname}")
    print(f"{'='*60}")
    model = YOLO(str(wpath))

    for cond_name, data_yaml in noise_conditions.items():
        print(f"\n  Condition: {cond_name}")
        t0 = time.time()
        res = model.val(
            data=data_yaml, imgsz=640, batch=8,
            device="cpu", split="val", verbose=False,
        )
        elapsed = time.time() - t0

        ap50 = list(res.box.ap50)
        pc   = {NAMES[i]: ap50[i] for i in range(len(NAMES))}
        core4 = sum(pc[c] for c in CORE4) / 4

        all_results[mname][cond_name] = {
            "map50_all": res.box.map50,
            "map50_95":  res.box.map,
            "per_class": pc,
            "core4":     core4,
        }

        print(f"    mAP@0.5 overall : {res.box.map50:.4f}")
        print(f"    Core-4 avg      : {core4:.4f}")
        for n in CORE4:
            print(f"      {n:<15}: {pc[n]:.4f}")
        print(f"    Time: {elapsed:.1f}s")

# ── Save raw results ──────────────────────────────────────────────────────────
out_json = ROOT / "robustness_results.json"
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(all_results, f, indent=2)
print(f"\nSaved raw results → {out_json}")

# ── Print summary table ───────────────────────────────────────────────────────
short_conds = {
    "Clean": "Clean",
    "L1 (mild,  70% brightness, noise σ=15)": "L1 (mild)",
    "L2 (severe, 40% brightness, noise σ=35)": "L2 (severe)",
}

print(f"\n\n{'#'*65}")
print("  ROBUSTNESS SUMMARY — Core-4 mAP@0.5")
print(f"{'#'*65}")
header = f"  {'Condition':<25}"
for m in MODELS:
    header += f"  {m:>20}"
header += f"  {'Δ (PFE−DCN)':>14}"
print(header)
print(f"  {'-'*63}")

for cond_full, cond_short in short_conds.items():
    dcn_c4 = all_results["DCNv2+pretrained"][cond_full]["core4"]
    pfe_c4 = all_results["PFE-final"][cond_full]["core4"]
    delta   = pfe_c4 - dcn_c4
    sign    = "▲" if delta >= 0 else "▼"
    print(f"  {cond_short:<25}  {dcn_c4:>20.4f}  {pfe_c4:>20.4f}  {sign}{abs(delta):.4f}")

# ── Plot robustness chart ─────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
})

cond_labels = ["Clean", "L1\n(mild)", "L2\n(severe)"]
x = np.arange(len(cond_labels))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

COLORS = {"DCNv2+pretrained": "#1f77b4", "PFE-final": "#d62728"}
MARKERS = {"DCNv2+pretrained": "o", "PFE-final": "s"}

for ax, metric_key, ylabel, title in [
    (ax1, "core4",     "Core-4 mAP@0.5",    "Robustness — Core-4 mAP@0.5"),
    (ax2, "map50_all", "Overall mAP@0.5",   "Robustness — Overall mAP@0.5"),
]:
    for mname in MODELS:
        vals = [all_results[mname][cf][metric_key]
                for cf in ["Clean",
                           "L1 (mild,  70% brightness, noise σ=15)",
                           "L2 (severe, 40% brightness, noise σ=35)"]]
        ax.plot(x, vals, marker=MARKERS[mname], lw=2.5, ms=9,
                color=COLORS[mname], label=mname, zorder=5)
        for xi, v in zip(x, vals):
            ax.annotate(f"{v:.3f}", xy=(xi, v),
                        xytext=(0, 10), textcoords="offset points",
                        ha="center", fontsize=9, color=COLORS[mname])

    ax.set_xticks(x)
    ax.set_xticklabels(cond_labels, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13, pad=12)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    ax.set_ylim(0.3, 1.0)
    ax.legend(fontsize=10, loc="lower left")

    # Shade degradation region
    ax.axvspan(0.5, 2.5, alpha=0.04, color="red", label="_nolegend_")
    ax.text(1.5, 0.33, "← noise stress →", ha="center", fontsize=9,
            color="gray", style="italic")

fig.suptitle("Model Robustness Under Simulated Underwater Turbidity\n"
             "(Gaussian noise + brightness attenuation)", fontsize=14, y=1.02)
fig.tight_layout()

out_fig = ROOT / "figures" / "fig3_robustness.png"
fig.savefig(str(out_fig), dpi=200, bbox_inches="tight")
print(f"\nSaved robustness chart → {out_fig}")

# Per-class degradation breakdown
fig2, axes = plt.subplots(1, 4, figsize=(16, 4.5), sharey=False)
for i, cls in enumerate(CORE4):
    ax = axes[i]
    for mname in MODELS:
        vals = [all_results[mname][cf]["per_class"][cls]
                for cf in ["Clean",
                           "L1 (mild,  70% brightness, noise σ=15)",
                           "L2 (severe, 40% brightness, noise σ=35)"]]
        ax.plot(x, vals, marker=MARKERS[mname], lw=2, ms=8,
                color=COLORS[mname], label=mname)
    ax.set_xticks(x)
    ax.set_xticklabels(["Clean", "L1", "L2"], fontsize=10)
    ax.set_title(cls, fontsize=12)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    ax.grid(True, alpha=0.35, ls="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if i == 0:
        ax.set_ylabel("mAP@0.5", fontsize=11)
    ax.legend(fontsize=8, loc="lower left")

fig2.suptitle("Per-Class Robustness Breakdown (Core-4 Categories)", fontsize=13)
fig2.tight_layout()
out_fig2 = ROOT / "figures" / "fig4_perclass_robustness.png"
fig2.savefig(str(out_fig2), dpi=200, bbox_inches="tight")
print(f"Saved per-class chart   → {out_fig2}")
