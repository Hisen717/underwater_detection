"""Generate domain-gap bar chart and update duo_results JSON."""
import json, shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

ROOT    = Path(__file__).resolve().parent
OUT_DIR = ROOT / 'exp_results' / 'duo_zeroshot'
PAPER   = ROOT / 'Paper_Draft_LaTeX' / 'figures'
ISJ     = ROOT / 'isj submission' / 'figures'
OUT_DIR.mkdir(parents=True, exist_ok=True)
PAPER.mkdir(parents=True, exist_ok=True)
ISJ.mkdir(parents=True, exist_ok=True)

# Complete results (URPC from main experiments, DUO from zero-shot runs)
results = {
    'DCNv2+pretrained': {
        'urpc_Core4': 0.860, 'urpc_mAP50': 0.816,
        'duo_Core4':  0.0017, 'duo_mAP50': 0.0017,
        'per_cls_duo': [0.0007, 0.0054, 0.0008, 0.0000],
    },
    'PFE-final': {
        'urpc_Core4': 0.868, 'urpc_mAP50': 0.793,
        'duo_Core4':  0.0019, 'duo_mAP50': 0.0019,
        'per_cls_duo': [0.0008, 0.0042, 0.0009, 0.0016],
    },
}
(OUT_DIR / 'duo_results.json').write_text(
    json.dumps(results, indent=2), encoding='utf-8')
print('Updated duo_results.json')

# ── Bar chart ─────────────────────────────────────────────────────────────────
labels   = list(results.keys())
urpc_c4  = [results[n]['urpc_Core4'] for n in labels]
duo_c4   = [results[n]['duo_Core4']  for n in labels]
gap      = [u - d for u, d in zip(urpc_c4, duo_c4)]

x = np.arange(len(labels))
w = 0.32

fig, ax = plt.subplots(figsize=(9.5, 5.8))
b1 = ax.bar(x - w/2, urpc_c4, w, label='URPC (in-domain)',
            color=['#1f77b4', '#d62728'], edgecolor='k', lw=0.7, alpha=0.9)
b2 = ax.bar(x + w/2, duo_c4,  w, label='DUO (zero-shot)',
            color=['#aec7e8', '#f4a999'], edgecolor='k', lw=0.7, alpha=0.9)

# Value labels
for bar, v in zip(b1, urpc_c4):
    ax.text(bar.get_x()+bar.get_width()/2, v+0.005, f'{v:.3f}',
            ha='center', va='bottom', fontsize=14, fontweight='bold')
for bar, v in zip(b2, duo_c4):
    ax.text(bar.get_x()+bar.get_width()/2, v+0.005, f'{v:.4f}',
            ha='center', va='bottom', fontsize=13)

# Domain gap annotation
for i, (u, d, g) in enumerate(zip(urpc_c4, duo_c4, gap)):
    ax.annotate(
        f'Gap: {g:.3f}\n({g/u*100:.0f}%)',
        xy=(i, u/2), ha='center', va='center', fontsize=13,
        color='white', fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.2', fc='#555', alpha=0.7))

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=15)
ax.set_ylabel('Core-4 mAP@0.5', fontsize=16)
ax.set_ylim(0, 1.05)
ax.legend(fontsize=14, loc='upper right')
ax.tick_params(axis='y', labelsize=14)
ax.grid(axis='y', alpha=0.4)

# Inset: zoom on DUO bar (magnified)
axin = ax.inset_axes([0.58, 0.38, 0.38, 0.35])
axin.bar(x - w/2, duo_c4, w, color=['#1f77b4','#d62728'], edgecolor='k', lw=0.7, alpha=0.9)
axin.bar(x + w/2, [0,0],  w, color=['#aec7e8','#f4a999'], edgecolor='k', lw=0.7, alpha=0.9)
axin.set_xticks(x); axin.set_xticklabels(['DCNv2','PFE'], fontsize=10)
axin.set_ylim(0, 0.006); axin.set_title('DUO detail', fontsize=11)
axin.yaxis.set_major_formatter(plt.matplotlib.ticker.FormatStrFormatter('%.4f'))
axin.tick_params(axis='y', labelsize=9)
axin.grid(axis='y', alpha=0.4)

plt.tight_layout()
for ext in ['pdf', 'png']:
    p = OUT_DIR / f'duo_domain_gap.{ext}'
    fig.savefig(p, dpi=200, bbox_inches='tight')
shutil.copy2(OUT_DIR / 'duo_domain_gap.png', PAPER / 'duo_domain_gap.png')
shutil.copy2(OUT_DIR / 'duo_domain_gap.png', ISJ / 'duo_domain_gap.png')
plt.close()
print('Saved duo_domain_gap.png (and copied to Paper_Draft_LaTeX/figures)')
