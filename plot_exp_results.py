"""Generate plots for Exp1 (confusion matrix) and Exp3 (JM turbidity)."""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

ROOT   = Path(r'.')
JM_OUT = ROOT / 'exp_results' / 'jm_turbidity'
CM_OUT = ROOT / 'exp_results' / 'confusion_matrix'

# ── Plot 1: JM Turbidity curves ───────────────────────────────────────────────
data   = json.loads((JM_OUT / 'jm_turbidity_results.json').read_text(encoding='utf-8'))
levels = ['clean', 'L1', 'L2']
xlbls  = ['Clean', 'L1\n(mild)', 'L2\n(severe)']
colors  = {'DCNv2+pretrained': 'steelblue', 'PFE-final': 'firebrick'}
markers = {'DCNv2+pretrained': 'o',          'PFE-final': 's'}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, metric, ytitle in zip(axes,
                               ['mAP50', 'Core4'],
                               ['Overall mAP@0.5', 'Core-4 mAP@0.5']):
    for mname in data:
        vals = [data[mname][lv][metric] for lv in levels]
        ax.plot(xlbls, vals,
                color=colors[mname], marker=markers[mname],
                linewidth=2.2, markersize=9, label=mname)
        for x, y in zip(xlbls, vals):
            ax.annotate(f'{y:.3f}', (x, y), textcoords='offset points',
                        xytext=(0, 9), ha='center', fontsize=9,
                        color=colors[mname], fontweight='bold')
    if metric == 'Core4':
        for lv, lbl in zip(levels, xlbls):
            dcn = data['DCNv2+pretrained'][lv][metric]
            pfe = data['PFE-final'][lv][metric]
            rel = (pfe - dcn) / max(dcn, 1e-9) * 100
            mid_y = (pfe + dcn) / 2
            ax.annotate(f'+{rel:.1f}%', (lbl, mid_y),
                        textcoords='offset points', xytext=(22, 0),
                        ha='left', fontsize=8.5, color='darkgreen', fontweight='bold',
                        arrowprops=dict(arrowstyle='->', color='darkgreen', lw=0.8))
    ax.set_xlabel('Turbidity Level  (Jaffe–McGlamery physics model)', fontsize=10)
    ax.set_ylabel(ytitle, fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.35)
    # title removed — described in LaTeX \caption{}

plt.tight_layout()
for ext in ['pdf', 'png']:
    fig.savefig(JM_OUT / f'jm_turbidity_curves.{ext}', dpi=200, bbox_inches='tight')
plt.close()
print('JM turbidity curves saved.')

# ── Print FP summary ──────────────────────────────────────────────────────────
fp_data = json.loads((CM_OUT / 'fp_analysis.json').read_text(encoding='utf-8'))
print('\nFP Analysis Summary:')
for name, d in fp_data.items():
    tp   = d['ww_TP']
    fn   = d['ww_FN_to_bg']
    fp_c = d['ww_FP_to_core']
    pct  = d['ww_FP_pct']
    print(f'  {name}: TP={tp}  FN={fn}  FP_to_core={fp_c} ({pct}%)')

print('\nAll done.')
