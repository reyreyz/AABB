"""Multilevel E (pyamg as shipped) vs multilevel E' per problem index: V-cycle convergence factor and work to 1e-8.
Writes latex/figures/ml_twin_index_m<m>.{png,pdf} and prints the index -> problem table.  usage: python ml_twin_index_plot.py results_ml_twin_m64.jsonl"""
import sys, json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'cm', 'font.size': 9,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6, 'xtick.major.width': .6,
                     'ytick.major.width': .6, 'xtick.major.size': 0, 'axes.grid': True, 'grid.color': '#e9e9e9', 'grid.linewidth': .5})
R = [json.loads(l) for l in open(sys.argv[1])]; m = R[0]['m']; CAP = 200
ORD = ['RS', 'RSd', 'AIR', 'SA', 'UA', 'PW']; R.sort(key=lambda o: (ORD.index(o['method']), o['fam'], o['prob']))
x = np.arange(1, len(R) + 1)
rE = np.array([min(o['E']['rho'], 1.0) for o in R]); rT = np.array([o['tw']['rho'] for o in R])
wE = np.array([o['E']['W'] * (o['E'].get('its') or CAP) for o in R]); wT = np.array([o['tw']['W'] * (o['tw'].get('its') or CAP) for o in R])
capE = np.array([not o['E'].get('its') or o['E']['its'] >= CAP for o in R]); capT = np.array([not o['tw'].get('its') or o['tw']['its'] >= CAP for o in R])
cE, cT, cL = '#8b919c', '#1f6fd1', '#c9cdd4'
fig, (a, b) = plt.subplots(2, 1, figsize=(7.0, 4.4), sharex=True, gridspec_kw=dict(hspace=.10, height_ratios=[1, 1.1]))
# method bands
groups, st = [], 0
for k in range(1, len(R) + 1):
    if k == len(R) or R[k]['method'] != R[st]['method']: groups.append((st + 1, k, R[st]['method'])); st = k
for gi, (g0, g1, nm) in enumerate(groups):
    for ax in (a, b):
        if gi % 2 == 0: ax.axvspan(g0 - .5, g1 + .5, color='#f4f6f9', lw=0, zorder=0)
    a.text((g0 + g1) / 2, 1.0, nm, ha='center', va='bottom', fontsize=8.5, color='#444', transform=a.get_xaxis_transform())
for ax, yE, yT in ((a, rE, rT), (b, wE, wT)):
    ax.vlines(x, np.minimum(yE, yT), np.maximum(yE, yT), color=cL, lw=1.6, zorder=1)
    ax.scatter(x, yE, s=30, color=cE, edgecolor='white', linewidth=.6, zorder=3)
    ax.scatter(x, yT, s=30, color=cT, marker='s', edgecolor='white', linewidth=.6, zorder=3)
    ax.grid(axis='x', visible=False); ax.set_xlim(.4, len(R) + .6)
for xx, yy, c, dx in ((x[capE], wE[capE], cE, -.0), (x[capT], wT[capT], cT, .28)):
    b.scatter(xx + dx, yy * 1.32, s=16, marker='^', color=c, zorder=3, linewidth=0)
a.set_ylim(0, 1.08); a.set_yticks([0, .25, .5, .75, 1]); a.set_ylabel(r'V-cycle factor $\rho$')
b.set_yscale('log'); b.set_ylim(40, 4500); b.set_ylabel(r'work to $10^{-8}$  [nnz$(A)$]')
b.set_xticks(x); b.tick_params(axis='x', labelsize=8); b.set_xlabel('problem index')
h = [Line2D([], [], marker='o', ls='none', color=cE, ms=6, mec='white', label='multilevel $E$ (pyamg)'),
     Line2D([], [], marker='s', ls='none', color=cT, ms=6, mec='white', label="multilevel $E'$"),
     Line2D([], [], marker='^', ls='none', color='#666', ms=4.5, label='not converged in %d cycles' % CAP)]
a.legend(handles=h, loc='lower center', bbox_to_anchor=(.5, 1.09), ncol=3, frameon=False, columnspacing=1.4, handletextpad=.3)
for ext in ('png', 'pdf'): fig.savefig('latex/figures/ml_twin_index_m%d.%s' % (m, ext), dpi=300, bbox_inches='tight')
