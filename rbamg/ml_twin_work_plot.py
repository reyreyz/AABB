"""Work statistics plot, multilevel E' vs ML-E and ML-E_best: per case total work to 1e-8, work per cycle, cycles.
Writes latex/figures/ml_twin_work_m<m>.{png,pdf}.  usage: python ml_twin_work_plot.py results_ml_twin_m64.jsonl"""
import sys, json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': .6})
R = [json.loads(l) for l in open(sys.argv[1])]; m = R[0]['m']; CAP = 200
ORD = ['RS', 'RSd', 'AIR', 'SA', 'UA', 'PW']; R.sort(key=lambda o: (ORD.index(o['method']), o['fam'], o['prob']))
def best(o):
    ks = [k for k in ('E', 'blk', 'blkfull', 'ff') if k in o and 'rho' in o[k]]; return min(ks, key=lambda k: (o[k]['rho'], o[k]['W']))
S = [('E', 'ML-E (as shipped)', '#b9bec7'), ('B', 'ML-E_best', '#6b7280'), ('T', "multilevel E′", '#257de0')]
def get(o, p): return o['E'] if p == 'E' else o[best(o)] if p == 'B' else o['tw']
lab = ['%s · %s %s' % (o['method'], o['fam'].split(' ', 1)[1], o['prob'].replace('eps', 'ε=').replace(' th', ' θ=')) for o in R]
y = np.arange(len(R))[::-1]; h = .27
fig, ax = plt.subplots(1, 3, figsize=(13, 9), sharey=True, gridspec_kw=dict(width_ratios=[1.5, 1, 1], wspace=.08))
for j, (p, nm, col) in enumerate(S):
    st = [get(o, p) for o in R]; its = np.array([s['its'] if s.get('its') else CAP for s in st], float)
    capped = np.array([not s.get('its') or s['its'] >= CAP for s in st]); W = np.array([s['W'] for s in st])
    yy = y + (1 - j) * h
    ax[0].barh(yy, W * its, h, color=col, label=nm, edgecolor='white', linewidth=.5)
    for yi, v, c in zip(yy, W * its, capped):
        if c: ax[0].text(v * 1.08, yi, '≥', va='center', fontsize=7, color='#b03a20')
    ax[1].barh(yy, W, h, color=col, edgecolor='white', linewidth=.5)
    ax[2].barh(yy, its, h, color=col, edgecolor='white', linewidth=.5)
ax[0].set_xscale('log'); ax[0].set_xlabel('total work to reach 10⁻⁸  (nnz(A) units, log)'); ax[0].set_title('Total work = work/cycle × cycles')
ax[1].set_xlabel('work per V-cycle (nnz(A) units)'); ax[1].set_title('Cost of one cycle')
ax[2].set_xscale('log'); ax[2].set_xlabel('V-cycles to 10⁻⁸ (log; cap 200)'); ax[2].set_title('Cycles needed')
ax[0].set_yticks(y); ax[0].set_yticklabels(lab, fontsize=7.5)
for a in ax: a.grid(axis='y', visible=False)
for k in range(1, len(R)):
    if R[k]['method'] != R[k - 1]['method']:
        for a in ax: a.axhline(y[k] + .5, color='#999', lw=.6)
ax[0].legend(loc='lower left', bbox_to_anchor=(0, 1.04), ncol=3, frameon=False)
B = np.array([get(o, 'B')['W'] * (get(o, 'B').get('its') or CAP) for o in R]); T = np.array([o['tw']['W'] * (o['tw'].get('its') or CAP) for o in R])
fig.suptitle('m = %d (n = %d): multilevel E′ is cheaper on %d / %d; median total work %.0f vs %.0f (ratio %.2f); ≥ = baseline hit the %d-cycle cap (work is a lower bound)'
             % (m, R[0]['n'], (T < B).sum(), len(R), np.median(T), np.median(B), np.median(T / B), CAP), fontsize=9.5, y=.995)
fig.savefig('latex/figures/ml_twin_work_m%d.png' % m, dpi=200, bbox_inches='tight'); fig.savefig('latex/figures/ml_twin_work_m%d.pdf' % m, bbox_inches='tight')
