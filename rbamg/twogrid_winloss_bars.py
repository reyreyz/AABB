"""Bar graphs of wins/ties/losses for E' vs E and E_best, per method, and the loss cases. Writes latex/figures/twogrid_winloss.{png,pdf}"""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
exec(open('twogrid_stats_plots.py').read().split("fl = 1e-4")[0].split("D = {")[0])
D = {'2D m=64': dataset('m64?', 'm64_p*', 'm64?', '7'), '3D m=16': dataset('m16_3d', 'm16_3d', 'm16_3d*', '2')}
C = {'better': '#257de0', 'tie': '#c9ced6', 'worse': '#e0583a'}; tb = 0
cnt = lambda p, q: ((p < q - tb).sum(), (abs(p - q) <= tb).sum(), (p > q + tb).sum())
def stack(a, labels, data, title):
    y = np.arange(len(labels))[::-1]; left = np.zeros(len(labels))
    for j, k in enumerate(C):
        v = np.array([d[j] for d in data], float)
        a.barh(y, v, left=left, color=C[k], edgecolor='white', linewidth=1.5, height=.7, label=k)
        for yi, l, vi in zip(y, left, v):
            if vi / sum(data[0]) >= .06: a.text(l + vi / 2, yi, '%d' % vi, ha='center', va='center', fontsize=8, color='white' if k != 'tie' else '#333')
        left += v
    a.set(yticks=y, title=title); a.set_yticklabels(['%s\n%d / %d / %d' % (l, *d) for l, d in zip(labels, data)], fontsize=8); a.grid(axis='y', visible=False); a.set_xlabel('number of problem–method pairs')
fig = plt.figure(figsize=(11, 19)); gs = fig.add_gridspec(3, 2, height_ratios=[1, 1.25, 5], hspace=.55, wspace=.35)
for i, (lab, rows) in enumerate(D.items()):
    a = {k: np.array([x[k] for x in rows]) for k in ('E', 'B', 'X', 'S')}
    stack(fig.add_subplot(gs[0, i]), ["sparse E′ vs E", "sparse E′ vs E_best", "exact E′ vs E", "exact E′ vs E_best"],
          [cnt(a['S'], a['E']), cnt(a['S'], a['B']), cnt(a['X'], a['E']), cnt(a['X'], a['B'])], '%s (%d pairs): overall' % (lab, len(rows)))
    ms = ['RS', 'RSd', 'AIR', 'SA', 'UA', 'PW']
    stack(fig.add_subplot(gs[1, i]), ms, [cnt(np.array([r['S'] for r in rows if r['m'] == m]), np.array([r['B'] for r in rows if r['m'] == m])) for m in ms],
          '%s: sparse E′ vs E_best, per method' % lab)
fig.axes[0].legend(ncol=3, fontsize=8, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.12))
# loss cases
L_ = [(lab[:2], r) for lab, rows in D.items() for r in rows if r['S'] > r['B'] + tb]
L_.sort(key=lambda t: -t[1]['S'] / max(t[1]['B'], 1e-16))
a = fig.add_subplot(gs[2, :]); y = np.arange(len(L_))[::-1]; w = .27; f = 1e-16
for j, (k, nm, col) in enumerate((('B', 'E_best', '#8a8f98'), ('S', 'sparse E′', '#e0583a'), ('X', 'exact E′', '#257de0'))):
    a.barh(y - (j - 1) * w, [max(t[1][k], f) for t in L_], w, color=col, edgecolor='white', linewidth=.8, label=nm)
a.set_xscale('log'); a.set_xlim(f, 1); a.set_xlabel(r'two-grid $\rho$ (log scale; values below $10^{-16}$ drawn at $10^{-16}$)')
a.set_yticks(y); a.set_yticklabels(['%s %s · %s %s' % (d, t['k'][2], t['k'][0].split(' ', 1)[1], t['k'][1].replace('eps', 'ε=').replace('th', 'θ=')) for d, t in L_], fontsize=7)
a.set_title('The %d losses vs E_best (strict: E_best ρ < sparse E′ ρ), sorted by ratio sparse E′ / E_best' % len(L_)); a.legend(fontsize=8, frameon=True, loc='upper left', bbox_to_anchor=(1.0, 1.0)); a.grid(axis='y', visible=False)
fig.savefig('latex/figures/twogrid_winloss.png', dpi=200, bbox_inches='tight'); fig.savefig('latex/figures/twogrid_winloss.pdf', bbox_inches='tight')
