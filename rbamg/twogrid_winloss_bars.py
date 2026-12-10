"""Bar graphs of wins/ties/losses for E' vs E and E_best, per method, and the loss cases. Writes latex/figures/twogrid_winloss.{png,pdf}"""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
exec(open('twogrid_stats_plots.py').read().split("fl = 1e-4")[0].split("D = {")[0])
D = {'2D, n=64²': dataset('m64_p*'), '3D, n=16³': dataset('m16_3d')}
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
fig = plt.figure(figsize=(11, 15)); gs = fig.add_gridspec(4, 2, height_ratios=[1, 1.25, 1.3, 1.3], hspace=.55, wspace=.35)
for i, (lab, rows) in enumerate(D.items()):
    a = {k: np.array([x[k] for x in rows]) for k in ('E', 'B', 'X', 'S')}
    stack(fig.add_subplot(gs[0, i]), ["approx. ideal\nvs pyamg", "approx. ideal\nvs pyamg-best", "ideal\nvs pyamg", "ideal\nvs pyamg-best"],
          [cnt(a['S'], a['E']), cnt(a['S'], a['B']), cnt(a['X'], a['E']), cnt(a['X'], a['B'])], '%s (%d pairs): overall' % (lab, len(rows)))
    ms = ['RS', 'RSd', 'AIR', 'SA', 'UA', 'PW']
    stack(fig.add_subplot(gs[1, i]), ms, [cnt(np.array([r['S'] for r in rows if r['m'] == m]), np.array([r['B'] for r in rows if r['m'] == m])) for m in ms],
          '%s: approx. ideal vs pyamg-best, per method' % lab)
fig.axes[0].legend(ncol=3, fontsize=8, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.12))
# magnitude: every pair, sorted gap in rho, and iterations to 1e-8
for i, (lab, rows) in enumerate(D.items()):
    b = np.array([r['B'] for r in rows]); s_ = np.array([r['S'] for r in rows]); d = np.sort(b - s_)[::-1]
    a = fig.add_subplot(gs[2, i]); x = np.arange(len(d))
    a.bar(x, d, width=1.0, color=np.where(d > 0, C['better'], np.where(d < 0, C['worse'], C['tie'])), linewidth=0)
    a.axhline(0, color='#333', lw=.8); a.set_xlim(-1, len(d)); a.set_ylim(-1, 1); a.grid(axis='x', visible=False)
    a.set(title='%s: factor difference, every pair' % lab, xlabel='pairs, sorted', ylabel='pyamg-best − approx. ideal\n(> 0: flowed wins)')
    a.text(.98, .06, 'largest loss %.3f\nlargest win %.2f' % (-d.min(), d.max()), transform=a.transAxes, ha='right', va='bottom', fontsize=8)
    ib, is_ = np.array([r['cB'] for r in rows]), np.array([r['cS'] for r in rows]); dd = np.where(np.isinf(ib) & np.isinf(is_), 0, np.clip(np.nan_to_num(ib - is_, posinf=1000, neginf=-1000), -1000, 1000)).astype(int)   # measured cycles
    a = fig.add_subplot(gs[3, i]); bins = np.arange(min(dd.min(), -1) - .5, min(dd.max(), 40) + 1.5)
    for sel, k in ((dd > 0, 'better'), (dd == 0, 'tie'), (dd < 0, 'worse')):
        a.hist(np.minimum(dd[sel], 40), bins=bins, color=C[k], edgecolor='white', linewidth=.5, label='%s: %d' % (k, sel.sum()))
    a.set(title='%s: measured cycles to 10⁻⁸ saved vs pyamg-best' % lab, xlabel='cycles: pyamg-best − approx. ideal\n(40 = 40 or more, incl. pyamg-best not converged in 1000)', ylabel='pairs')
    a.legend(fontsize=8, frameon=False); a.grid(axis='x', visible=False)
fig.savefig('latex/figures/twogrid_winloss.png', dpi=200, bbox_inches='tight'); fig.savefig('latex/figures/twogrid_winloss.pdf', bbox_inches='tight')
# detail of the strict losses, separate figure
fig = plt.figure(figsize=(11, 10)); gs = fig.add_gridspec(1, 1)
# loss cases
L_ = [(lab[:2], r) for lab, rows in D.items() for r in rows if r['S'] > r['B'] + tb]
L_.sort(key=lambda t: -t[1]['S'] / max(t[1]['B'], 1e-16))
a = fig.add_subplot(gs[0, :]); y = np.arange(len(L_))[::-1]; w = .27; f = 1e-16
for j, (k, nm, col) in enumerate((('B', 'pyamg-best', '#8a8f98'), ('S', 'approx. ideal', '#e0583a'), ('X', 'ideal', '#257de0'))):
    a.barh(y - (j - 1) * w, [max(t[1][k], f) for t in L_], w, color=col, edgecolor='white', linewidth=.8, label=nm)
a.set_xscale('log'); a.set_xlim(f, 1); a.set_xlabel(r'two-grid convergence factor (log scale; values below $10^{-16}$ drawn at $10^{-16}$)')
a.set_yticks(y); a.set_yticklabels(['%s %s · %s %s' % (d, t['k'][2], t['k'][0].split(' ', 1)[1], t['k'][1].replace('eps', 'ε=').replace('th', 'angle ').replace(' c1e', ' contrast 1e')) for d, t in L_], fontsize=7)
a.set_title('The %d losses vs pyamg-best (strict: pyamg-best factor < approximate ideal factor), sorted by their ratio' % len(L_)); a.legend(fontsize=8, frameon=True, loc='upper left', bbox_to_anchor=(1.0, 1.0)); a.grid(axis='y', visible=False)
fig.savefig('latex/figures/twogrid_losses.png', dpi=200, bbox_inches='tight'); fig.savefig('latex/figures/twogrid_losses.pdf', bbox_inches='tight')
