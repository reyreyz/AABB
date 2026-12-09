"""Compact publication figure: (a) total work to 1e-8, ML-E_best vs multilevel E' (log-log, per pair);
(b) decomposition: cycle-count ratio vs work-per-cycle ratio (E'/E_best); total-work ratio = product (dashed iso-lines).
Writes latex/figures/ml_twin_work_compact_m<m>.{png,pdf}.  usage: python ml_twin_work_compact.py results_ml_twin_m64.jsonl"""
import sys, json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'cm', 'font.size': 8.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6,
                     'axes.grid': True, 'grid.color': '#ececec', 'grid.linewidth': .5, 'legend.fontsize': 7.5})
COL = {'RS': '#257de0', 'RSd': '#00b894', 'AIR': '#f47230', 'SA': '#ee7fac', 'UA': '#c99a00', 'PW': '#008a17'}
MK = {'RS': 'o', 'RSd': 's', 'AIR': 'D', 'SA': '^', 'UA': 'v', 'PW': 'P'}
R = [json.loads(l) for l in open(sys.argv[1])]; m = R[0]['m']; CAP = 200
def best(o):
    ks = [k for k in ('E', 'blk', 'blkfull', 'ff') if k in o and 'rho' in o[k]]; return min(ks, key=lambda k: (o[k]['rho'], o[k]['W']))
def its(s): return s['its'] if s.get('its') else CAP
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.1), gridspec_kw=dict(wspace=.32))
lo, hi = 30, 5000
a.fill_between([lo, hi], [lo, hi], [hi, hi], color='#fbe9e5', zorder=0, lw=0)
for f, ls in ((1, '-'), (.5, '--'), (.1, ':')): a.plot([lo, hi], [f * lo, f * hi], ls, color='#555', lw=.7, zorder=1)
a.text(1500, 1500 * 1.15, 'equal', rotation=37, fontsize=7, color='#555', ha='center'); a.text(3000, 3000 * .5 * 1.15, '÷2', rotation=37, fontsize=7, color='#555', ha='center')
a.text(3000, 3000 * .1 * 1.15, '÷10', rotation=37, fontsize=7, color='#555', ha='center'); a.text(.36, .93, "E′ costlier", transform=a.transAxes, fontsize=7, color='#b03a20')
xr, yr = [], []
for meth in COL:
    S = [o for o in R if o['method'] == meth]
    if not S: continue
    B = [o[best(o)] for o in S]; T = [o['tw'] for o in S]
    x = np.array([s['W'] * its(s) for s in B]); y = np.array([s['W'] * its(s) for s in T]); cap = np.array([its(s) >= CAP for s in B])
    a.scatter(x[~cap], y[~cap], s=26, marker=MK[meth], color=COL[meth], edgecolor='white', linewidth=.5, zorder=3, label=meth)
    a.scatter(x[cap], y[cap], s=26, marker=MK[meth], facecolor='white', edgecolor=COL[meth], linewidth=1, zorder=3)
    for xi, yi in zip(x[cap], y[cap]): a.annotate('', (xi * 1.6, yi), (xi * 1.08, yi), arrowprops=dict(arrowstyle='->', color=COL[meth], lw=.7))
    cr = np.array([its(t) / its(s) for s, t in zip(B, T)]); wr = np.array([t['W'] / s['W'] for s, t in zip(B, T)])
    b.scatter(wr[~cap], cr[~cap], s=26, marker=MK[meth], color=COL[meth], edgecolor='white', linewidth=.5, zorder=3)
    b.scatter(wr[cap], cr[cap], s=26, marker=MK[meth], facecolor='white', edgecolor=COL[meth], linewidth=1, zorder=3)
    xr += list(x); yr += list(y)
a.set(xscale='log', yscale='log', xlim=(lo, hi), ylim=(lo, hi), xlabel=r'ML-$E_{\mathrm{best}}$: work to $10^{-8}$', ylabel=r"multilevel $E'$: work to $10^{-8}$")
a.set_title('(a) total work, units of nnz$(A)$', fontsize=8.5, loc='left')
a.legend(loc='upper left', bbox_to_anchor=(0, .9), ncol=2, frameon=False, handletextpad=.2, columnspacing=.6)
xr, yr = np.array(xr), np.array(yr)
a.text(.05, .56, '%d / %d cheaper\nmedian ratio %.2f' % ((yr < xr).sum(), len(xr), np.median(yr / xr)), transform=a.transAxes, fontsize=7.5, ha='left')
wl, wh, cl, ch = 0.8, 4, 0.02, 2
w = np.geomspace(wl, wh, 50)
for f, ls, t in ((1, '-', 'equal work'), (.5, '--', '÷2'), (.1, ':', '÷10')):
    b.plot(w, f / w, ls, color='#555', lw=.7, zorder=1); b.text(wl * 1.03, f / wl * 1.12, t, fontsize=7, color='#555', ha='left')
b.axvline(1, color='#bbb', lw=.6); b.axhline(1, color='#bbb', lw=.6)
b.set(xscale='log', yscale='log', xlim=(wl, wh), ylim=(cl, ch), xlabel=r"work per cycle, $E'$ / ML-$E_{\mathrm{best}}$", ylabel=r"cycles to $10^{-8}$, $E'$ / ML-$E_{\mathrm{best}}$")
b.set_xticks([1, 2, 3, 4]); b.set_xticklabels(['1', '2', '3', '4']); b.set_title('(b) why: more work per cycle, far fewer cycles', fontsize=8.5, loc='left')
for ext in ('png', 'pdf'): fig.savefig('latex/figures/ml_twin_work_compact_m%d.%s' % (m, ext), dpi=300, bbox_inches='tight')
