"""Multilevel E (pyamg as shipped) vs multilevel E' per problem index: V-cycle convergence factor and work to 1e-8.
Writes latex/figures/ml_twin_index_m<m>.{png,pdf} and prints the index -> problem table.  usage: python ml_twin_index_plot.py results_ml_twin_m64.jsonl"""
import sys, json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'cm', 'font.size': 9,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#ececec', 'grid.linewidth': .5})
R = [json.loads(l) for l in open(sys.argv[1])]; m = R[0]['m']; CAP = 200
ORD = ['RS', 'RSd', 'AIR', 'SA', 'UA', 'PW']; R.sort(key=lambda o: (ORD.index(o['method']), o['fam'], o['prob']))
x = np.arange(1, len(R) + 1)
rE = np.array([min(o['E']['rho'], 1.0) for o in R]); rT = np.array([o['tw']['rho'] for o in R])
wE = np.array([o['E']['W'] * (o['E'].get('its') or CAP) for o in R]); wT = np.array([o['tw']['W'] * (o['tw'].get('its') or CAP) for o in R])
capE = np.array([not o['E'].get('its') or o['E']['its'] >= CAP for o in R]); capT = np.array([not o['tw'].get('its') or o['tw']['its'] >= CAP for o in R])
fig, (a, b) = plt.subplots(2, 1, figsize=(7.0, 4.6), sharex=True, gridspec_kw=dict(hspace=.12))
cE, cT = '#6b7280', '#257de0'
for ax, yE, yT in ((a, rE, rT), (b, wE, wT)):
    ax.vlines(x, np.minimum(yE, yT), np.maximum(yE, yT), color='#d0d4da', lw=1, zorder=1)
    ax.plot(x, yE, 'o', color=cE, ms=5.5, label='multilevel $E$ (pyamg as shipped)', zorder=3)
    ax.plot(x, yT, 's', color=cT, ms=5.5, label="multilevel $E'$", zorder=3)
a.set_ylim(0, 1.05); a.set_ylabel(r'V-cycle factor $\rho$')
a.legend(loc='lower left', bbox_to_anchor=(0, 1.13), ncol=2, frameon=False)
b.plot(x[capE] - .18, wE[capE] * 1.45, marker=r'$\uparrow$', ls='none', color=cE, ms=7)
b.plot(x[capT] + .18, wT[capT] * 1.45, marker=r'$\uparrow$', ls='none', color=cT, ms=7)
b.set_yscale('log'); b.set_ylabel('work to $10^{-8}$\n(units of nnz$(A)$)')
b.set_xlabel('problem index'); b.set_xticks(x); b.set_xlim(.4, len(R) + .6)
for ax in (a, b): ax.grid(axis='x', visible=False)
for k in range(1, len(R)):
    if R[k]['method'] != R[k - 1]['method']:
        for ax in (a, b): ax.axvline(k + .5, color='#aaa', lw=.6)
st = 0
for k in range(1, len(R) + 1):
    if k == len(R) or R[k]['method'] != R[st]['method']:
        a.text((st + 1 + k) / 2, 1.07, R[st]['method'], ha='center', va='bottom', fontsize=8.5, transform=a.get_xaxis_transform()); st = k
b.text(.995, .97, r'$\uparrow$ = did not reach $10^{-8}$ in %d cycles;  $\rho\geq1$ drawn at 1' % CAP, transform=b.transAxes, ha='right', va='top', fontsize=7.5, color='#555')
for ext in ('png', 'pdf'): fig.savefig('latex/figures/ml_twin_index_m%d.%s' % (m, ext), dpi=300, bbox_inches='tight')
for i, o in enumerate(R, 1):
    print('%2d  %-4s %-12s %-18s rho E %.3f E\' %.3f | work E %6.0f%s E\' %5.0f' % (i, o['method'], o['fam'].split(' ', 1)[1], o['prob'], rE[i-1], rT[i-1], wE[i-1], '+' if capE[i-1] else ' ', wT[i-1]))
