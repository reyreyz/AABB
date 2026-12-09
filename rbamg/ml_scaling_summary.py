"""Scaling summary + figure: is multilevel E' O(n)?  Per case and n: cycles to 1e-8, rho, work/cycle W, operator complexity,
setup time per unknown; fitted exponents  t_setup ~ n^a,  work-to-1e-8 ~ n^b  (O(n) <=> a ~ 1, b ~ 0 per unknown).
Writes results_ml_scaling_summary.txt (stdout) and latex/figures/ml_scaling.{png,pdf}."""
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'cm', 'font.size': 8.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6, 'axes.grid': True, 'grid.color': '#ececec', 'grid.linewidth': .5})
R = [json.loads(l) for l in open('results_ml_scaling.jsonl')]; CAP = 200
keys = []; [keys.append((o['fam'], o['prob'], o['method'])) for o in R if (o['fam'], o['prob'], o['method']) not in keys]
lab = lambda k: '%s %s %s' % (k[2], k[0].split(' ', 1)[1], k[1].replace('eps1e+00 th0.00', '(Poisson)'))
its = lambda s: s['its'] if s.get('its') else CAP
fit = lambda n, y: np.polyfit(np.log(n), np.log(y), 1)[0] if len(n) > 1 else np.nan
D = {}
for k in keys:
    S = sorted([o for o in R if (o['fam'], o['prob'], o['method']) == k], key=lambda o: o['n']); D[k] = S
    print('\n## ' + lab(k))
    print('%8s | %-40s | %-40s | %-30s' % ('n', "E': its rho W oc lev setup[s]", 'ML-E: its rho W oc setup', 'ML-E_blk: its rho W'))
    for o in S:
        t, e, b = o['tw'], o['E'], o['blk']
        if 'rho' not in t: print('%8d | twin error %s' % (o['n'], t.get('err'))); continue
        print('%8d | %4s %.3f %5.1f %.2f %2d %7.1f        | %4s %.3f %5.1f %.2f %6.2f         | %4s %.3f %5.1f' % (o['n'], t['its'], t['rho'], t['W'], t['oc'], t['levels'], t['setup'],
              e.get('its'), e.get('rho', 9), e.get('W', 0), e.get('oc', 0), e.get('setup', 0), b.get('its'), b.get('rho', 9), b.get('W', 0)))
    ok = [o for o in S if 'rho' in o['tw']]; n = np.array([o['n'] for o in ok], float)
    if len(ok) > 1:
        a = fit(n, [o['tw']['setup'] for o in ok]); bb = fit(n, [o['tw']['W'] * its(o['tw']) for o in ok]); ae = fit(n, [o['E']['setup'] for o in ok]); be = fit(n, [o['E']['W'] * its(o['E']) for o in ok])
        print("exponents: E' setup ~ n^%.2f, E' work/unknown to 1e-8 ~ n^%.2f | ML-E setup ~ n^%.2f, work ~ n^%.2f" % (a, bb, ae, be))
COL = plt.cm.tab10(np.linspace(0, 1, 10)); MK = 'osD^vP*Xhd'
fig, ax = plt.subplots(1, 4, figsize=(13, 3.4), gridspec_kw=dict(wspace=.38))
for i, k in enumerate(keys):
    S = [o for o in D[k] if 'rho' in o['tw']]; n = np.array([o['n'] for o in S])
    kw = dict(color=COL[i], marker=MK[i], ms=4, lw=1.1)
    ax[0].plot(n, [its(o['tw']) for o in S], label=lab(k), **kw); ax[0].plot(n, [its(o['E']) for o in S], ls=':', color=COL[i], lw=.9, marker=MK[i], ms=3, mfc='white')
    ax[1].plot(n, [o['tw']['W'] for o in S], **kw)
    ax[2].plot(n, [o['tw']['oc'] for o in S], **kw)
    ax[3].plot(n, [o['tw']['setup'] / o['n'] * 1e3 for o in S], **kw); ax[3].plot(n, [o['E']['setup'] / o['n'] * 1e3 for o in S], ls=':', color=COL[i], lw=.9, marker=MK[i], ms=3, mfc='white')
ax[0].set(xscale='log', yscale='log', ylabel='cycles to $10^{-8}$', title="cycles (solid $E'$, dotted ML-$E$)")
ax[1].set(xscale='log', ylabel='work per cycle [nnz$(A)$]', title="$E'$ work per V-cycle")
ax[2].set(xscale='log', ylabel='operator complexity', title="$E'$ operator complexity")
ax[3].set(xscale='log', yscale='log', ylabel='setup time per unknown [ms]', title="setup / n (solid $E'$, dotted pyamg)")
for a in ax: a.set_xlabel('$n$')
ax[0].legend(fontsize=6.5, frameon=False, loc='upper left', bbox_to_anchor=(0, -0.22), ncol=1)
fig.legend(*ax[0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(.5, -.18), ncol=5, frameon=False, fontsize=7)
ax[0].get_legend().remove()
for ext in ('png', 'pdf'): fig.savefig('latex/figures/ml_scaling.%s' % ext, dpi=300, bbox_inches='tight')
