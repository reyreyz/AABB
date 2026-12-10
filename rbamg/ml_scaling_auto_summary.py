"""Scaling of multilevel E' with automatic fill control (twin_auto) vs unfiltered local E' and ML-E_best, n = 32^2..256^2.
Per case: chosen tolerance per n, cycles, rho, W, oc, setup; exponents of oc, W, solve work per unknown, setup.
Writes results_ml_scaling_auto_summary.txt (stdout) and latex/figures/ml_scaling_auto.{png,pdf}."""
import sys, json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'cm', 'font.size': 8.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6, 'axes.grid': True, 'grid.color': '#ececec', 'grid.linewidth': .5})
CAP = 200; key = lambda o: (o['fam'], o['prob'], o['method'])
U = {(key(o), o['m']): o for o in map(json.loads, open('results_ml_scaling.jsonl'))}
F = {(key(o), o['m']): o for o in map(json.loads, open(sys.argv[1] if len(sys.argv) > 1 else 'results_ml_scaling_auto.jsonl'))}
keys = []; [keys.append(k) for (k, m) in U if k not in keys]
lab = lambda k: '%s %s %s' % (k[2], k[0].split(' ', 1)[1], k[1].replace('eps1e+00 th0.00', '(Poisson)').replace('eps', 'ε=').replace(' th', ', angle ').replace('c1e', 'contrast 1e'))
its = lambda s: s['its'] if s.get('its') and s['its'] < CAP else CAP
fit = lambda n, y: np.polyfit(np.log(n), np.log(y), 1)[0] if len(n) > 1 else np.nan
best = lambda o: min((o[k] for k in ('E', 'blk') if 'rho' in o.get(k, {})), key=lambda s: (its(s) * s['W'], s['rho']))
D = {}
for k in keys:
    ms = sorted(m for (kk, m) in F if kk == k and 'rho' in F[(kk, m)]['tw']); D[k] = ms
    print('\n## ' + lab(k))
    print('%7s | %-38s | %-28s | %-22s' % ('n', "E' auto: tol its rho W oc setup", "E' unfiltered: its rho W oc", 'ML-E_best: its rho W'))
    for m in ms:
        f, u, b = F[(k, m)]['tw'], U[(k, m)]['tw'], best(U[(k, m)])
        print('%7d | %5g %4s %.3f %5.1f %.2f %6.1f      | %4s %.3f %5.1f %.2f     | %4s %.3f %5.1f' % (m * m, f['auto']['tol'], f['its'], f['rho'], f['W'], f['oc'], f['setup'],
              u['its'], u['rho'], u['W'], u['oc'], b['its'], b['rho'], b['W']))
    if len(ms) > 1:
        n = np.array(ms, float) ** 2
        for tag, S in (('auto', [F[(k, m)]['tw'] for m in ms]), ('unfiltered', [U[(k, m)]['tw'] for m in ms])):
            print("  %-10s exponents: oc ~ n^%5.2f  W ~ n^%5.2f  work/unknown to 1e-8 ~ n^%5.2f  setup ~ n^%.2f" % (tag,
                  fit(n, [s['oc'] for s in S]), fit(n, [s['W'] for s in S]), fit(n, [s['W'] * its(s) for s in S]), fit(n, [s['setup'] for s in S])))
COL = plt.cm.tab10(np.linspace(0, 1, 10)); MK = 'osD^vP*Xhd'
fig, ax = plt.subplots(1, 4, figsize=(13, 3.4), gridspec_kw=dict(wspace=.38))
for i, k in enumerate(keys):
    ms = D[k]
    if not ms: continue
    n = np.array(ms) ** 2; f = [F[(k, m)]['tw'] for m in ms]; u = [U[(k, m)]['tw'] for m in ms]
    kw = dict(color=COL[i], marker=MK[i], ms=4, lw=1.2); kd = dict(color=COL[i], lw=.8, ls='--', alpha=.55)
    for j, fn in enumerate((its, lambda s: s['W'], lambda s: s['oc'], lambda s: s['W'] * its(s))):
        ax[j].plot(n, [fn(s) for s in f], label=lab(k) if j == 0 else None, **kw); ax[j].plot(n, [fn(s) for s in u], **kd)
ax[0].set(xscale='log', yscale='log', ylabel='cycles to $10^{-8}$', title='cycles')
ax[1].set(xscale='log', ylabel='work per cycle [work units]', title='work per V-cycle')
ax[2].set(xscale='log', ylabel='operator complexity', title='operator complexity')
ax[3].set(xscale='log', yscale='log', ylabel='work to $10^{-8}$ [work units]', title='total solve work')
for a in ax: a.set_xlabel('n')
fig.suptitle('Multilevel flowed method with automatic fill control (solid) vs unfiltered (dashed)', y=1.03, fontsize=9.5)
fig.legend(*ax[0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(.5, -.18), ncol=5, frameon=False, fontsize=7)
for ext in ('png', 'pdf'): fig.savefig('latex/figures/ml_scaling_auto.%s' % ext, dpi=300, bbox_inches='tight')
