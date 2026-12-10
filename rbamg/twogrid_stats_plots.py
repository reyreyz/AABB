"""Plots + statistics for E vs E' (exact and recommended sparse rule; AIR uses v7 in 2D, v2 in 3D).
Writes latex/figures/twogrid_stats_{scatter,ratio,work,meshdep}.png and results_twogrid_stats.md"""
import json, glob, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
COL = {'RS': '#257de0', 'RSd': '#00b894', 'AIR': '#f47230', 'SA': '#ee7fac', 'UA': '#f2a600', 'PW': '#008a17'}
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'cm', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': .6})
def L(pat, key): return {(r['fam'], r['prob'], r['method']): r for f in glob.glob(pat) for r in map(json.loads, open(f)) if key in r}
def dataset(d):
    """one row per (problem, method) pair, all from one run (twogrid_cycles_run.py): factors by power iteration and measured cycles to 1e-8"""
    W = L('results_twogrid_work_rec_%s.jsonl' % d, 'WT'); W.update(L('results_twogrid_work_air9_%s.jsonl' % d.replace('_p*', ''), 'WT'))   # AIR: work of the v9 rule
    cy = lambda v: np.inf if v is None else v                                                    # None = not reached in 1000 cycles
    BV = ('E', 'E_ff', 'E_blk', 'E_blkfull'); rows = []
    for k, c in L('results_twogrid_cycles_%s.jsonl' % d, 'cyc_sp').items():
        rows.append(dict(k=k, m=k[2], E=c['rhoE'], B=min(c['rho' + v] for v in BV if 'rho' + v in c), X=c['rho_tw'], S=c['rho_sp'], nnz=c['nnzP'],
                         WE=W.get(k, {}).get('WE'), WT=W.get(k, {}).get('WT'),
                         cE=cy(c['cycE']), cB=min(cy(c['cyc' + v]) for v in BV if 'cyc' + v in c), cX=cy(c['cyc_tw']), cS=cy(c['cyc_sp'])))
    return rows
D = {'2D, n=64²': dataset('m64_p*'), '3D, n=16³': dataset('m16_3d')}
fl = 1e-4; cl = lambda x: np.maximum(np.asarray(x, float), fl)
REF = {'E': ('factor, pyamg (as shipped)', 'E'), 'B': ('factor, pyamg-best (best of as shipped, forward–forward GS, line GS)', 'E_best')}
def save(fig, name): fig.savefig('latex/figures/%s.png' % name, dpi=200); fig.savefig('latex/figures/%s.pdf' % name)
for ref, (xl, tag) in REF.items():
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.6), constrained_layout=True)
    for a, (lab, rows) in zip(ax, D.items()):
        for m, c in COL.items():
            r = [x for x in rows if x['m'] == m]
            a.scatter(cl([x[ref] for x in r]), cl([x['S'] for x in r]), s=22, color=c, label=m, edgecolor='white', linewidth=.6, zorder=3)
            a.scatter(cl([x[ref] for x in r]), cl([x['X'] for x in r]), s=14, facecolor='none', edgecolor=c, linewidth=.8, alpha=.6, zorder=2)
        t = np.logspace(-4, 0, 50); a.plot(t, t, color='#666', lw=1); a.plot(t, t / 2, color='#999', lw=.8, ls='--'); a.plot(t, t / 10, color='#bbb', lw=.8, ls=':')
        a.text(0.2, 0.32, '=', color='#666', fontsize=9); a.text(0.45, 0.13, r'$\div 2$', color='#888', fontsize=8); a.text(0.45, 0.027, r'$\div 10$', color='#999', fontsize=8)
        a.set(xscale='log', yscale='log', xlim=(fl, 1.05), ylim=(fl, 1.05), xlabel=xl, ylabel='factor, flowed', title='%s, %d pairs' % (lab, len(rows)))
    ax[0].legend(title='filled: approximate ideal, hollow: ideal', fontsize=8, title_fontsize=8, loc='upper left', frameon=False)
    save(fig, 'twogrid_stats_scatter_%s' % tag)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True); bins = np.logspace(-1, 3.5, 28)
    for a, (lab, rows) in zip(ax, D.items()):
        h = [x for x in rows if x[ref] >= 0.1]
        a.hist([x[ref] / max(x['X'], fl) for x in h], bins=bins, color='#b6d5f8', edgecolor='white', label='ideal')
        a.hist([x[ref] / max(x['S'], fl) for x in h], bins=bins, color='#257de0', edgecolor='white', alpha=.9, label='approximate ideal')
        a.axvline(1, color='#666', lw=1); a.axvline(2, color='#999', lw=.8, ls='--')
        a.set(xscale='log', xlabel='factor of %s / factor of flowed   (> 1: flowed better)' % ('pyamg' if ref == 'E' else 'pyamg-best'), ylabel='pairs',
              title='%s, %d hard pairs (%s factor ≥ 0.1)' % (lab, len(h), 'pyamg' if ref == 'E' else 'pyamg-best'))
    ax[0].legend(frameon=False, fontsize=8)
    save(fig, 'twogrid_stats_ratio_%s' % tag)
# 3. work-normalised: digits per unit work, E vs sparse E'
fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), constrained_layout=True)
for a, (lab, rows) in zip(ax, D.items()):
    for m, c in COL.items():
        r = [x for x in rows if x['m'] == m and x['WE']]
        a.scatter([-np.log10(max(x['E'], 1e-6)) / x['WE'] for x in r], [-np.log10(max(x['S'], 1e-6)) / x['WT'] for x in r], s=22, color=c, label=m, edgecolor='white', linewidth=.6)
    t = np.linspace(0, 1.2, 10); a.plot(t, t, color='#666', lw=1)
    a.set(xlim=(0, 1.0), ylim=(0, 1.0), xlabel='digits per unit work, pyamg', ylabel='digits per unit work, approximate ideal', title=lab)
ax[0].legend(fontsize=8, frameon=False, loc='lower right')
save(fig, 'twogrid_stats_work')
# 4. mesh dependence
M = [r for r in map(json.loads, open('results_twogrid_meshdep.jsonl')) if 'rhoE' in r]; MS = [r for f in glob.glob('results_twogrid_meshdep_rec_m*.jsonl') for r in map(json.loads, open(f)) if 'rho_sp' in r and r['method'] != 'AIR'] + [r for f in glob.glob('results_twogrid_meshdep_air9_m*.jsonl') for r in map(json.loads, open(f)) if 'rho_sp' in r]
cases = sorted({(r['fam'], r['prob'], r['method']) for r in M})
cases = [c for c in cases if any((r['fam'], r['prob'], r['method']) == c for r in MS) and max(r['rhoE'] for r in M if (r['fam'], r['prob'], r['method']) == c) >= 0.3][:12]   # hard cases only
nc = 4; nr = -(-len(cases) // nc)
fig, ax = plt.subplots(nr, nc, figsize=(12, 2.9 * nr), constrained_layout=True, sharey=True, sharex=True); ax = ax.ravel()
for a in ax[len(cases):]: a.axis('off')
for a, cs in zip(ax, cases):
    g = sorted([r for r in M if (r['fam'], r['prob'], r['method']) == cs], key=lambda r: r['m']); gs = sorted([r for r in MS if (r['fam'], r['prob'], r['method']) == cs], key=lambda r: r['m'])
    a.plot([r['m'] for r in g], [r['rhoE'] for r in g], 'o-', color='#666', label='pyamg')
    if 'rhoE_blk' in g[0]: a.plot([r['m'] for r in g], [r['rhoE_blk'] for r in g], 's--', color='#999', label='pyamg, line GS', ms=4)
    a.plot([r['m'] for r in gs], [r['rho_sp'] for r in gs], 'o-', color=COL.get(cs[2], '#257de0'), label='approximate ideal')
    a.plot([r['m'] for r in g], [r['rho_tw'] for r in g], 'o:', color=COL.get(cs[2], '#257de0'), mfc='white', label='ideal')
    a.set(title='%s %s, %s' % (cs[0].split()[1], cs[1].replace('eps', 'ε=').replace(' th', ', angle ').replace('c1e', 'contrast 1e'), cs[2]), ylim=(0, 1.02), xticks=[32, 48, 64]); a.title.set_fontsize(9)
[a.set_ylabel('two-grid factor') for a in ax[::nc]]; [a.set_xlabel('√n') for a in ax[-nc:]]; ax[0].legend(fontsize=7, frameon=False)
save(fig, 'twogrid_stats_meshdep')
# statistics
out = ['# Two-grid E vs E′: statistics', '', 'sparse E′ = recommended fixed rule (RS/RSd v3, SA/UA/PW v5, AIR v9). Strict counting: we lose whenever the baseline ρ is smaller; tie = identical ρ.', '']
for lab, rows in D.items():
    a = {k: np.array([x[k] for x in rows]) for k in ('E', 'B', 'X', 'S', 'nnz')}
    t = lambda p, q: '%d / %d / %d' % ((p < q).sum(), (p == q).sum(), (p > q).sum())
    h = a['B'] >= 0.1; g = lambda p: np.exp(np.mean(np.log(np.maximum(p, fl))))
    out += ['## %s (%d pairs)' % (lab, len(rows)), '', '| | exact E′ | sparse E′ |', '|---|---|---|',
            '| vs E: better / tie / worse | %s | %s |' % (t(a['X'], a['E']), t(a['S'], a['E'])),
            '| vs E_best: better / tie / worse | %s | %s |' % (t(a['X'], a['B']), t(a['S'], a['B'])),
            '| median ρ (E %.3f, E_best %.3f) | %.3f | %.3f |' % (np.median(a['E']), np.median(a['B']), np.median(a['X']), np.median(a['S'])),
            '| hard pairs (E_best ≥ 0.1): n | %d | %d |' % (h.sum(), h.sum()),
            '| hard: halved (ρ′ ≤ E_best/2) | %d | %d |' % ((a['X'][h] <= a['B'][h] / 2).sum(), (a['S'][h] <= a['B'][h] / 2).sum()),
            '| hard: ÷10 | %d | %d |' % ((a['X'][h] <= a['B'][h] / 10).sum(), (a['S'][h] <= a['B'][h] / 10).sum()),
            '| hard: geometric-mean factor ρ(E_best)/ρ′ | %.1f | %.1f |' % (g(a['B'][h] / np.maximum(a['X'][h], fl)), g(a['B'][h] / np.maximum(a['S'][h], fl))),
            '| median nnz/col P | — | %.1f |' % np.median(a['nnz']), '']
    wr = [x for x in rows if x['WE'] and x['E'] >= 0.2]
    if wr:
        f = [np.log(max(x['S'], 1e-6)) / x['WT'] / (np.log(x['E']) / x['WE']) for x in wr]
        out += ['work-normalised, ρ_E ≥ 0.2 (%d pairs): sparse E′ more digits per unit work on %d; speed-up median %.1f×, min %.2f×, max %.1f×' % (len(wr), sum(v > 1 for v in f), np.median(f), min(f), max(f)), '']
    cB, cS = np.array([x['cB'] for x in rows]), np.array([x['cS'] for x in rows]); dd = np.where(np.isinf(cB) & np.isinf(cS), 0, cB - cS)
    out += ['measured cycles to 1e-8 (zero initial guess), sparse E′ vs E_best (best measured variant): fewer on %d, equal on %d, more on %d (%d of these by 1–2); '
            'median saving where fewer %.0f (non-converged E_best counted at 1000); E_best not converged in 1000 cycles on %d, sparse E′ on %d' % ((dd > 0).sum(), (dd == 0).sum(), (dd < 0).sum(),
            ((dd < 0) & (dd >= -2)).sum(), np.median(np.minimum(dd[dd > 0], 1000)), np.isinf(cB).sum(), np.isinf(cS).sum()), '']
    out += ['per method (sparse E′): better/tie/worse vs E_best, median ρ E_best → ρ′', '']
    for m in COL:
        r = [x for x in rows if x['m'] == m]
        if r: out.append('- %-4s %s,  %.3f → %.3f' % (m, t(np.array([x['S'] for x in r]), np.array([x['B'] for x in r])), np.median([x['B'] for x in r]), np.median([x['S'] for x in r])))
    out.append('')
open('results_twogrid_stats.md', 'w').write('\n'.join(out)); print('\n'.join(out))
