"""Summary of twogrid_terms.py: latex/data/terms_table.tex and printed statistics."""
import json, glob, numpy as np
AS = ('1', '2', '3', '4')


def load(pat):
    D = [json.loads(l) for f in sorted(glob.glob(pat)) for l in open(f)]
    return [d for d in D if 'err' not in d], [d for d in D if 'err' in d]


def stats(D, key):
    """key(d) -> rho; returns median all, median hard, #div, #beats pyamg"""
    v = np.array([min(max(key(d), 1e-15), 9.9) for d in D]); E = np.array([d['rho_E'] for d in D]); h = E >= 0.2
    return np.median(v), np.median(v[h]), int((v >= 1).sum()), int((v < E).sum()), len(v), int(h.sum())


rows = []
for dim, pat in (('2D', 'results_tgterms_m32.jsonl'), ('3D', 'results_tgterms_m10_3d.jsonl')):
    D, bad = load(pat)
    print(dim, len(D), 'pairs,', len(bad), 'errors:', [(b['prob'], b['method'], b['err'][:60]) for b in bad])
    s = stats(D, lambda d: d['rho_E']); print('  pyamg       med %.3f hard %.3f div %d' % s[:3])
    keys = [('none', '0', lambda d: d['a0'])] + [(Rk, a, (lambda d, a=a, Rk=Rk: d['blocks_' + Rk][a])) for a in AS for Rk in ('fix', 'flow')]
    for Rk, a, f in keys:
        s = stats(D, f)
        ratio = np.median([f(d) / max(d['rhoK2a'][a], 1e-300) for d in D if a != '0' and d['rhoK'] > 1e-3]) if a != '0' else np.nan
        print('  a=%s %-5s med %.2e hard %.2e div %3d beats pyamg %3d/%d  med rho/rhoK^2a %.2f' % (a, Rk, *s[:4], s[4], ratio))
        rows.append((dim, a, Rk, s, ratio))
    s = stats(D, lambda d: d['rhoK']); print('  rho(K)      med %.3f hard %.3f' % s[:2])
    rows.append((dim, 'K', '', s, np.nan))
    rows.append((dim, 'E', '', stats(D, lambda d: d['rho_E']), np.nan))


def fmt(x):
    if x >= 0.995: return r'$\ge1$'
    if x >= 0.01: return '%.3f' % x
    if x <= 1e-14: return r'$<10^{-14}$'
    m, e = ('%.1e' % x).split('e'); return r'$%s\cdot10^{%d}$' % (m, int(e))


lab = {'E': 'pyamg as shipped', 'K': r'CR factor $\rho(K)$', '0': r'$a=0$: no term, 2 complement sweeps, baseline $P$, $R$'}
with open('latex/data/terms_table.tex', 'w') as f:
    f.write(r'\begin{tabular}{@{}ll rrrr rrrr@{}}\toprule' '\n'
            r'& & \multicolumn{4}{c}{2D, $n=32^2$, 174 pairs} & \multicolumn{4}{c}{3D, $n=10^3$, 66 pairs}\\'
            r'\cmidrule(lr){3-6}\cmidrule(lr){7-10}' '\n'
            r'kept terms & $R$ & median & hard & div. & $<$pyamg & median & hard & div. & $<$pyamg\\\midrule' '\n')
    order = [('E', ''), ('0', 'none')] + [(a, Rk) for a in AS for Rk in ('fix', 'flow')] + [('K', '')]
    for a, Rk in order:
        r2 = [r for r in rows if r[0] == '2D' and r[1] == a and r[2] == Rk][0][3]; r3 = [r for r in rows if r[0] == '3D' and r[1] == a and r[2] == Rk][0][3]
        name = lab[a] if a in lab else r'$a=%s$: $m<%d$, closure $<%d$' % (a, 2 * int(a), 2 * int(a))
        rk = {'fix': r'$R_0$', 'flow': 'flowed', '': '', 'none': r'$R_0$'}[Rk] if a not in ('0',) else r'$R_0$'
        cells = [fmt(r2[0]), fmt(r2[1]), str(r2[2]), str(r2[3]) if a not in ('E', 'K') else '', fmt(r3[0]), fmt(r3[1]), str(r3[2]), str(r3[3]) if a not in ('E', 'K') else '']
        if a == 'K': cells[2] = cells[6] = ''
        f.write(name + ' & ' + rk + ' & ' + ' & '.join(cells) + r'\\' + ('\\midrule' if a in ('E', '0') else '') + '\n')
    f.write(r'\bottomrule\end{tabular}' '\n')
