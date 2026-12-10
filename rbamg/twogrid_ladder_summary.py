"""Derivation ladder summary (results_twogrid_ladder_*.jsonl + results_twogrid_cycles_*.jsonl) -> latex/data/ladder_table.tex.
Median factor and median measured cycles over all pairs and over the hard pairs (pyamg factor >= 0.2), per rung."""
import json, glob, numpy as np
def L(p): return {(d['fam'], d['prob'], d['method']): d for f in glob.glob(p) for d in map(json.loads, open(f)) if 'err' not in d}
RUNG = [('E', 'pyamg (as shipped)'), ('jac', r'ideal transfers, twin of Jacobi (F-relaxation)'), ('pgs', r'ideal transfers, twin of Gauss--Seidel'),
        ('lgs', r'ideal transfers, twin of line-block Gauss--Seidel'), ('tw', r'ideal transfers, final rule'), ('sp', r'truncated transfers, final rule')]
cy = lambda v: np.inf if v is None else v
rows = []
for lab, d in (('2D, $n=64^2$', 'm64_p*'), ('3D, $n=16^3$', 'm16_3d')):
    Lad, C = L('results_twogrid_ladder_%s.jsonl' % d), L('results_twogrid_cycles_%s.jsonl' % d); K = sorted(set(Lad) & set(C))
    get = lambda k, r, w: (C[k]['rhoE'] if w == 'rho' else cy(C[k]['cycE'])) if r == 'E' else \
        ((C[k]['rho_' + r] if w == 'rho' else cy(C[k]['cyc_' + r])) if r in ('tw', 'sp') else (Lad[k]['rho_' + r] if w == 'rho' else cy(Lad[k]['cyc_' + r])))
    hard = [k for k in K if C[k]['rhoE'] >= 0.2]
    col = {}
    for r, _ in RUNG:
        f = lambda ks, w: np.median([min(get(k, r, w), 9.9 if w == 'rho' else 1e9) for k in ks])
        nc = sum(np.isinf(get(k, r, 'cyc')) for k in K)
        col[r] = (f(K, 'rho'), f(hard, 'rho'), f(K, 'cyc'), f(hard, 'cyc'), nc)
    rows.append((lab, len(K), len(hard), col)); print(lab, len(K), len(hard)); [print('  %-4s %.3f %.3f %5.0f %5.0f  nonconv %d' % ((r,) + col[r])) for r, _ in RUNG]
T = [r'\begin{tabular}{@{}l rrr rrr@{}}\toprule', r' & \multicolumn{3}{c}{%s} & \multicolumn{3}{c}{%s}\\' % (rows[0][0], rows[1][0]),
     r'\cmidrule(lr){2-4}\cmidrule(lr){5-7} & \multicolumn{2}{c}{median factor} & cycles & \multicolumn{2}{c}{median factor} & cycles\\',
     r'rung & all & hard & hard & all & hard & hard\\\midrule']
for r, name in RUNG:
    c = [rows[i][3][r] for i in (0, 1)]
    fmt = lambda v: '$>1000$' if v > 1000 else '%.0f' % v
    T.append(name + ' & ' + ' & '.join('%.3f & %.3f & %s' % (x[0], x[1], fmt(x[3])) for x in c) + r'\\')
T.append(r'\bottomrule\end{tabular}')
open('latex/data/ladder_table.tex', 'w').write('\n'.join(T) + '\n'); print('\n'.join(T))
