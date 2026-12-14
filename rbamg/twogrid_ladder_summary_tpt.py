"""Derivation ladder (latex/data/ladder_table.tex) for the T_b C T'_f configuration.
Rungs: pyamg as shipped and matched pyamg (results_tpt_tg_*), the twin rungs of the derivation with ideal transfers (results_twogrid_ladder_*,
unchanged: they do not use the cycle of the method), ideal transfers with the method's cycle and the truncated transfers with the method's
cycle (results_tpt_tg_*).  2D: families F1-F5 (space-time F6 and graph F7 are reported separately), n = 64^2; 3D: F8, F9, n = 16^3.
Median factor over all pairs and over the hard pairs (pyamg as shipped >= 0.2), median cycles to 1e-8 over the hard pairs."""
import json, glob, numpy as np
import os; PFX = os.environ.get('RBPFX', 'tpt')   # 'thy': theory rerun, 'pair': exact pairing (RBPAIR=ff)
import os as _os; DATA = _os.environ.get('RBDATA') or ('latex/data_pair' if _os.environ.get('RBPFX') == 'pair' else 'latex/data')   # exact-pairing data kept apart
def L(p): return {(d['fam'], d['prob'], d['method']): d for f in glob.glob(p) for d in map(json.loads, open(f)) if 'err' not in d and 'errE' not in d}
RUNG = [('E', 'pyamg (as shipped)'), ('M', r'matched pyamg ($T_f$, $C$, $T_b$)'), ('jac', r'ideal transfers, twin of Jacobi ($\mathcal F$-relaxation)'),
        ('pgs', r'ideal transfers, twin of Gauss--Seidel'), ('lgs', r'ideal transfers, twin of line-block Gauss--Seidel'),
        ('id', r"ideal transfers, $T_b$, $C$, $T'_f$"), ('sp', r"truncated transfers, $T_b$, $C$, $T'_f$")]
if PFX in ('thy', 'pair'):     # theory cycle: ours T_b T_f C T'_f^2, matched T_b T_f C T_f^2 (AIR: C T'_f; pyamg default)
    RUNG[1] = ('M', r'matched pyamg ($T_bT_f\,C\,T_f^2$)'); RUNG[5] = ('id', r"ideal transfers, $T_bT_f\,C\,T_f'^2$"); RUNG[6] = ('sp', r"truncated transfers, $T_bT_f\,C\,T_f'^2$")
cy = lambda v: np.inf if v is None else v
rows = []
for lab, d, dold, fams in (('2D, $n=64^2$', 'results_' + PFX + '_tg_m64.jsonl', 'm64_p*', ('F1', 'F2', 'F3', 'F4', 'F5')), ('3D, $n=16^3$', 'results_' + PFX + '_tg_m16_3d.jsonl', 'm16_3d', ('F8', 'F9'))):
    N, Lad = L(d), L('results_twogrid_ladder_%s.jsonl' % dold); K = sorted(k for k in set(N) & set(Lad) if k[0][:2] in fams)
    def get(k, r, w):
        if r in ('E', 'M'): return N[k]['rho' + r] if w == 'rho' else cy(N[k]['cyc' + r])
        if r in ('id', 'sp'): return N[k]['rho_' + r] if w == 'rho' else cy(N[k]['cyc_' + r])
        return Lad[k]['rho_' + r] if w == 'rho' else cy(Lad[k]['cyc_' + r])
    hard = [k for k in K if N[k]['rhoE'] >= 0.2]; col = {}
    for r, _ in RUNG:
        f = lambda ks, w: np.median([min(get(k, r, w), 9.9 if w == 'rho' else 1e9) for k in ks])
        col[r] = (f(K, 'rho'), f(hard, 'rho'), f(K, 'cyc'), f(hard, 'cyc'), sum(np.isinf(get(k, r, 'cyc')) for k in K))
    rows.append((lab, len(K), len(hard), col)); print(lab, len(K), 'pairs,', len(hard), 'hard')
    for r, _ in RUNG: print('  %-4s %.3f %.3f %5.0f %5.0f  nonconv %d' % ((r,) + col[r]))
T = [r'\begin{tabular}{@{}l rrr rrr@{}}\toprule', r' & \multicolumn{3}{c}{%s, %d pairs} & \multicolumn{3}{c}{%s, %d pairs}\\' % (rows[0][0], rows[0][1], rows[1][0], rows[1][1]),
     r'\cmidrule(lr){2-4}\cmidrule(lr){5-7} & \multicolumn{2}{c}{median factor} & cycles & \multicolumn{2}{c}{median factor} & cycles\\',
     r'rung & all & hard & hard & all & hard & hard\\\midrule']
fmt = lambda v: '$>1000$' if v > 1000 else '%.0f' % v
for r, name in RUNG:
    c = [rows[i][3][r] for i in (0, 1)]
    T.append(name + ' & ' + ' & '.join('%.3f & %.3f & %s' % (x[0], x[1], fmt(x[3])) for x in c) + r'\\')
T.append(r'\bottomrule\end{tabular}')
open(DATA + '/ladder_table.tex', 'w').write('\n'.join(T) + '\n'); print('\n'.join(T))
