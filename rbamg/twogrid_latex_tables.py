"""Emit LaTeX tables for latex/twogrid_report.tex from the same data as twogrid_stats_plots.py."""
import numpy as np, importlib.util, sys, matplotlib; matplotlib.use('Agg')
spec = importlib.util.spec_from_file_location('sp', 'twogrid_stats_plots.py'); sp = importlib.util.module_from_spec(spec)
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): spec.loader.exec_module(sp)
D, fl = sp.D, 1e-4
T = []
t = lambda p, q: '%d / %d / %d' % ((p < q).sum(), (p == q).sum(), (p > q).sum())
g = lambda p: np.exp(np.mean(np.log(np.maximum(p, fl))))
T.append(r"\begin{table}[t]\centering\small\caption{Two-grid convergence factors over all problem/method pairs. Better / tie / worse is strict: worse whenever the reference factor is smaller; tie only for identical factors. ``Hard'' pairs have a reference factor $\ge 0.1$. Ideal: transfers $\widetilde{P}$ and the ideal restriction; approx.\ ideal: the sparse flowed transfers.}\label{tab:summary}")
T.append(r'\begin{tabular}{l rr rr}\toprule & \multicolumn{2}{c}{2D, $n=64^2$ (174 pairs)} & \multicolumn{2}{c}{3D, $n=16^3$ (66 pairs)}\\ \cmidrule(lr){2-3}\cmidrule(lr){4-5} & ideal & approx.\ ideal & ideal & approx.\ ideal\\ \midrule')
A = {lab: {k: np.array([x[k] for x in rows]) for k in ('E', 'B', 'X', 'S', 'nnz')} for lab, rows in D.items()}
L2, L3 = A['2D, n=64²'], A['3D, n=16³']
def row(name, f): T.append(name + ' & ' + ' & '.join(f(a, k) for a in (L2, L3) for k in ('X', 'S')) + r'\\')
for ref, rn in (('E', 'pyamg'), ('B', 'pyamg-best')):
    T.append(r'\multicolumn{5}{l}{\emph{reference %s}}\\' % rn)
    row(r'\quad better / tie / worse', lambda a, k: t(a[k], a[ref]))
    row(r'\quad hard pairs', lambda a, k: '%d' % (a[ref] >= .1).sum())
    row(r'\quad hard: flowed $\le$ reference / 2', lambda a, k: '%d' % (a[k][a[ref] >= .1] <= a[ref][a[ref] >= .1] / 2).sum())
    row(r'\quad hard: flowed $\le$ reference / 10', lambda a, k: '%d' % (a[k][a[ref] >= .1] <= a[ref][a[ref] >= .1] / 10).sum())
    row(r'\quad hard: geo-mean reference / flowed', lambda a, k: '%.1f' % g(a[ref][a[ref] >= .1] / np.maximum(a[k][a[ref] >= .1], fl)))
T.append(r'\midrule')
row(r'median flowed factor', lambda a, k: '%.3f' % np.median(a[k]))
T.append(r'median factor pyamg / pyamg-best & \multicolumn{2}{c}{%.3f / %.3f} & \multicolumn{2}{c}{%.3f / %.3f}\\' % (np.median(L2['E']), np.median(L2['B']), np.median(L3['E']), np.median(L3['B'])))
T.append(r'median nonzeros per column of $P$ & -- & %.1f & -- & %.1f\\' % (np.median(L2['nnz']), np.median(L3['nnz'])))
T.append(r'\bottomrule\end{tabular}\end{table}')
# per method
T.append(r'\begin{table}[t]\centering\small\caption{Approximate ideal transfers per method: better / tie / worse and median convergence factor.}\label{tab:method}')
T.append(r'\begin{tabular}{l cc ccc cc ccc}\toprule & \multicolumn{5}{c}{2D, $n=64^2$} & \multicolumn{5}{c}{3D, $n=16^3$}\\ \cmidrule(lr){2-6}\cmidrule(lr){7-11}')
T.append(r'method & vs pyamg & vs best & pyamg & best & flowed & vs pyamg & vs best & pyamg & best & flowed\\ \midrule')
for m in sp.COL:
    c = []
    for lab, rows in D.items():
        r = [x for x in rows if x['m'] == m]; S, E, B = (np.array([x[k] for x in r]) for k in ('S', 'E', 'B'))
        c += [t(S, E), t(S, B), '%.3f' % np.median(E), '%.3f' % np.median(B), '%.3f' % np.median(S)]
    T.append(m + ' & ' + ' & '.join(c) + r'\\')
T.append(r'\bottomrule\end{tabular}\end{table}')
# work
T.append(r'\begin{table}[t]\centering\small\caption{Work-normalised comparison. Top four rows: digits per unit work from the asymptotic factor, i.e.\ digits per cycle divided by the work per cycle; work per cycle = smoothing sweeps $+$ 1 $+$ (nonzeros of $P$, $R$ and $A_\sigma$) / nonzeros of $A$. Bottom two rows: measured work to $10^{-8}$, the measured cycles times the work per cycle, pyamg over flowed (pyamg runs not converged in 1000 cycles counted at 1000).}\label{tab:work}')
T.append(r'\begin{tabular}{l cc}\toprule & 2D, $n=64^2$ & 3D, $n=16^3$\\ \midrule')
cells = {}
for lab, rows in D.items():
    w = [x for x in rows if x['WE']]; wr = [x for x in w if x['E'] >= 0.2]
    f = np.array([np.log(max(x['S'], 1e-6)) / x['WT'] / (np.log(x['E']) / x['WE']) for x in wr])
    re, rt = np.array([x['E'] ** (1 / x['WE']) for x in w]), np.array([max(x['S'], 1e-6) ** (1 / x['WT']) for x in w])
    cells[lab] = ['%d / %d' % ((rt < re).sum(), (rt > re).sum()), '%.2f / %.2f' % (np.median([x['WE'] for x in w]), np.median([x['WT'] for x in w])),
                  '%d of %d' % ((f > 1).sum(), len(f)), '%.1f$\\times$ / %.2f$\\times$' % (np.median(f), f.min())]
    # measured: work to 1e-8 = measured cycles x work per cycle (pyamg not converged in 1000 cycles: counted at 1000, ratio is a lower bound)
    wm = np.array([min(x['cE'], 1000) * x['WE'] / (x['cS'] * x['WT']) for x in wr])
    cells[lab] += ['%d of %d' % ((wm > 1).sum(), len(wm)), '%.1f$\\times$ / %.2f$\\times$' % (np.median(wm), wm.min())]
for i, n in enumerate(['per-work rate better / worse (all pairs)', 'median work per cycle: pyamg / approx.\\ ideal', 'pyamg factor $\\ge0.2$: flowed better per work', 'pyamg factor $\\ge0.2$: speed-up median / min',
                       'pyamg factor $\\ge0.2$: less measured work to $10^{-8}$', 'pyamg factor $\\ge0.2$: measured work ratio median / min']):
    T.append(n + ' & ' + ' & '.join(cells[l][i] for l in D) + r'\\')
T.append(r'\bottomrule\end{tabular}\end{table}')
# hardest cases vs E
icase = len(T)
T.append(r'{\scriptsize\begin{longtable}{llll rrrr}\caption{Hard pairs (pyamg factor $\ge0.3$), sorted by the ratio of the pyamg factor to the approximate ideal factor. In brackets: nonzeros per column of the sparse $P$.}\label{tab:cases}\\')
hdr = r'\toprule set & family & problem & method & pyamg & pyamg-best & approx.\ ideal (nonzeros) & ideal\\ \midrule'
T.append(hdr + r'\endfirsthead'); T.append(hdr + r'\endhead'); T.append(r'\bottomrule\endfoot')
for lab, rows in D.items():
    for x in sorted([x for x in rows if x['E'] >= 0.3], key=lambda x: x['E'] / max(x['S'], fl), reverse=True):
        T.append('%s & %s & %s & %s & %.3f & %.3f & %.3f (%.0f) & %.3f\\\\' % (lab[:2], x['k'][0].split(' ', 1)[1].replace('_', ' '), x['k'][1].replace('_', ' ').replace('eps', r'$\varepsilon$=').replace(' th', ', angle ').replace(' c1e', ' contrast 1e'), x['m'], x['E'], x['B'], x['S'], x['nnz'], x['X']))
    T.append(r'\midrule')
T[-1] = r'\end{longtable}}'
open('latex/twogrid_tables.tex', 'w').write('\n'.join(T[:icase]) + '\n'); open('latex/twogrid_cases.tex', 'w').write('\n'.join(T[icase:]) + '\n'); print(len(T), 'lines')
