"""Emit LaTeX tables for latex/twogrid_report.tex from the same data as twogrid_stats_plots.py."""
import numpy as np, importlib.util, sys, matplotlib; matplotlib.use('Agg')
spec = importlib.util.spec_from_file_location('sp', 'twogrid_stats_plots.py'); sp = importlib.util.module_from_spec(spec)
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): spec.loader.exec_module(sp)
D, fl = sp.D, 1e-4
T = []
t = lambda p, q: '%d / %d / %d' % ((p < q).sum(), (p == q).sum(), (p > q).sum())
g = lambda p: np.exp(np.mean(np.log(np.maximum(p, fl))))
T.append(r"\begin{table}[t]\centering\small\caption{Two-grid convergence factors over all problem/method pairs. Better / tie / worse is strict: worse whenever the reference $\rho$ is smaller; tie only for identical $\rho$. ``Hard'' pairs have reference $\rho\ge 0.1$.}\label{tab:summary}")
T.append(r'\begin{tabular}{l rr rr}\toprule & \multicolumn{2}{c}{2D, $m=64$ (174 pairs)} & \multicolumn{2}{c}{3D, $m=16$ (66 pairs)}\\ \cmidrule(lr){2-3}\cmidrule(lr){4-5} & exact $E^\prime$ & sparse $E^\prime$ & exact $E^\prime$ & sparse $E^\prime$\\ \midrule')
A = {lab: {k: np.array([x[k] for x in rows]) for k in ('E', 'B', 'X', 'S', 'nnz')} for lab, rows in D.items()}
L2, L3 = A['2D m=64'], A['3D m=16']
def row(name, f): T.append(name + ' & ' + ' & '.join(f(a, k) for a in (L2, L3) for k in ('X', 'S')) + r'\\')
for ref, rn in (('E', '$E$'), ('B', r'$E_{\mathrm{best}}$')):
    T.append(r'\multicolumn{5}{l}{\emph{reference %s}}\\' % rn)
    row(r'\quad better / tie / worse', lambda a, k: t(a[k], a[ref]))
    row(r'\quad hard pairs', lambda a, k: '%d' % (a[ref] >= .1).sum())
    row(r'\quad hard: $\rho^\prime\le\rho_{\mathrm{ref}}/2$', lambda a, k: '%d' % (a[k][a[ref] >= .1] <= a[ref][a[ref] >= .1] / 2).sum())
    row(r'\quad hard: $\rho^\prime\le\rho_{\mathrm{ref}}/10$', lambda a, k: '%d' % (a[k][a[ref] >= .1] <= a[ref][a[ref] >= .1] / 10).sum())
    row(r'\quad hard: geo-mean $\rho_{\mathrm{ref}}/\rho^\prime$', lambda a, k: '%.1f' % g(a[ref][a[ref] >= .1] / np.maximum(a[k][a[ref] >= .1], fl)))
T.append(r'\midrule')
row(r'median $\rho^\prime$', lambda a, k: '%.3f' % np.median(a[k]))
T.append(r'median $\rho(E)$ / $\rho(E_{\mathrm{best}})$ & \multicolumn{2}{c}{%.3f / %.3f} & \multicolumn{2}{c}{%.3f / %.3f}\\' % (np.median(L2['E']), np.median(L2['B']), np.median(L3['E']), np.median(L3['B'])))
T.append(r'median nnz/col of $P$ & -- & %.1f & -- & %.1f\\' % (np.median(L2['nnz']), np.median(L3['nnz'])))
T.append(r'\bottomrule\end{tabular}\end{table}')
# per method
T.append(r'\begin{table}[t]\centering\small\caption{Sparse $E^\prime$ per method: better / tie / worse and median $\rho$.}\label{tab:method}')
T.append(r'\begin{tabular}{l cc ccc cc ccc}\toprule & \multicolumn{5}{c}{2D, $m=64$} & \multicolumn{5}{c}{3D, $m=16$}\\ \cmidrule(lr){2-6}\cmidrule(lr){7-11}')
T.append(r'method & vs $E$ & vs $E_{\mathrm{best}}$ & $\rho(E)$ & $\rho(E_{\mathrm{best}})$ & $\rho^\prime$ & vs $E$ & vs $E_{\mathrm{best}}$ & $\rho(E)$ & $\rho(E_{\mathrm{best}})$ & $\rho^\prime$\\ \midrule')
for m in sp.COL:
    c = []
    for lab, rows in D.items():
        r = [x for x in rows if x['m'] == m]; S, E, B = (np.array([x[k] for x in r]) for k in ('S', 'E', 'B'))
        c += [t(S, E), t(S, B), '%.3f' % np.median(E), '%.3f' % np.median(B), '%.3f' % np.median(S)]
    T.append(m + ' & ' + ' & '.join(c) + r'\\')
T.append(r'\bottomrule\end{tabular}\end{table}')
# work
T.append(r'\begin{table}[t]\centering\small\caption{Work-normalised comparison: digits per unit work $-\log_{10}\rho/W$, with $W$ = smoothing sweeps $+1+(\mathrm{nnz}P+\mathrm{nnz}R+\mathrm{nnz}A_c)/\mathrm{nnz}A$.}\label{tab:work}')
T.append(r'\begin{tabular}{l cc}\toprule & 2D, $m=64$ & 3D, $m=16$\\ \midrule')
cells = {}
for lab, rows in D.items():
    w = [x for x in rows if x['WE']]; wr = [x for x in w if x['E'] >= 0.2]
    f = np.array([np.log(max(x['S'], 1e-6)) / x['WT'] / (np.log(x['E']) / x['WE']) for x in wr])
    re, rt = np.array([x['E'] ** (1 / x['WE']) for x in w]), np.array([max(x['S'], 1e-6) ** (1 / x['WT']) for x in w])
    cells[lab] = ['%d / %d' % ((rt < re).sum(), (rt > re).sum()), '%.2f / %.2f' % (np.median([x['WE'] for x in w]), np.median([x['WT'] for x in w])),
                  '%d of %d' % ((f > 1).sum(), len(f)), '%.1f$\\times$ / %.2f$\\times$' % (np.median(f), f.min())]
for i, n in enumerate(['per-work rate better / worse (all pairs)', r'median $W$: $E$ / sparse $E^\prime$', r'$\rho(E)\ge0.2$: $E^\prime$ better per work', r'$\rho(E)\ge0.2$: speed-up median / min']):
    T.append(n + ' & ' + ' & '.join(cells[l][i] for l in D) + r'\\')
T.append(r'\bottomrule\end{tabular}\end{table}')
# hardest cases vs E
icase = len(T)
T.append(r'{\scriptsize\begin{longtable}{llll rrrr}\caption{Hard pairs ($\rho(E)\ge0.3$), sorted by $\rho(E)/\rho(E^\prime_{\mathrm{sparse}})$. nnz = nonzeros per column of the sparse $P$.}\label{tab:cases}\\')
hdr = r'\toprule set & family & problem & method & $\rho(E)$ & $\rho(E_{\mathrm{best}})$ & sparse $\rho^\prime$ (nnz) & exact $\rho^\prime$\\ \midrule'
T.append(hdr + r'\endfirsthead'); T.append(hdr + r'\endhead'); T.append(r'\bottomrule\endfoot')
for lab, rows in D.items():
    for x in sorted([x for x in rows if x['E'] >= 0.3], key=lambda x: x['E'] / max(x['S'], fl), reverse=True):
        T.append('%s & %s & %s & %s & %.3f & %.3f & %.3f (%.0f) & %.3f\\\\' % (lab.split()[0], x['k'][0].split(' ', 1)[1].replace('_', ' '), x['k'][1].replace('_', ' '), x['m'], x['E'], x['B'], x['S'], x['nnz'], x['X']))
    T.append(r'\midrule')
T[-1] = r'\end{longtable}}'
open('latex/twogrid_tables.tex', 'w').write('\n'.join(T[:icase]) + '\n'); open('latex/twogrid_cases.tex', 'w').write('\n'.join(T[icase:]) + '\n'); print(len(T), 'lines')
