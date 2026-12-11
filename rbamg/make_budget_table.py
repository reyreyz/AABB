"""latex/data/budget_table.tex from results_budget_m32.jsonl (budget_study.py): pairs with a non-trivial CR factor."""
import json
NAME = {'eps1e-02 th0.39': r'aniso.\ $10^{-2}$, $0.39$', 'checker c1e+06': r'checker $10^6$', 'recirc eps1e-02': r'recirc.\ $10^{-2}$',
        'const eps1e-04': r'const.\ $10^{-4}$', 'jump': 'transport'}
f = lambda x: r'$1.0$' if x >= 0.995 else ('%.2f' % x if x >= 0.1 else '%.3f' % x if x >= 0.01 else ('$%.1e}$' % x).replace('e-0', r'\cdot10^{-').replace('e-', r'\cdot10^{-'))
rows = []
for l in open('results_budget_m32.jsonl'):
    d = json.loads(l)
    if d['rhoK'] < 1e-3: continue
    ex, tr, idl = d['exact'], d['trunc'], d['ideal']
    r = lambda s, k, t=ex: t[str(s)]['rho'][str(k)]
    smin = [next((str(s) for s in (0, 1, 2, 3, 4, 6, 8) if r(s, k) <= 1.5 * idl[str(k)]), r'$>8$') for k in (2, 4, 6)]
    floor = min(r(s, 6, tr) for s in (1, 2, 3, 4, 6, 8))
    cells = [d['method'], NAME[d['prob']], '%.3f' % d['rhoK'], f(d['rho_E'])] + smin + [f(r(s, k)) for s, k in ((2, 4), (3, 3), (4, 2), (2, 6), (4, 4), (6, 2))] + [f(floor)]
    rows.append(' & '.join(cells) + r' \\')
head = (r'\begin{tabular}{@{}llll ccc ccc ccc c@{}}\toprule' '\n'
        r'& & & & \multicolumn{3}{c}{$s_{\min}$ at $k=$} & \multicolumn{3}{c}{$s+k=6$: $(s,k)=$} & \multicolumn{3}{c}{$s+k=8$: $(s,k)=$} & truncated\\'
        r'\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}' '\n'
        r'method & problem & $\rho(K)$ & pyamg & 2 & 4 & 6 & (2,4) & (3,3) & (4,2) & (2,6) & (4,4) & (6,2) & floor\\\midrule')
open('latex/data/budget_table.tex', 'w').write(head + '\n' + '\n'.join(rows) + '\n' + r'\bottomrule\end{tabular}' + '\n')
print('\n'.join(rows))
