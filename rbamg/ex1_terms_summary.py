"""Tables for the Example 1 expansion-term study (ex1_terms.py):
latex/data/ex1terms_tg_table.tex (two-grid norms, m = 48) and latex/data/ex1terms_ml_table.tex (V-cycle WU, m = 180, 720)."""
import json, glob
PROBS = ['stagnation', 'curved', 'jump', 'wind_neg', 'oscillating']
LAB = {p: p.replace('_', r'\_') for p in PROBS}
FIX = (0, 1, 2, 3, 4, 8)          # nu = 3, d_P varies
DIAG = (1, 2, 4, 6, 8)            # d_P = nu
R = [json.loads(l) for f in ('results_ex1terms_m180.jsonl', 'results_ex1terms_m720.jsonl', 'results_ex1terms_tg_m48.jsonl')
     for l in open(f)]
TG = {r['prob']: r for r in R if r['kind'] == 'tg2'}
ML = {(r['prob'], r['m'], r['nu'], r['dP']): r for r in R if r['kind'] == 'ml'}


def e(x):
    if x < 1e-15: return '0'
    if x >= 0.1: return f'{x:.2f}'
    s = f'{x:.1e}'; mnt, ex = s.split('e'); return rf'{mnt}{{\cdot}}10^{{{int(ex)}}}'


def tg_table():
    L = [r'\begin{tabular}{ll' + 'r' * len(FIX) + '|' + 'r' * len(DIAG) + 'r}', r'\toprule',
         r' & & \multicolumn{%d}{c|}{$\nu=3$, $d_P=$} & \multicolumn{%d}{c}{$d_P=\nu=$} & \\' % (len(FIX), len(DIAG)),
         'problem & & ' + ' & '.join(map(str, FIX)) + ' & ' + ' & '.join(map(str, DIAG)) + r' & $\rho(K)$ \\', r'\midrule']
    for p in PROBS:
        t = TG[p]['tg']
        for i, lab in ((1, r'$\|E\|_2$'), (2, r'$\|E^4\|_2^{1/4}$')):
            row = [LAB[p] if i == 1 else '', lab] + [f'${e(t[f"3,{d}"][i])}$' for d in FIX] + \
                  [f'${e(t[f"{n},{n}"][i])}$' for n in DIAG] + [f'${e(TG[p]["rhoK"])}$' if i == 1 else '']
            L.append(' & '.join(row) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L) + '\n'


def wu(r):
    if r is None: return '--'
    if not r.get('ok'): return 'n.c.'
    return f'{r["wu"]:.1f}/{r["cyc"]}'


def ml_table():
    L = [r'\begin{tabular}{lr' + 'r' * len(FIX) + '|' + 'r' * len(DIAG) + '|l}', r'\toprule',
         r' & & \multicolumn{%d}{c|}{$\nu=3$, $d_P=$} & \multicolumn{%d}{c|}{$d_P=\nu=$} & cheapest \\' % (len(FIX), len(DIAG)),
         'problem & $m$ & ' + ' & '.join(map(str, FIX)) + ' & ' + ' & '.join(map(str, DIAG)) + r' & $(\nu,d_P)$: WU/cyc \\',
         r'\midrule']
    for p in PROBS:
        for m in (180, 720):
            cand = [(r['wu'], k) for k, r in ML.items() if k[0] == p and k[1] == m and r.get('ok')]
            if not cand: continue
            best = min(cand)[1]
            row = [LAB[p] if m == 180 else '', str(m)] + [wu(ML.get((p, m, 3, d))) for d in FIX] + \
                  [wu(ML.get((p, m, n, n))) for n in DIAG] + [f'$({best[2]},{best[3]})$: {wu(ML[best])}']
            L.append(' & '.join(row) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    open('latex/data/ex1terms_tg_table.tex', 'w').write(tg_table())
    open('latex/data/ex1terms_ml_table.tex', 'w').write(ml_table())
    print(tg_table()); print(ml_table())
