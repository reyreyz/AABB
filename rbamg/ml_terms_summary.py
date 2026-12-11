"""latex/data/mlterms_table.tex from results_mlterms_m128.jsonl (ml_terms_run.py); pyamg-best from latex/data/scal_<tag>.dat (n = 128^2)."""
import json, glob
from rbamg_section_data_tags import TAG
V = ('rule', 'sweeps2', 'sweeps3', 'both2', 'both3')
NAME = {'rspois': 'RS Poisson', 'pwpois': 'PW Poisson', 'rsrecirc': r'RS recirc.\ $10^{-4}$', 'rsaniso': r'RS aniso.\ $10^{-4}$',
        'rsdheat': 'RSd heat flux', 'airchk': r'AIR checker $10^2$', 'airaniso': r'AIR aniso.\ $10^{-4}$', 'saaniso': r'SA aniso.\ $10^{-2}$',
        'ualogn': 'UA lognormal', 'pwrecirc': r'PW recirc.\ $1$'}
D = {}
for f in sorted(glob.glob('results_mlterms_m128*.jsonl')):
    for l in open(f):
        d = json.loads(l); D[(d['fam'], d['prob'], d['method'], d['variant'])] = d
rows, ratios = [], {v: [] for v in V}
for key, tag in TAG.items():
    base = {}
    for l in open('latex/data/scal_%s.dat' % tag).read().split('\n')[1:]:
        if l.strip() and l.split()[0] == '16384': c = l.split(); base = dict(wuB=float(c[7]), convB=c[8] == '1')
    cells = [NAME[tag]]
    wr = D.get(key + ('rule',), {}).get('WU')
    for v in V:
        d = D.get(key + (v,))
        if d is None or d.get('err') or not d.get('its'): cells.append('--'); continue
        cells.append(r'%d / %.1f / %.0f' % (d['its'], d['W'], d['WU']) if v == 'rule' else r'%d / %.0f' % (d['its'], d['WU']))
        if wr: ratios[v].append(d['WU'] / wr)
    cells.append(('%.0f' % base['wuB']) + ('' if base.get('convB') else r'$^{\ast}$') if base else '--')
    rows.append(' & '.join(cells) + r'\\')
with open('latex/data/mlterms_table.tex', 'w') as f:
    f.write(r'\begin{tabular}{@{}l l llll l@{}}\toprule' '\n'
            r'& rule ($a=1$) & \multicolumn{2}{c}{sweeps $\times a$} & \multicolumn{2}{c}{flow steps and sweeps $\times a$} & pyamg-best\\'
            r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}' '\n'
            r'problem & cyc / WU/cyc / WU & $a=2$ & $a=3$ & $a=2$ & $a=3$ & WU\\\midrule' '\n' + '\n'.join(rows) + '\n' r'\bottomrule\end{tabular}' '\n')
print('\n'.join(rows))
import numpy as np
for v in V: print(v, 'WU / WU(rule): median %.2f  min %.2f  max %.2f  (n=%d)' % (np.median(ratios[v]), min(ratios[v]), max(ratios[v]), len(ratios[v])))
