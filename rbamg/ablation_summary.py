"""Summary of ablation_tg.py: tables (markdown), pgfplots data and figure code for latex/ablation_report.tex.

reads results_ablation_m32.jsonl (2D) and results_ablation_m10_3d.jsonl (3D)
writes results_ablation.md, latex/data/abl_*.dat, latex/data/abl_fig.tex, latex/data/abl_tab.tex, latex/data/abl_meth_tab.tex
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'latex', 'data')
FILES = {'2d': 'results_ablation_m32.jsonl', '3d': 'results_ablation_m10_3d.jsonl'}
METHODS = ['RS', 'RSd', 'AIR', 'SA', 'UA', 'PW']
VARS = [('rule', 'the rule'), ('R0', r'$R=R_0$ (no flow of $R$)'), ('notrunc', 'no truncation'),
        ('norescale', 'drop without rescale'), ('once_1', r'once, $d=1$'), ('once_2', r'once, $d=2$'), ('once_4', r'once, $d=4$'),
        ('once_8', r'once, $d=8$'), ('once_inf', r'once, $d=\infty$'), ('ideal', r'ideal $\widetilde P$, $\widehat R$'),
        ('ideal_R0', r'ideal $\widetilde P$, $R=R_0$'), ('q_only', 'complement sweeps only'), ('a_only', 'sweeps on $A$ only'),
        ('shipped', 'baseline as shipped')]
PREFIX, MDOUT, TITLE = 'abl', 'results_ablation.md', '# Two-level ablation of the flowed method'
ONCE = ((1, 'once_1'), (2, 'once_2'), (4, 'once_4'), (8, 'once_8'), (16, 'once_inf'))
VSEP = '2.3cm'                               # vertical gap between the plot rows
NOISE = 1e-10                                # pairs with both factors below this are ties (rounding)
CAP = 1.0                                    # factors >= 1 count as divergent; capped in medians


def load(dim):
    p = os.path.join(HERE, FILES[dim])
    return [r for r in map(json.loads, open(p)) if 'err' not in r and 'rule' in r] if os.path.exists(p) else []


def val(r, k):
    v = r.get(k, np.nan); return np.nan if v is None else min(float(v), 9.9)


def stats(rows, k):
    v = np.array([val(r, k) for r in rows]); rr = np.array([val(r, 'rule') for r in rows])
    ok = np.isfinite(v)
    ratio = np.where((rr > 1e-12) & ok, np.maximum(v, 1e-12) / np.maximum(rr, 1e-12), np.nan)
    return dict(med=float(np.nanmedian(np.minimum(v, CAP))), div=int(np.sum(v >= 1)), worse=int(np.sum((ratio > 1.5) & (v > NOISE))),
                better=int(np.sum((ratio < 1 / 1.5) & (rr > NOISE))), gmratio=float(np.exp(np.nanmedian(np.log(ratio)))),
                nnzP=float(np.nanmedian([r.get('nnzP_' + k, np.nan) for r in rows])) if ('nnzP_' + k) in rows[0] else np.nan,
                oc=float(np.nanmedian([r.get('oc_' + k, np.nan) for r in rows])) if ('oc_' + k) in rows[0] else np.nan)


def hard(rows):
    return [r for r in rows if val(r, 'shipped') >= 0.2]


def main():
    R = {d: load(d) for d in FILES}
    L = [TITLE, '']
    for d in FILES:
        rows = R[d]
        if not rows: continue
        L += ['## %s: %d pairs (%d hard: shipped factor >= 0.2)' % (d, len(rows), len(hard(rows))), '',
              '| variant | median rho | median rho (hard) | rho >= 1 | worse x1.5 than rule | better x1.5 | median ratio to rule | nnz/col P | nnz(Ac)/nnz(A) |',
              '|---|---|---|---|---|---|---|---|---|']
        for k, lab in VARS:
            s = stats(rows, k); h = stats(hard(rows), k)
            L.append('| %s | %.3g | %.3g | %d | %d | %d | %.2f | %s | %s |' % (k, s['med'], h['med'], s['div'], s['worse'], s['better'],
                     s['gmratio'], '%.1f' % s['nnzP'] if np.isfinite(s['nnzP']) else '', '%.2f' % s['oc'] if np.isfinite(s['oc']) else ''))
        L += ['', '| method | ' + ' | '.join(k for k, _ in VARS) + ' |', '|---' * (len(VARS) + 1) + '|']
        for m in METHODS:
            rm = [r for r in rows if r['method'] == m]
            if rm: L.append('| %s | ' % m + ' | '.join('%.3g' % stats(rm, k)['med'] for k, _ in VARS) + ' |')
        L.append('')
    open(os.path.join(HERE, MDOUT), 'w').write('\n'.join(L) + '\n')
    write_tex(R)


def write_tex(R):
    rows2, rows3 = R['2d'], R['3d']
    # main table
    T = [r'\begin{tabular}{@{}l rrrrr rrrrr@{}}\toprule',
         r' & \multicolumn{5}{c}{2D, %d pairs (%d hard)} & \multicolumn{5}{c}{3D, %d pairs (%d hard)}\\\cmidrule(lr){2-6}\cmidrule(l){7-11}' % (len(rows2), len(hard(rows2)), len(rows3), len(hard(rows3))),
         r'variant & median & hard & $\rho\ge1$ & worse & better & median & hard & $\rho\ge1$ & worse & better\\\midrule']
    for k, lab in VARS:
        a = stats(rows2, k); h = stats(hard(rows2), k); b = stats(rows3, k); hb = stats(hard(rows3), k)
        T.append(r'%s & %s & %s & %d & %d & %d & %s & %s & %d & %d & %d\\' % (lab, f3(a['med']), f3(h['med']), a['div'], a['worse'], a['better'],
                 f3(b['med']), f3(hb['med']), b['div'], b['worse'], b['better']))
        if k in ('nofilter', 'norescale', 'once_inf', 'ideal_R0') or (k == 'rule' and 'nofilter' not in dict(VARS)): T.append(r'\addlinespace[2pt]')
    T.append(r'\bottomrule\end{tabular}')
    open(os.path.join(DATA, PREFIX + '_tab.tex'), 'w').write('\n'.join(T) + '\n')
    # per-method table (2D, median factor)
    KM = ['shipped', 'rule', 'R0', 'notrunc', 'norescale', 'once_1', 'once_inf', 'ideal', 'ideal_R0', 'q_only', 'a_only']
    head = {'shipped': 'shipped', 'rule': 'rule', 'R0': '$R_0$', 'notrunc': 'no trunc.', 'norescale': 'no resc.', 'once_1': '$d{=}1$',
            'once_inf': r'$d{=}\infty$', 'ideal': 'ideal', 'ideal_R0': r'ideal, $R_0$', 'q_only': 'compl.', 'a_only': '$A$ only'}
    T = [r'\begin{tabular}{@{}l' + 'r' * len(KM) + '@{}}\\toprule', 'method & ' + ' & '.join(head[k] for k in KM) + r'\\\midrule']
    for dim, rows in (('2D', rows2), ('3D', rows3)):
        if not rows: continue
        for m in METHODS:
            rm = [r for r in hard(rows) if r['method'] == m]
            if rm: T.append('%s %s (%d) & ' % (m, dim, len(rm)) + ' & '.join(f3(stats(rm, k)['med']) for k in KM) + r'\\')
        if dim == '2D' and rows3: T.append(r'\addlinespace[2pt]')
    T.append(r'\bottomrule\end{tabular}')
    open(os.path.join(DATA, PREFIX + '_meth_tab.tex'), 'w').write('\n'.join(T) + '\n')
    # pgf data: once_d ladder
    for dim, rows in (('2d', rows2), ('3d', rows3)):
        if not rows: continue
        with open(os.path.join(DATA, PREFIX + '_once_%s.dat' % dim), 'w') as fh:
            fh.write('d med hard nnz oc rule rulehard rulennz ruleoc\n')
            s0, h0 = stats(rows, 'rule'), stats(hard(rows), 'rule')
            for x, k in ONCE:
                s, h = stats(rows, k), stats(hard(rows), k)
                fh.write('%d %.4e %.4e %.3f %.3f %.4e %.4e %.3f %.3f\n' % (x, s['med'], h['med'], s['nnzP'], s['oc'], s0['med'], h0['med'], s0['nnzP'], s0['oc']))
        # per-method ratios to the rule
        with open(os.path.join(DATA, PREFIX + '_ratio_%s.dat' % dim), 'w') as fh:
            ks = ['R0', 'notrunc', 'norescale', 'once_1', 'once_inf', 'q_only', 'a_only']
            fh.write('i ' + ' '.join(ks) + '\n')
            for i, m in enumerate(METHODS):
                rm = [r for r in rows if r['method'] == m]
                fh.write('%d ' % i + ' '.join('%.4e' % stats(rm, k)['gmratio'] for k in ks) + '\n')
        # sorted ratio curves (cumulative view)
        for k in [c[0] for c in CDF]:
            v = np.array([val(r, k) for r in rows]); rr = np.array([val(r, 'rule') for r in rows])
            q = np.sort(np.maximum(v, 1e-12) / np.maximum(rr, 1e-12)); q = np.minimum(q, 1e3)
            with open(os.path.join(DATA, PREFIX + '_cdf_%s_%s.dat' % (k, dim)), 'w') as fh:
                fh.write('p r\n'); [fh.write('%.4f %.4e\n' % ((i + 0.5) / len(q), x)) for i, x in enumerate(q)]


def f3(x):
    if not np.isfinite(x): return '--'
    if x >= 1: return r'$\ge1$'
    return '%.3f' % x if x >= 1e-3 else r'$%.0f\cdot10^{%d}$' % (x / 10 ** np.floor(np.log10(x)), np.floor(np.log10(x))) if x > 0 else '0'


FIGVARS = ['rule', 'R0', 'notrunc', 'norescale', 'once_1', 'once_2', 'once_inf', 'ideal', 'ideal_R0', 'q_only', 'a_only', 'shipped']
FIGLAB = {'rule': 'rule', 'R0': '$R=R_0$', 'notrunc': 'no trunc.', 'norescale': 'no rescale', 'once_1': 'once, $d{=}1$',
          'once_2': 'once, $d{=}2$', 'once_inf': r'once, $d{=}\infty$', 'ideal': 'ideal', 'ideal_R0': r'ideal, $R_0$',
          'q_only': 'compl.\\ only', 'a_only': '$A$ only', 'shipped': 'shipped'}
CDF = [('R0', 'cBlue', 'solid'), ('norescale', 'cOrange', 'solid'), ('once_1', 'cAqua', 'solid'), ('notrunc', 'cMagenta', 'dashed'),
       ('q_only', 'cViolet', 'solid'), ('a_only', 'cGreen', 'dashed')]


def write_fig():
    R = {d: load(d) for d in FILES}
    with open(os.path.join(DATA, PREFIX + '_med.dat'), 'w') as fh:
        fh.write('i m2 h2 m3 h3\n')
        for i, k in enumerate(FIGVARS):
            fh.write('%d %.4e %.4e %.4e %.4e\n' % (i, stats(R['2d'], k)['med'], stats(hard(R['2d']), k)['med'],
                                                  stats(R['3d'], k)['med'], stats(hard(R['3d']), k)['med']))
    L = []; a = L.append
    a('% generated by rbamg/ablation_summary.py; needs pgfplots with the groupplots library')
    a(r'\providecolor{cBlue}{HTML}{257DE0}\providecolor{cOrange}{HTML}{F47230}\providecolor{cAqua}{HTML}{00B894}')
    a(r'\providecolor{cMagenta}{HTML}{EE7FAC}\providecolor{cViolet}{HTML}{6A4CE2}\providecolor{cGray}{HTML}{8C8C8C}\providecolor{cGreen}{HTML}{008A17}')
    a(r'\pgfplotsset{ablstyle/.style={width=7.2cm,height=4.8cm,tick label style={font=\scriptsize},label style={font=\small},')
    a(r'  title style={font=\small},grid=major,major grid style={draw=black!8},axis line style={draw=black!55},tick style={draw=black!55},')
    a(r'  every axis plot/.append style={line width=0.9pt,mark size=1.8pt},legend style={font=\scriptsize,draw=none,fill=none}}}')
    a(r'\begin{tikzpicture}')
    a(r'\begin{groupplot}[group style={group size=2 by 2,horizontal sep=1.5cm,vertical sep=%s},ablstyle,ymode=log]' % VSEP)
    labs = ','.join('{%s}' % FIGLAB[k] for k in FIGVARS)
    a(r'\nextgroupplot[title={(a) median factor},ylabel={$\rho(E)$},xtick={0,...,%d},xticklabels={%s},' % (len(FIGVARS) - 1, labs))
    a(r'  x tick label style={rotate=60,anchor=east},xmin=-0.6,xmax=%.1f,ymin=5e-3,ymax=1,only marks,' % (len(FIGVARS) - 0.4))
    a(r'  legend to name=@@med,legend columns=4,legend style={/tikz/every even column/.append style={column sep=8pt}}]')
    a(r'  \addplot[cBlue,mark=square*] table[x=i,y=m2]{data/@@_med.dat}; \addlegendentry{2D, all}')
    a(r'  \addplot[cBlue,mark=square,mark options={line width=0.9pt}] table[x=i,y=h2]{data/@@_med.dat}; \addlegendentry{2D, hard}')
    a(r'  \addplot[cOrange,mark=triangle*] table[x=i,y=m3]{data/@@_med.dat}; \addlegendentry{3D, all}')
    a(r'  \addplot[cOrange,mark=triangle,mark options={line width=0.9pt}] table[x=i,y=h3]{data/@@_med.dat}; \addlegendentry{3D, hard}')
    a(r'\nextgroupplot[title={(b) $\tau=1$, $d$ terms at once, one truncation},xlabel={$d$},ylabel={median $\rho(E)$},xmode=log,log basis x=2,')
    a(r'  xtick={1,2,4,8,16},xticklabels={1,2,4,8,$\infty$},xmin=0.8,xmax=20,ymin=5e-3,ymax=1]')
    for dim, c, mk in (('2d', 'cBlue', 'square*'), ('3d', 'cOrange', 'triangle*')):
        a(r'  \addplot[%s,mark=%s,forget plot] table[x=d,y=med]{data/@@_once_%s.dat};' % (c, mk, dim))
        a(r'  \addplot[%s,mark=%s,mark options={fill=white},forget plot] table[x=d,y=hard]{data/@@_once_%s.dat};' % (c, mk, dim))
        a(r'  \addplot[%s,dashed,no marks,forget plot] table[x=d,y=rule]{data/@@_once_%s.dat};' % (c, dim))
        a(r'  \addplot[%s,dashed,no marks,forget plot] table[x=d,y=rulehard]{data/@@_once_%s.dat};' % (c, dim))
    for j, (dim, D) in enumerate((('2d', '2D'), ('3d', '3D'))):
        opt = r'legend to name=@@cdf,legend columns=6,legend style={/tikz/every even column/.append style={column sep=8pt}},' if j == 0 else ''
        a(r'\nextgroupplot[title={(%s) %s: sorted $\rho(\text{variant})/\rho(\text{rule})$},xlabel={share of pairs},%s' % ('cd'[j], D, 'ylabel={ratio},' if j == 0 else ''))
        a(r'  xmin=0,xmax=1,ymin=0.1,ymax=1000,ytick={0.1,1,10,100,1000},%s]' % opt)
        a(r'  \addplot[black!60,thin,forget plot] coordinates {(0,1) (1,1)};')
        for k, c, sty in CDF:
            a(r'  \addplot[%s,%s,no marks] table[x=p,y=r]{data/@@_cdf_%s_%s.dat};%s' % (c, sty, k, dim, r' \addlegendentry{%s}' % FIGLAB[k] if j == 0 else ''))
    a(r'\end{groupplot}')
    a(r'\end{tikzpicture}\\[2pt]')
    a(r'\pgfplotslegendfromname{%smed}\\[1pt]' % PREFIX)
    a(r'\pgfplotslegendfromname{%scdf}' % PREFIX)
    L = [x.replace('@@', PREFIX) for x in L]
    open(os.path.join(DATA, PREFIX + '_fig.tex'), 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main(); write_fig()
