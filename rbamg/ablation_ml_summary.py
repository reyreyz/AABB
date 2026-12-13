"""Summary of ablation_ml.py (multilevel ablation), with the tables and figure code of ablation_summary.py.

reads results_ablation_ml_m32.jsonl (2D) and results_ablation_ml_m10_3d.jsonl (3D)
writes results_ablation_ml.md, latex/data/mlabl_*.dat, mlabl_fig.tex, mlabl_tab.tex, mlabl_meth_tab.tex, mlabl_cost_tab.tex
"""
import os, json, numpy as np
import ablation_summary as S

S.FILES = {'2d': 'results_ablation_ml_m32.jsonl', '3d': 'results_ablation_ml_m10_3d.jsonl'}
S.PREFIX, S.MDOUT, S.TITLE = 'mlabl', 'results_ablation_ml.md', '# Multilevel ablation of the flowed method (V-cycle, max_coarse 50, filter 0.005)'
S.VARS = [v for v in S.VARS if v[0] != 'once_8']
S.VARS.insert(1, ('nofilter', 'no coarse filter'))
S.ONCE = ((1, 'once_1'), (2, 'once_2'), (4, 'once_4'), (16, 'once_inf'))
i = [k for k, _ in S.VARS].index('shipped')
S.VARS[i:i] = [('R0_nf', r'$R=R_0$, no filter'), ('notrunc_nf', 'no truncation, no filter'), ('ideal_nf', 'ideal, no filter'),
               ('ideal_R0_nf', r'ideal, $R=R_0$, no filter')]
S.FIGVARS = ['rule', 'nofilter'] + [k for k in S.FIGVARS if k not in ('rule', 'shipped')] + ['R0_nf', 'notrunc_nf', 'ideal_nf', 'shipped']
S.FIGLAB['nofilter'] = 'no filter'
S.FIGLAB.update(R0_nf='$R_0$, no filt.', notrunc_nf='no trunc., no filt.', ideal_nf='ideal, no filt.')
S.VSEP = '3.1cm'
S.CDF = S.CDF + [('nofilter', 'cGray', 'solid')]


def cost_table():
    """median levels, operator complexity, work per cycle W (TwinML.stats) and nnz/col of P per variant"""
    R = {d: S.load(d) for d in S.FILES}
    ks = [k for k, _ in S.VARS if k != 'shipped']
    T = [r'\begin{tabular}{@{}l rrrr rrrr@{}}\toprule',
         r' & \multicolumn{4}{c}{2D} & \multicolumn{4}{c}{3D}\\\cmidrule(lr){2-5}\cmidrule(l){6-9}',
         r'variant & $\mathrm{nnz}/\mathrm{col}$ & o.c. & $W$ & $W/\text{digit}$ & $\mathrm{nnz}/\mathrm{col}$ & o.c. & $W$ & $W/\text{digit}$\\\midrule']
    L = ['', '## cost (medians; W/digit = W / log10(1/rho), inf if rho >= 1)', '',
         '| variant | 2D nnz/col P | 2D oc | 2D W | 2D W/digit | 3D nnz/col P | 3D oc | 3D W | 3D W/digit |', '|---|---|---|---|---|---|---|---|---|']
    for k in ks:
        c = []
        for d in ('2d', '3d'):
            for f in ('nnzP_', 'oc_', 'W_'):
                v = [r.get(f + k) for r in R[d] if r.get(f + k) is not None]; c.append(float(np.median(v)) if v else np.nan)
            w = [0.0 if r[k] == 0 else (r['W_' + k] / -np.log10(r[k]) if r[k] < 1 and ('W_' + k) in r else np.inf) for r in R[d]]
            c.append(float(np.median(w)))
        lab = dict(S.VARS)[k]
        T.append(lab + ' & ' + ' & '.join('%.1f' % x if np.isfinite(x) else '--' for x in c) + r'\\')
        L.append('| %s | ' % k + ' | '.join('%.2f' % x for x in c) + ' |')
    v = {d: [r['oc_shipped'] for r in R[d] if 'oc_shipped' in r] for d in R}
    T.append(r'baseline as shipped & & %.1f & & & %.1f & \\' % (np.median(v['2d']), np.median(v['3d'])))
    T.append(r'\bottomrule\end{tabular}')
    open(os.path.join(S.DATA, 'mlabl_cost_tab.tex'), 'w').write('\n'.join(T) + '\n')
    open(os.path.join(S.HERE, S.MDOUT), 'a').write('\n'.join(L) + '\n')


def cmp_table():
    """median factor, two-level (ablation_tg) against V-cycle (ablation_ml), all pairs and hard pairs (hard: as in each study)"""
    tg = {'2d': 'results_ablation_m32.jsonl', '3d': 'results_ablation_m10_3d.jsonl'}
    TG = {d: [r for r in map(json.loads, open(os.path.join(S.HERE, f))) if 'err' not in r and 'rule' in r] for d, f in tg.items()}
    ML = {d: S.load(d) for d in S.FILES}
    ks = ['rule', 'R0', 'notrunc', 'norescale', 'once_1', 'once_2', 'once_4', 'once_inf', 'ideal', 'ideal_R0', 'q_only', 'a_only', 'shipped']
    T = [r'\begin{tabular}{@{}l rr rr@{}}\toprule', r' & \multicolumn{2}{c}{2D} & \multicolumn{2}{c}{3D}\\\cmidrule(lr){2-3}\cmidrule(l){4-5}',
         r'variant & two-level & V-cycle & two-level & V-cycle\\\midrule']
    for k in ks:
        T.append(dict(S.VARS)[k] + ' & ' + ' & '.join(S.f3(S.stats(X[d], k)['med']) for d in ('2d', '3d') for X in (TG, ML)) + r'\\')
    T.append(r'\bottomrule\end{tabular}')
    open(os.path.join(S.DATA, 'mlabl_cmp_tab.tex'), 'w').write('\n'.join(T) + '\n')


def filt_table():
    """the coarse filter on nonsymmetric / Petrov-Galerkin levels: four choices, against the current one ('rule')"""
    R = {d: S.load(d) for d in S.FILES}
    ks = [('rule', '(a) current'), ('galerkin', '(b) Galerkin levels'), ('pathns', r'(c) path for $S$, $K$'), ('nofilter', '(d) none')]
    wpd = lambda r, k: 0.0 if r[k] == 0 else (r['W_' + k] / -np.log10(r[k]) if r[k] < 1 else np.inf)
    T = [r'\begin{tabular}{@{}l rrrr rr rrrr rr@{}}\toprule',
         r' & \multicolumn{6}{c}{2D} & \multicolumn{6}{c}{3D}\\\cmidrule(lr){2-7}\cmidrule(l){8-13}',
         r'filter & med. & hard & $\rho\ge1$ & w/b & $W$ & $W$/dig. & med. & hard & $\rho\ge1$ & w/b & $W$ & $W$/dig.\\\midrule']
    for k, lab in ks:
        c = []
        for d in ('2d', '3d'):
            s_, h = S.stats(R[d], k), S.stats(S.hard(R[d]), k)
            c += [S.f3(s_['med']), S.f3(h['med']), '%d' % s_['div'], '--' if k == 'rule' else '%d/%d' % (s_['worse'], s_['better']),
                  '%.1f' % np.median([r['W_' + k] for r in R[d]]), '%.1f' % np.median([wpd(r, k) for r in R[d]])]
        T.append(lab + ' & ' + ' & '.join(c) + r'\\')
    T.append(r'\bottomrule\end{tabular}')
    open(os.path.join(S.DATA, 'mlabl_filt_tab.tex'), 'w').write('\n'.join(T) + '\n')


if __name__ == '__main__':
    S.main(); cost_table(); cmp_table(); filt_table(); S.write_fig()
