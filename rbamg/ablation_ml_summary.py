"""Summary of ablation_ml.py (multilevel ablation), with the tables and figure code of ablation_summary.py.

reads results_ablation_ml_m32.jsonl (2D) and results_ablation_ml_m10_3d.jsonl (3D)
writes results_ablation_ml.md, latex/data/mlabl_*.dat, mlabl_fig.tex, mlabl_tab.tex, mlabl_meth_tab.tex, mlabl_cost_tab.tex
"""
import os, numpy as np
import ablation_summary as S

S.FILES = {'2d': 'results_ablation_ml_m32.jsonl', '3d': 'results_ablation_ml_m10_3d.jsonl'}
S.PREFIX, S.MDOUT, S.TITLE = 'mlabl', 'results_ablation_ml.md', '# Multilevel ablation of the flowed method (V-cycle, max_coarse 50, filter 0.005)'
S.VARS = [v for v in S.VARS if v[0] != 'once_8']
S.VARS.insert(1, ('nofilter', 'no coarse filter'))
S.ONCE = ((1, 'once_1'), (2, 'once_2'), (4, 'once_4'), (16, 'once_inf'))
S.FIGVARS = ['rule', 'nofilter'] + [k for k in S.FIGVARS if k != 'rule']
S.FIGLAB['nofilter'] = 'no filter'
S.CDF = S.CDF + [('nofilter', 'cGray', 'solid')]


def cost_table():
    """median levels, operator complexity, work per cycle W (TwinML.stats) and nnz/col of P per variant"""
    R = {d: S.load(d) for d in S.FILES}
    ks = [k for k, _ in S.VARS if k != 'shipped']
    T = [r'\begin{tabular}{@{}l rrr rrr@{}}\toprule',
         r' & \multicolumn{3}{c}{2D} & \multicolumn{3}{c}{3D}\\\cmidrule(lr){2-4}\cmidrule(l){5-7}',
         r'variant & $\mathrm{nnz}(P)/n_c$ & op.\ compl. & $W$ & $\mathrm{nnz}(P)/n_c$ & op.\ compl. & $W$\\\midrule']
    L = ['', '## cost (medians)', '', '| variant | 2D nnz/col P | 2D oc | 2D W | 3D nnz/col P | 3D oc | 3D W |', '|---|---|---|---|---|---|---|']
    for k in ks:
        c = []
        for d in ('2d', '3d'):
            for f in ('nnzP_', 'oc_', 'W_'):
                v = [r.get(f + k) for r in R[d] if r.get(f + k) is not None]; c.append(float(np.median(v)) if v else np.nan)
        lab = dict(S.VARS)[k]
        T.append(lab + ' & ' + ' & '.join('%.1f' % x if np.isfinite(x) else '--' for x in c) + r'\\')
        L.append('| %s | ' % k + ' | '.join('%.2f' % x for x in c) + ' |')
    v = {d: [r['oc_shipped'] for r in R[d] if 'oc_shipped' in r] for d in R}
    T.append(r'baseline as shipped & & %.1f & & & %.1f & \\' % (np.median(v['2d']), np.median(v['3d'])))
    T.append(r'\bottomrule\end{tabular}')
    open(os.path.join(S.DATA, 'mlabl_cost_tab.tex'), 'w').write('\n'.join(T) + '\n')
    open(os.path.join(S.HERE, S.MDOUT), 'a').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    S.main(); cost_table(); S.write_fig()
