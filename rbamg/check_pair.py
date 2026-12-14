"""RBPAIR=ff check: (1) Qbar T_f Q = I - L_Q^{-1} A_Q = Qbar T'_f Q for ours' T_f (line GS on A, F first, F-lines of A_Q);
(2) the matched baseline's level-0 T is the same operator (same F set and lines).  12 pairs of tpt22_run.CASES, m = 16."""
import os, numpy as np, scipy.sparse as sp
assert os.environ.get('RBPAIR') == 'ff'
import ml_twin as MT, ml_twin_run as R, twogrid as TG
from tpt22_run import CASES
m = 16; worst = 0
for fam, name, meth in CASES:
    g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw)); n = A.shape[0]; I = np.eye(n)
    T = MT.TwinML(A, meth, max_levels=2, afilt=0.0); lv = T.L[0]
    Q = lv['Q'].toarray(); Qb = np.linalg.solve(Q.T @ Q, Q.T); Ad = A.toarray()
    Tf = I - np.column_stack([lv['sa'](Ad[:, j], 'f') for j in range(n)])                     # T_f = I - M_f^{-1} A
    AQ = lv['AQ'].toarray(); K = np.eye(AQ.shape[0]) - np.column_stack([lv['sq'](AQ[:, j], 'f') for j in range(AQ.shape[0])])
    Tq = I - Q @ np.column_stack([lv['sq'](Q.T @ Ad[:, j], 'f') for j in range(n)])           # T'_f = I - Q L_Q^{-1} Q^T A
    e1 = np.abs(Qb @ Tf @ Q - K).max(); e2 = np.abs(Qb @ Tq @ Q - K).max()
    ml = TG.ml_E(A, meth); Qm = MT.level_Q(ml.levels[0].A, meth, ml.levels[0])
    same = Qm.shape == lv['Q'].shape and abs(Qm - lv['Q']).max() == 0
    e3 = np.nan
    if same and meth != 'AIR':
        apm = MT.paired_solver(sp.csr_matrix(ml.levels[0].A), Qm); Tm = I - np.column_stack([apm(Ad[:, j], 'f') for j in range(n)]); e3 = np.abs(Tm - Tf).max()
    worst = max(worst, e1, e2, 0 if np.isnan(e3) else e3)
    print('%-4s %-24s QbTfQ-K %.1e  QbT\'fQ-K %.1e  matched Q same %s  |T_m - T_f| %.1e' % (meth, name, e1, e2, same, e3), flush=True)
print('worst', worst)
