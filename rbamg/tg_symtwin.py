"""Two-level test (n = 64^2): the twin of the composition T = T_b T_f, i.e. the projected sweep with the baseline's own M,
    x <- x + Q Qbar M_sym r,   M_sym = M_f + M_b - M_b A M_f   (one symmetric line-block GS sweep on A, F-part kept),
so Qbar T' Q = Qbar T_b T_f Q = K_sym.  Compared with T'_f^2 and with the product of complement twins T'_b T'_f; post T_b T_f.
k = 1 (one twin sweep of T = T_b T_f) and k = 2.  Truncated and ideal transfers; rho(E) by power iteration.  Non-AIR pairs of tpt22_run.CASES.
usage: RBCYCLE=tpt RBTPT=theory python tg_symtwin.py out.jsonl"""
import sys, json, numpy as np, scipy.sparse as sp
import ml_twin as MT, ml_twin_run as R, tg_tpt as TT, twogrid as TG
from tpt22_run import CASES
out = sys.argv[1]; m = 64
_sm0 = MT.TwinML._sm
def _sm(self, lv, op, x, b):
    if op[0] != 's': return _sm0(self, lv, op, x, b)
    A_ = lv['A']; r = b - A_ @ x; y = lv['sa'](r, 'f'); y = y + lv['sa'](r - A_ @ y, 'b')     # y = M_sym r
    Q = lv['Q']; return x + Q @ (Q.T @ y)                                                       # keep the F-part: x += Q Qbar M_sym r
MT.TwinML._sm = _sm
for fam, name, meth in [c for c in CASES if c[2] != 'AIR']:
    g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw)); n = A.shape[0]; z = np.zeros(n); o = dict(fam=fam, prob=name, method=meth, m=m)
    lv = MT.twin_level(A, meth, np.ones(n), local=True); P, Rr = TT.ideal(A, lv); post = [('a', 'f'), ('a', 'b')]
    for tr in ('sp', 'id'):
        l0 = dict(lv)
        if tr == 'id': l0['P'], l0['R'] = P, Rr
        T = MT.TwinML(A, meth, max_levels=2, afilt=0.0, lv0=l0)
        for lab, pre in (('ff', [('q', 'f')] * 2), ('fb', [('q', 'f'), ('q', 'b')]), ('sym1', [('s', '')]), ('sym2', [('s', '')] * 2)):
            for L in T.L: L['pre'], L['post'] = pre, post
            o['%s_%s' % (lab, tr)] = float(TG.rho_power(lambda e: T.cycle(e, z), n, it=120, seed=1))
    open(out, 'a').write(json.dumps(o) + '\n'); print(meth, name, {k: round(v, 4) for k, v in o.items() if '_' in k}, flush=True)
