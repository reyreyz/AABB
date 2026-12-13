"""Diverging pairs of the T' C T run: ours with k = 1, 2 sweeps per side (T'^k C T^k) against the matched pyamg cycle with k sweeps
per side (T^k C T^k), n = 128^2.  Coarse filter: twin_auto ('path').  usage: python ml_k2.py out.jsonl part nparts"""
import sys, os, json, numpy as np, scipy.sparse as sp
assert os.environ.get('RBCYCLE') == 'tpt'
import ml_twin as MT, ml_twin_run as R
CASES = [('F3 convdiff', 'recirc eps1e-04', 'SA'), ('F3 convdiff', 'recirc eps1e-04', 'PW'), ('F2 jump', 'checker c1e+06', 'SA')]
_T0 = MT.TwinML
def cls(k):
    class TK(_T0):
        def __init__(s, *a, **kw):
            super().__init__(*a, **kw)
            for lv in s.L: lv['pre'], lv['post'] = [('q', 'f')] * k, [('a', 'f')] * k
    return TK
def matched(A, meth, k):
    ml = MT.ml_full(A, meth, 50); n0 = ml.levels[0].A.nnz; W = 0.0
    for lev in ml.levels[:-1]:
        A_ = MT.csr(lev.A); W += A_.nnz + lev.P.nnz + lev.R.nnz; ap = MT.line_solver(A_)
        def f(_, x, b, A_=A_, ap=ap):
            for _i in range(k): x += ap(b - A_ @ x, 'f')
        lev.presmoother = f; lev.postsmoother = f; W += 2 * k * MT.sweep_cost(A_, ap)
    return ml, (W + ml.levels[-1].A.nnz) / n0
if __name__ == '__main__':
    out, part, nparts, m = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), 128
    for fam, name, meth in CASES[part::nparts]:
        g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw))
        for k in (1, 2):
            o = dict(fam=fam, prob=name, method=meth, m=m, k=k)
            MT.TwinML = cls(k)
            try:
                T, info = MT.twin_auto(A, meth); st = T.stats(); r, it = MT.measure(T.cycle, A, it=80)
                o['tw'] = dict(rho=r, its=it, W=st['W'], tol=info['tol'], tried=info['tried'])
            except Exception as ex: o['tw'] = dict(err=repr(ex)[:150])
            finally: MT.TwinML = _T0
            ml, W = matched(A, meth, k); r, it = MT.measure(MT.pyamg_cycle(ml), A, it=80); o['M'] = dict(rho=r, its=it, W=W)
            open(out, 'a').write(json.dumps(o) + '\n'); print(name, meth, k, o['tw'], o['M'], flush=True)
