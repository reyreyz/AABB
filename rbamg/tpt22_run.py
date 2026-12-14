"""Two sweeps on each side (multilevel V-cycle, n = 128^2), small sample: the ten scaling pairs plus SA and PW recirculation 1e-4.
  ours22 : T_b^2 C T'_f^2  (two forward complement sweeps before, two backward line-block GS sweeps on A after; AIR the same)
  M22    : pyamg's hierarchy with T_f^2 before and T_b^2 after (AIR included: line-block GS on pyamg's AIR hierarchy)
The one-sweep variants (ours T_b C T'_f, matched T_f C T_b) are read from results_tpt_scaling.jsonl / results_tpt_m128.jsonl.
Work per cycle counted as everywhere else (in-place sweeps, ml_twin.sweep_cost).  rho by power iteration, cycles to 1e-8 (cap 200).
usage: RBCYCLE=tpt RBFMODE=path python tpt22_run.py out.jsonl part nparts"""
import sys, os, json, time, numpy as np, scipy.sparse as sp
assert os.environ.get('RBCYCLE') == 'tpt'
import ml_twin as MT, ml_twin_run as R
from ml_scaling_run import CASES
CASES = CASES + [('F3 convdiff', 'recirc eps1e-04', 'SA'), ('F3 convdiff', 'recirc eps1e-04', 'PW')]
M = 128
_T0 = MT.TwinML


class TwinML22(_T0):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        for lv in self.L: lv['pre'], lv['post'] = [('q', 'f')] * 2, [('a', 'b')] * 2


def matched22(A, meth):
    ml = MT.ml_full(A, meth, 50); n0 = ml.levels[0].A.nnz; W = 0.0
    for lev in ml.levels[:-1]:
        A_ = sp.csr_matrix(lev.A); ap = MT.line_solver(A_); W += A_.nnz + lev.P.nnz + lev.R.nnz + 4 * MT.sweep_cost(A_, ap)
        def f(_, x, b, A_=A_, ap=ap):
            for _k in range(2): x += ap(b - A_ @ x, 'f')
        def g(_, x, b, A_=A_, ap=ap):
            for _k in range(2): x += ap(b - A_ @ x, 'b')
        lev.presmoother = f; lev.postsmoother = g
    return ml, (W + ml.levels[-1].A.nnz) / n0


if __name__ == '__main__':
    out, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for fam, name, meth in CASES[part::nparts]:
        g, kw = R.G[fam][name]; A = sp.csr_matrix(g(M, **kw)); o = dict(fam=fam, prob=name, method=meth, m=M)
        try:
            MT.TwinML = TwinML22; t = time.time(); T, info = MT.twin_auto(A, meth); st = T.stats()
            o['ours22'] = dict(W=st['W'], oc=st['oc'], tol=info['tol'], setup=time.time() - t)
            o['ours22']['rho'], o['ours22']['its'] = MT.measure(T.cycle, A, it=80)
        except Exception as ex: o['ours22'] = dict(err=repr(ex)[:200])
        finally: MT.TwinML = _T0
        try:
            ml, W = matched22(A, meth); o['M22'] = dict(W=W); o['M22']['rho'], o['M22']['its'] = MT.measure(MT.pyamg_cycle(ml), A, it=80)
        except Exception as ex: o['M22'] = dict(err=repr(ex)[:200])
        open(out, 'a').write(json.dumps(o) + '\n'); print(name, meth, {k: o[k] for k in ('ours22', 'M22')}, flush=True)
