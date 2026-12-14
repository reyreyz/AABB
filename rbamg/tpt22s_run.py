"""12-pair multilevel sample (n = 128^2), theory-consistent pre-smoothing with alternating post-smoothing:
  ours  : T_b T_f C T'_f^2  (two forward complement sweeps before; after: forward then backward line-block GS on A)
  M22s  : matched pyamg with the same sweep pattern on A: T_b T_f C T_f^2
AIR pairs are not run here: AIR keeps C T'_f against pyamg's default AIR (results_tpt_*.jsonl, last night's run).
usage: RBCYCLE=tpt RBFMODE=path python tpt22s_run.py out.jsonl part nparts"""
import sys, os, json, time, scipy.sparse as sp
assert os.environ.get('RBCYCLE') == 'tpt'
import ml_twin as MT, ml_twin_run as R
from tpt22_run import CASES
CASES = [c for c in CASES if c[2] != 'AIR']; M = 128; _T0 = MT.TwinML
class TwinML22s(_T0):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        for lv in self.L: lv['pre'], lv['post'] = [('q', 'f')] * 2, [('a', 'f'), ('a', 'b')]
def matched22s(A, meth):
    ml = MT.ml_full(A, meth, 50); n0 = ml.levels[0].A.nnz; W = 0.0
    for lev in ml.levels[:-1]:
        A_ = sp.csr_matrix(lev.A); ap = MT.line_solver(A_); W += A_.nnz + lev.P.nnz + lev.R.nnz + 4 * MT.sweep_cost(A_, ap)
        def f(_, x, b, A_=A_, ap=ap):
            for _k in range(2): x += ap(b - A_ @ x, 'f')
        def g(_, x, b, A_=A_, ap=ap):
            for d in ('f', 'b'): x += ap(b - A_ @ x, d)
        lev.presmoother = f; lev.postsmoother = g
    return ml, (W + ml.levels[-1].A.nnz) / n0
if __name__ == '__main__':
    out, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for fam, name, meth in CASES[part::nparts]:
        g, kw = R.G[fam][name]; A = sp.csr_matrix(g(M, **kw)); o = dict(fam=fam, prob=name, method=meth, m=M)
        try:
            MT.TwinML = TwinML22s; t = time.time(); T, info = MT.twin_auto(A, meth); st = T.stats()
            o['ours'] = dict(W=st['W'], oc=st['oc'], tol=info['tol'], setup=time.time() - t)
            o['ours']['rho'], o['ours']['its'] = MT.measure(T.cycle, A, it=80)
        except Exception as ex: o['ours'] = dict(err=repr(ex)[:200])
        finally: MT.TwinML = _T0
        try:
            ml, W = matched22s(A, meth); o['M22s'] = dict(W=W); o['M22s']['rho'], o['M22s']['its'] = MT.measure(MT.pyamg_cycle(ml), A, it=80)
        except Exception as ex: o['M22s'] = dict(err=repr(ex)[:200])
        open(out, 'a').write(json.dumps(o) + '\n'); print(name, meth, {k: o[k] for k in ('ours', 'M22s')}, flush=True)
