"""Matched baseline for 'T', C, T': pyamg's hierarchy (its P, R, A_c) with ONE forward line-block GS sweep on A before and ONE
after the coarse correction, for every method (AIR included).  W: residual + P + R + 2 in-place sweeps per level + coarsest.
usage: python ml_base1.py out.jsonl m part nparts"""
import sys, os, json, time
import numpy as np, scipy.sparse as sp, ml_twin as MT, ml_twin_run as R
from ml_theoryT import CASES

def set_T1(ml):
    W = 0.0; n0 = ml.levels[0].A.nnz
    for lev in ml.levels[:-1]:
        A_ = sp.csr_matrix(lev.A); ap = MT.line_solver(A_)
        def f(_, x, b, A_=A_, ap=ap): x += ap(b - A_ @ x, 'f')
        lev.presmoother = f; lev.postsmoother = f
        W += A_.nnz + lev.P.nnz + lev.R.nnz + 2 * MT.sweep_cost(A_, ap)
    return (W + ml.levels[-1].A.nnz) / n0

if __name__ == '__main__':
    out, m, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    for fam, name, meth in CASES[part::nparts]:
        g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw)); o = dict(fam=fam, prob=name, method=meth, m=m); t0 = time.time()
        try:
            ml = MT.ml_full(A, meth, 50); o['pyT1'] = dict(W=set_T1(ml))
            o['pyT1']['rho'], o['pyT1']['its'] = MT.measure(MT.pyamg_cycle(ml), A, it=80)
        except Exception as ex: o['err'] = repr(ex)[:200]
        o['t'] = time.time() - t0
        with open(out, 'a') as fh: fh.write(json.dumps(o) + '\n')
        print(json.dumps(o), flush=True)
