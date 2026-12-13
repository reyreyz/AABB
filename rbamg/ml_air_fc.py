"""Fully matched AIR pair: ours = T' (one forward line-block CR sweep on A_Q) before, the flowed coarse correction, then pyamg's
own T after (fc_jacobi: F, F, C Jacobi sweeps, omega = 1); pyamg = its default AIR (no pre, fc_jacobi after).  V-cycle.
usage: python ml_air_fc.py out.jsonl m part nparts"""
import sys, json, time
import scipy.sparse as sp, ml_twin as MT, ml_twin_run as R
from ml_theoryT import CASES, Strict

if __name__ == '__main__':
    out, m, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    for fam, name, meth in [c for c in CASES if c[2] == 'AIR'][part::nparts]:
        g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw)); o = dict(fam=fam, prob=name, method=meth, m=m); t0 = time.time()
        try:
            T = MT.TwinML(A, meth, max_coarse=50, local=True, afilt=0.005, fmode='galerkin'); S = Strict(T)
            for lv, lv0 in zip(S.L, T.L):
                lv['sq'] = lv0['sq']                                   # T': line-block CR sweep (as in qCa)
                lv['pre'] = [('q', 'f')]; lv['post'] = [('J', 'F'), ('J', 'F'), ('J', 'C')]   # T = fc_jacobi
            o['qCfc'] = dict(W=S.work()); o['qCfc']['rho'], o['qCfc']['its'] = MT.measure(S.cycle, A, it=80)
        except Exception as ex: o['err'] = repr(ex)[:200]
        o['t'] = time.time() - t0
        with open(out, 'a') as fh: fh.write(json.dumps(o) + '\n')
        print(json.dumps(o), flush=True)
