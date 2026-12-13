"""Two-grid test: the flowed transfers P, R with pyamg's own smoothing (the shipped pre/post structure).

E = S_post C S_pre,  C = I - P (R A P)^{-1} R A,  P, R the flowed transfers of the rule (exact coarse solve, no filter);
S_pre, S_post the smoothers pyamg attaches to the same method: symmetric Gauss--Seidel before and after (RS, RSd, SA, UA, PW),
AIR: none before, fc_jacobi (2 F-sweeps + 1 C-sweep, omega = 1) after.
Variants: py_full (S_post C S_pre), py_nopost (C S_pre).  rho of the dense error map; W counted as in tg_nopost.baseline.
usage: python tg_pysmooth.py out.jsonl part nparts     (2D m = 32: aniso, jump, convdiff, transport, heatflux)
"""
import sys, os, json, time, warnings
import numpy as np, scipy.sparse as sp, scipy.linalg as sla
warnings.filterwarnings('ignore')
import twogrid as TG, emap_problems as PP, ablation_tg as AB

csr = sp.csr_matrix
FAMS = ('F1 aniso', 'F2 jump', 'F3 convdiff', 'F4 transport', 'F5 heatflux')


def run(A, meth):
    st = AB.setup(A, meth); P, R = AB.flow_pair(A, meth, st, st['s'], st['dp'], 0.01, st['cv'])  # flowed P, R (the rule)
    P, R = csr(P), csr(R); Ac = (R @ A @ P).toarray(); lu = sla.lu_factor(Ac)                       # A_c = R A P, exact solve
    lev = TG.ml_E(A, meth).levels[0]; pre, post = lev.presmoother, lev.postsmoother                    # pyamg's smoothers
    n = A.shape[0]; z = np.zeros(n); o = {}
    def cyc(e, with_post):
        x = e.copy(); pre(A, x, z)                                # S_pre (in place, b = 0)
        x -= P @ sla.lu_solve(lu, R @ (A @ x))                    # C = I - P A_c^{-1} R A
        if with_post: post(A, x, z)                               # S_post
        return x
    rows = np.diff(A.indptr)
    if meth == 'AIR':
        C = lev.splitting.astype(bool); sm = {'pre': 0.0, 'post': (2 * rows[~C].sum() + rows[C].sum()) / A.nnz}
    else: sm = {'pre': 2.0, 'post': 2.0}                          # symmetric GS = 2 sweeps
    base = 1 + (P.nnz + R.nnz + np.count_nonzero(Ac)) / A.nnz     # residual + P + R + coarse solve
    for v, wp in (('full', True), ('nopost', False)):
        E = np.column_stack([cyc(np.eye(n)[:, j], wp) for j in range(n)])
        o['py_' + v] = AB.rho(E); o['Wpy_' + v] = base + sm['pre'] + (sm['post'] if wp else 0)
    return o


if __name__ == '__main__':
    out, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    jobs = [(f, l, g, kw, me) for f in FAMS for l, g, kw in PP.FAMILIES[f] for me in TG.METHODS]
    done = {(d['fam'], d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
    for f, l, g, kw, me in jobs[part::nparts]:
        if (f, l, me) in done: continue
        t0 = time.time(); o = dict(fam=f, prob=l, method=me, m=32)
        try: A = csr(g(32, **kw)); o.update(run(A, me))
        except Exception as ex: o['err'] = repr(ex)[:200]
        o['t'] = time.time() - t0
        with open(out, 'a') as fh: fh.write(json.dumps(o) + '\n')
        print(l, me, o.get('py_full'), o.get('py_nopost'), o.get('err', ''), flush=True)
