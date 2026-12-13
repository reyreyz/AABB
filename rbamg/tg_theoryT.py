"""Two-grid test of the theory's cycle: the baseline's own smoother T (pyamg's) plus compatible-relaxation sweeps on Q,
with the flowed transfers P, R.  No line blocks anywhere.

E = S_post C S_pre,  C = I - P (R A P)^{-1} R A  (flowed P, R of the rule; exact coarse solve, no filter).
Variants (same P, R):
  TQ     S_pre = (Q-sweep) T_pre,  S_post = T_post (Q-sweep)  -- the baseline's T, plus pointwise GS on A_Q = Q^T A Q
         symmetric: T_pre, then forward GS on A_Q | backward GS on A_Q, then T_post
         nonsymmetric: T_pre, then backward on A_Q | forward on A_Q, then T_post      (the mirror used by the method)
         AIR: no pre; post = two forward GS sweeps on A_Q, then T_post (fc_jacobi)
  point  the method's own sweep structure, pointwise GS instead of line-block GS (on A and on A_Q)
T = pyamg's smoother for the method: symmetric GS before and after (RS, RSd, SA, UA, PW); AIR: none before, fc_jacobi after.
A Q-sweep:  e <- e + Q L^{-1} Q^T (b - A e),  L = lower (f) / upper (b) triangle of A_Q.
usage: python tg_theoryT.py out.jsonl part nparts   (2D m = 32: aniso, jump, convdiff, transport, heatflux)
"""
import sys, os, json, time, warnings
import numpy as np, scipy.sparse as sp, scipy.linalg as sla
warnings.filterwarnings('ignore')
import twogrid as TG, ml_twin as MT, emap_problems as PP, ablation_tg as AB

csr = sp.csr_matrix
FAMS = ('F1 aniso', 'F2 jump', 'F3 convdiff', 'F4 transport', 'F5 heatflux')


def run(A, meth):
    st = AB.setup(A, meth); P, R = AB.flow_pair(A, meth, st, st['s'], st['dp'], 0.01, st['cv'])
    P, R = csr(P), csr(R); Ac = (R @ A @ P).toarray(); lu = sla.lu_factor(Ac)           # A_c = R A P
    Q, AQ, sym = st['Q'], st['AQ'], st['sym']
    sq = MT.line_solver(AQ, theta=2.0); sa = MT.line_solver(A, theta=2.0)                       # theta > 1: no strong pairs, singleton blocks = pointwise GS
    lev = TG.ml_E(A, meth).levels[0]; Tpre, Tpost = lev.presmoother, lev.postsmoother  # the baseline's T
    n = A.shape[0]; z = np.zeros(n); nA = A.nnz
    def op(kind, d, x):                                       # one smoothing operation on the error x (b = 0)
        if kind == 'T': (Tpre if d == 'pre' else Tpost)(A, x, z); return x
        r = -(A @ x)                                          # r = b - A x
        if kind == 'q': return x + Q @ sq(Q.T @ r, d)         # GS on A_Q, prolonged by Q
        if kind == 'a': return x + sa(r, d)                   # GS on A
        if kind == 'c':                                       # C-rows sweep (AIR, the method's structure)
            y = np.zeros_like(x); y[C] = sc(r[C], d); return x + y
    if meth == 'AIR':
        C = st['C']; sc = MT.line_solver(A[C][:, C], theta=2.0)
        rows = np.diff(A.indptr); Cm = lev.splitting.astype(bool)
        wT = {'pre': 0.0, 'post': (2 * rows[~Cm].sum() + rows[Cm].sum()) / nA}
        V = {'TQ': ([], [('q', 'f'), ('q', 'f'), ('T', 'post')]),
             'point': ([], [('q', 'f'), ('q', 'f'), ('c', 'f')])}
    else:
        wT = {'pre': 2.0, 'post': 2.0}
        V = {'TQ': ([('T', 'pre'), ('q', 'f' if sym else 'b')], [('q', 'b' if sym else 'f'), ('T', 'post')]),
             'point': ([('a', 'f'), ('q', 'f' if sym else 'b')], [('q', 'b' if sym else 'f'), ('a', 'b')])}
    cost = {'q': MT.sweep_cost(A, sq, Q) / nA, 'a': MT.sweep_cost(A, sa) / nA}
    if meth == 'AIR': cost['c'] = MT.sweep_cost(A, sc, rows=C) / nA
    base = 1 + (P.nnz + R.nnz + np.count_nonzero(Ac)) / nA     # residual + P + R + coarse solve
    o = {}
    for v, (pre, post) in V.items():
        def cyc(e):
            x = e.copy()
            for k, d in pre: x = op(k, d, x)
            x = x - P @ sla.lu_solve(lu, R @ (A @ x))
            for k, d in post: x = op(k, d, x)
            return x
        o['th_' + v] = AB.rho(np.column_stack([cyc(np.eye(n)[:, j]) for j in range(n)]))
        o['Wth_' + v] = base + sum(wT[d] if k == 'T' else cost[k] for k, d in pre + post)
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
        print(l, me, {k: round(v, 4) for k, v in o.items() if k.startswith(('th_', 'Wth_'))}, o.get('err', ''), flush=True)
