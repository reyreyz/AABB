"""Two-grid comparison E vs E' (exact coarse solve), all problem families.

E   : the literature method's own two-level hierarchy (pyamg, max_levels=2, coarse solver splu), its own smoothers.
E'  : same complement Q as E (C/F: injection on F; aggregation: roots 'r0' or ker T^T 'rall'), the limits of the flows
      P* = (I - Q A_Q^-1 Q^T A) P0,  R* = R0 (I - A Q A_Q^-1 Q^T),  A_Q = Q^T A Q   (Q^T A P* = 0, R* A Q = 0),
      smoother x <- x + Q N Q^T (b - A x), N = GS on A_Q (forward pre, backward post; per-aggregate blocks for aggregation).
rho : asymptotic two-grid convergence factor, power iteration on the error (b = 0).
usage: python twogrid.py out.jsonl m [families]
"""
import sys, json, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, pyamg, warnings
import emap_problems as PP, emap_q as EQ
warnings.filterwarnings('ignore')
csr = sp.csr_matrix


def rho_power(step, n, it=300, seed=1):
    """asymptotic factor of x <- step(x): geometric mean of the last half of the norm ratios"""
    x = np.random.default_rng(seed).standard_normal(n); x /= np.linalg.norm(x); r = []
    for _ in range(it):
        x = step(x); nx = np.linalg.norm(x)
        if not np.isfinite(nx) or nx > 1e30: return 9.9
        if nx < 1e-280: return 0.0
        r.append(nx); x /= nx
    return float(np.exp(np.mean(np.log(np.maximum(r[it // 2:], 1e-300)))))


# ------------------------------------------------------------------ E (literature two-grid)
def ml_E(A, meth):
    kw = dict(max_levels=2, max_coarse=1, keep=True, coarse_solver='splu')
    if meth == 'RS':  return pyamg.ruge_stuben_solver(A, **kw)
    if meth == 'RSd': return pyamg.ruge_stuben_solver(A, interpolation='direct', **kw)
    if meth == 'AIR': return pyamg.air_solver(A, **kw)
    if meth == 'SA':  return pyamg.smoothed_aggregation_solver(A, **kw)
    if meth == 'UA':  return pyamg.smoothed_aggregation_solver(A, smooth=None, **kw)
    if meth == 'PW':  return pyamg.aggregation.pairwise_solver(A, max_levels=2, max_coarse=1, coarse_solver='splu')
    raise ValueError(meth)


def rho_E(A, ml):
    z = np.zeros(A.shape[0])
    return rho_power(lambda x: ml.solve(z, x0=x, tol=1e-300, maxiter=1, cycle='V', accel=None), A.shape[0])


# ------------------------------------------------------------------ E' (twin with limit transfers)
def complement(A, meth, ml, kind):
    """(Q, P0, R0, column groups) for E's complement"""
    n = A.shape[0]
    if meth in ('RS', 'RSd', 'AIR'):
        C = np.flatnonzero(ml.levels[0].splitting); F = np.setdiff1d(np.arange(n), C)
        Q = csr((np.ones(len(F)), (F, np.arange(len(F)))), shape=(n, len(F)))
        P0 = csr((np.ones(len(C)), (C, np.arange(len(C)))), shape=(n, len(C)))
        return Q, P0, csr(P0.T), np.arange(len(F))              # singleton groups: pointwise F-GS; Phi = R0 = injection
    Agg = csr(ml.levels[0].AggOp) if meth != 'PW' else None
    if meth == 'PW':
        Agg = csr(ml.levels[0].P); Agg.data[:] = 1
    b = np.ones(n); T, Q, _, qa = EQ.build_TQ_core(A, Agg, b, 0 if kind == 'r0' else 'all')
    return Q, T, csr(T.T), qa


SWEEPS = {'AIR': ((), ('f', 'b'))}                             # (pre, post) sweeps on A_Q, matched to E's smoothing
DEFAULT_SWEEPS = (('f', 'b'), ('f', 'b'))                      # RS, RSd, SA, UA, PW: symmetric GS pre and post


def phi_of(Q, P0):
    """local Phi with Phi Q = 0, Phi P0 = I: rows are the coarse-variable functionals of the complement
       (C/F: injection; roots: scaled root injection; aggregate/core means: weighted sums).  Built from the points
       NOT covered by unit columns of Q (the cores), weighted by P0."""
    n = Q.shape[0]; unit = np.zeros(n, bool); Qc = Q.tocsc()
    one = np.diff(Qc.indptr) == 1; unit[Qc.indices[Qc.indptr[:-1][one]]] = True       # rows hit by unit columns
    core = np.flatnonzero(~unit); Zc = sp.coo_matrix(csr(P0)[core].T)                   # Z = P0|_cores^T
    Zfull = csr((Zc.data, (Zc.row, core[Zc.col])), shape=(P0.shape[1], n))
    D = (Zfull @ P0).diagonal(); Phi = csr(sp.diags(1 / D) @ Zfull)
    assert abs(Phi @ Q).max() < 1e-10 and abs(Phi @ P0 - sp.identity(P0.shape[1])).max() < 1e-10
    return Phi


def twin_TG(A, Q, P0, R0, qa, sweeps=DEFAULT_SWEEPS, smoother='Q', ml=None):
    """smoother 'Q': GS on A_Q in Q coordinates;  'proj': M' = (I - P* Phi) M_GS (full GS sweep on A, coarse part removed)"""
    A = csr(A); AQ = csr(Q.T @ A @ Q); luQ = spla.splu(sp.csc_matrix(AQ))
    QtAP0 = (Q.T @ (A @ P0)).toarray(); P = P0.toarray() - Q @ luQ.solve(QtAP0)             # P*
    R0AQ = (R0 @ (A @ Q)).toarray(); R = R0.toarray() - (luQ.solve(R0AQ.T, trans='T')).T @ Q.T   # R* = R0 - R0 A Q A_Q^-1 Q^T
    Ac = R @ (A @ P); luc = np.linalg.inv(Ac) if Ac.shape[0] < 3000 else None
    DB, LB, UB = EQ.block_parts(AQ, qa)
    ll, lu_ = spla.splu(sp.csc_matrix(LB), permc_spec='NATURAL'), spla.splu(sp.csc_matrix(UB), permc_spec='NATURAL')
    acs = None if luc is not None else spla.splu(sp.csc_matrix(Ac))
    if smoother == 'projE':                                    # E's own pyamg smoother M_E, then (I - P* Phi): the paper's twin
        Phi = phi_of(Q, P0); lev = ml.levels[0]
        def smooth(e, which):
            fn = getattr(lev, which, None)
            if fn is None: return e
            y = np.zeros_like(e); fn(A, y, -(A @ e))           # y = M_E r, r = b - A e with b = 0
            return e + (y - P @ (Phi @ y))
        def step(e):
            e = smooth(e, 'presmoother'); rc = R @ (A @ e); e = e - P @ (luc @ rc if luc is not None else acs.solve(rc))
            return smooth(e, 'postsmoother')
        nnzP = int((np.abs(P) > 1e-3 * np.abs(P).max(axis=0, keepdims=True)).sum())
        return rho_power(step, A.shape[0]), nnzP / P.shape[1]
    if smoother == 'Q':
        sw = lambda e, d: e - Q @ (ll if d == 'f' else lu_).solve(Q.T @ (A @ e))   # one (block) GS sweep on A_Q, b = 0
    else:
        Phi = phi_of(Q, P0); Lo, Up = sp.tril(A, format='csr'), sp.triu(A, format='csr')
        def sw(e, d):                                          # e <- e - (I - P* Phi) M_GS A e
            y = spla.spsolve_triangular(Lo if d == 'f' else Up, A @ e, lower=(d == 'f'))
            return e - (y - P @ (Phi @ y))
    def step(e):                                               # error propagation, b = 0
        for d in sweeps[0]: e = sw(e, d)
        rc = R @ (A @ e); e = e - P @ (luc @ rc if luc is not None else acs.solve(rc))
        for d in sweeps[1]: e = sw(e, d)
        return e
    nnzP = int((np.abs(P) > 1e-3 * np.abs(P).max(axis=0, keepdims=True)).sum())
    return rho_power(step, A.shape[0]), nnzP / P.shape[1]


METHODS = ['RS', 'RSd', 'AIR', 'SA', 'UA', 'PW']

if __name__ == '__main__':
    out, m = sys.argv[1], int(sys.argv[2]); fams = sys.argv[3].split('|') if len(sys.argv) > 3 else None
    import os
    done = {(d['fam'], d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
    for fam, P in PP.FAMILIES.items():
        if fams and fam not in fams: continue
        if not fams and (fam.startswith('F8') or fam.startswith('F9')): continue
        for name, g, kw in P:
            A = csr(g(m, **kw))
            for meth in METHODS:
                if (fam, name, meth) in done: continue
                t0 = time.time(); o = dict(fam=fam, prob=name, m=m, n=A.shape[0], method=meth)
                try:
                    ml = ml_E(A, meth); o['rhoE'] = rho_E(A, ml); o['ncE'] = ml.levels[1].A.shape[0] / A.shape[0]
                    for kind in (['cf'] if meth in ('RS', 'RSd', 'AIR') else ['r0', 'rall']):
                        Q, P0, R0, qa = complement(A, meth, ml, kind)
                        for smo in ('Q', 'proj', 'projE'):
                            o['rho_%s_%s' % (kind, smo)], o['Pw_' + kind] = twin_TG(A, Q, P0, R0, qa, SWEEPS.get(meth, DEFAULT_SWEEPS), smo, ml)
                except Exception as ex: o['err'] = repr(ex)[:100]
                o['t'] = time.time() - t0; open(out, 'a').write(json.dumps(o) + '\n')
                print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items()}), flush=True)
