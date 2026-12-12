"""Ablation of the flowed method at two levels, on all 240 problem--method pairs (2D m = 32, 3D m = 10).

Every variant uses the two-level cycle of the method as used (ml_twin.TwinML with max_levels = 2, exact Galerkin coarse solve,
no coarse filter) and changes one ingredient; the factor is the spectral radius of the dense error map of one cycle.

  rule        the method: s flow steps (RS/RSd 2, aggregation 4, AIR 1), drop after every step + row rescale,
              R = P^T (symmetric) or the same flow on A^T (drop 0.01; AIR: per-row budget), sweeps a/q as in the rule
  R0          rule P, restriction not flowed: R = R0 (C/F: the baseline R; aggregation: P0^T)
  notrunc     rule, but no drop (untruncated s-step flow, P and R)
  norescale   rule, drop without the row rescale
  once_d      tau = 1 with the memory terms m < d in P' at once, d = 1, 2, 4, 8, inf (inf: ideal P), then ONE drop + rescale
              (same tolerances as the rule); R built the same way (symmetric: P'^T)
  ideal       untruncated ideal transfers (P-tilde, R-hat or P-tilde^T)
  ideal_R0    untruncated ideal P with R = R0
  q_only      rule transfers, complement sweeps only (no sweeps on A);  a_only: sweeps on A only (no complement sweeps)
Also recorded: nnz per column of P and nnz(A_c)/nnz(A) for each transfer variant, and the baseline as shipped (pyamg, two levels).
usage: python ablation_tg.py out.jsonl m dim part nparts
"""
import sys, os, json, time, copy, warnings
import numpy as np, scipy.sparse as sp
warnings.filterwarnings('ignore')
import twogrid as TG, ml_twin as MT, emap_problems as PP

csr = sp.csr_matrix
DS = (1, 2, 4, 8, 'inf')


def rho(X):
    return float(np.max(np.abs(np.linalg.eigvals(X)))) if np.all(np.isfinite(X)) else float('inf')


def emap(cyc, n):
    I = np.eye(n); z = np.zeros(n); return np.column_stack([cyc(I[:, j], z) for j in range(n)])


def dense_sym_lbgs(M):
    ap = MT.line_solver(M); M = csr(M); I = np.eye(M.shape[0])
    def N(r):
        z = ap(r, 'f'); return z + ap(r - M @ z, 'b')
    return np.column_stack([N(I[:, j]) for j in range(M.shape[0])])


def truncate(X, drop, keep, cvec=None, budget=None):
    """one drop (column-relative, keep rows untouched, optional per-column budget) + optional row rescale, as in flow_sparse"""
    X = np.array(X, dtype=float); Xs = np.abs(X)
    small = (Xs < drop * Xs.max(axis=0, keepdims=True)) & ~keep[:, None]
    if budget is not None:
        for j in range(X.shape[1]):
            c = np.where(keep, -np.inf, Xs[:, j]); kk = max(int(budget[j]) - int((X[keep, j] != 0).sum()), 0)
            if kk > 0: small[np.argpartition(-c, min(kk, len(c) - 1))[:kk], j] = False
    if cvec is not None: s0 = X @ cvec
    X[small] = 0
    if cvec is not None:
        s1 = X @ cvec; ok = (~keep) & (np.abs(s1) > 1e-14); f = np.ones(len(s1)); f[ok] = s0[ok] / s1[ok]; X = X * f[:, None]
    return csr(X)


def setup(A, meth, B=None):
    """the pieces of twin_level, kept so that the variants can rebuild P and R (B: near-kernel vector, default ones)"""
    sym = MT.is_sym(A); B = np.ones(A.shape[0]) if B is None else np.asarray(B, dtype=float)
    ml = TG.ml_E(A, meth) if meth not in ('SA', 'UA') else \
        MT.pyamg.smoothed_aggregation_solver(A, B=B.reshape(-1, 1), max_levels=2, max_coarse=1, keep=True, coarse_solver='splu',
                                             **({} if meth == 'SA' else dict(smooth=None)))
    Q, P0, R0, C = MT.complement_B(A, meth, ml, B)
    Phi = TG.phi_of(Q, P0); keep = np.zeros(A.shape[0], bool); keep[np.unique(Phi.indices)] = True
    AQ = csr(Q.T @ A @ Q)
    if meth in ('RS', 'RSd', 'AIR'):
        S0, T0 = csr(ml.levels[0].P), csr(ml.levels[0].R); cv = np.ones(S0.shape[1]); Bc = None
        s, dp = (1, 0.05) if meth == 'AIR' else (2, 0.02)
    else:
        S0, T0 = P0, R0; Bc = np.asarray(Phi @ B).ravel(); cv = Bc; s, dp = 4, 0.05
    bud = np.diff(T0.indptr) if meth == 'AIR' else None
    return dict(sym=sym, Q=Q, C=C, keep=keep, AQ=AQ, S0=S0, T0=T0, cv=cv, Bc=Bc, s=s, dp=dp, bud=bud)


def lv_of(st, P, R):
    return dict(P=csr(P), R=csr(R), Q=st['Q'], C=st['C'], sym=st['sym'], Bc=st['Bc'], AQ=st['AQ'])


def flow_pair(A, meth, st, steps, drop_p, drop_r, cvec):
    """rule-type transfers: `steps` flow steps, drop after each (drop 0: untruncated)"""
    Q, AQ, keep = st['Q'], st['AQ'], st['keep']
    P = MT.flow_sparse(A, Q, st['S0'], AQ, Q.T @ (A @ st['S0']), steps, drop_p, keep, cvec=cvec)
    if st['sym'] and meth != 'AIR': return P, csr(P.T)
    RT = MT.flow_sparse(A, Q, st['T0'].T, csr(AQ.T), Q.T @ (A.T @ st['T0'].T), steps, drop_r, keep,
                        budget=st['bud'] if drop_r > 0 else None)
    return P, csr(RT.T)


def run_pair(A, meth):
    A = csr(A); n = A.shape[0]; st = setup(A, meth); o = {}
    Ad = A.toarray(); Qd = st['Q'].toarray(); AQd = st['AQ'].toarray(); nf = Qd.shape[1]

    def factor(P, R, sweeps=None, tag=None):
        try: return _factor(P, R, sweeps, tag)
        except (RuntimeError, ValueError, np.linalg.LinAlgError): return float('inf')    # singular coarse operator

    def _factor(P, R, sweeps=None, tag=None):
        T = MT.TwinML(A, meth, max_levels=2, afilt=0.0, lv0=lv_of(st, P, R))
        lv = T.L[0]
        if sweeps == 'q_only':
            lv['pre'] = [op for op in lv['pre'] if op[0] != 'a']; lv['post'] = [op for op in lv['post'] if op[0] != 'a']
            if meth == 'AIR': lv['post'] = [('q', 'f'), ('q', 'f')]
        elif sweeps == 'a_only':
            lv['pre'] = [op for op in lv['pre'] if op[0] != 'q']; lv['post'] = [op for op in lv['post'] if op[0] != 'q']
            if meth == 'AIR': lv['post'] = [('a', 'f'), ('a', 'f')]
        r = rho(emap(T.cycle, n))
        if tag is not None:
            Pc = csr(P); Ac = csr(csr(R) @ A @ Pc)
            o['nnzP_' + tag] = Pc.nnz / Pc.shape[1]; o['oc_' + tag] = Ac.nnz / A.nnz
        return r

    # rule and its direct ablations
    P, R = flow_pair(A, meth, st, st['s'], st['dp'], 0.01, st['cv'])
    o['rule'] = factor(P, R, tag='rule')
    o['q_only'] = factor(P, R, 'q_only'); o['a_only'] = factor(P, R, 'a_only')
    o['R0'] = factor(P, st['T0'], tag='R0')
    Pn, Rn = flow_pair(A, meth, st, st['s'], st['dp'], 0.01, None); o['norescale'] = factor(Pn, Rn, tag='norescale')
    Pu, Ru = flow_pair(A, meth, st, st['s'], 0.0, 0.0, st['cv']); o['notrunc'] = factor(Pu, Ru, tag='notrunc')

    # tau = 1 with d memory terms at once, truncated once
    N = dense_sym_lbgs(st['AQ']); K = np.eye(nf) - N @ AQd; S0 = st['S0'].toarray(); T0 = st['T0'].toarray()
    G = N @ (Qd.T @ Ad @ S0)
    nsym = not (st['sym'] and meth != 'AIR')
    if nsym:
        Nt = dense_sym_lbgs(csr(st['AQ'].T)); Kt = np.eye(nf) - Nt @ AQd.T; Gt = Nt @ (Qd.T @ Ad.T @ T0.T)
    Ptil = S0 - Qd @ np.linalg.solve(AQd, Qd.T @ Ad @ S0)
    Rtil = (T0.T - Qd @ np.linalg.solve(AQd.T, Qd.T @ Ad.T @ T0.T)).T if nsym else Ptil.T
    Y = np.zeros_like(G); Z = G.copy(); YR = np.zeros_like(Gt) if nsym else None; ZR = Gt.copy() if nsym else None; d0 = 0
    for d in DS:
        if d == 'inf': Pd, Rd = Ptil, Rtil
        else:
            while d0 < d:
                Y += Z; Z = K @ Z
                if nsym: YR += ZR; ZR = Kt @ ZR
                d0 += 1
            Pd = S0 - Qd @ Y; Rd = (T0.T - Qd @ YR).T if nsym else Pd.T
        Pt_ = truncate(Pd, st['dp'], st['keep'], st['cv'])
        Rt_ = csr(Pt_.T) if not nsym else csr(truncate(Rd.T, 0.01, st['keep'], None, st['bud']).T)
        o['once_%s' % d] = factor(Pt_, Rt_, tag='once_%s' % d)
    o['ideal'] = factor(Ptil, Rtil, tag='ideal')
    o['ideal_R0'] = factor(Ptil, st['T0'])
    o['rhoK_sym'] = rho(K)
    return o


if __name__ == '__main__':
    out, m, dim, part, nparts = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    fams = [f for f in PP.FAMILIES if (f.startswith('F8') or f.startswith('F9')) == (dim == '3d')]
    jobs = [(f, l, g, kw, meth) for f in fams for l, g, kw in PP.FAMILIES[f] for meth in TG.METHODS]
    done = {(d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
    for fam, lab, g, kw, meth in jobs[part::nparts]:
        if (lab, meth) in done: continue
        t0 = time.time(); o = dict(fam=fam, prob=lab, method=meth, m=m, dim=dim)
        try:
            A = csr(g(m, **kw)); o['n'] = A.shape[0]
            o['shipped'] = TG.rho_E(A, TG.ml_E(A, meth))
            o.update(run_pair(A, meth))
        except Exception as ex: o['err'] = repr(ex)[:200]
        o['t'] = time.time() - t0
        with open(out, 'a') as fh: fh.write(json.dumps(o) + '\n')
        print(lab, meth, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()
                          if k in ('shipped', 'rule', 'R0', 'once_1', 'once_inf', 'err')}, '%.0fs' % o['t'], flush=True)
