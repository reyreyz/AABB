"""Why extra expansion terms stop paying: flowed method, the ten scaling pairs at n = 32^2.

Two levels (untruncated, as twogrid_terms.py).  Basis [Ptilde Q], Ptilde = P0 + Q What, What = -A_Q^{-1} Q^T A P0; complement sweep
T = I - Q M Q^T A (M forward line-block GS on A_Q), K = I - M A_Q, T Ptilde = Ptilde, T Q = Q K.  s flow steps: P_s = Ptilde - Q K^s What;
R = R0 (fixed) or flowed with the same powers.  With Pi_s = P_s (R A P_s)^{-1} R A and k complement sweeps,
    E(s, k) = (I - Pi_s) T^k = D + S,   D = (I - Pi_s) Q K^s What Pbar  (omitted terms),   S = (I - Pi_s) Q K^k Qbar  (CR power).
Ladders: whole blocks s = k = 2a (a = 1..4), and fixed k = 2 with s = 0..8.
V-cycle (ml_terms_run variants rule / both2 / both3 = blocks a = 1, 2, 3, automatic filter), same sweeps throughout:
  E_V = E_exact + truncation part + coarse-filter part + coarse-level part, with E_exact the two-level cycle with untruncated flow and
  unfiltered A_c, then truncated flow, then the filtered A_c (= E_TG, exact coarse solve), then the full V-cycle; E_c = the level-1 cycle.
usage: python why_terms_flowed.py out.jsonl part nparts
"""
import sys, os, json, functools, warnings
import numpy as np, scipy.sparse as sp
warnings.filterwarnings('ignore')
import twogrid as TG, ml_twin as MT, ml_twin_run as RR
from twogrid_terms_lib import Mdense
from ml_scaling_run import CASES
import ml_terms_run as MTR

M = 32
nrm = lambda X: float(np.linalg.norm(X, 2)) if np.all(np.isfinite(X)) else float('inf')
rho = lambda X: float(np.max(np.abs(np.linalg.eigvals(X)))) if np.all(np.isfinite(X)) else float('inf')


def twolevel(A, meth):
    ml = TG.ml_E(A, meth)
    Q, P0, R0, _ = TG.complement(A, meth, ml, 'cf' if meth in ('RS', 'RSd', 'AIR') else 'r0')
    if meth in ('RS', 'RSd', 'AIR'): P0, R0 = sp.csr_matrix(ml.levels[0].P), sp.csr_matrix(ml.levels[0].R)
    Ad, Q, P0, R0 = A.toarray(), Q.toarray(), P0.toarray(), R0.toarray(); n, nf = Q.shape
    AQ = Q.T @ Ad @ Q; Mf = Mdense(AQ); K = np.eye(nf) - Mf @ AQ
    Ms = Mdense(AQ.T); Ks = np.eye(nf) - Ms @ AQ.T
    sym = bool(np.abs(Ad - Ad.T).max() <= 1e-12 * np.abs(Ad).max())
    What = -np.linalg.solve(AQ, Q.T @ Ad @ P0); Pt = P0 + Q @ What
    B = np.linalg.inv(np.hstack([Pt, Q])); nc = P0.shape[1]; Pbar, Qbar = B[:nc], B[nc:]
    Gs = -Ms @ (Q.T @ Ad.T @ R0.T)
    T = np.eye(n) - Q @ Mf @ Q.T @ Ad
    Kp, YR = {0: np.eye(nf)}, {0: np.zeros_like(Gs)}; Z = Gs.copy()
    for p in range(1, 9): Kp[p] = K @ Kp[p - 1]; YR[p] = YR[p - 1] + Z; Z = Ks @ Z
    rows = []
    def one(s, k, Rk, lad):
        Ps = Pt - Q @ Kp[s] @ What
        R = R0 if Rk == 'fix' else (Ps.T if sym and meth != 'AIR' else (R0.T + Q @ YR[s]).T)
        IPi = np.eye(n) - Ps @ np.linalg.solve(R @ Ad @ Ps, R @ Ad); IPiQ = IPi @ Q
        E = IPi @ np.linalg.matrix_power(T, k); D = IPiQ @ Kp[s] @ What @ Pbar; S = IPiQ @ Kp[k] @ Qbar
        rows.append(dict(ladder=lad, s=s, k=k, R=Rk, E=nrm(E), D=nrm(D), S=nrm(S), split_err=nrm(E - D - S), rhoE=rho(E),
                         omitted=nrm(Kp[s] @ What), CRpow=nrm(Kp[k]), IPiQ=nrm(IPiQ), RAQ=nrm(R @ Ad @ Q), rhoKk=rho(K) ** k))
    for Rk in ('fix', 'flow'):
        for a in (1, 2, 3, 4): one(2 * a, 2 * a, Rk, 'blocks')
        for s in (0, 1, 2, 3, 4, 6, 8): one(s, 2, Rk, 'k2')
    return dict(rhoK=rho(K), n=n, nc=nc), rows


def emap(cyc, n, l=0):
    I = np.eye(n); z = np.zeros(n); return np.column_stack([cyc(I[:, j], z, l) for j in range(n)])


def nodrop(f):
    @functools.wraps(f)
    def g(A_, Q_, X0, M_, Bm, k, drop, *a, **kw): return f(A_, Q_, X0, M_, Bm, k, 0.0, *a, **kw)
    return g


def vcycle(A, meth):
    """E_V = E_exact + (E_trunc - E_exact) + (E_TG - E_trunc) + (E_V - E_TG):
    exact two-level (untruncated flow, unfiltered A_c), truncation part, coarse-filter part, coarse-level part."""
    rows = []; n = A.shape[0]
    for vname, mult, q in [('rule', 1, 1), ('both2', 2, 2), ('both3', 3, 3)]:
        MT.twin_level = functools.partial(MTR.twin_level_s, mult=mult); MT.TwinML = MTR.make_class(q)
        try:
            T, info = MT.twin_auto(A, meth, max_coarse=50); lv0 = T.L[0]
            two = lambda lv, f: MT.TwinML(A, meth, max_coarse=50, max_levels=2, local=True, afilt=f, fmode='path', lv0=lv)
            EV = emap(T.cycle, n); ETG = emap(two(lv0, info['tol']).cycle, n); ETR = emap(two(lv0, 0.0).cycle, n)
            fs = MT.flow_sparse; MT.flow_sparse = nodrop(fs)
            try: lvx = MT.twin_level(A, meth, np.ones(n), False)
            finally: MT.flow_sparse = fs
            EX = emap(two(lvx, 0.0).cycle, n)
            r = dict(variant=vname, a=mult, tol=info['tol'], levels=len(T.L) + 1, EV=nrm(EV), ETG=nrm(ETG), Eexact=nrm(EX),
                     trunc=nrm(ETR - EX), filt=nrm(ETG - ETR), coarse=nrm(EV - ETG),
                     rhoEV=rho(EV), rhoETG=rho(ETG), rhoEtrunc=rho(ETR), rhoEexact=rho(EX))
            if len(T.L) > 1:
                n1 = T.L[1]['A'].shape[0]; Ec = emap(T.cycle, n1, 1); r.update(Ec=nrm(Ec), rhoEc=rho(Ec))
            rows.append(r)
        except Exception as ex: rows.append(dict(variant=vname, err=repr(ex)[:120]))
        finally: MT.twin_level, MT.TwinML = MTR._twin_level0, MTR._TwinML0
    return rows


if __name__ == '__main__':
    out, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for fam, name, meth in CASES[part::nparts]:
        g, kw = RR.G[fam][name]; A = sp.csr_matrix(g(M, **kw))
        o = dict(fam=fam, prob=name, method=meth, m=M)
        try: info, rows = twolevel(A, meth); o.update(info); o['two'] = rows
        except Exception as ex: o['two_err'] = repr(ex)[:160]
        o['ml'] = vcycle(A, meth)
        open(out, 'a').write(json.dumps(o) + '\n'); print(name, meth, 'done', flush=True)
