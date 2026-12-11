"""Two-grid factor as terms of the complete expansion are added, for every problem--method pair.

Basis [P0 Q]: P0 = the method's start (C/F: baseline P; aggregation: tentative prolongation), Q = its complement.
Relaxation: the complement sweep T = I - Q M Q^T A, M = forward line-block Gauss-Seidel on A_Q = Q^T A Q (the F-block of the
baseline's relaxation ordered F first).  K = I - M A_Q, memory sums Y_p = -sum_{m<p} K^m M Q^T A P0, P'_p = P0 + Q Y_p.

Keeping the first a blocks of the complete expansion (k = 2 relaxation steps per block: memory powers m < 2a and closure terms of
power < 2a) gives E_a = (I - Pi(P'_{2a})) Q K^{2a} Qbar.  Since Qbar P0 = 0 and Qbar P'_p = Y_p, the non-zero spectrum of E_a is that of
    X_0 = K^k - Y_k (R A P0)^{-1} R A Q                     (a = 0: no term kept, k sweeps, baseline transfers)
    X_a = K^{2a} (I - Y_{2a} (R A P'_{2a})^{-1} R A Q)       (a >= 1)
with R either the baseline restriction R0 (the coarse equation keeps the same terms: R-hat fixed) or the restriction flowed with the
same powers on A^T (as in the flowed method; for SPD with R0 = P0^T this is R = P'^T).
usage: python twogrid_terms.py out.jsonl m dim part nparts
"""
import sys, os, json, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import twogrid as TG, twogrid_blk as TB, emap_problems as PP
from twogrid_terms_lib import Mdense

out, m, dim, part, nparts = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
AS = (1, 2, 3, 4)


def rho(X):
    if not np.all(np.isfinite(X)): return 9.9
    return float(max(abs(np.linalg.eigvals(X))))


fams = [f for f in PP.FAMILIES if (f.startswith('F8') or f.startswith('F9')) == (dim == '3d')]
jobs = [(f, l, g, kw, meth) for f in fams for l, g, kw in PP.FAMILIES[f] for meth in TG.METHODS]
done = {(d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
for fam, lab, g, kw, meth in jobs[part::nparts]:
    if (lab, meth) in done: continue
    t0 = time.time(); o = dict(fam=fam, prob=lab, method=meth, m=m)
    try:
        A = sp.csr_matrix(g(m, **kw)); o['n'] = A.shape[0]
        ml = TG.ml_E(A, meth); o['rho_E'] = TG.rho_E(A, ml)
        Q, P0, R0, _ = TG.complement(A, meth, ml, 'cf' if meth in ('RS', 'RSd', 'AIR') else 'r0')
        if meth in ('RS', 'RSd', 'AIR'): P0, R0 = sp.csr_matrix(ml.levels[0].P), sp.csr_matrix(ml.levels[0].R)
        Ad = A.toarray(); Qd = Q.toarray(); P0d = P0.toarray(); R0d = R0.toarray(); nf = Qd.shape[1]
        AQ = Qd.T @ Ad @ Qd; M = Mdense(AQ); K = np.eye(nf) - M @ AQ; o['nc'] = P0d.shape[1]; o['rhoK'] = rho(K)
        Ms = Mdense(AQ.T); Ks = np.eye(nf) - Ms @ AQ.T                       # CR operator of A^T (restriction flow)
        G = -M @ (Qd.T @ Ad @ P0d); Gs = -Ms @ (Qd.T @ Ad.T @ R0d.T)
        sym = bool(abs(A - A.T).max() <= 1e-12 * abs(A).max())
        Ys, YRs, Kp = {0: np.zeros_like(G)}, {0: np.zeros_like(Gs)}, {0: np.eye(nf)}
        Y, YR, Z, ZR = np.zeros_like(G), np.zeros_like(Gs), G.copy(), Gs.copy()
        for p in range(1, 2 * max(AS) + 1):                                 # Y_p = sum_{m<p} K^m G, Kp[p] = K^p
            Y = Y + Z; Z = K @ Z; YR = YR + ZR; ZR = Ks @ ZR; Ys[p], YRs[p] = Y.copy(), YR.copy(); Kp[p] = K @ Kp[p - 1]
        RAQ0 = R0d @ Ad @ Qd
        def X(p, Rkind):
            Pp = P0d + Qd @ Ys[p]
            Rp = R0d if Rkind == 'fix' else (Pp.T if sym and meth not in ('AIR',) else (R0d.T + Qd @ YRs[p]).T)
            Ac = Rp @ Ad @ Pp; RAQ = Rp @ Ad @ Qd
            return Ys[p], np.linalg.solve(Ac, RAQ)
        k = 2
        Yk, S = X(k, 'fix'); o['a0'] = rho(Kp[k] - Yk @ np.linalg.solve(R0d @ Ad @ P0d, RAQ0))
        for Rk in ('fix', 'flow'):
            o['blocks_' + Rk] = {}
            for a in AS:
                Yp, S = X(2 * a, Rk); o['blocks_' + Rk][str(a)] = rho(Kp[2 * a] @ (np.eye(nf) - Yp @ S))
        o['rhoK2a'] = {str(a): o['rhoK'] ** (2 * a) for a in AS}
    except Exception as ex: o['err'] = repr(ex)[:160]
    o['t'] = time.time() - t0
    open(out, 'a').write(json.dumps(o) + '\n'); print(lab, meth, {k_: v for k_, v in o.items() if k_ in ('rho_E', 'a0', 'blocks_fix', 'blocks_flow', 'err')}, '%.0fs' % o['t'], flush=True)
