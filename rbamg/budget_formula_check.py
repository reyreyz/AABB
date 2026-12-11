"""Check of the budget law of the flowed two-level method (SPD, Galerkin R = P_s^T, exact flow, k projected steps).

With N the symmetric line-block GS step on A_Q, K = I - N A_Q, W-hat = -A_Q^{-1} Q^T A P_0 and P_s = P~ - Q K^s W-hat,
the nonzero spectrum of E(s,k) = (I - Pi(P_s)) (I - Q N Q^T A)^k is that of the n_f x n_f matrix
    X(s,k) = K^k + (I - K^k) K^s C K^{sT} A_Q,      C = W-hat (P_s^T A P_s)^{-1} W-hat^T,
so rho(E) = rho(K)^k + O(||K^s||^2).  Compared with the cycle itself (power iteration, twogrid_blk.twin_mixed)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import twogrid as TG, twogrid_blk as TB, emap_problems as PP
from emap_q import block_parts

def Ndense(AQ, theta=0.5, cap=128):
    lab = TB.strong_labels(AQ, theta, cap); perm = np.argsort(lab, kind='stable'); _, LB, UB = block_parts(AQ[perm][:, perm], lab[perm])
    ll = spla.splu(sp.csc_matrix(LB), permc_spec='NATURAL'); lu = spla.splu(sp.csc_matrix(UB), permc_spec='NATURAL')
    I = np.eye(AQ.shape[0]); Z = np.empty_like(I); Z[perm] = ll.solve(I[perm]); R2 = I - AQ @ Z
    Wm = np.empty_like(I); Wm[perm] = lu.solve(R2[perm]); return Z + Wm

for lab, g, kw in [PP.FAMILIES['F1 aniso'][4], PP.FAMILIES['F2 jump'][1]]:
    A = sp.csr_matrix(g(16, **kw))
    for meth in ('RS', 'SA'):
        ml = TG.ml_E(A, meth); Q, P0, R0, _ = TG.complement(A, meth, ml, 'cf' if meth == 'RS' else 'r0')
        if meth == 'RS': P0, R0 = sp.csr_matrix(ml.levels[0].P), sp.csr_matrix(ml.levels[0].R)
        Ad = A.toarray(); Qd = Q.toarray(); AQ = Qd.T @ Ad @ Qd; N = Ndense(sp.csr_matrix(AQ)); nf = AQ.shape[0]
        K = np.eye(nf) - N @ AQ; Wh = -np.linalg.solve(AQ, Qd.T @ Ad @ P0.toarray()); Pt = P0.toarray() + Qd @ Wh
        rhoK = max(abs(np.linalg.eigvals(K)))
        for s, k in ((1, 1), (1, 3), (2, 2), (2, 4), (3, 6)):
            Ks = np.linalg.matrix_power(K, s); Kk = np.linalg.matrix_power(K, k); Ps = Pt - Qd @ Ks @ Wh
            C = Wh @ np.linalg.solve(Ps.T @ Ad @ Ps, Wh.T); X = Kk + (np.eye(nf) - Kk) @ Ks @ C @ Ks.T @ AQ
            P, R, _ = TB.flow_PR(A, Q, P0, R0, s, drop=0.0)
            rcyc = TB.twin_mixed(A, Q, P0, R0, [('q', 'f'), ('q', 'b')] * k, [], PR=(P, R))
            print(f"{lab:16s} {meth} s={s} k={k}: ||P_flow-P_s||={np.abs(P - Ps).max():.1e}  rho(X)={max(abs(np.linalg.eigvals(X))):.4e}"
                  f"  rho(cycle)={rcyc:.4e}  rhoK^k={rhoK**k:.4e}  rhoK^2s={rhoK**(2*s):.4e}")
