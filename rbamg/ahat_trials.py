"""Ideal transfers built from the relaxation operator Ahat = M A instead of Ahat = A (three trials).

  Ptilde = (I - Q (Qb Ahat Q)^{-1} Qb Ahat) P0,   R = R0 (I - Ahat Q (Qb Ahat Q)^{-1} Qb),   Qb = Q^T
  coarse correction  I - Ptilde (R Ahat Ptilde)^{-1} R Ahat  =  I - Ptilde (R' A Ptilde)^{-1} R' A,  R' = R M
The relaxation of the two-level cycle is the final fixed rule (unchanged); only the transfers and the coarse correction change.
M: 'A' (Ahat = A, current), 'lgs_f' forward line-block GS on A, 'lgs_s' symmetric line-block GS (forward then backward),
'jac' damped Jacobi (2/3) D^{-1}.
usage: python ahat_trials.py out.jsonl m"""
import sys, json, numpy as np, scipy.sparse as sp, scipy.linalg as sla
import twogrid as TG, twogrid_blk as TB, emap_problems as PP, twogrid_wcomp as WC
from emap_q import block_parts
out, m = sys.argv[1], int(sys.argv[2])
TRIALS = [('F5 heatflux', 'eps1e-03', 'RS'), ('F3 convdiff', 'recirc eps1e-04', 'RS'), ('F1 aniso', 'eps1e-02 th0.39', 'SA')]
PB = ([('p', 'f')] * 2, [('p', 'f')] * 2); QB = ([('q', 'f')] * 2, [('q', 'f')] * 2)


def M_dense(A, kind):
    n = A.shape[0]; Ad = A.toarray()
    if kind == 'jac': return np.diag(2 / 3 / A.diagonal())
    lab = TB.strong_labels(A); perm = np.argsort(lab, kind='stable'); _, LB, UB = block_parts(A[perm][:, perm], lab[perm])
    iP = np.empty(n, int); iP[perm] = np.arange(n); I = np.eye(n)
    Mf = sla.solve_triangular(LB.toarray(), I, lower=True)[iP][:, iP]                   # (block lower of A)^{-1}, original order
    if kind == 'lgs_f': return Mf
    Mb = sla.solve_triangular(UB.toarray(), I, lower=False)[iP][:, iP]
    return Mf + Mb - Mb @ Ad @ Mf                                                         # e <- (I - Mb A)(I - Mf A) e


def transfers(A, Q, P0, R0, M):
    Ah = A.toarray() if M is None else M @ A.toarray(); Qd = Q.toarray()
    QAQ = Qd.T @ Ah @ Qd; P = P0.toarray() - Qd @ np.linalg.solve(QAQ, Qd.T @ Ah @ P0.toarray())
    R = R0.toarray() - (R0.toarray() @ Ah @ Qd) @ np.linalg.solve(QAQ, Qd.T)
    return P, R, Ah


done = set()
for fam, name, meth in TRIALS:
    g, kw = next((g, kw) for nm, g, kw in PP.FAMILIES[fam] if nm == name)
    A = sp.csr_matrix(g(m, **kw)); sym = bool(abs(A - A.T).max() <= 1e-12 * abs(A).max()); ml = TG.ml_E(A, meth)
    if meth in ('RS', 'RSd'): Q, P0, R0, _ = TG.complement(A, meth, ml, 'cf'); sw = PB if sym else QB
    else:
        Agg = sp.csr_matrix(ml.levels[0].AggOp); Q, P0, R0, _ = WC.complement_w(A, Agg, np.sqrt(np.abs(A.diagonal()))); sw = PB
    PA, RA, _ = transfers(A, Q, P0, R0, None); Qd = Q.toarray(); Ad = A.toarray()
    for kind in ('A', 'lgs_f', 'lgs_s', 'jac'):
        M = None if kind == 'A' else M_dense(A, kind)
        P, R, Ah = transfers(A, Q, P0, R0, M); Rp = R if M is None else R @ M
        o = dict(fam=fam, prob=name, method=meth, m=m, n=A.shape[0], sym=sym, M=kind)
        o['rho_rule'] = TB.twin_mixed(A, Q, P0, R0, *sw, PR=(P, Rp))                       # final relaxation rule
        o['rho_cr'] = TB.twin_mixed(A, Q, P0, R0, *QB, PR=(P, Rp))                         # complement sweeps only
        o['dP'] = float(np.linalg.norm(P - PA) / np.linalg.norm(PA))                        # change of Ptilde vs Ahat = A
        o['QAP'] = float(np.linalg.norm(Qd.T @ Ad @ P) / np.linalg.norm(Qd.T @ Ad @ P0.toarray()))   # A-orthogonality to the complement
        o['RAhQ'] = float(np.linalg.norm(R @ Ah @ Qd))                                      # condition RAQ for this Ahat
        o['RAQ'] = float(np.linalg.norm(Rp @ Ad @ Qd) / np.linalg.norm(R0.toarray() @ Ad @ Qd))      # same with A (effective R' = R M)
        open(out, 'a').write(json.dumps(o) + '\n'); print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in o.items()}), flush=True)
