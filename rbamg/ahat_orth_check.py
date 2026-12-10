"""SA trial: what Ahat-orthogonality means for Ahat = M A, and the dual Qbar = (Q^T M^-1 Q)^-1 Q^T M^-1 that reproduces the Ahat = A construction."""
import sys; sys.path.insert(0, '.')
import numpy as np, scipy.sparse as sp, scipy.linalg as sla, twogrid as TG, emap_problems as PP, twogrid_wcomp as WC
import importlib.util; spec = importlib.util.spec_from_file_location('ah', 'ahat_trials.py')
src = open('ahat_trials.py').read().split('done = set()')[0].replace('out, m = sys.argv[1], int(sys.argv[2])', '')
ns = {}; exec(src, ns)
g, kw = next((g, kw) for nm, g, kw in PP.FAMILIES['F1 aniso'] if nm == 'eps1e-02 th0.39')
A = sp.csr_matrix(g(32, **kw)); ml = TG.ml_E(A, 'SA'); Agg = sp.csr_matrix(ml.levels[0].AggOp)
Q, P0, R0, _ = WC.complement_w(A, Agg, np.sqrt(np.abs(A.diagonal()))); Qd = Q.toarray(); Ad = A.toarray()
L = np.linalg.cholesky(Ad)                                   # A = L L^T, A-norm of X is ||L^T X L^-T||
def anorm(X): return np.linalg.norm(L.T @ X @ np.linalg.inv(L.T), 2)
for kind in ('A', 'lgs_f', 'lgs_s'):
    M = None if kind == 'A' else ns['M_dense'](A, kind)
    P, R, Ah = ns['transfers'](A, Q, P0, R0, M); Rp = R if M is None else R @ M
    MQ = Qd if M is None else M @ Qd
    C = np.eye(A.shape[0]) - P @ np.linalg.solve(Rp @ Ad @ P, Rp @ Ad)          # coarse correction
    herm = 0.0 if M is None else np.linalg.norm(Ad @ Ah - (Ad @ Ah).T) / np.linalg.norm(Ad @ Ah)
    print(kind, ' QbAhP=%.1e' % np.linalg.norm(Qd.T @ Ah @ P), ' (MQ)^T A P=%.1e' % np.linalg.norm(MQ.T @ Ad @ P),
          ' Q^T A P / Q^T A P0=%.2f' % (np.linalg.norm(Qd.T @ Ad @ P) / np.linalg.norm(Qd.T @ Ad @ P0.toarray())),
          ' ||C||_A=%.3f' % anorm(C), ' Ahat A-selfadjoint defect=%.2f' % herm,
          ' col energy sum=%.4g' % np.trace(P.T @ Ad @ P))
print('--- dual Qbar = (Q^T M^-1 Q)^-1 Q^T M^-1, restriction R0 M^-1 (paper: rhat = R M^-1)')
PA, RA, _ = ns['transfers'](A, Q, P0, R0, None); CA = np.eye(A.shape[0]) - PA @ np.linalg.solve(RA @ Ad @ PA, RA @ Ad)
for kind in ('lgs_f', 'lgs_s'):
    M = ns['M_dense'](A, kind); Mi = np.linalg.inv(M); Ah = M @ Ad
    Qb = np.linalg.solve(Qd.T @ Mi @ Qd, Qd.T @ Mi)                                   # dual: Qb Q = I
    P = P0.toarray() - Qd @ np.linalg.solve(Qb @ Ah @ Qd, Qb @ Ah @ P0.toarray())
    R = (R0.toarray() @ Mi) @ (np.eye(A.shape[0]) - Ah @ Qd @ np.linalg.solve(Qb @ Ah @ Qd, Qb))
    C = np.eye(A.shape[0]) - P @ np.linalg.solve(R @ Ah @ P, R @ Ah)
    print(kind, ' QbQ-I=%.1e' % np.linalg.norm(Qb @ Qd - np.eye(Qd.shape[1])), ' ||P-P_A||=%.1e' % np.linalg.norm(P - PA),
          ' ||C-C_A||=%.1e' % np.linalg.norm(C - CA), ' R Ahat Q=%.1e' % np.linalg.norm(R @ Ah @ Qd))
