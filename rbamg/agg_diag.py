"""Dense two-grid diagnostics for aggregation twins (n ~ 1000).
Objects:  T tentative basis (T^T T = I), dual P0^dag = T^T;  flow (4.5) P_{t+1} = sum_{l<=k} (Q_t Tm)^l P_t,
Q_t = I - P_t T^T, Tm = I - M A;  twin smoother M' = (I - P' T^T) M;  E' = (I - P'(R A P')^-1 R A)(I - M'A)^nu.
CR rate = rho((I - P' T^T)(I - M A)) (nonzero spectrum = relaxation on the complement ker T^T)."""
import numpy as np, scipy.sparse as sp, pyamg, warnings, sys
import emap_problems as PP
warnings.filterwarnings('ignore')
rho = lambda X: np.max(np.abs(np.linalg.eigvals(X)))


def cgc(A, P, R): return np.eye(A.shape[0]) - P @ np.linalg.solve(R @ A @ P, R @ A)


def sgs(A):
    Lw = np.tril(A); Up = np.triu(A); I = np.eye(A.shape[0])
    return (I - np.linalg.solve(Up, A)) @ (I - np.linalg.solve(Lw, A))


def flow(A, P, Pd, M, k, steps):
    I = np.eye(A.shape[0]); Tm = I - M @ A
    for _ in range(steps):
        Q = I - P @ Pd; S = P.copy(); X = P.copy()
        for _ in range(k): X = Q @ (Tm @ X); S = S + X
        P = S
    return P


def diag(name, A, agg='sa', ks=(1, 2, 3), steps=(1, 2, 4), nu=1):
    A = sp.csr_matrix(A); n = A.shape[0]; Ad = A.toarray(); I = np.eye(n); d = Ad.diagonal()
    if agg == 'sa':  ml = pyamg.smoothed_aggregation_solver(A, max_levels=2, max_coarse=1, keep=True)
    if agg == 'pair':                                         # pairwise-type: aggregation with 'naive' standard aggregates of size ~2-4
        ml = pyamg.smoothed_aggregation_solver(A, max_levels=2, max_coarse=1, keep=True, aggregate='naive')
    L = ml.levels[0]; T = L.T.toarray(); Psa = L.P.toarray(); nc = T.shape[1]
    Sgs = sgs(Ad)
    lam = rho(np.diag(1 / d) @ Ad); w = 4 / (3 * lam); M = np.diag(w / d)
    J = I - M @ Ad
    out = {}
    out['SA (sGS)'] = rho(Sgs @ cgc(Ad, Psa, Psa.T) @ Sgs)
    out['SA (Jac)'] = rho(J @ cgc(Ad, Psa, Psa.T) @ J)
    out['UA T (Jac)'] = rho(J @ cgc(Ad, T, T.T) @ J)
    Pd = T.T
    out['CR(T)'] = rho((I - T @ Pd) @ J)
    for k in ks:
        for s in steps:
            P1 = flow(Ad, T, Pd, M, k, s); Mp = (I - P1 @ Pd) @ M; Jp = I - Mp @ Ad
            C = cgc(Ad, P1, P1.T)
            out['tw T k%d s%d' % (k, s)] = (rho(Jp @ C @ Jp) if nu else rho(C @ Jp), rho((I - P1 @ Pd) @ J),
                                           np.count_nonzero(np.abs(P1) > 1e-8 * np.abs(P1).max()) / nc)
    # exact-dual twin from SA's P: P0^dag = (T^T Psa)^-1 T^T
    Pd2 = np.linalg.solve(T.T @ Psa, T.T)
    for k in ks[:2]:
        P1 = flow(Ad, Psa, Pd2, M, k, 1); Mp = (I - P1 @ Pd2) @ M; Jp = I - Mp @ Ad
        out['tw SA k%d s1' % k] = (rho(Jp @ cgc(Ad, P1, P1.T) @ Jp), rho((I - P1 @ Pd2) @ J), 0)
    print('==', name, 'n=%d nc=%d' % (n, nc), agg)
    for kk, v in out.items():
        print('  %-14s' % kk, ('%.3f' % v) if np.isscalar(v) else 'rho=%.3f  CR=%.3f  nnz/col=%.1f' % v)


if __name__ == '__main__':
    m = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    diag('poisson', pyamg.gallery.poisson((m, m)))
    diag('aniso 1e-2 pi/8', PP.aniso(m, eps=1e-2, theta=np.pi / 8))
    diag('aniso 1e-4 0', PP.aniso(m, eps=1e-4, theta=0.0))
    diag('jump checker', PP.jump(m))
