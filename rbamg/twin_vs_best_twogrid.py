"""Twin (= N) vs the best Markovian two-grid cycle on the same smoother T and coarse dimension n_c.
Best Markovian: P, R spanning T's dominant right/left invariant subspaces (dimension n_c) -> rate |lambda_{nc+1}(T)|^k
(for Jacobi on SPD A this is the optimum over all P, Xu-Zikatanov).  Also: Markovian with the twin's own P' and with ideal P."""
import sys, numpy as np, scipy.sparse as sp, scipy.linalg as sla, warnings
warnings.filterwarnings('ignore')
import sparse_problems as spp
from robust_n import recirc, greedy_f_points
mp = np.linalg.matrix_power; rho = lambda E: np.abs(np.linalg.eigvals(E)).max()
def run(name, A, omega, k, delta):
    A = sp.csr_matrix(A); isF = greedy_f_points(A, delta); C, F = np.flatnonzero(~isF), np.flatnonzero(isF)
    perm = np.concatenate([C, F]); A = A.toarray()[np.ix_(perm, perm)]; nc, n = len(C), A.shape[0]; nf = n - nc
    M = omega * np.diag(1 / np.diag(A)); T = np.eye(n) - M @ A
    Q0 = np.vstack([np.zeros((nc, nf)), np.eye(nf)]); P0 = np.vstack([np.eye(nc), np.zeros((nf, nc))])
    K = Q0.T @ T @ Q0; H = Q0.T @ T @ P0; S = sum(mp(K, l) for l in range(k)) @ H; Pp = P0 + Q0 @ S
    proj = lambda P, R: np.eye(n) - P @ np.linalg.solve(R @ A @ P, R @ A)
    TQ = np.eye(n) - Q0 @ Q0.T @ M @ A
    twin = rho(proj(Pp, Pp.T) @ mp(TQ, k))
    Mp = rho(proj(Pp, Pp.T) @ mp(T, k))                                   # Markovian, same T, twin's interpolation
    W = -np.linalg.solve(A[nc:, nc:], A[nc:, :nc]); Pid = np.vstack([np.eye(nc), W])
    Mid = rho(proj(Pid, Pid.T) @ mp(T, k))                                # Markovian, same T, ideal interpolation
    lam, VR = sla.eig(T); order = np.argsort(-np.abs(lam)); lam = lam[order]
    lamL, VL = sla.eig(T.T); oL = np.argsort(-np.abs(lamL))
    best_pred = np.abs(lam[nc]) ** k
    Pb = np.real_if_close(VR[:, order[:nc]]); Rb = np.real_if_close(VL[:, oL[:nc]]).conj().T
    best = rho(proj(Pb, Rb @ np.linalg.inv(A) ) @ mp(T, k)) if False else None
    # spectral projector along the complementary invariant subspace: Pi = Pb (Rb Pb)^{-1} Rb  (removes the top nc modes exactly)
    Pi = Pb @ np.linalg.solve(Rb @ Pb, Rb); best = rho((np.eye(n) - Pi) @ mp(T, k))
    print('| %s | %d | %d | %.3g | %.3g | %.3g | %.3g | %.3g (pred. %.3g) | %d |' % (name, n, nc, rho(T), twin, Mp, Mid, best, best_pred,
          int((np.abs(lam) > 1).sum())), flush=True)
print('| problem | n | n_c | rho(T) | twin (= N) | Markovian, P\' | Markovian, ideal P | best Markovian (spectral P, R) | #|lambda(T)|>1 |')
print('|---|---|---|---|---|---|---|---|---|')
m = 31
run('Poisson, Jacobi 0.8, k=2', spp.cd(m, lambda x, y: (0 * x, 0 * y), 1.0, 'centered'), 0.8, 2, 0.3)
run('Poisson, Jacobi 0.8, k=4', spp.cd(m, lambda x, y: (0 * x, 0 * y), 1.0, 'centered'), 0.8, 4, 0.3)
run('recirculating Pe 20, Jacobi 1, k=4', recirc(m), 1.0, 4, 0.3)
from flows import cd as cdflow
run('constant Pe 6, Jacobi 1, k=2', cdflow(m, 'const', 6.0)[0], 1.0, 2, 0.3)
run('constant Pe 20, Jacobi 0.9, k=2', cdflow(m, 'const', 20.0)[0], 0.9, 2, 0.3)
