"""Dense two-grid tau study on 2D Poisson (5-point, Dirichlet, m x m interior, m odd), no sparsity or filtering.
P = bilinear interpolation (standard coarsening, C = odd-odd points), R = P^T (bilinear restriction), Ahat = A.
T = damped Jacobi, omega = 2/3, k sweeps.  Q = F-point injection, [Pb; Qb] = [P Q]^{-1}, K = Qb T Q (CR propagator).
P_tau = P + Q sum_{l=1}^{tau} K^{l-1} Qb T P;  rho(E(t,s)) = rho(K^k (I - Qb P_s (R A P_t)^{-1} R A Q))  (bracket forms, sheet row 4).
std = rho((I - P (RAP)^{-1} RA) T^k) is the ordinary two-grid (sheet row 1).   usage: python tau_poisson.py out.json"""
import sys, json, numpy as np
out = sys.argv[1]; om = 2 / 3
rho = lambda X: float(np.abs(np.linalg.eigvals(X)).max())
res = []
for m in (15, 31):
    I1 = np.eye(m); L1 = 2 * I1 - np.eye(m, k=1) - np.eye(m, k=-1); A = np.kron(L1, I1) + np.kron(I1, L1); n = m * m; I = np.eye(n)
    mc = (m - 1) // 2; p1 = np.zeros((m, mc))                     # 1D linear interpolation, coarse point j at fine 2j+1
    for j in range(mc): p1[2 * j + 1, j] = 1; p1[2 * j, j] += .5; p1[2 * j + 2, j] += .5
    P = np.kron(p1, p1); R = P.T                                    # bilinear P, R = P^T
    c1 = np.zeros(m, bool); c1[1::2] = True; C = np.kron(c1, c1); Q = I[:, ~C]
    Bi = np.linalg.inv(np.hstack([P, Q])); nc = P.shape[1]; Pb, Qb = Bi[:nc], Bi[nc:]
    T = I - om * A / 4                                              # damped Jacobi, D = 4 I
    K = Qb @ T @ Q; G = Qb @ T @ P; RA = R @ A
    for k in (1, 2, 3):
        Kk = np.linalg.matrix_power(K, k); Pt = [P]
        for l in range(1, k + 1): Pt.append(Pt[-1] + Q @ np.linalg.matrix_power(K, l - 1) @ G)
        grid = {'%d%d' % (t, s): rho(Kk @ (Qb @ Q - Qb @ Pt[s] @ np.linalg.solve(RA @ Pt[t], RA @ Q))) for t in range(k + 1) for s in range(k + 1)}
        std = rho((I - P @ np.linalg.solve(RA @ P, RA)) @ np.linalg.matrix_power(T, k))
        o = dict(m=m, k=k, rhoK=rho(K), rhoKk=rho(Kk), nKk=float(np.linalg.norm(Kk, 2)), std=std, grid=grid); res.append(o)
        print(m, k, 'rhoK^k %.4f std %.4f' % (o['rhoKk'], std), ' '.join('%s:%.4f' % kv for kv in grid.items()), flush=True)
json.dump(res, open(out, 'w'))
