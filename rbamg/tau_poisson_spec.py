"""Sorted |eigenvalues| (largest 150) of E(t,s) and of the ordinary two-grid, 2D Poisson m = 31, bilinear P, R = P^T fixed,
damped Jacobi (2/3), k = 1, 2.  Writes overleaf/tau_data/tau_pois_spec_k<k>.dat."""
import numpy as np
m, om, N = 31, 2 / 3, 150
I1 = np.eye(m); L1 = 2 * I1 - np.eye(m, k=1) - np.eye(m, k=-1); A = np.kron(L1, I1) + np.kron(I1, L1); n = m * m; I = np.eye(n)
mc = (m - 1) // 2; p1 = np.zeros((m, mc))
for j in range(mc): p1[2 * j + 1, j] = 1; p1[2 * j, j] += .5; p1[2 * j + 2, j] += .5
P = np.kron(p1, p1); R = P.T; c1 = np.zeros(m, bool); c1[1::2] = True; Q = I[:, ~np.kron(c1, c1)]
Bi = np.linalg.inv(np.hstack([P, Q])); nc = P.shape[1]; Qb = Bi[nc:]; T = I - om * A / 4; K = Qb @ T @ Q; G = Qb @ T @ P; RA = R @ A
sv = lambda X: np.sort(np.abs(np.linalg.eigvals(X)))[::-1][:N]
for k in (1, 2):
    Kk = np.linalg.matrix_power(K, k); Pt = [P]
    for l in range(1, k + 1): Pt.append(Pt[-1] + Q @ np.linalg.matrix_power(K, l - 1) @ G)
    cols = {'std': sv((I - P @ np.linalg.solve(RA @ P, RA)) @ np.linalg.matrix_power(T, k)), 'K': sv(Kk)}
    for t, s in [(0, 0), (0, k), (k, 0), (k, k)]: cols['t%ds%d' % (t, s)] = sv(Kk @ (Qb @ Q - Qb @ Pt[s] @ np.linalg.solve(RA @ Pt[t], RA @ Q)))
    with open('overleaf/tau_data/tau_pois_spec_k%d.dat' % k, 'w') as f:
        f.write('i ' + ' '.join(cols) + '\n')
        for i in range(N): f.write('%d ' % (i + 1) + ' '.join('%.5f' % cols[c][i] for c in cols) + '\n')
    print(k, {c: round(float(v[[0, 9, 49, 99]].round(4)[0]), 4) for c, v in cols.items()}, {c: [round(float(x), 3) for x in v[[9, 49, 99]]] for c, v in cols.items()})
