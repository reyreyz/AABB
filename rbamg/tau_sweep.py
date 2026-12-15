"""Search for cases where flowing P_phi (s > 0) beats the CR rate: rho(E(t,s)) < rho(K)^k.  Same dense setup as tau_dense.py
(P = P0, R = R0 fixed, Ahat = A, T = forward paired line GS).  Anisotropic diffusion, eps x theta sweep, RS and SA.
usage: RBPAIR=ff python tau_sweep.py out.jsonl m k"""
import os, sys, json, numpy as np, scipy.sparse as sp
import ml_twin as MT, ml_twin_run as RR, twogrid as TG, pyamg
out, m, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); g = RR.G['F1 aniso']['eps1e-04 th0.39'][0]
rho = lambda X: float(np.abs(np.linalg.eigvals(X)).max())
for meth in ('RS', 'SA'):
    for eps in (1e-1, 1e-2, 1e-3, 1e-4):
        for j in range(5):
            th = j * np.pi / 8; A = sp.csr_matrix(g(m, eps=eps, theta=th)); n = A.shape[0]; Ad = A.toarray(); I = np.eye(n)
            ml = TG.ml_E(A, meth) if meth != 'SA' else pyamg.smoothed_aggregation_solver(A, B=np.ones((n, 1)), max_levels=2, max_coarse=1, keep=True, coarse_solver='splu')
            Q, P0, R0, _ = MT.complement_B(A, meth, ml, np.ones(n)); Q, P, R = Q.toarray(), P0.toarray(), R0.toarray()
            Bi = np.linalg.inv(np.hstack([P, Q])); nc = P.shape[1]; Pb, Qb = Bi[:nc], Bi[nc:]
            sa = MT.paired_solver(A, sp.csr_matrix(Q)); T = I - np.column_stack([sa(Ad[:, c], 'f') for c in range(n)])
            K = Qb @ T @ Q; Kk = np.linalg.matrix_power(K, k); G = Qb @ T @ P; Pt = [P]
            for l in range(1, k + 1): Pt.append(Pt[-1] + Q @ np.linalg.matrix_power(K, l - 1) @ G)
            RA = R @ Ad; grid = {'%d%d' % (t, s): rho(Kk @ (Qb @ Q - Qb @ Pt[s] @ np.linalg.solve(RA @ Pt[t], RA @ Q))) for t in range(k + 1) for s in range(k + 1)}
            o = dict(method=meth, eps=eps, theta=th, m=m, k=k, rhoKk=rho(Kk), grid=grid); open(out, 'a').write(json.dumps(o) + '\n')
            b = min((v, key) for key, v in grid.items()); print(meth, eps, '%.2f' % th, 'rhoK^k %.4f' % o['rhoKk'], 'best %.4f (t,s)=%s ratio %.2f' % (b[0], b[1], b[0] / max(o['rhoKk'], 1e-300)), flush=True)
