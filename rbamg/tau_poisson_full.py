"""The sheet's propagator, realizable (T^k) form, 2D Poisson m = 31: base T = damped Jacobi (2/3), base P = bilinear, R = P^T fixed, Ahat = A.
  P_tau = P + Q sum_{l=1}^{tau} K^{l-1} Qb T P                                   (K = Qb T Q)
  T_tau = T^k + Q sum_{l=1}^{tau} K^{l-1} Qb T P Pb (T^k - T^{k-l})              (non-Markovian correction; tau = 0: T^k, tau = k: twin)
  E = T_phi - P_phi (R A P_sigma)^{-1} R A T_sigma, four truncations (sP, sT, pP, pT) = (tau_sigma^P, tau_sigma^T, tau_phi^P, tau_phi^T).
All zero: ordinary two-grid (sheet row 1); all k: (I - P'(RAP')^{-1}RA) Q K^k Qb (row 2).  Writes results_tau_poisson_full.json"""
import json, itertools, numpy as np
import os; m, om = 31, 2 / 3; EPS = float(os.environ.get("RBEPS", "1"))   # A = -EPS d_xx - d_yy (EPS = 1: Poisson)
I1 = np.eye(m); L1 = 2 * I1 - np.eye(m, k=1) - np.eye(m, k=-1); A = np.kron(L1, I1) + EPS * np.kron(I1, L1); n = m * m; I = np.eye(n)
PROB = os.environ.get("RBPROB", "")              # e.g. "F2 jump|lognormal c1e+02": A from the problem set instead
if PROB:
    import ml_twin_run as RR; g_, kw_ = RR.G[PROB.split("|")[0]][PROB.split("|")[1]]; A = g_(m, **kw_).toarray()
mc = (m - 1) // 2; p1 = np.zeros((m, mc))
for j in range(mc): p1[2 * j + 1, j] = 1; p1[2 * j, j] += .5; p1[2 * j + 2, j] += .5
P = np.kron(p1, p1); R = P.T; c1 = np.zeros(m, bool); c1[1::2] = True; Q = I[:, ~np.kron(c1, c1)]
Bi = np.linalg.inv(np.hstack([P, Q])); nc = P.shape[1]; Pb, Qb = Bi[:nc], Bi[nc:]
T = I - om * A / np.diag(A)[:, None]; K = Qb @ T @ Q; G = Qb @ T @ P; RA = R @ A; mp = np.linalg.matrix_power
rho = lambda X: float(np.abs(np.linalg.eigvals(X)).max()); res = []
for k in (1, 2, 3):
    Tp = [mp(T, j) for j in range(k + 1)]; Pt = [P]; Tt = [Tp[k]]
    for l in range(1, k + 1):
        W = Q @ mp(K, l - 1) @ G; Pt.append(Pt[-1] + W); Tt.append(Tt[-1] + W @ Pb @ (Tp[k] - Tp[k - l]))   # P_tau, T_tau
    for sP, sT, pP, pT in itertools.product(range(k + 1), repeat=4):
        E = Tt[pT] - Pt[pP] @ np.linalg.solve(RA @ Pt[sP], RA @ Tt[sT]); res.append(dict(k=k, sP=sP, sT=sT, pP=pP, pT=pT, rho=rho(E)))
    res.append(dict(k=k, rhoKk=rho(mp(K, k))))
    d = {(o['sP'], o['sT'], o['pP'], o['pT']): o['rho'] for o in res if o['k'] == k and 'rho' in o}
    print('k', k, 'rho(K)^k %.4f' % rho(mp(K, k)), 'diag tau=0..k:', ' '.join('%.4f' % d[(t, t, t, t)] for t in range(k + 1)),
          ' min %.4f at %s' % min((v, key) for key, v in d.items()), ' max %.4f at %s' % max((v, key) for key, v in d.items()), flush=True)
json.dump(res, open("results_tau_poisson_full_%s.json" % (PROB.replace(" ", "_").replace("|", "_") or "eps%g" % EPS), "w"))
