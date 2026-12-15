"""Explicit non-Markovian two-level cycle (paper Algorithm 3.1, corrected), dense and exact (no dropping, no filtering).
Basis [P Q]: C/F methods P = pyamg's P (identity on C), aggregation P = tentative P0; Q = unit vectors at F / non-root points;
[Pb; Qb] = [P Q]^{-1}.  T = I - M A: forward line-block GS (exact pairing, RBPAIR=ff).  Rh = pyamg's R (R-hat = R M absorbed).
Corrected algorithm (k sweeps; H = W = Qb T P; coarse operator Rh A P'):
  x^(l+1) = x^(l) + M (b - A x^(l)),  l = 0..k-1
  d^(l)   = Pb (x^(k) - x^(l)),        l = 0..k-1
  y = 0;  y <- K y + W d^(l),  l = 0..k-1;   h = Q y          (K = Qb T Q)
  solve  (Rh A P') s = Rh (b - A x^(k)) - Rh A h,   P' = P + Q sum_{j<k} K^j W
  return x^(k) + P' s + h
Error propagator (derivation in the session): (I - P'(Rh A P')^{-1} Rh A) Q K^k Qb   = paper (3.15) with R-hat.
Baseline: pyamg's own two-grid with the same T, (I - P_E (R_E A P_E)^{-1} R_E A) T^k.
usage: RBPAIR=ff python nm_twogrid.py out.jsonl k m1 [m2 ...]"""
import os, sys, json, numpy as np, scipy.sparse as sp, scipy.linalg as sla
assert os.environ.get('RBPAIR') == 'ff'
import ml_twin as MT, ml_twin_run as RR, twogrid as TG, pyamg
from mock_cycle_cases import CASES
out, k, ms = sys.argv[1], int(sys.argv[2]), [int(a) for a in sys.argv[3:]]
rho = lambda X: float(np.abs(np.linalg.eigvals(X)).max())
done = {(o['fam'], o['prob'], o['method'], o['m']) for o in map(json.loads, open(out))} if os.path.exists(out) else set()
for m in ms:
    for fam, prob, meth in CASES:
        if (fam, prob, meth, m) in done: continue
        g, kw = RR.G[fam][prob]; A = sp.csr_matrix(g(m, **kw)); n = A.shape[0]; Ad = A.toarray(); I = np.eye(n)
        ml = TG.ml_E(A, meth) if meth not in ('SA', 'UA') else pyamg.smoothed_aggregation_solver(A, B=np.ones((n, 1)), max_levels=2,
              max_coarse=1, keep=True, coarse_solver='splu', **({} if meth == 'SA' else dict(smooth=None)))
        Q, P0, _, _ = MT.complement_B(A, meth, ml, np.ones(n)); Q, P0 = Q.toarray(), P0.toarray()
        PE, RE = ml.levels[0].P.toarray(), ml.levels[0].R.toarray()
        P = PE if meth in ('RS', 'RSd', 'AIR') else P0; Rh = RE
        Bi = np.linalg.inv(np.hstack([P, Q])); nc = P.shape[1]; Pb, Qb = Bi[:nc], Bi[nc:]
        sa = MT.paired_solver(A, sp.csr_matrix(Q)); Msol = lambda R_: sa(R_, 'f')        # M applied to a block of vectors
        T = I - Msol(Ad); K = Qb @ T @ Q; W = Qb @ T @ P
        Pp = P.copy(); Kj = np.eye(K.shape[0])
        for j in range(k): Pp = Pp + Q @ Kj @ W; Kj = K @ Kj                         # P' = P + Q sum_{j<k} K^j W
        As = Rh @ Ad @ Pp; lu = sla.lu_factor(As)
        def cycle(X, B):                                                             # the algorithm on a block of iterates
            xs = [X]
            for l in range(k): xs.append(xs[-1] + Msol(B - Ad @ xs[-1]))
            Y = np.zeros((K.shape[0], X.shape[1]))
            for l in range(k): Y = K @ Y + W @ (Pb @ (xs[k] - xs[l]))
            H = Q @ Y; S = sla.lu_solve(lu, Rh @ (B - Ad @ xs[k]) - Rh @ (Ad @ H))
            return xs[k] + Pp @ S + H
        E = cycle(I, np.zeros((n, n)))                                               # propagator: error = -x for b = 0 (linear)
        Ef = (I - Pp @ sla.lu_solve(lu, Rh @ Ad)) @ Q @ np.linalg.matrix_power(K, k) @ Qb
        Tk = np.linalg.matrix_power(T, k); EB = (I - PE @ np.linalg.solve(RE @ Ad @ PE, RE @ Ad)) @ Tk
        o = dict(fam=fam, prob=prob, method=meth, m=m, n=n, k=k, rho_nm=rho(E), rho_base=rho(EB), rho_Kk=rho(np.linalg.matrix_power(K, k)),
                 check=float(np.abs(E - Ef).max()), condG=float(np.linalg.cond(np.hstack([P, Q]))))
        open(out, 'a').write(json.dumps(o) + '\n')
        print('m %d %-4s %-12s %-18s nonMarkov %.4f  base %.4f  rho(K)^k %.4f  |E_alg - E_(3.15)| %.1e' % (m, meth, fam, prob, o['rho_nm'],
              o['rho_base'], o['rho_Kk'], o['check']), flush=True)
