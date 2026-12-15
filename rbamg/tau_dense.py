"""Dense two-grid tau study (no sparsity, no filtering), the 24 pairs of the rate study at m = 32.
Basis [P Q] with P = P0 (tentative: C/F injection or aggregation core basis), [Pb; Qb] = [P Q]^{-1}, R = R0 fixed, Ahat = A.
T = forward line-block GS on A (exact pairing, RBPAIR=ff), k sweeps.  K = Qb T Q (CR propagator).
P(tau) = P + Q sum_{l=1}^{tau} K^{l-1} Qb T P.  E(t,s) = T_phi - P_s (R A P_t)^{-1} R A T_sigma, bracket forms
  T(tau) = P(tau) Pb T^k + Q K^k Qb  =>  E(t,s) = (I - P_s (R A P_t)^{-1} R A) Q K^k Qb  (row 4 of the sheet).
Also: standard two-grid (I - P(RAP)^{-1}RA) T^k for P = P(0) (row 1) and for pyamg's own P, R (reference).
usage: RBPAIR=ff python tau_dense.py out.jsonl [m] [k]"""
import os, sys, json, numpy as np, scipy.sparse as sp
assert os.environ.get('RBPAIR') == 'ff'
import ml_twin as MT, ml_twin_run as RR, twogrid as TG, pyamg
CASES = [('F1 aniso', 'eps1e+00 th0.00', 'PW'), ('F1 aniso', 'eps1e-02 th0.39', 'SA'), ('F1 aniso', 'eps1e-04 th0.39', 'AIR'), ('F1 aniso', 'eps1e-04 th0.39', 'RS'),
 ('F1 aniso', 'eps1e-04 th0.39', 'RSd'), ('F1 aniso', 'eps1e-04 th0.79', 'RS'), ('F1 aniso', 'eps1e-04 th0.79', 'RSd'), ('F2 jump', 'checker c1e+02', 'AIR'),
 ('F2 jump', 'checker c1e+02', 'SA'), ('F2 jump', 'checker c1e+02', 'UA'), ('F2 jump', 'checker c1e+06', 'AIR'), ('F2 jump', 'checker c1e+06', 'SA'),
 ('F2 jump', 'layers c1e+02', 'AIR'), ('F2 jump', 'lognormal c1e+02', 'UA'), ('F3 convdiff', 'const eps1e+00', 'PW'), ('F3 convdiff', 'const eps1e+00', 'UA'),
 ('F3 convdiff', 'recirc eps1e+00', 'PW'), ('F3 convdiff', 'recirc eps1e-04', 'PW'), ('F3 convdiff', 'recirc eps1e-04', 'RS'), ('F3 convdiff', 'recirc eps1e-04', 'RSd'),
 ('F3 convdiff', 'recirc eps1e-04', 'SA'), ('F4 transport', 'jump', 'UA'), ('F5 heatflux', 'eps1e-03', 'RS'), ('F5 heatflux', 'eps1e-03', 'RSd')]
out = sys.argv[1]; m = int(sys.argv[2]) if len(sys.argv) > 2 else 32; k = int(sys.argv[3]) if len(sys.argv) > 3 else 2
rho = lambda X: float(np.abs(np.linalg.eigvals(X)).max())
done = {(o['fam'], o['prob'], o['method']) for o in map(json.loads, open(out))} if os.path.exists(out) else set()
for fam, prob, meth in CASES:
    if (fam, prob, meth) in done: continue
    g, kw = RR.G[fam][prob]; A = sp.csr_matrix(g(m, **kw)); n = A.shape[0]; Ad = A.toarray(); I = np.eye(n)
    ml = TG.ml_E(A, meth) if meth not in ('SA', 'UA') else pyamg.smoothed_aggregation_solver(A, B=np.ones((n, 1)), max_levels=2, max_coarse=1,
          keep=True, coarse_solver='splu', **({} if meth == 'SA' else dict(smooth=None)))
    Q, P0, R0, _ = MT.complement_B(A, meth, ml, np.ones(n)); Q, P, R = Q.toarray(), P0.toarray(), R0.toarray()
    Bi = np.linalg.inv(np.hstack([P, Q])); nc = P.shape[1]; Pb, Qb = Bi[:nc], Bi[nc:]                  # [Pb; Qb] = [P Q]^{-1}
    sa = MT.paired_solver(A, sp.csr_matrix(Q))                                                        # line-block GS, F-lines of A_Q first
    T = I - np.column_stack([sa(Ad[:, j], 'f') for j in range(n)])                                     # T = I - M^{-1} A
    K = Qb @ T @ Q; Kk = np.linalg.matrix_power(K, k); Tk = np.linalg.matrix_power(T, k)               # CR propagator, K^k
    G = Qb @ T @ P; Pt = [P]                                                                           # P(tau) = P + Q sum K^{l-1} Qb T P
    for l in range(1, k + 1): Pt.append(Pt[-1] + Q @ np.linalg.matrix_power(K, l - 1) @ G)
    RA = R @ Ad; grid = {}
    for t in range(k + 1):
        for s in range(k + 1):                       # nonzero spectrum of (I - P_s A_t^{-1} RA) Q K^k Qb = that of K^k Qb (I - ...) Q
            M = Qb @ Q - Qb @ Pt[s] @ np.linalg.solve(RA @ Pt[t], RA @ Q); grid['%d%d' % (t, s)] = rho(Kk @ M)
    std0 = rho((I - P @ np.linalg.solve(RA @ P, RA)) @ Tk)                                             # row 1 (tau = 0, T^k form)
    PE, RE = ml.levels[0].P.toarray(), ml.levels[0].R.toarray()
    stdE = rho((I - PE @ np.linalg.solve(RE @ Ad @ PE, RE @ Ad)) @ Tk)                                 # pyamg's P, R with T^k
    o = dict(fam=fam, prob=prob, method=meth, m=m, k=k, nf=Q.shape[1], rhoK=rho(K), nK=float(np.linalg.norm(K, 2)),
             nKk=float(np.linalg.norm(Kk, 2)), rhoKk=rho(Kk), grid=grid, std0=std0, stdE=stdE, cond=float(np.linalg.cond(np.hstack([P, Q]))))
    open(out, 'a').write(json.dumps(o) + '\n'); print(meth, fam, prob, 'rhoK^k %.3f' % o['rhoKk'], 'kk %.3f' % grid['%d%d' % (k, k)], 'stdE %.3f' % stdE, flush=True)
