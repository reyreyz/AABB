"""Mock cycle: our two-grid cycle exactly as run (RBCYCLE=tpt RBTPT=theory RBPAIR=ff RBFMODE=path; level-0 P, R, filtered A_sigma
from TwinML, exact coarse solve) against the same cycle with each complement sweep T'_f = I - Q L_Q^{-1} Q^T A replaced by the
theory's complement relaxation Q K Qb, K = Qb T_f Q ([Pb; Qb] = [P0 Q]^{-1}, T_f the paired forward line-block GS on A).
  actual: E = T_b T_f C T'_f^2   (AIR: C T'_f)       mock: E = T_b T_f C (Q K Qb)^2   (AIR: C Q K Qb)
Dense, the 24 pairs of the rate study, m = 32.  usage: RBCYCLE=tpt RBTPT=theory RBPAIR=ff RBFMODE=path python mock_cycle.py out.jsonl [m]"""
import os, sys, json, numpy as np, scipy.sparse as sp
import ml_twin as MT, ml_twin_run as RR, twogrid as TG, pyamg
CASES = [('F1 aniso', 'eps1e+00 th0.00', 'PW'), ('F1 aniso', 'eps1e-02 th0.39', 'SA'), ('F1 aniso', 'eps1e-04 th0.39', 'AIR'), ('F1 aniso', 'eps1e-04 th0.39', 'RS'),
 ('F1 aniso', 'eps1e-04 th0.39', 'RSd'), ('F1 aniso', 'eps1e-04 th0.79', 'RS'), ('F1 aniso', 'eps1e-04 th0.79', 'RSd'), ('F2 jump', 'checker c1e+02', 'AIR'),
 ('F2 jump', 'checker c1e+02', 'SA'), ('F2 jump', 'checker c1e+02', 'UA'), ('F2 jump', 'checker c1e+06', 'AIR'), ('F2 jump', 'checker c1e+06', 'SA'),
 ('F2 jump', 'layers c1e+02', 'AIR'), ('F2 jump', 'lognormal c1e+02', 'UA'), ('F3 convdiff', 'const eps1e+00', 'PW'), ('F3 convdiff', 'const eps1e+00', 'UA'),
 ('F3 convdiff', 'recirc eps1e+00', 'PW'), ('F3 convdiff', 'recirc eps1e-04', 'PW'), ('F3 convdiff', 'recirc eps1e-04', 'RS'), ('F3 convdiff', 'recirc eps1e-04', 'RSd'),
 ('F3 convdiff', 'recirc eps1e-04', 'SA'), ('F4 transport', 'jump', 'UA'), ('F5 heatflux', 'eps1e-03', 'RS'), ('F5 heatflux', 'eps1e-03', 'RSd')]
out = sys.argv[1]; m = int(sys.argv[2]) if len(sys.argv) > 2 else 32
rho = lambda X: float(np.abs(np.linalg.eigvals(X)).max())
for fam, prob, meth in CASES:
    g, kw = RR.G[fam][prob]; A = sp.csr_matrix(g(m, **kw)); n = A.shape[0]; I = np.eye(n)
    TW = MT.TwinML(A, meth, max_levels=2, afilt=0.005, fmode='path'); lv = TW.L[0]
    def op(kind, d):                                           # dense matrix of one smoothing step (b = 0): x <- S x
        return np.column_stack([TW._sm(lv, (kind, d), I[:, j], np.zeros(n)) for j in range(n)])
    Ac = TW.Acoarse.toarray(); P, R = lv['P'].toarray(), lv['R'].toarray(); Ad = A.toarray()
    C = I - P @ np.linalg.solve(Ac, R @ Ad)                     # coarse correction with the (filtered) coarse operator, exact solve
    ml = TG.ml_E(A, meth) if meth not in ('SA', 'UA') else pyamg.smoothed_aggregation_solver(A, B=np.ones((n, 1)), max_levels=2, max_coarse=1,
          keep=True, coarse_solver='splu', **({} if meth == 'SA' else dict(smooth=None)))
    Q, P0, _, _ = MT.complement_B(A, meth, ml, np.ones(n)); Q, P0 = Q.toarray(), P0.toarray()
    assert np.abs(Q - lv['Q'].toarray()).max() == 0             # same Q as the run
    Qb = np.linalg.inv(np.hstack([P0, Q]))[P0.shape[1]:]
    Tf, Tb, Tq = op('a', 'f'), op('a', 'b'), op('q', 'f'); K = Qb @ Tf @ Q; QKQ = Q @ K @ Qb
    if meth == 'AIR': Ea, Em = C @ Tq, C @ QKQ
    else: Ea, Em = Tb @ Tf @ C @ Tq @ Tq, Tb @ Tf @ C @ QKQ @ QKQ
    o = dict(fam=fam, prob=prob, method=meth, m=m, rho_actual=rho(Ea), rho_mock=rho(Em), dE=float(np.linalg.norm(Ea - Em, 2)),
             nEa=float(np.linalg.norm(Ea, 2)), dT=float(np.linalg.norm(Tq - QKQ, 2)), dK=float(np.abs(Qb @ Tq @ Q - K).max()))
    open(out, 'a').write(json.dumps(o) + '\n')
    print('%-4s %-12s %-18s rho actual %.4f mock %.4f  |Ea-Em| %.3f (|Ea| %.3f)  |T\'-QKQb| %.3f  |Qb T\' Q - K| %.1e' % (
        meth, fam, prob, o['rho_actual'], o['rho_mock'], o['dE'], o['nEa'], o['dT'], o['dK']), flush=True)
