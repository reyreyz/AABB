"""Check: the cycle of nm.TwoLevel (Algorithm 3.1) equals the closed-form propagator
E = (I - P'(R~ A P')^{-1} R~ A) Q K^k Qbar   (R~ = R for the 'A' form, R M^{-1} for 'Ahat'),
and the Markovian references equal (I - Pi) T^k.  Small grids, dense."""
import numpy as np, scipy.sparse as sp, nm, ml_twin_run as R
CASES = [('F3 convdiff', 'recirc eps1e-04', 'RS'), ('F1 aniso', 'eps1e-04 th0.39', 'RS'), ('F2 jump', 'checker c1e+02', 'AIR'),
         ('F1 aniso', 'eps1e-02 th0.39', 'SA'), ('F2 jump', 'lognormal c1e+02', 'UA'), ('F3 convdiff', 'recirc eps1e+00', 'PW')]
m = 16
for fam, name, meth in CASES:
    g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw)); n = A.shape[0]; I = np.eye(n)
    for k in (1, 3):
        for form in ('A', 'Ahat'):
            tl = nm.TwoLevel(A, meth, k, form); lv = tl.lv; z = np.zeros(n)
            Emap = lambda kind: np.column_stack([tl.cycle(kind)(I[:, j], z) for j in range(n)])
            Qd = lv.Qy(np.eye(len(lv.F))); Qb = lv.Qbar(I); Kd = lv.Qbar(lv.T(Qd)); Td = lv.T(I)
            Rt = lv.R.toarray() if form == 'A' else lv.R @ lv.sa(I, 'f')
            Pi = lambda P: P @ np.linalg.solve(Rt @ A @ P, Rt @ A.toarray())
            Ef = (I - Pi(lv.P)) @ Qd @ np.linalg.matrix_power(Kd, k) @ Qb
            Tk = np.linalg.matrix_power(Td, k)
            dNM = abs(Emap('NM') - Ef).max(); dMs = abs(Emap('Ms') - (I - Pi(lv.P)) @ Tk).max()
            dMp = abs(Emap('Mp') - (I - Pi(lv.PE.toarray())) @ Tk).max()
            rho = lambda E: max(abs(np.linalg.eigvals(E)))
            print('%-4s %-18s k=%d %-4s |E_alg-E_formula| NM %.1e Ms %.1e Mp %.1e   rho NM %.3f Ms %.3f Mp %.3f   duality %.1e'
                  % (meth, name, k, form, dNM, dMs, dMp, rho(Ef), rho(Emap('Ms')), rho(Emap('Mp')),
                     abs(np.vstack([lv.Pbar(I), Qb]) @ np.hstack([lv.X.toarray(), Qd]) - I).max()), flush=True)
