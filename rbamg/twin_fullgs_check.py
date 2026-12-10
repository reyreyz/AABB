"""Is the flowed cycle the Markovian twin of the non-Markovian two-level scheme with full Gauss-Seidel on A?
Dense check, ideal transfers (Q^T A P~ = 0, R A Q = 0), so the coarse correction is the projector Cc = Q Qbar onto range Q along range P~.
  NM   non-Markovian full GS, memory and noise exact:  E = Q (Qbar T Q)^k Qbar, i.e. Cc after every sweep (projected sweeps)
  M    Markovian full GS (one coarse correction, memory dropped):        E = T^2 Cc T^2
  F    complement point GS only (semi-Markovian):                         E = T_F^2 Cc T_F^2
  U    sweeps as used (A sweep + complement sweep, one coarse correction)
plus the factorisation Qbar T Q = (I + W M_cc A_cf)(I - M_ff A_ff) for full GS ordered F first.
usage: python twin_fullgs_check.py [m]"""
import sys, numpy as np, scipy.sparse as sp, twogrid as TG, emap_problems as PP
m = int(sys.argv[1]) if len(sys.argv) > 1 else 24
rho = lambda E: max(abs(np.linalg.eigvals(E)))
CASES = [('F1', 'eps1e+00 th0.00'), ('F1', 'eps1e-02 th0.39'), ('F1', 'eps1e-04 th0.39'), ('F2', 'checker c1e+06'),
         ('F3', 'recirc eps1e-04'), ('F5', 'eps1e-06')]
probs = {(f.split()[0], n): (g, kw) for f, P in PP.FAMILIES.items() for n, g, kw in P}
print('%-22s %-4s %8s %8s %8s %8s %8s %9s %9s' % ('problem', 'meth', 'rho_NM', 'rho_M', 'rho_F', 'rho_U', 'rho_SC', 'mem_A', 'ident'))
for key in CASES:
    g, kw = probs[key]; A = sp.csr_matrix(g(m, **kw)); n = A.shape[0]; Ad = A.toarray(); I = np.eye(n)
    for meth in ('RS', 'SA'):
        ml = TG.ml_E(A, meth); Q, P0, R0, _ = TG.complement(A, meth, ml, 'cf' if meth == 'RS' else 'r0')
        Q, P0, R0 = Q.toarray(), P0.toarray(), R0.toarray()
        S = Q.T @ Ad @ Q                                                    # A_ff = Q^T A Q
        Pt = P0 - Q @ np.linalg.solve(S, Q.T @ Ad @ P0)                     # P~ = (I - Q S^-1 Q^T A) P0      (Q^T A P~ = 0)
        Rt = R0 - np.linalg.solve(S.T, Q.T @ Ad.T @ R0.T).T @ Q.T            # R^ = R0 (I - A Q S^-1 Q^T)       (R^ A Q = 0)
        Cc = I - Pt @ np.linalg.solve(Rt @ Ad @ Pt, Rt @ Ad)                # coarse correction = Q Qbar
        Qbar = np.linalg.pinv(np.hstack([Pt, Q]))[Pt.shape[1]:]             # dual block of [P~ Q]
        assert np.allclose(Cc, Q @ Qbar, atol=1e-8)
        Tf = I - np.linalg.solve(np.tril(Ad), Ad); Tb = I - np.linalg.solve(np.triu(Ad), Ad)     # full GS on A, natural order
        Mf = Q @ np.linalg.solve(np.tril(S), Q.T); Mb = Q @ np.linalg.solve(np.triu(S), Q.T)
        TFf = I - Mf @ Ad; TFb = I - Mb @ Ad                                # complement sweeps, T_F = I - Q M_ff Q^T A
        r_nm = rho(Qbar @ Tb @ Q @ Qbar @ Tb @ Q @ Qbar @ Tf @ Q @ Qbar @ Tf @ Q)   # (Qbar T Q)^4, one Cc per sweep
        r_m = rho(Tb @ Tb @ Cc @ Tf @ Tf)                                    # one Cc per cycle
        r_f = rho(TFb @ TFb @ Cc @ TFf @ TFf)
        r_u = rho(Tb @ TFb @ Cc @ TFf @ Tf)                                  # as used for SPD
        mem = np.linalg.norm(Qbar @ (I - Tf) @ Pt, 2) / np.linalg.norm(Pt, 2)   # interpolation memory ||Qbar A^ P~||
        # F-first ordering: full GS = F-sweep then C-sweep;  Qbar T Q = (I + W M_cc A_cf)(I - M_ff A_ff)
        Fi = np.flatnonzero(Q.sum(1) > 0); Ci = np.setdiff1d(np.arange(n), Fi)
        if meth == 'RS':
            p = np.r_[Fi, Ci]; Ap = Ad[np.ix_(p, p)]; Tp = np.eye(n) - np.linalg.solve(np.tril(Ap), Ap)
            T1 = np.empty_like(Tp); T1[np.ix_(p, p)] = Tp                    # back to natural indexing
            Mff = np.linalg.inv(np.tril(Ad[np.ix_(Fi, Fi)])); Mcc = np.linalg.inv(np.tril(Ad[np.ix_(Ci, Ci)]))
            W = Pt[Fi]                                                       # P~ = [W; I] in (F, C) blocks (C rows of P~ = I)
            SC = np.eye(len(Fi)) + W @ Mcc @ Ad[np.ix_(Ci, Fi)]
            lhs = Qbar @ T1 @ Q; rhs = SC @ (np.eye(len(Fi)) - Mff @ Ad[np.ix_(Fi, Fi)])
            ident = np.abs(lhs - rhs).max(); rsc = rho(SC)
        else: ident = rsc = float('nan')
        print('%-22s %-4s %8.4f %8.4f %8.4f %8.4f %8.4f %9.2e %9.1e' % (key[0] + ' ' + key[1], meth, r_nm, r_m, r_f, r_u, rsc, mem, ident), flush=True)
