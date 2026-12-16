"""Flow (4.2) of P and R on the five problems of Fig. 2, with the Fig. 2 relaxation T = I - M A (one forward line-block GS
sweep on A).  Dense, small m.  Q = Q(0) and Pbar = Pbar(0) fixed (stationary duals), Qbar(tau) = Q^+ (I - P(tau) Pbar),
Q^+ = (Q^T Q)^{-1} Q^T, so that Qbar Q = I and Qbar P(tau) = 0.
  P(tau+1) = P + Q sum_{l=1}^{eta} (Qbar T Q)^{l-1} Qbar T P              (right, T)
  R(tau+1) = R + R T Q(tau) sum_{l=1}^{eta} (Qbar T Q(tau))^{l-1} Qbar   (Neumann series of Rtilde = R(I - Ahat Q (Qbar Ahat Q)^-1 Qbar))
  with Qbar = Q^+ fixed and Q(tau) = (I - Rbar R(tau)) Qbar^T (Qbar Qbar^T)^{-1}, Rbar fixed with R(0) Rbar = I, Qbar Rbar = 0,
  so that R(tau) Q(tau) = 0 and Qbar Q(tau) = I: the left mirror of the P flow; only T (Ahat), no transpose.
Measured: sin of the largest principal angle between span P(tau) and the slowest right invariant subspace of T
(n_c eigenvalues of largest |lambda|), same for R^T and the left subspace; two-grid factor rho(T^k (I - P(RAhatP)^-1 RAhat))
with Ahat = M A, against the optimal |lambda_{nc+1}|^k.
usage: python flow_fig2.py m eta steps"""
import sys, os, json, numpy as np, scipy.sparse as sp, scipy.linalg as sl
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import ml_twin as MT, ml_twin_run as R, twogrid as TG, pyamg

csr = sp.csr_matrix
CASES = [('rsrecirc', 'F3 convdiff', 'recirc eps1e-04', 'RS'), ('rsheat', 'F5 heatflux', 'eps1e-06', 'RS'),
         ('airaniso', 'F1 aniso', 'eps1e-02 th0.39', 'AIR'), ('sachk', 'F2 jump', 'checker c1e+06', 'SA'),
         ('pwaniso', 'F1 aniso', 'eps1e-02 th0.39', 'PW')]


def elements(A, meth):
    """tentative P0, R0 and the complement Q, Pbar as in the Fig. 2 runs (pyamg P/R for C/F, tentative for aggregation)"""
    B = np.ones(A.shape[0])
    ml = TG.ml_E(A, meth) if meth not in ('SA', 'UA') else pyamg.smoothed_aggregation_solver(
        A, B=B.reshape(-1, 1), max_levels=2, max_coarse=1, keep=True, coarse_solver='splu', **({} if meth == 'SA' else dict(smooth=None)))
    Q, P0, R0, C = MT.complement_B(A, meth, ml, B)
    Pbar = TG.phi_of(Q, P0)
    if meth in ('RS', 'RSd', 'AIR'): P0, R0 = ml.levels[0].P, ml.levels[0].R
    return [np.asarray(csr(X).todense()) for X in (P0, R0, Q, Pbar)]


def flow_step(P, T, Q, Qp, Pbar, eta):
    Qb = Qp @ (np.eye(T.shape[0]) - P @ Pbar)                      # Qbar(tau): Qbar Q = I, Qbar P = 0
    K, G = Qb @ T @ Q, Qb @ T @ P
    if eta == 0: return P + Q @ np.linalg.solve(np.eye(K.shape[0]) - K, G)     # eta = infinity: (Qbar Ahat Q)^{-1}
    S = G.copy(); X = G.copy()
    for _ in range(eta - 1): X = K @ X; S = S + X
    return P + Q @ S


def flow_step_R(Rm, T, Qb, Qbp, Rbar, eta):
    Qt = (np.eye(T.shape[0]) - Rbar @ Rm) @ Qbp                    # Q(tau): R Q = 0, Qbar Q = I
    K, G = Qb @ T @ Qt, Rm @ T @ Qt
    if eta == 0: return Rm + np.linalg.solve((np.eye(K.shape[0]) - K).T, G.T).T @ Qb
    S = G.copy(); X = G.copy()
    for _ in range(eta - 1): X = X @ K; S = S + X
    return Rm + S @ Qb


def contain(X, V):                                                # sin of the angle by which span X misses span V
    Ux = sl.orth(X); Uv = sl.orth(V)
    return float(np.linalg.norm(Uv - Ux @ (Ux.conj().T @ Uv), 2))


def sin_angle(X, V):
    Ux = sl.orth(X); Uv = sl.orth(V)
    return float(np.linalg.norm(Uv - Ux @ (Ux.conj().T @ Uv), 2))


if __name__ == '__main__':
    m, eta, steps = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); k = 2
    out = {}
    for tag, fam, name, meth in CASES:
        g, kw = R.G[fam][name]; A = csr(g(m, **kw)); n = A.shape[0]; Ad = A.toarray()
        if os.environ.get('FLOWT') == 'jac':                                  # check: weighted Jacobi, omega = 0.5
            Ah = 0.5 * Ad / Ad.diagonal()[:, None]
        else:
            ap = MT.line_solver(A); Ah = ap(Ad, 'f')                         # T = I - M A, forward line-block GS
        T = np.eye(n) - Ah
        P0, R0, Q, Pbar = elements(A, meth); nc = P0.shape[1]; Qp = np.linalg.solve(Q.T @ Q, Q.T)
        lam, VL, VR = sl.eig(T, left=True); o = np.argsort(-abs(lam)); lam, VL, VR = lam[o], VL[:, o], VR[:, o]
        VRc, VLc = VR[:, :nc], VL[:, :nc]; opt = abs(lam[nc]) ** k
        oa = np.argsort(abs(1 - lam)); VRa, VLa = VR[:, oa[:nc]], VL[:, oa[:nc]]        # near-kernel of Ahat: smallest |mu|, mu = 1 - lambda
        Ea = np.linalg.matrix_power(T, k); Pa = VRa; Ra = VLa.conj().T
        opt_a = float(max(abs(np.linalg.eigvals(Ea - Pa @ np.linalg.solve(Ra @ Ah @ Pa, Ra @ Ah @ Ea)))))
        print(tag, '|lam| nc,nc+1: %.4f %.4f   |mu| nc,nc+1: %.4f %.4f' % (abs(lam[nc-1]), abs(lam[nc]), abs(1-lam[oa[nc-1]]), abs(1-lam[oa[nc]])), flush=True)
        Qb = Qp; Qbp = Qb.T @ np.linalg.inv(Qb @ Qb.T); D = np.eye(n) - Q @ Qp
        Rbar = D @ R0.T @ np.linalg.inv(R0 @ D @ R0.T)                   # R(0) Rbar = I, Qbar Rbar = 0
        J = [max(1, nc // 8), max(1, nc // 4), max(1, nc // 2)]
        def rho_tg(P, Rm):
            E = np.linalg.matrix_power(T, k) - P @ np.linalg.solve(Rm @ Ah @ P, Rm @ Ah @ np.linalg.matrix_power(T, k))
            return float(max(abs(np.linalg.eigvals(E))))
        P, Rm = P0.copy(), R0.copy(); rec = []
        for t in range(steps + 1):
            if not (np.isfinite(P).all() and np.isfinite(Rm).all()) or abs(P).max() > 1e8 or abs(Rm).max() > 1e8:
                print(tag, 'blew up at', t, abs(P).max(), abs(Rm).max(), flush=True); break
            rec.append(dict(t=t, sinP=sin_angle(P, VRc), sinR=sin_angle(Rm.T, VLc.conj()), sinPa=sin_angle(P, VRa), sinRa=sin_angle(Rm.T, VLa.conj()),
                            cP=[contain(P, VRa[:, :j]) for j in J], cR=[contain(Rm.T, VLa[:, :j].conj()) for j in J], rho=rho_tg(P, Rm)))
            if t < steps:
                P = flow_step(P, T, Q, Qp, Pbar, eta); Rm = flow_step_R(Rm, T, Qb, Qbp, Rbar, eta)
        print(tag, 'rho(QbTQ) %.3f' % max(abs(np.linalg.eigvals(Qp @ (np.eye(n) - P0 @ Pbar) @ T @ Q))), flush=True)
        out[tag] = dict(n=n, nc=nc, meth=meth, opt=opt, opt_a=opt_a, lam_c=float(abs(lam[nc - 1])), lam_f=float(abs(lam[nc])), rec=rec)
        print(tag, n, nc, 'opt %.3g / %.3g' % (opt, opt_a), ' '.join('%d:P%s R%s %.3f' % (r['t'], ','.join('%.0e' % v for v in r['cP']), ','.join('%.0e' % v for v in r['cR']), r['rho']) for r in rec[::max(1, steps // 6)]), flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(__file__), 'flow_fig2_%s_m%d_eta%d.json' % (os.environ.get('FLOWT', 'gs'), m, eta)), 'w'))
