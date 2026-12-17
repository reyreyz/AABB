"""Flow of P and R towards the optimal subspaces, on the problems of fig:tg:propagator. Dense, T = one forward line-block
GS sweep (F first), Ahat = M A.  Stationary duals: Q, Pbar fixed for P; Qbar, Rbar fixed for R.
  P(tau+1) = P + Q(tau) sum_{l=0}^{eta} (Qbar(tau) T Q)^l Qbar(tau) T P,   Qbar(tau) = Q^+ (I - P(tau) Pbar)   [eq. 4.2]
  R(tau+1) = R - R Ahat Q(tau) sum_{l=0}^{eta} (Qbar T Q(tau))^l Qbar,     Q(tau) = (I - Rbar R(tau)) Qbar^+
  (eta = -1: the limit, (Qbar Ahat Q)^{-1}).
Measured per tau:
  sP, sR : sin of the largest principal angle between span P(tau) (row space of R(tau)) and the right (left) invariant
           subspace of T for the n_c eigenvalues of largest |lambda|  (the optimal subspace of Sec. 4)
  sPq, sRq: the same for the slowest n_c/4 eigenvectors (containment)
  raq   : ||R(tau) Ahat Q_P(tau)||_2 / ||R(tau) Ahat||_2, Q_P(tau) = Q (I - ...) the complement of the P flow: we use the
          pair (P(tau), R(tau)) and Q completing P(tau): R Ahat Q = 0 is the semi-Markovian condition
  crP, crR: ||(Qbar(tau) T Q)^k||_2 and ||(Qbar T Q(tau))^k||_2
usage: python flow_opt.py m eta steps k"""
import sys, os, json, numpy as np, scipy.sparse as sp, scipy.linalg as sl
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import ml_twin as MT, ml_twin_run as R
from flow_fig2 import elements
ORD = os.environ.get('FLOWORD', 'lam')   # 'lam': largest |lambda(T)|; 'mu': smallest |1 - lambda| (smallest |eig(Ahat)|)
CASES = [('rsrecirc', 'F3 convdiff', 'recirc eps1e-04', 'RS'), ('rsheat', 'F5 heatflux', 'eps1e-06', 'RS'),
         ('saaniso', 'F1 aniso', 'eps1e-02 th0.39', 'SA'), ('pwaniso', 'F1 aniso', 'eps1e-02 th0.39', 'PW')]


def sin_angle(X, V):
    Ux = sl.orth(X); Uv = sl.orth(V); return float(min(1.0, np.linalg.norm(Uv - Ux @ (Ux.conj().T @ Uv), 2)))


def series(K, eta):
    if eta < 0: return np.linalg.inv(np.eye(K.shape[0]) - K)
    S = np.eye(K.shape[0]); X = np.eye(K.shape[0])
    for _ in range(eta): X = K @ X; S = S + X
    return S


def run(A, meth, eta, steps, k):
    P, Rm, Q, Pbar = elements(A, meth); n = A.shape[0]; I = np.eye(n); nc = P.shape[1]
    ap = MT.paired_solver(sp.csr_matrix(A), sp.csr_matrix(Q)); M = np.column_stack([ap(I[:, j], 'f') for j in range(n)])
    Ah = M @ A.toarray(); T = I - Ah
    lam, VL, VR = sl.eig(T, left=True); o = np.argsort(np.abs(1 - lam)) if ORD == 'mu' else np.argsort(-np.abs(lam)); lam = lam[o]; VR = VR[:, o]; VL = VL[:, o]
    Vr, Vl = VR[:, :nc], VL[:, :nc]; q = max(1, nc // 4); Vrq, Vlq = VR[:, :q], VL[:, :q]
    Qp = np.linalg.solve(Q.T @ Q, Q.T)                                   # Q^+
    Qb0 = Qp @ (I - P @ Pbar)                                            # fixed Qbar for the R flow (Qbar P = 0, Qbar Q = I)
    Qbp = Qb0.T @ np.linalg.inv(Qb0 @ Qb0.T)                             # Qbar^+
    Rbar = P @ np.linalg.inv(Rm @ P)                                     # fixed Rbar: R Rbar = I
    Rbar = Rbar - Qbp @ (Qb0 @ Rbar)                                     # Qbar Rbar = 0
    Rbar = Rbar @ np.linalg.inv(Rm @ Rbar)
    rows = []; Pt, Rt = P.copy(), Rm.copy()
    for t in range(steps + 1):
        Qb = Qp @ (I - Pt @ Pbar); KP = Qb @ T @ Q                        # P flow: Qbar(tau)
        Qt = (I - Rbar @ Rt) @ Qbp; KR = Qb0 @ T @ Qt                     # R flow: Q(tau)
        Qc = (I - Pt @ np.linalg.solve(Rt @ Pt, Rt)) @ Q                  # complement of P(tau) in the kernel of R(tau)... for RAQ
        RA = Rt @ Ah
        row = dict(t=t, sP=sin_angle(Pt, Vr), sR=sin_angle(Rt.conj().T, Vl), sPq=sin_angle(Pt, Vrq), sRq=sin_angle(Rt.conj().T, Vlq),
                   raq=float(np.linalg.norm(RA @ Qt, 2) / np.linalg.norm(RA, 2)),
                   crP=float(np.linalg.norm(np.linalg.matrix_power(KP, k), 2)), crR=float(np.linalg.norm(np.linalg.matrix_power(KR, k), 2)),
                   rhoP=float(np.abs(np.linalg.eigvals(KP)).max()), rhoR=float(np.abs(np.linalg.eigvals(KR)).max()))
        rows.append(row)
        if t == steps or not all(np.isfinite(v) for v in row.values()) or np.abs(Pt).max() > 1e8 or np.abs(Rt).max() > 1e8: break
        Pt = Pt + Q @ (series(KP, eta) @ (Qb @ T @ Pt)) if eta >= 0 else Pt - Q @ np.linalg.solve(Qb @ Ah @ Q, Qb @ Ah @ Pt)
        Rt = Rt - (Rt @ Ah @ Qt) @ series(KR, eta) @ Qb0 if eta >= 0 else Rt - Rt @ Ah @ Qt @ np.linalg.solve(Qb0 @ Ah @ Qt, Qb0)
    return dict(nc=nc, n=n, lam_nc=float(abs(lam[nc - 1])), lam_nc1=float(abs(lam[nc])), rows=rows)


if __name__ == '__main__':
    m, eta, steps, k = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); out = {}
    for tag, fam, name, meth in CASES:
        g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw)); o = run(A, meth, eta, steps, k); out[tag] = o
        r = o['rows']
        print(tag, 'gap |l_nc| %.3f |l_nc+1| %.3f' % (o['lam_nc'], o['lam_nc1']), 'steps', len(r) - 1, flush=True)
        for row in r[::max(1, len(r) // 6)] + [r[-1]]:
            print('   t %2d sP %.2e sR %.2e sPq %.2e sRq %.2e raq %.2e crP %.2e crR %.2e rhoP %.3f rhoR %.3f' % tuple(
                row[q] for q in ('t', 'sP', 'sR', 'sPq', 'sRq', 'raq', 'crP', 'crR', 'rhoP', 'rhoR')), flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(__file__), 'flow_opt_%s_m%d_eta%d.json' % (ORD, m, eta)), 'w'))
