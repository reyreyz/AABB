"""Flow of P and R to the optimal subspaces with the coarse dimension n_c at a spectral gap of T.
Problems and T as in flow_opt.py (one forward line-block GS sweep, Ahat = M A).  Coarse space:
  n_c = argmin_{n/32 <= j <= n/4} |lambda_{j+1}| / |lambda_j|   (eigenvalues of T by decreasing modulus)
  C points by QR with column pivoting of a real basis of the optimal right subspace V_c (so that Pbar V_c is invertible)
  start (4.3): P(0) = E_C, R(0) = E_C^T, Q = E_F, Pbar = E_C^T, Qbar = E_F^T, Rbar = E_C.
Flows (stationary duals):
  P(tau+1) = P + Q sum_{l=0}^{eta} (Qbar(tau) T Q)^l Qbar(tau) T P,     Qbar(tau) = Q^T (I - P Pbar)
  R(tau+1) = R - R Ahat Q(tau) sum_{l=0}^{eta} (Qbar T Q(tau))^l Qbar,   Q(tau) = (I - Rbar R) Qbar^T
  eta = -1: the limit (inverse subspace iteration).
Per tau: sin angle(span P, V_c), sin angle(row R, W_c), ||R Ahat Q(tau)|| / ||R Ahat||, ||(Qbar(tau) T Q)^k||, ||(Qbar T Q(tau))^k||.
usage: python flow_gap.py m steps k eta1,eta2,..."""
import sys, os, json, numpy as np, scipy.sparse as sp, scipy.linalg as sl
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import ml_twin as MT, ml_twin_run as R
from flow_opt import CASES as _C, sin_angle, series

JAC = float(os.environ.get('FLOWJAC', '0'))
CASES = [c for c in _C if c[0] != 'pwaniso' and c[0] in os.environ.get('FLOWTAGS', c[0]).split(',')]   # P(0) = E_C: the method no longer matters, PW and SA aniso. are the same operator


def setup(A):
    n = A.shape[0]; I = np.eye(n)
    def tmat(Fs):                                                       # T = I - M A, line GS with F points first (paired)
        if JAC > 0: Ah = JAC * A.toarray() / A.diagonal()[:, None]; return Ah, I - Ah      # FLOWJAC=omega: point Jacobi
        ap = MT.paired_solver(sp.csr_matrix(A), sp.csr_matrix(I[:, Fs])); M = np.column_stack([ap(I[:, j], 'f') for j in range(n)])
        Ah = M @ A.toarray(); return Ah, I - Ah
    def spec(T):
        lam, VL, VR = sl.eig(T, left=True); o = np.argsort(-np.abs(lam)); return lam[o], VL[:, o], VR[:, o]
    ap0 = MT.line_solver(sp.csr_matrix(A)); T0 = (I - JAC * A.toarray() / A.diagonal()[:, None]) if JAC > 0 else I - np.column_stack([ap0(I[:, j], 'f') for j in range(n)]) @ A.toarray()
    lam, VL, VR = spec(T0); a = np.abs(lam); js = np.arange(max(2, n // 32), n // 4)
    nc = int(js[np.argmin(a[js] / a[js - 1])])                         # cut between j-1 and j: n_c = j
    for it in range(3):                                                 # C by pivoted QR of the optimal subspace; T paired with C/F
        B = sl.orth(np.hstack([VR[:, :nc].real, VR[:, :nc].imag]))[:, :nc]
        _, _, piv = sl.qr(B.T, pivoting=True); C = np.sort(piv[:nc]); F = np.setdiff1d(np.arange(n), C)
        Ah, T = tmat(F); lam, VL, VR = spec(T); a = np.abs(lam)
    return dict(n=n, I=I, Ah=Ah, T=T, nc=nc, C=C, F=F, Vr=VR[:, :nc], Vl=VL[:, :nc], lam_nc=float(a[nc - 1]), lam_nc1=float(a[nc]))


def run(S, eta, steps, k):
    n, I, Ah, T, C, F = S['n'], S['I'], S['Ah'], S['T'], S['C'], S['F']
    EC, EF = I[:, C], I[:, F]; P, Rm, Q, Pbar, Qb0, Rbar = EC.copy(), EC.T.copy(), EF, EC.T, EF.T, EC
    rows = []
    for t in range(steps + 1):
        Qb = Q.T @ (I - P @ Pbar); KP = Qb @ T @ Q
        Qt = (I - Rbar @ Rm) @ Qb0.T; KR = Qb0 @ T @ Qt; RA = Rm @ Ah
        row = dict(t=t, sP=sin_angle(P, S['Vr']), sR=sin_angle(Rm.conj().T, S['Vl']),
                   raq=float(np.linalg.norm(RA @ Qt, 2) / np.linalg.norm(RA, 2)), raqa=float(np.linalg.norm(RA @ Qt, 2)), nRA=float(np.linalg.norm(RA, 2)), RRbar=float(np.linalg.norm(Rm @ Rbar - np.eye(Rbar.shape[1]))),
                   crP=float(np.linalg.norm(np.linalg.matrix_power(KP, k), 2)), crP1=float(np.linalg.norm(KP, 2)), crPk=[float(np.linalg.norm(np.linalg.matrix_power(KP, j), 2)) for j in range(1, 17)], crR=float(np.linalg.norm(np.linalg.matrix_power(KR, k), 2)))
        rows.append(row)
        if t == steps or not all(np.isfinite(v) for v in row.values() if not isinstance(v, list)) or max(np.abs(P).max(), np.abs(Rm).max()) > 1e8: break
        P = P + Q @ (series(KP, eta) @ (Qb @ T @ P)) if eta >= 0 else P - Q @ np.linalg.solve(Qb @ Ah @ Q, Qb @ Ah @ P)
        Rm = Rm - (Rm @ Ah @ Qt) @ series(KR, eta) @ Qb0 if eta >= 0 else Rm - Rm @ Ah @ Qt @ np.linalg.solve(Qb0 @ Ah @ Qt, Qb0)
    return rows


if __name__ == '__main__':
    m, steps, k = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); etas = [int(e) for e in sys.argv[4].split(',')]; out = {}
    for tag, fam, name, meth in CASES:
        g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw)); S = setup(A)
        out[tag] = dict(n=S['n'], nc=S['nc'], lam_nc=S['lam_nc'], lam_nc1=S['lam_nc1'], runs={})
        print(tag, 'n', S['n'], 'n_c', S['nc'], '|l_nc| %.4f |l_nc+1| %.4f ratio %.3f' % (S['lam_nc'], S['lam_nc1'], S['lam_nc1'] / S['lam_nc']), flush=True)
        for e in etas:
            r = run(S, e, steps, k); out[tag]['runs'][str(e)] = r; z = r[-1]
            print('   eta %2d steps %2d  sP %.1e sR %.1e raq %.1e crP %.1e crR %.1e' % (e, z['t'], z['sP'], z['sR'], z['raq'], z['crP'], z['crR']), flush=True)
        json.dump(out, open(os.path.join(os.path.dirname(__file__), 'flow_gap_%s_m%d.json' % ('jac' if JAC > 0 else 'gs', m)), 'w'))
