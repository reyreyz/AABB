"""Expansion-term study on the Example 1 problems (upwind transport).

Basis [P Q0], P = [I; W0] (one-point W0), injection restriction, F-relaxation T_F = I - Q0 D_ff^{-1} Q0^T A.
Keeping the memory terms m < d_P of the expansion with nu smoothing sweeps gives (numerics, eq. twin-dP)
    E(nu, d_P) = (I - Pi(P'_{d_P})) T_F^nu,   P'_{d} = [I; W_d],   W_{j+1} = K W_j + H_0,
so d_P = 0 is the empty truncation M (with one-point W0) and d_P = nu is N.  d_P > nu keeps more interpolation
terms than smoothing sweeps (not an N any more, listed for completeness).

  two-grid : dense rho(E), ||E||_2, ||E^4||_2^(1/4) at m = 48, level-0 blocks exactly as the V-cycle builds them (filtered A for W and A_c)
  V-cycle  : ex1_build / ex1_cycle (the tutorial code), WU and cycles to 1e-10, b = A x_rand (seed 1), x0 = 0

usage: python ex1_terms.py out.jsonl [m_ml]
"""
import sys, json, warnings
import numpy as np, scipy.sparse as sp
warnings.filterwarnings('ignore')
from pyamg.strength import classical_strength_of_connection
from pyamg.classical.split import RS
from pyamg.classical.interpolate import one_point_interpolation
from pyamg.util.utils import filter_matrix_rows
from twin_amg_problems import upwind_2d, csr32
import ex1_build

PROBS = {   # name: (matrix, theta, filter tau) -- theta/tau of each problem's own configuration
    'stagnation':  (lambda m: upwind_2d(m, lambda x, y: (x, -y), 0.0), 0.25, 1e-4),
    'curved':      (lambda m: upwind_2d(m, lambda x, y: (1.0 + 0.5 * y, 0.5 * np.sin(np.pi * x)), 0.0), 0.25, 1e-4),
    'jump':        (lambda m: upwind_2d(m, lambda x, y: (np.where(y > 0, 1.0, -1.0), 0.3 + 0 * x), 1e-6), 0.25, 1e-4),
    'wind_neg':    (lambda m: upwind_2d(m, lambda x, y: (-y, -x), 1e-6), 0.25, 1e-4),
    'oscillating': (lambda m: upwind_2d(m, lambda x, y: (np.cos(y / 0.05), 0.1 + 0 * x), 1e-6), 0.5, 1e-3),
}
NUS = (1, 2, 3, 4, 6, 8)
DPS = (0, 1, 2, 3, 4, 6, 8)


def twogrid(A, theta, tau):
    """level-0 blocks as in ex1_build; returns rho(nu, dP) for the grid"""
    As = csr32(A.copy()); filter_matrix_rows(As, tau, diagonal=True, lump=True)
    S = classical_strength_of_connection(As, theta=theta, norm='min'); spl = RS(S, second_pass=True)
    C, F = np.flatnonzero(spl == 1), np.flatnonzero(spl == 0); nc, n = len(C), A.shape[0]
    W = sp.csr_array(one_point_interpolation(As, S, spl))[F].toarray()
    Ad, Asd = A.toarray(), As.toarray()                                   # cycle relaxes with A, builds P with As
    Aff, Afc, Acf, Acc = (Ad[np.ix_(F, F)], Ad[np.ix_(F, C)], Ad[np.ix_(C, F)], Ad[np.ix_(C, C)])
    sAff, sAfc, sAcf, sAcc = (Asd[np.ix_(F, F)], Asd[np.ix_(F, C)], Asd[np.ix_(C, F)], Asd[np.ix_(C, C)])
    dinv = 1 / np.diag(Asd)[F]
    Ap = np.block([[Acc, Acf], [Afc, Aff]])                               # A in the [C F] ordering
    TF = np.eye(n); TF[nc:, :] -= (1 / np.diag(Aff))[:, None] * Ap[nc:, :]   # T_F = I - Q0 D_ff^{-1} Q0^T A
    K = np.eye(len(F)) - dinv[:, None] * Aff                              # K = I - D_ff^{-1} A_ff (cycle's A)
    Ws = {0: W.copy()}
    for d in range(1, max(DPS) + 1):
        W = W - dinv[:, None] * (sAff @ W + sAfc); Ws[d] = W.copy()      # W_{j+1} = K W_j + H_0
    Tp = {0: np.eye(n)}
    for nu in range(1, max(NUS) + 1): Tp[nu] = TF @ Tp[nu - 1]
    out = {}
    for dP in DPS:
        P = np.vstack([np.eye(nc), Ws[dP]]); Ac = sAcc + sAcf @ Ws[dP]   # injection: A_c = A_cc + A_cf W
        CG = np.eye(n) - P @ np.linalg.solve(Ac, Ap[:nc, :])              # I - P A_c^{-1} R A,  R = [I 0]
        for nu in NUS:
            E = CG @ Tp[nu]; E2 = E @ E
            out[(nu, dP)] = (float(np.max(np.abs(np.linalg.eigvals(E)))), float(np.linalg.norm(E, 2)),
                             float(np.linalg.norm(E2 @ E2, 2) ** 0.25))          # rho, ||E||_2, ||E^4||_2^(1/4)
    rhoK = float(np.max(np.abs(np.linalg.eigvals(K))))
    return out, rhoK, nc / n


def vcycle(A, theta, tau, nu, dP):
    b = A @ np.random.default_rng(1).standard_normal(A.shape[0])
    try:
        H = ex1_build.build(A, theta=theta, W0='onepoint', dP=dP, pre='F' * nu, post='', filt=tau)
        cyc, wu, res = H.solve(b, tol=1e-10, maxiter=300)
        ok = res[-1] <= 1e-10
        return dict(wu=float(wu), cyc=int(cyc), ok=bool(ok), oc=float(H.operator_complexity()),
                    fac=float(res[-1] ** (1 / cyc)) if np.isfinite(res[-1]) and res[-1] > 0 else None)
    except Exception as e:
        return dict(err=str(e)[:80])


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[2] == 'tg':                         # two-grid only
        with open(sys.argv[1], 'a') as f:
            for name in sys.argv[3].split(','):
                mk, theta, tau = PROBS[name]; tg, rhoK, frac = twogrid(mk(48), theta, tau)
                f.write(json.dumps(dict(kind='tg2', prob=name, m=48, rhoK=rhoK, ncn=frac,
                                        tg={f'{nu},{d}': v for (nu, d), v in tg.items()})) + '\n')
        sys.exit()
    out = sys.argv[1]; m_ml = int(sys.argv[2]) if len(sys.argv) > 2 else 180
    names = sys.argv[3].split(',') if len(sys.argv) > 3 else list(PROBS)
    with open(out, 'a') as f:
        for name in names:
            mk, theta, tau = PROBS[name]
            tg, rhoK, frac = twogrid(mk(48), theta, tau)
            f.write(json.dumps(dict(kind='tg', prob=name, m=48, rhoK=rhoK, ncn=frac,
                                    rho={f'{nu},{d}': v for (nu, d), v in tg.items()})) + '\n'); f.flush()
            print(name, 'tg done', flush=True)
            A = mk(m_ml)
            for nu in NUS:
                for dP in DPS:
                    r = vcycle(A, theta, tau, nu, dP)
                    f.write(json.dumps(dict(kind='ml', prob=name, m=m_ml, nu=nu, dP=dP, **r)) + '\n'); f.flush()
            print(name, 'ml done', flush=True)
