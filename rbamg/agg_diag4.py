"""Sparse realisations of the GS-aggregation twin (dense check, n~576).
flowM: M used in the flow (jac / gs, with relative column truncation 'drop' after each step)
smoother: M' = (I - P' T^T) M_gs pre;  post = forward ('f') or backward ('b': (D+U)^-1)."""
import numpy as np, scipy.sparse as sp, pyamg, warnings, sys
import emap_problems as PP
from agg_diag import rho, cgc, sgs
warnings.filterwarnings('ignore')


def coldrop(X, tol):
    mx = np.abs(X).max(axis=0, keepdims=True); return np.where(np.abs(X) >= tol * mx, X, 0.0)


def flowd(A, P, Pd, M, k, steps, drop):
    I = np.eye(A.shape[0]); Tm = I - M @ A
    for _ in range(steps):
        Q = I - P @ Pd; S = P.copy(); X = P.copy()
        for _ in range(k):
            X = Q @ (Tm @ X)
            if drop: X = coldrop(X, drop); X = X - P @ (Pd @ X)     # keep Pd X = 0 (exact left inverse kept)
            S = S + X
        if drop: D = coldrop(S - P, drop); S = P + D - P @ (Pd @ D)
        P = S
    return P


def run(name, A):
    A = sp.csr_matrix(A); Ad = A.toarray(); n = A.shape[0]; I = np.eye(n); d = Ad.diagonal()
    ml = pyamg.smoothed_aggregation_solver(A, max_levels=2, max_coarse=1, keep=True)
    L = ml.levels[0]; T = L.T.toarray(); Psa = L.P.toarray(); nc = T.shape[1]; Pd = T.T
    S = sgs(Ad); print('== %s n=%d nc=%d  SA(sGS)=%.3f  nnzP_sa/nnzA=%.2f' % (name, n, nc, rho(S @ cgc(Ad, Psa, Psa.T) @ S), (Psa != 0).sum() / A.nnz))
    lam = rho(np.diag(1 / d) @ Ad); Mj = np.diag(4 / (3 * lam) / d); Mf = np.linalg.inv(np.tril(Ad)); Mb = np.linalg.inv(np.triu(Ad))
    for fl, Mfl in (('jac', Mj), ('gs', Mf)):
        for drop in (0.0, 0.02, 0.05, 0.1):
            if fl == 'jac' and drop not in (0.0, 0.05): continue
            for k, s in ((1, 1), (2, 1), (2, 2)):
                P1 = flowd(Ad, T, Pd, Mfl, k, s, drop); C = cgc(Ad, P1, P1.T)
                Jf = I - (I - P1 @ Pd) @ Mf @ Ad; Jb = I - (I - P1 @ Pd) @ Mb @ Ad
                print('  flow %-3s drop %.2f k%ds%d  nnzP/nnzA=%.2f | post f %.3f | post b %.3f' % (
                    fl, drop, k, s, (np.abs(P1) > 0).sum() / A.nnz, rho(Jf @ C @ Jf), rho(Jb @ C @ Jf)), flush=True)


if __name__ == '__main__':
    m = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    run('poisson', pyamg.gallery.poisson((m, m)))
    run('aniso 1e-2 pi/8', PP.aniso(m, eps=1e-2, theta=np.pi / 8))
