"""Aggregation twins with complement-block relaxation M (the aggregation analogue of F-relaxation).
M_cb = sum_a  Z_a (Z_a^T A_aa Z_a)^-1 Z_a^T   (Z_a: orthonormal basis of span(T_a)^perp on aggregate a)
M_bj = w sum_a A_aa^-1                         (aggregate block Jacobi)
M_j  = w D^-1                                  (point Jacobi, reference)"""
import numpy as np, scipy.sparse as sp, pyamg, warnings, sys
import emap_problems as PP
from agg_diag import rho, cgc, sgs, flow
warnings.filterwarnings('ignore')


def blocks(A, AggOp, T, kind):
    n = A.shape[0]; M = np.zeros((n, n)); agg = AggOp.tocsc()
    for a in range(agg.shape[1]):
        idx = agg.indices[agg.indptr[a]:agg.indptr[a + 1]]
        Aaa = A[np.ix_(idx, idx)]
        if kind == 'bj': M[np.ix_(idx, idx)] = np.linalg.inv(Aaa)
        else:
            Ta = T[idx][:, T[idx].any(axis=0)]                  # local tentative columns (null-space pieces)
            Qf, _ = np.linalg.qr(np.c_[Ta, np.eye(len(idx))]); Z = Qf[:, Ta.shape[1]:len(idx)]
            if Z.shape[1]: M[np.ix_(idx, idx)] = Z @ np.linalg.solve(Z.T @ Aaa @ Z, Z.T)
    return M


def run(name, A, agg='standard'):
    A = sp.csr_matrix(A); Ad = A.toarray(); n = A.shape[0]; I = np.eye(n); d = Ad.diagonal()
    ml = pyamg.smoothed_aggregation_solver(A, max_levels=2, max_coarse=1, keep=True, aggregate=agg)
    L = ml.levels[0]; T = L.T.toarray(); Psa = L.P.toarray(); nc = T.shape[1]; Pd = T.T
    S = sgs(Ad); print('==', name, 'n=%d nc=%d (%.1f/agg)' % (n, nc, n / nc), ' SA(sGS) %.3f' % rho(S @ cgc(Ad, Psa, Psa.T) @ S))
    lam = rho(np.diag(1 / d) @ Ad)
    Ms = {'jac': np.diag(4 / (3 * lam) / d), 'cb': blocks(Ad, L.AggOp, T, 'cb')}
    Mbj = blocks(Ad, L.AggOp, T, 'bj'); Ms['bj'] = Mbj / rho(Mbj @ Ad) * 4 / 3
    for mk, M in Ms.items():
        J = I - M @ Ad; cr = rho((I - T @ Pd) @ J)
        line = '  M=%-4s CR(T)=%.3f |' % (mk, cr)
        for k, s in ((0, 0), (1, 1), (2, 1), (2, 2)):
            P1 = T if s == 0 else flow(Ad, T, Pd, M, k, s); Jp = I - (I - P1 @ Pd) @ M @ Ad
            line += ' k%ds%d %.3f' % (k, s, rho(Jp @ cgc(Ad, P1, P1.T) @ Jp))
        print(line, flush=True)


if __name__ == '__main__':
    m = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    run('poisson', pyamg.gallery.poisson((m, m)))
    run('aniso 1e-2 pi/8', PP.aniso(m, eps=1e-2, theta=np.pi / 8))
    run('aniso 1e-4 0', PP.aniso(m, eps=1e-4, theta=0.0))
    run('jump checker', PP.jump(m))
    run('lognormal', PP.jump(m, layout='lognormal'))
