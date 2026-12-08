"""Pairwise aggregation (Notay) twins, dense two-grid (n~576-1024).
M in {jac, gs, bgs (aggregate-block forward GS)}, twin: flow (4.5) from T with dual T^T (exact), M' = (I - P'T^T) M,
pre M', post M'^T-type (backward), R in {T^T (E's R), P'^T}. Compare PW two-grid with symmetric GS and SA."""
import numpy as np, scipy.sparse as sp, pyamg, warnings, sys
import emap_problems as PP
from agg_diag import rho, cgc, sgs, flow
warnings.filterwarnings('ignore')


def bgs_mats(Ad, agg):
    """forward/backward aggregate-block GS: M = (D_B + L_B)^-1 with block lower part (ordering = aggregate index)"""
    n = Ad.shape[0]; order = np.argsort(agg, kind='stable'); Pm = np.eye(n)[order]
    Ap = Pm @ Ad @ Pm.T; ag = agg[order]; same = ag[:, None] == ag[None, :]; low = ag[:, None] > ag[None, :]
    Lf = np.where(same | low, Ap, 0); Ub = np.where(same | ~low & ~same, Ap, 0)
    return Pm.T @ np.linalg.inv(Lf) @ Pm, Pm.T @ np.linalg.inv(Ub) @ Pm


def run(name, A):
    A = sp.csr_matrix(A); Ad = A.toarray(); n = A.shape[0]; I = np.eye(n); d = Ad.diagonal()
    ml = pyamg.aggregation.pairwise_solver(A, max_levels=2, max_coarse=1); P = ml.levels[0].P.toarray()
    T = P / np.sqrt((P ** 2).sum(0)); agg = np.argmax(P, axis=1); Pd = T.T
    S = sgs(Ad); out = 'PW(sGS) %.3f' % rho(S @ cgc(Ad, P, P.T) @ S)
    sa = pyamg.smoothed_aggregation_solver(A, max_levels=2, max_coarse=1, keep=True).levels[0].P.toarray()
    out += '  SA(sGS) %.3f' % rho(S @ cgc(Ad, sa, sa.T) @ S)
    print('== %s n=%d nc=%d  %s' % (name, n, P.shape[1], out))
    lam = rho(np.diag(1 / d) @ Ad)
    Mf_gs, Mb_gs = np.linalg.inv(np.tril(Ad)), np.linalg.inv(np.triu(Ad)); Mf_b, Mb_b = bgs_mats(Ad, agg)
    for mk, (Mf, Mb) in {'jac': (np.diag(4 / (3 * lam) / d),) * 2, 'gs': (Mf_gs, Mb_gs), 'bgs': (Mf_b, Mb_b)}.items():
        cr = rho((I - T @ Pd) @ (I - Mf @ Ad)); line = '  M=%-3s CR %.3f |' % (mk, cr)
        for k, s in ((0, 0), (1, 1), (2, 1), (2, 2)):
            P1 = T if s == 0 else flow(Ad, T, Pd, Mf, k, s)
            Jf = I - (I - P1 @ Pd) @ Mf @ Ad; Jb = I - (I - P1 @ Pd) @ Mb @ Ad
            line += ' k%ds%d RT %.3f RP %.3f' % (k, s, rho(Jb @ cgc(Ad, P1, T.T) @ Jf), rho(Jb @ cgc(Ad, P1, P1.T) @ Jf))
        print(line, flush=True)


if __name__ == '__main__':
    m = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    run('poisson', pyamg.gallery.poisson((m, m)))
    run('aniso2 pi/8', PP.aniso(m, eps=1e-2, theta=np.pi / 8))
    run('aniso4 0', PP.aniso(m, eps=1e-4, theta=0.0))
    run('lognormal', PP.jump(m, layout='lognormal'))
    run('heatflux', PP.heatflux(m, eps=1e-6))
