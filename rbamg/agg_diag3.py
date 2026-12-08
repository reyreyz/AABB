"""Which dual gives a good complement for aggregation?  Dense, n~576.
Duals (all exact left inverses of their start P0):
  Tt     : P0^dag = T^T,                                   P0 = T
  Tsm1/2 : P0^dag = T^T [I + B (I - T T^T)], B = S^j - I,  S = I - w D^-1 A,  P0 = T     (P0^dag T = I exactly)
  LSsa   : P0^dag = (Psa^T Psa)^-1 Psa^T,                  P0 = Psa  (dense; reference only)
twin: flow (4.5) k=2 steps s, M' = (I - P' P0^dag) M, E' = (I - M'A)^nu C (I - M'A)^nu."""
import numpy as np, scipy.sparse as sp, pyamg, warnings, sys
import emap_problems as PP
from agg_diag import rho, cgc, sgs, flow
warnings.filterwarnings('ignore')


def run(name, A):
    A = sp.csr_matrix(A); Ad = A.toarray(); n = A.shape[0]; I = np.eye(n); d = Ad.diagonal()
    ml = pyamg.smoothed_aggregation_solver(A, max_levels=2, max_coarse=1, keep=True)
    L = ml.levels[0]; T = L.T.toarray(); Psa = L.P.toarray(); nc = T.shape[1]
    S = sgs(Ad); base = rho(S @ cgc(Ad, Psa, Psa.T) @ S)
    lam = rho(np.diag(1 / d) @ Ad); Sj = I - 4 / (3 * lam) * np.diag(1 / d) @ Ad
    duals = {'Tt': (T.T, T), 'LSsa': (np.linalg.solve(Psa.T @ Psa, Psa.T), Psa)}
    for j in (1, 2, 4):
        B = np.linalg.matrix_power(Sj, j) - I; duals['Tsm%d' % j] = (T.T @ (I + B @ (I - T @ T.T)), T)
    Ms = {'jac': np.diag(4 / (3 * lam) / d), 'gs': np.linalg.inv(np.tril(Ad))}
    print('== %s n=%d nc=%d  SA(sGS)=%.3f' % (name, n, nc, base))
    for dk, (Pd, P0) in duals.items():
        assert np.abs(Pd @ P0 - np.eye(nc)).max() < 1e-8
        for mk, M in Ms.items():
            J = I - M @ Ad; line = '  %-5s M=%-3s' % (dk, mk)
            for k, s in ((2, 1), (2, 2), (3, 4)):
                P1 = flow(Ad, P0, Pd, M, k, s); Jp = I - (I - P1 @ Pd) @ M @ Ad
                C = cgc(Ad, P1, P1.T); line += ' | k%ds%d tw %.3f CR %.3f' % (k, s, rho(Jp @ C @ Jp), rho((I - P1 @ Pd) @ J))
            print(line, flush=True)


if __name__ == '__main__':
    m = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    run('poisson', pyamg.gallery.poisson((m, m)))
    run('aniso 1e-2 pi/8', PP.aniso(m, eps=1e-2, theta=np.pi / 8))
    run('lognormal', PP.jump(m, layout='lognormal'))
