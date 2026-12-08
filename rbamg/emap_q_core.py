"""intermediate complements: two-grid limit rho_Q (block GS on Q^T A Q) vs core radius"""
import sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, pyamg, warnings, emap_q as EQ, emap_problems as PP
warnings.filterwarnings('ignore')
def rho_block(A, kind, core):
    A = sp.csr_matrix(A); b = np.ones(A.shape[0]); T, Q, _, qa = EQ.build_TQ_core(A, EQ.aggregates(A, kind, b), b, core)
    AQ = sp.csr_matrix(Q.T @ A @ Q); DB, LB, UB = EQ.block_parts(AQ, qa)
    ll, lu_ = spla.splu(sp.csc_matrix(LB), permc_spec='NATURAL'), spla.splu(sp.csc_matrix(UB), permc_spec='NATURAL')
    G = lambda x: (lambda y: y - lu_.solve(AQ @ y))(x - ll.solve(AQ @ x))
    ev = spla.eigs(spla.LinearOperator(AQ.shape, matvec=G, dtype=float), k=1, which='LM', tol=1e-3, maxiter=3000, return_eigenvectors=False)
    ncore = (T.shape[0] - Q.shape[1])
    return abs(ev[0])
m = int(sys.argv[1]) if len(sys.argv) > 1 else 64
for name, A in (('poisson', pyamg.gallery.poisson((m, m)).tocsr()), ('rot aniso 1e-2', PP.aniso(m, eps=1e-2, theta=np.pi / 8)),
                ('aligned aniso 1e-4', PP.aniso(m, eps=1e-4, theta=0.0)), ('heat flux', PP.heatflux(m, eps=1e-6))):
    print('%-18s' % name, '  '.join('%s r=%s: %.3f' % (k, c, rho_block(A, k, c)) for k in ('SA25', 'PW') for c in (0, 1, 2, 'all')), flush=True)
