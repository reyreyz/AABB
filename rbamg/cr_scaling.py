"""CR rate (symmetric F-point GS, the twin's limiting rate for the injection dual) vs m: does it grow toward 1?"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, pyamg, warnings, sys, emap as E, emap_problems as PP
warnings.filterwarnings('ignore')
def rate(A, meth):
    e = E.setup_E(A, meth); n = A.shape[0]; F = np.setdiff1d(np.arange(n), e['C']); Aff = sp.csr_matrix(A[F][:, F])
    Lo = sp.tril(Aff, format='csr'); Up = sp.triu(Aff, format='csr')
    def G(x):                                      # x -> (I - U^-1 A)(I - L^-1 A) x
        x = x - sla.spsolve_triangular(Lo, Aff @ x, lower=True); return x - sla.spsolve_triangular(Up, Aff @ x, lower=False)
    op = sla.LinearOperator(Aff.shape, matvec=G, dtype=float)
    ev = sla.eigs(op, k=1, which='LM', tol=1e-4, maxiter=3000, return_eigenvectors=False)
    return len(F) / n, abs(ev[0])
cases = [('heat flux, PW roots', 'PWr', lambda m: PP.heatflux(m, eps=1e-6)), ('aligned aniso, PW roots', 'PWr', lambda m: PP.aniso(m, eps=1e-4, theta=0.0)),
         ('heat flux, AIR', 'AIR', lambda m: PP.heatflux(m, eps=1e-6)), ('heat flux, RS', 'RS', lambda m: PP.heatflux(m, eps=1e-6)),
         ('rotated aniso, RS', 'RS', lambda m: PP.aniso(m, eps=1e-2, theta=np.pi / 8))]
for name, meth, f in cases:
    print(name, ' '.join('m=%d: %.3f' % (m, rate(f(m), meth)[1]) for m in (16, 32, 64, 128)), flush=True)
