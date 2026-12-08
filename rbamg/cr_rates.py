"""CR rates of F-relaxation on E's C/F splitting (the twin's limiting rate for the injection dual):
rho(I - M_ff A_ff) for M_ff = wf D_ff^-1 (Jacobi, wf = min(1, 4/(3 rho(D_ff^-1 A_ff)))), forward GS (D_ff+L_ff)^-1,
and the symmetric pair (forward then backward) as used pre/post."""
import numpy as np, pyamg, warnings, emap as E, emap_problems as PP
warnings.filterwarnings('ignore')
rho = lambda X: np.max(np.abs(np.linalg.eigvals(X)))
m = 24
cases = [('heat flux, AIR', 'AIR', PP.heatflux(m, eps=1e-6)), ('aligned aniso, AIR', 'AIR', PP.aniso(m, eps=1e-4, theta=0.0)),
         ('rotated aniso, RS', 'RS', PP.aniso(m, eps=1e-2, theta=np.pi / 8)), ('stagnation, RS', 'RS', PP.transport(m, kind='stagnation')),
         ('heat flux, RS', 'RS', PP.heatflux(m, eps=1e-6)), ('lognormal, RS', 'RS', PP.jump(m, layout='lognormal')),
         ('Poisson, PW roots', 'PWr', pyamg.gallery.poisson((m, m)).tocsr()), ('aligned aniso, PW roots', 'PWr', PP.aniso(m, eps=1e-4, theta=0.0)),
         ('heat flux, PW roots', 'PWr', PP.heatflux(m, eps=1e-6))]
print('%-24s %5s %8s %8s %8s %8s' % ('case', 'nF/n', 'Jacobi', 'GS fwd', 'GS f+b', 'Jac^2'))
for name, meth, A in cases:
    e = E.setup_E(A, meth); n = A.shape[0]; F = np.setdiff1d(np.arange(n), e['C']); Aff = A[F][:, F].toarray(); d = Aff.diagonal()
    I = np.eye(len(F)); lam = rho(Aff / d[:, None]); wf = min(1, 4 / (3 * lam))
    J = I - wf * Aff / d[:, None]; Gf = I - np.linalg.solve(np.tril(Aff), Aff); Gb = I - np.linalg.solve(np.triu(Aff), Aff)
    print('%-24s %5.2f %8.3f %8.3f %8.3f %8.3f' % (name, len(F) / n, rho(J), rho(Gf), rho(Gb @ Gf), rho(J @ J)), flush=True)
