"""spectral radius of the flow iteration I - M_ff A_ff for the flow preconditioners (PW roots): does the Neumann flow converge?"""
import numpy as np, scipy.sparse as sp, warnings, emap as E, emap_problems as PP
warnings.filterwarnings('ignore')
rho = lambda X: np.max(np.abs(np.linalg.eigvals(X)))
m = 32
for name, A in (('heatflux', PP.heatflux(m, eps=1e-6)), ('aniso4', PP.aniso(m, eps=1e-4, theta=0.0)), ('aniso2 rot', PP.aniso(m, eps=1e-2, theta=np.pi/8))):
    e = E.setup_E(A, 'PWr'); n = A.shape[0]; F = np.setdiff1d(np.arange(n), e['C']); Aff = A[F][:, F].toarray(); d = Aff.diagonal()
    I = np.eye(len(F)); Nl = -np.tril(Aff, -1) / d[:, None]; out = []
    for p in (1, 2, 3, 5, 8):
        Mp = sum(np.linalg.matrix_power(Nl, j) for j in range(p)) / d[None, :] if False else sum(np.linalg.matrix_power(Nl, j) for j in range(p)) @ np.diag(1 / d)
        out.append('fgs%d %.3f' % (p, rho(I - Mp @ Aff)))
    out.append('GS %.3f' % rho(I - np.linalg.solve(np.tril(Aff), Aff)))
    print(name, ' '.join(out), flush=True)
