"""Coordinate implementation of the Markovian twin with general sparse B = [P Q], using N's own K, H:
c = P# x0 (fixed during smoothing, since P# T_Q = P#), f <- K f + H c + g (g = Q# M b, once per solve), x^ = P c + Q f_k.
Compared with N (Alg. 4.2) and the projector twin on the Claim-2 class: P0 = [I;0], Q = Q0 + P0 Z = [Z; I], P# = [I -Z],
Q# = [0 I], Jacobi omega = 1, injection restriction, exact coarse LU.  Ops in nnz(A)."""
import sys, numpy as np, scipy.sparse as sp
sys.argv = [sys.argv[0]]
import claims
from claims import TwoLevelP0
import ml_cycles as mc, ml_nz as mz, ml_z73 as mzz, sparse_problems as spp

def cycle_twin_coord(self, x0, b, ops):
    A, C, F, k = self.A, self.C, self.F, self.k
    if not hasattr(self, 'g'):                                     # g = Q# M b = (b/D)_F, once per solve
        self.g = b[F] / self.D[F]
    c = x0[C] - self.Z @ x0[F]; f = x0[F].copy()                   # c = P# x0, f = Q# x0
    hc = self.H @ c + self.g
    for _ in range(k):
        f = self.K @ f + hc
    x = np.empty_like(x0); x[C] = c + self.Z @ f; x[F] = f         # x^ = P0 c + Q f = [c + Z f; f]
    ops[0] += (2 * self.Z.nnz + self.H.nnz + k * self.K.nnz + len(C) + len(F)) / self.nnzA
    rc = b[C] - self.AC @ x; ops[0] += self.AC.nnz / self.nnzA
    e = self.coarse(rc, ops)
    return self.prolong(x, e, ops)
TwoLevelP0.cycle_twin_coord = cycle_twin_coord

def run(tl, f, b, cycles=3):
    x, ops = np.zeros(tl.A.shape[0]), [0.0]
    for _ in range(cycles): x = f(x, b, ops)
    return x, ops[0] / cycles

print('| m | complement | k | nnz(Z)/nnz(A) | ‖x_N − x_coord‖/‖x_N‖ | N: WU/cycle | projector twin | coordinate twin |')
print('|---|---|---|---|---|---|---|---|')
for m in (63, 127, 255):
    A = spp.cd(m, spp.RECIRC, spp.eps_for_peclet(m, spp.RECIRC, 20, "2", False), "centered")
    b = np.random.default_rng(0).standard_normal(A.shape[0])
    for delta, qlab in ((0.3, 'Q0'), (0.6, 'Q0 + P0 Z')):
        isF = mc.greedy_f_points(A, delta); C, F = np.nonzero(~isF)[0], np.nonzero(isF)[0]
        for k in (2, 4, 8):
            if delta == 0.3: Z = sp.csr_matrix((len(C), len(F)))
            else:
                Aff, Afc = A[F][:, F], A[F][:, C]; Dfi = sp.diags(1 / Aff.diagonal())
                K0, H0 = (sp.eye(len(F)) - Dfi @ Aff).tocsr(), (-Dfi @ Afc).tocsr()
                patt = mzz.bounded_pattern(A, C, F, K0, H0, 4)
                Z = mz.z_kk(K0, H0, patt, k, mz.z_ls(K0, H0, patt), maxiter=100)
            tl = TwoLevelP0(A, isF, Z, k)
            xn, wn = run(tl, tl.cycle_N, b); xt, wt = run(tl, tl.cycle_twin, b)
            tl.__dict__.pop('g', None); xc, wc = run(tl, tl.cycle_twin_coord, b)
            print('| %d | %s | %d | %.2f | %.1e | %.2f | %.2f | %.2f |' % (m, qlab, k, sp.csr_matrix(Z).nnz / A.nnz,
                  np.linalg.norm(xn - xc) / np.linalg.norm(xn), wn, wt, wc), flush=True)
