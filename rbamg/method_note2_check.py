"""Numerical checks behind latex/method_note_iter2.tex (corrections to the handwritten notes, iteration 2).

1. rescale: after the truncation of each flow step, P c equals its value before the truncation of the same step
   (not the value of the previous step);
2. restriction flow: R_s = R_0 - R_0 A Q sum_{m<s} Mt^T (Kt^T)^m Q^T,  Mt = symmetric line-block GS on Q^T A^T Q,
   Kt = I - Mt Q^T A^T Q  (untruncated flow_sparse on A^T, drop 0);
3. symmetric line-block GS: N = (D_B+U_B)^{-1} D_B (D_B+L_B)^{-1};
4. complement sweep T' = I - Q M_ff Q^T A:  T'^k = I - Q (I - K^k)(Q^T A Q)^{-1} Q^T A,  and T'^k != Q K^k Q^T;
5. coarse filter, symmetric 'path' mode: filtered - Galerkin is PSD and the action on constants is kept;
   nonsymmetric ('strong' redistribution): row sums kept.
"""
import numpy as np, scipy.sparse as sp, pyamg
import ml_twin as MT, twogrid as TG, twogrid_blk as TB, emap_q as EQ

csr = sp.csr_matrix
rng = np.random.default_rng(0)


def poisson(m):
    return csr(pyamg.gallery.poisson((m, m), format='csr'))


def convdiff(m, eps=1e-2):
    h = 1.0 / (m + 1); I = sp.identity(m); e = np.ones(m)
    D2 = sp.diags([-e[:-1], 2 * e, -e[:-1]], [-1, 0, 1]) / h ** 2
    D1 = sp.diags([-e[:-1], e], [-1, 0]) / h                     # upwind, wind (1, 0.5)
    return csr(eps * (sp.kron(I, D2) + sp.kron(D2, I)) + sp.kron(I, D1) + 0.5 * sp.kron(D1, I))


def sym_lbgs_dense(M, theta=0.5, cap=128):
    M = csr(M); lab = TB.strong_labels(M, theta, cap); perm = np.argsort(lab, kind='stable'); Mp = M[perm][:, perm].toarray()
    lp = lab[perm]; same = lp[:, None] == lp[None, :]; low = np.tril(np.ones_like(Mp, bool), -1); up = np.triu(np.ones_like(Mp, bool), 1)
    D = np.where(same, Mp, 0); L = np.where(~same & low, Mp, 0); U = np.where(~same & up, Mp, 0)
    Np = np.linalg.solve(D + U, D) @ np.linalg.inv(D + L); Nf = np.empty_like(Np); Nf[np.ix_(perm, perm)] = Np; return Nf


def main():
    out = []
    # ---------------------------------------------------------------- 1. rescale target (UA, Poisson 12x12, b = 1, 1 step)
    A = poisson(12); b = np.ones(A.shape[0]); lv = MT.twin_level(A, 'UA', b); Q = lv['Q']
    ml = MT.pyamg.smoothed_aggregation_solver(A, B=b.reshape(-1, 1), max_levels=2, max_coarse=1, keep=True, smooth=None)
    Q, P0, _, _ = MT.complement_B(A, 'UA', ml, b); Phi = TG.phi_of(Q, P0); c = np.asarray(Phi @ b).ravel()
    keep = np.zeros(A.shape[0], bool); keep[np.unique(Phi.indices)] = True; AQ = csr(Q.T @ A @ Q)
    N = sym_lbgs_dense(AQ); Qd = Q.toarray(); Ad = A.toarray(); P0d = P0.toarray()
    P1 = MT.flow_sparse(A, Q, P0, AQ, Q.T @ (A @ P0), 1, 0.05, keep, cvec=c).toarray()
    pre1 = P0d - Qd @ N @ Qd.T @ Ad @ P0d                              # step 1 before truncation
    out.append(('rescale: max |P_1 c - (P_1 c before truncation)|', np.abs(P1 @ c - pre1 @ c).max()))
    out.append(('          max |P_1 c - P_0 c| (previous step, the notes)', np.abs(P1 @ c - P0d @ c).max()))
    out.append(('          max |P_0 c - b| (tentative P keeps b exactly)', np.abs(P0d @ c - b).max()))
    out.append(('          entries removed by the truncation in step 1', int((np.abs(pre1) > 1e-14).sum() - (P1 != 0).sum())))
    # basis for checks 3, 4: RS on rotated anisotropy (Poisson F-lines are solved exactly, K = 0 would make them trivial)
    A = csr(pyamg.gallery.stencil_grid(pyamg.gallery.diffusion_stencil_2d(epsilon=0.01, theta=0.4, type='FD'), (12, 12), format='csr'))
    ml = TG.ml_E(A, 'RS'); Q, _, _, C = MT.complement_B(A, 'RS', ml, b); AQ = csr(Q.T @ A @ Q)
    N = sym_lbgs_dense(AQ); Qd = Q.toarray(); Ad = A.toarray()
    # ---------------------------------------------------------------- 3. symmetric line-block GS
    lam = MT.line_solver(AQ)
    def Nap(r):
        z = lam(r, 'f'); return z + lam(r - AQ @ z, 'b')
    Nm = np.column_stack([Nap(e) for e in np.eye(AQ.shape[0])])
    out.append(('sym. line-block GS: max |N - (D+U)^-1 D (D+L)^-1|', np.abs(Nm - N).max()))
    # ---------------------------------------------------------------- 4. complement sweep powers
    k = 3; Tp = np.eye(A.shape[0]) - Qd @ N @ Qd.T @ Ad; AQd = AQ.toarray(); K = np.eye(AQd.shape[0]) - N @ AQd
    Tk = np.linalg.matrix_power(Tp, k); Kk = np.linalg.matrix_power(K, k)
    form = np.eye(A.shape[0]) - Qd @ (np.eye(K.shape[0]) - Kk) @ np.linalg.solve(AQd, Qd.T @ Ad)
    out.append(('rho(K) of this complement sweep', max(abs(np.linalg.eigvals(K)))))
    out.append(("T'^k = I - Q(I-K^k)(Q^TAQ)^-1 Q^TA: max error", np.abs(Tk - form).max()))
    out.append(("T'^k vs Q K^k Q^T (the notes): max difference", np.abs(Tk - Qd @ Kk @ Qd.T).max()))
    out.append(("T'^k Q - Q K^k: max error", np.abs(Tk @ Qd - Qd @ Kk).max()))
    # ---------------------------------------------------------------- 2. restriction flow closed form (nonsymmetric)
    A = convdiff(12); ml = TG.ml_E(A, 'RS'); Q, _, _, C = MT.complement_B(A, 'RS', ml, np.ones(A.shape[0]))
    RE = csr(ml.levels[0].R); AQ = csr(Q.T @ A @ Q); AQT = csr(AQ.T); keep = np.zeros(A.shape[0], bool); keep[C] = True
    s = 2; RT = MT.flow_sparse(A, Q, RE.T, AQT, Q.T @ (A.T @ RE.T), s, 0.0, keep).toarray()
    Mt = sym_lbgs_dense(AQT); Qd = Q.toarray(); Ad = A.toarray(); Kt = np.eye(Mt.shape[0]) - Mt @ AQT.toarray()
    S = sum(Mt.T @ np.linalg.matrix_power(Kt.T, m) for m in range(s))
    Rs = RE.toarray() - RE.toarray() @ Ad @ Qd @ S @ Qd.T
    out.append(('R_s closed form vs flow on A^T (drop 0): max error', np.abs(RT.T - Rs).max()))
    # ---------------------------------------------------------------- 5. coarse filter
    A = csr(pyamg.gallery.stencil_grid(pyamg.gallery.diffusion_stencil_2d(epsilon=0.01, theta=0.4, type='FD'), (16, 16), format='csr'))
    lv = MT.twin_level(A, 'RS', np.ones(A.shape[0])); Ac = csr(lv['R'] @ A @ lv['P'])
    Af = MT.filter_lump(Ac, 0.05, 'path'); D = (Af - Ac).toarray(); ev = np.linalg.eigvalsh((D + D.T) / 2)
    one = np.ones(Ac.shape[0])
    out.append(('path filter (sym, rotated anisotropy): entries removed', int(Ac.nnz - Af.nnz)))
    out.append(('path filter (sym): min eigenvalue of A_f - A_c', ev.min()))
    out.append(('path filter (sym): max |(A_f - A_c) 1|', np.abs((Af - Ac) @ one).max()))
    A = convdiff(16); lv = MT.twin_level(A, 'RS', np.ones(A.shape[0])); Ac = csr(lv['R'] @ A @ lv['P'])
    Af = MT.filter_lump(Ac, 0.05, 'path'); one = np.ones(Ac.shape[0])
    out.append(('strong filter (nonsym): dropped entries', int((Ac.nnz - Af.nnz))))
    out.append(('strong filter (nonsym): max |(A_f - A_c) 1|', np.abs((Af - Ac) @ one).max()))
    for name, v in out:
        print('%-60s %s' % (name, ('%.2e' % v) if isinstance(v, float) else v))


if __name__ == '__main__':
    main()
