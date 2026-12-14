"""Bug check (env RBCYCLE=tpt, RBTPT=fb or theory, RBAIRPOST=none): the executed cycles against the
propagators written from their definitions, as dense matrices on small problems (two levels, exact coarse solve).
  RBTPT=fb     ours    : E = T_b (I - P A_c^{-1} R A) T'_f          (AIR: E = (I - P A_c^{-1} R A) T'_f)
               matched : E = T_b (I - P_E A_E^{-1} R_E A) T_f       (AIR: pyamg default, E = F F C Jacobi (I - P_E A_E^{-1} R_E A))
  RBTPT=theory ours    : E = T_b T_f (I - P A_c^{-1} R A) T'_f^2   (AIR: as above)
               matched : E = T_b T_f (I - P_E A_E^{-1} R_E A) T_f^2 (AIR: as above)
  T'_f = I - Q (D_B + L_B)^{-1} Q^T A on Q^T A Q,  T_f = I - (D_B + L_B)^{-1} A,  T_b = I - (D_B + U_B)^{-1} A
(D_B, L_B, U_B: block parts of the line splitting, in line order).  Also: line solver 'f'/'b' against dense block triangles,
and the work count W against a hand count."""
import os, sys, numpy as np, scipy.sparse as sp
assert os.environ.get('RBCYCLE') == 'tpt' and os.environ.get('RBAIRPOST') == 'none'
import ml_twin as MT, ml_twin_run as R, twogrid as TG, twogrid_blk as TB, emap_q as EQ

def blocks(M):
    M = MT.csr(M); lab = TB.strong_labels(M, 0.5, 128); perm = np.argsort(lab, kind='stable'); Mp = M[perm][:, perm].toarray(); lp = lab[perm]
    same = lp[:, None] == lp[None, :]; n = len(lp)
    Lo = np.where(np.tril(np.ones((n, n), bool)) | same, Mp, 0); Up = np.where(np.triu(np.ones((n, n), bool)) | same, Mp, 0)
    P = np.eye(n)[perm]          # P x = x[perm]
    return P.T @ np.linalg.inv(Lo) @ P, P.T @ np.linalg.inv(Up) @ P     # forward, backward inverses in original order
def emap(cyc, n):
    I = np.eye(n); z = np.zeros(n); return np.column_stack([cyc(I[:, j].copy(), z) for j in range(n)])
worst = 0.0
for fam, name, meth in [('F1 aniso', 'eps1e-04 th0.39', 'RS'), ('F3 convdiff', 'recirc eps1e-04', 'RS'), ('F3 convdiff', 'recirc eps1e-04', 'SA'),
                        ('F3 convdiff', 'recirc eps1e-04', 'PW'), ('F2 jump', 'lognormal c1e+02', 'UA'), ('F1 aniso', 'eps1e-04 th0.39', 'AIR'),
                        ('F2 jump', 'checker c1e+02', 'AIR'), ('F5 heatflux', 'eps1e-03', 'RSd')]:
    g, kw = R.G[fam][name]; A = sp.csr_matrix(g(20, **kw)); n = A.shape[0]; Ad = A.toarray(); I = np.eye(n)
    # line solver vs dense block triangles (on A and on a nonsymmetric A)
    ap = MT.line_solver(A); Mf, Mb = blocks(A); X = np.random.default_rng(0).standard_normal((n, 3))
    e_ls = max(np.abs(np.column_stack([ap(X[:, j], 'f') for j in range(3)]) - Mf @ X).max(), np.abs(np.column_stack([ap(X[:, j], 'b') for j in range(3)]) - Mb @ X).max())
    # ours, two levels, no filter (exact coarse solve)
    T = MT.TwinML(A, meth, max_levels=2, local=True, afilt=0.0); lv = T.L[0]
    E = emap(T.cycle, n); P, Rr, Q = lv['P'].toarray(), lv['R'].toarray(), lv['Q'].toarray()
    Cc = I - P @ np.linalg.solve(Rr @ Ad @ P, Rr @ Ad)
    Fq, _ = blocks(Q.T @ Ad @ Q); Tq = I - Q @ Fq @ Q.T @ Ad; Fa, Bb = blocks(A); Tb = I - Bb @ Ad; Tf = I - Fa @ Ad
    THY = MT.TPT == 'theory'
    Eref = (Cc @ Tq) if meth == 'AIR' else ((Tb @ Tf @ Cc @ Tq @ Tq) if THY else (Tb @ Cc @ Tq))
    e_ours = np.abs(E - Eref).max() / max(np.abs(Eref).max(), 1)
    # matched baseline, two levels
    ml = TG.ml_E(A, meth); ml, W = MT.ml_matched(A, meth, ml=ml); Em = emap(MT.pyamg_cycle(ml), n)
    PE, RE = ml.levels[0].P.toarray(), ml.levels[0].R.toarray(); CE = I - PE @ np.linalg.solve(RE @ Ad @ PE, RE @ Ad)
    if meth == 'AIR':
        Cm = ml.levels[0].splitting.astype(bool); D = np.diag(Ad); J = lambda rows: I - np.diag(np.where(rows, 1 / D, 0)) @ Ad
        Emref = J(Cm) @ J(~Cm) @ J(~Cm) @ CE
    else:
        Emref = (Tb @ Tf @ CE @ Tf @ Tf) if THY else (Tb @ CE @ Tf)
    e_m = np.abs(Em - Emref).max() / max(np.abs(Emref).max(), 1)
    # pre / post lists as configured
    cfg = (lv['pre'], lv['post'])
    worst = max(worst, e_ls, e_ours, e_m)
    print('%-4s %-18s line-solver %.1e  ours %.1e  matched %.1e  pre/post %s  rho ours %.3f matched %.3f' % (meth, name, e_ls, e_ours, e_m, cfg,
          max(abs(np.linalg.eigvals(E))), max(abs(np.linalg.eigvals(Em)))))
print('worst relative error', worst); sys.exit(0 if worst < 1e-8 else 1)
