"""Exact two-grid matrices for PyAMG's finest level (dense, small n):
   base   E  = T_post (I - P A_c^{-1} R A) T_pre                 (PyAMG: its P, R, smoothers)
   twin   E' = (I - P'(R A P')^{-1} R A) T_Q^k,  T_Q = I - QQ# M A,  P' = P0 + Q S_k(T),  S_k from the SAME T
          budget-matched: the twin's T_Q^k uses the same smoother applications as T_pre, T_post together
   trunc  P' truncated (tau, pmax, row sums kept) -> E'_tau
Reports rho, ||E^j||_2^{1/j} for j = 1, 4, 16, and nnz(P)."""
import sys, numpy as np, scipy.sparse as sp, scipy.linalg as la, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/user/AABB/rbamg')
from twin_amg import build, truncate_rows
from twin_amg_problems import PROBLEMS

def smoother_matrix(fn, A):
    """x <- S(x, b) is affine: x_new = T x + M b.  M e_j = S(0, e_j)"""
    n = A.shape[0]; M = np.zeros((n, n))
    for j in range(n):
        x = np.zeros(n); e = np.zeros(n); e[j] = 1.0; fn(A, x, e); M[:, j] = x
    return M

def stats(E, js=(1, 4, 16)):
    ev = np.abs(la.eigvals(E)).max(); out = [ev]; Ej = np.eye(E.shape[0]); jj = 0
    for j in js:
        Ej = np.linalg.matrix_power(E, j); out.append(np.linalg.norm(Ej, 2) ** (1 / j))
    return out

def run(prob, base, m, taus=(0.0, 0.02, 0.1, 0.25), pmaxs=(None, 4), out=print):
    A = PROBLEMS[prob](m); H = build(A, base); L = H['levels'][0]; ml = H['ml'].levels[0]
    Ad = A.toarray(); n = A.shape[0]; I = np.eye(n)
    P, R = L.P.toarray(), L.R.toarray()
    Mpre = smoother_matrix(ml.presmoother, A) if H['cfg']['pre'] else None
    Mpost = smoother_matrix(ml.postsmoother, A) if H['cfg']['post'] else None
    Ms = [M for M in (Mpre, Mpost) if M is not None]
    Tpre = I - Mpre @ Ad if Mpre is not None else I; Tpost = I - Mpost @ Ad if Mpost is not None else I
    C = I - P @ np.linalg.solve(R @ Ad @ P, R @ Ad)
    E = Tpost @ C @ Tpre
    if L.kind == 'CF':
        Fp, Cp = L.Fp, L.Cp; nc = len(Cp)
        P0 = P.copy(); Q = np.zeros((n, len(Fp))); Q[Fp, np.arange(len(Fp))] = 1
        Qs = np.zeros((len(Fp), n)); Qs[:, Fp] = np.eye(len(Fp)); Qs[:, Cp] = -L.W.toarray()
        Ps = np.zeros((nc, n)); Ps[np.arange(nc), Cp] = 1
    else:
        T0 = L.Tt.toarray(); P0 = T0
        U, _, _ = np.linalg.svd(I - T0 @ T0.T); Q = U[:, :n - T0.shape[1]]; Qs = Q.T; Ps = T0.T
    assert np.allclose(np.hstack([P0, Q]) @ np.vstack([Ps, Qs]), I)
    # twin: product of the same smoother applications, all projected
    TQs = [I - Q @ Qs @ M @ Ad for M in Ms]; TQ = I
    for X in TQs[::-1]: TQ = X @ TQ                # order: pre then post (applied right to left)
    Ttot = I
    for M in Ms[::-1]: Ttot = (I - M @ Ad) @ Ttot
    K = Qs @ Ttot @ Q; Hh = Qs @ Ttot @ P0          # (exact only if the T_Q factors commute with the split; check below)
    # exact twin P': T_Q^k = P' P# + Q K^k Q#  ->  P' = T_Q P0
    Pp_exact = TQ @ P0
    chk = np.linalg.norm(TQ - (Pp_exact @ Ps + Q @ (Qs @ TQ @ Q) @ Qs))
    def twin_E(Pp, Rr):
        Cc = I - Pp @ np.linalg.solve(Rr @ Ad @ Pp, Rr @ Ad); return Cc @ TQ
    Rb = R
    res = dict(base=stats(E), nnzP=np.count_nonzero(np.abs(P) > 1e-14))
    rows = [('base PyAMG %s' % base, stats(E), np.count_nonzero(np.abs(P) > 1e-14), np.count_nonzero(np.abs(R @ Ad @ P) > 1e-14))]
    rs0 = P0.sum(axis=1)
    for rmode in ('base', 'Pp'):
        for tau in taus:
            for pmax in pmaxs:
                if tau == 0 and pmax is not None: continue
                Pp = Pp_exact.copy()
                if L.kind == 'CF':
                    Wt = truncate_rows(sp.csr_array(Pp[Fp]), tau, pmax).toarray(); Pp[Fp] = Wt; Pp[Cp] = np.eye(nc)[np.argsort(np.argsort(Cp))] if False else P0[Cp]
                else:
                    Pp = truncate_rows(sp.csr_array(np.where(np.abs(Pp) > 1e-14, Pp, 0)), tau, pmax).toarray()
                Rr = Rb if rmode == 'base' else Pp.T
                rows.append(('twin R=%s tau=%g pmax=%s' % (rmode, tau, pmax), stats(twin_E(Pp, Rr)),
                             np.count_nonzero(np.abs(Pp) > 1e-14), np.count_nonzero(np.abs(Rr @ Ad @ Pp) > 1e-14)))
    out('== %s  %s  n=%d nc=%d   twin-identity residual %.1e' % (prob, base, n, P.shape[1], chk))
    out('   %-34s %7s %8s %8s %8s %7s %7s' % ('', 'rho', '||E||', '|E^4|^¼', '|E^16|^1/16', 'nnzP', 'nnzAc'))
    for lab, s, z, zc in rows:
        out('   %-34s %7.3f %8.3f %8.3f %8.3f %7d %7d' % (lab, *s, z, zc))

if __name__ == '__main__':
    m = int(sys.argv[1]) if len(sys.argv) > 1 else 23
    for prob, base in (('Poisson 2D', 'RS'), ('Poisson 2D', 'SA'), ('aniso rotated', 'RS'), ('aniso rotated', 'SA'),
                       ('jumping coef', 'RS'), ('stagnation', 'AIR'), ('stagnation', 'RS'), ('curved', 'AIR'),
                       ('recirc eps1e-4', 'AIR'), ('conv-diff eps1e-2', 'RS'), ('conv-diff eps1e-2', 'AIR')):
        run(prob, base, m)


def twogrid_pair(prob, base, m, tw, js=(1, 2, 4, 8, 16)):
    """finest-level two-grid E (PyAMG) and E' (the twin exactly as used in the multilevel runs: same truncated P',
    same R', T_Q from the base smoother calls); exact coarse solve.  Returns rho and ||E^j||_2 for j in js."""
    A = PROBLEMS[prob](m); Ad = A.toarray(); n = A.shape[0]; I = np.eye(n)
    H0 = build(A, base); H1 = build(A, base, tw)
    L0, L1, ml = H0['levels'][0], H1['levels'][0], H0['ml'].levels[0]
    Ts, TQs = [], []
    if L0.kind == 'CF':
        Q = np.zeros((n, len(L0.Fp))); Q[L0.Fp, np.arange(len(L0.Fp))] = 1
        Qs = np.zeros((len(L0.Fp), n)); Qs[:, L0.Fp] = np.eye(len(L0.Fp)); Qs[:, L0.Cp] = -L0.W.toarray(); QQ = Q @ Qs
    else:
        T0 = L0.Tt.toarray(); QQ = I - T0 @ T0.T
    for spec, fn in ((H0['cfg']['pre'], ml.presmoother), (H0['cfg']['post'], ml.postsmoother)):
        if spec is None: Ts.append(I); TQs.append(I); continue
        M = smoother_matrix(fn, A); Ts.append(I - M @ Ad); TQs.append(I - QQ @ M @ Ad)
    def cc(P, R): return I - P @ np.linalg.solve(R @ Ad @ P, R @ Ad)
    E = Ts[1] @ cc(L0.P.toarray(), L0.R.toarray()) @ Ts[0]
    E2 = TQs[1] @ cc(L1.P.toarray(), L1.R.toarray()) @ TQs[0]
    def st(E):
        out = {'rho': float(np.abs(la.eigvals(E)).max())}
        for j in js: out[j] = float(np.linalg.norm(np.linalg.matrix_power(E, j), 2))
        return out
    return dict(base=st(E), twin=st(E2), nnzP=(L0.P.nnz, L1.P.nnz), nnzAc=(H0['levels'][1].A.nnz, H1['levels'][1].A.nnz), n=n)
