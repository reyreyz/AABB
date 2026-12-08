"""E -> E' : apply the relaxation-based flow of transfer operators (Theory of Relaxation-Based AMG, arXiv:2603.26513)
to transfer operators produced by literature AMG methods E, level by level, and compare total work.

On every level l, E's own one-level setup (the PyAMG solver of that method with max_levels=2 and its default
parameters) is run on the current operator A_l and returns (P, R, dual).  A ladder rung then maps
    P -> P'   flow (4.5):  P_{t+1} = sum_{l=0..k} (Q_t T)^l P_t,  Q_t = I - P_t P0^dagger,  T = I - M A
    R -> R'   dual flow:   R_{t+1} = R_t sum_{l=0..k} (T Q^L_t)^l,  Q^L_t = I - R0^dagger R_t
and A_{l+1} = R' A_l P'.  Rungs (option dict):
    start : 'E'   start from E's P (and R)
            'inj' start from injection on E's C-points (CF methods) or the tentative/aggregation basis (SA family)
    tP, tR: number of flow steps for P and R;  k: relaxation steps per flow step;  drop: lumped row truncation
    cr    : non-Markovian rung (3.9): smoother M replaced by Q Q^dagger M  (compatible relaxation)
E and E' use E's native smoother (RS/SA/RN: symmetric Gauss-Seidel, AIR: post F-F-C Jacobi); the flow uses
M = wf D^-1 (wf = 1 by default, on all points, or on F-points only with Mf='F'), so the comparison isolates the
transfer operators.  Strict work rule: every nonzero touched (residuals, scalings, transfers, coarse LU factors).
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, pyamg

csr = sp.csr_matrix


def row_drop(X, tol):
    """drop entries |x_ij| < tol * max_j |x_ij| per row and lump the dropped mass onto the largest entry"""
    if tol <= 0 or X.nnz == 0: return X
    X = csr(X); X.sort_indices(); rows = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr)); a = np.abs(X.data)
    mx = np.zeros(X.shape[0]); np.maximum.at(mx, rows, a)
    small = a < tol * mx[rows]
    if not small.any(): return X
    lost = np.zeros(X.shape[0]); np.add.at(lost, rows[small], X.data[small])
    data = X.data.copy(); data[small] = 0
    big = np.zeros(X.shape[0], dtype=int); amax = np.where(small, -1, a)
    order = np.lexsort((-amax, rows)); first = np.r_[0, np.flatnonzero(np.diff(rows[order])) + 1]
    big = order[first]; data[big] += lost[rows[big]]
    Y = csr((data, X.indices, X.indptr), shape=X.shape); Y.eliminate_zeros(); return Y


# ---------------------------------------------------------------- literature methods E (one-level setups)
def setup_E(A, method):
    """returns dict(P, R, Pdag, Rdag, P0inj, R0inj) for one level of method E on A"""
    n = A.shape[0]
    if method in ('RS', 'RSd', 'AIR'):
        if method == 'RS':  ml = pyamg.ruge_stuben_solver(A, max_levels=2, max_coarse=1, keep=True)
        if method == 'RSd': ml = pyamg.ruge_stuben_solver(A, max_levels=2, max_coarse=1, keep=True, interpolation='direct')
        if method == 'AIR': ml = pyamg.air_solver(A, max_levels=2, max_coarse=1, keep=True)
        L = ml.levels[0]; C = np.flatnonzero(L.splitting); nc = len(C)
        Sc = csr((np.ones(nc), (C, np.arange(nc))), shape=(n, nc))         # injection on C-points
        return dict(P=csr(L.P), R=csr(L.R), Pdag=csr(Sc.T), Rdag=Sc, P0=Sc, R0=csr(Sc.T), C=C)
    if method in ('SA', 'SAem', 'RN'):
        if method == 'SA':   ml = pyamg.smoothed_aggregation_solver(A, max_levels=2, max_coarse=1, keep=True)
        if method == 'SAem': ml = pyamg.smoothed_aggregation_solver(A, max_levels=2, max_coarse=1, keep=True, smooth='energy')
        if method == 'RN':   ml = pyamg.rootnode_solver(A, max_levels=2, max_coarse=1, keep=True)
        L = ml.levels[0]; T = csr(L.T); P = csr(L.P); R = csr(L.R)
        if method == 'RN':                                                  # root nodes: P has identity rows there
            C = np.asarray(L.Cpts); nc = len(C); Sc = csr((np.ones(nc), (C, np.arange(nc))), shape=(n, nc))
            return dict(P=P, R=R, Pdag=csr(Sc.T), Rdag=Sc, P0=Sc, R0=csr(Sc.T), C=C)
        Td = csr(T.T)                                                       # T^T T = I (orthonormal tentative basis)
        Dp = np.asarray((Td.multiply(P.T)).sum(axis=1)).ravel()             # approximate left inverse of smoothed P
        Pdag = csr(sp.diags(1 / Dp) @ Td)
        return dict(P=P, R=R, Pdag=Pdag, Rdag=csr(Pdag.T), P0=T, R0=Td, P0dag=Td)
    raise ValueError(method)


# ---------------------------------------------------------------- the map (flow of transfer operators)
def flow_P(A, P, Pdag, M, k, steps, drop, reproj=False):
    """reproj: after truncating an increment X, apply Q again (X <- X - P Pdag X) so that Pdag X = 0 and
       Pdag P' = I hold exactly (only matters for non-injective duals; injection increments have zero C-rows)."""
    for _ in range(steps):
        S = P; X = P; P_ = P
        for _ in range(k):                                    # X <- Q T X = T X - P (Pdag T X)
            TX = X - M @ (A @ X); X = csr(TX - P @ (Pdag @ TX))
            if drop:
                X = row_drop(X, drop)
                if reproj: X = csr(X - P_ @ (Pdag @ X))
            S = S + X
        if drop and reproj: D = row_drop(csr(S - P_), drop); P = csr(P_ + D - P_ @ (Pdag @ D))
        else: P = row_drop(csr(S), drop) if drop else csr(S)
    return P


def flow_R(A, R, P, Pdag, M, k, steps, drop):
    """restriction towards R A Q = 0 (3.4), Q = complement of P (projection QQ = I - P Pdag):
       R' = R - R A sum_{l=0}^{k-1} (QQ T)^l QQ M   (truncated Neumann series of (Q^dag M A Q)^-1)"""
    for _ in range(steps):
        V = csr(R @ A); S = None
        for _ in range(k):
            S = V if S is None else S + V
            VQ = csr(V - (V @ P) @ Pdag); V = csr(VQ - (VQ @ M) @ A)          # V <- V QQ T
            if drop: V = row_drop(V, drop)
        SQ = csr(S - (S @ P) @ Pdag)
        R = csr(R - SQ @ M); R = row_drop(R, drop) if drop else R
    return R


def dual_cf(P, R, C, kind):
    """P = [W; I] (F rows, C rows).  Exact sparse left inverse P0^dag = [Z, I - Z W]  (P0^dag P = Z W + I - Z W = I).
       'ls': Z = diag(I + W^T W)^-1 W^T    ~ (P^T P)^-1 P^T
       'pg': Z = diag(R P)^-1 R_F          ~ (R P)^-1 R"""
    n, nc = P.shape; Fm = np.ones(n, bool); Fm[C] = False; F = np.flatnonzero(Fm)
    W = csr(P[F]); PC = csr(P[C])
    assert abs(PC - sp.identity(nc)).max() < 1e-12, 'CF interpolation without identity C-rows'
    if kind == 'ls': Z = csr(sp.diags(1 / (1 + np.asarray(W.multiply(W).sum(axis=0)).ravel())) @ W.T)
    elif kind == 'pg':
        RF = csr(R[:, F]); dRP = (R @ P).diagonal(); Z = csr(sp.diags(1 / dRP) @ RF)
    else: raise ValueError(kind)
    Zc = csr(sp.identity(nc) - Z @ W)
    Pdag = csr(sp.hstack([Z, Zc]).tocsr()[:, np.argsort(np.r_[F, C])])
    return P, R, Pdag


class Level: pass


def build(A0, method, rung, coarsest=100, maxlev=12):
    levs, A = [], csr(A0)
    while A.shape[0] > coarsest and len(levs) < maxlev:
        e = setup_E(A, method)
        if e['P'].shape[1] >= 0.9 * A.shape[0] or e['P'].shape[1] == 0: break
        d = A.diagonal(); useF = rung.get('Mf', 'F') == 'F' and 'C' in e
        wf = rung.get('wf')
        if wf is None:                                        # SA's rule on the relaxed block: w = min(1, 4/(3 rho))
            from pyamg.util.linalg import approximate_spectral_radius
            if useF:
                F = np.setdiff1d(np.arange(A.shape[0]), e['C']); Aff = csr(A[F][:, F])
                rho = approximate_spectral_radius(csr(sp.diags(1 / d[F]) @ Aff))
            else: rho = approximate_spectral_radius(csr(sp.diags(1 / d) @ A))
            wf = min(1.0, 4 / (3 * rho))
        if useF:
            mf = np.full(A.shape[0], wf) / d; mf[e['C']] = 0; M = sp.diags(mf)
        else: M = sp.diags(wf / d)
        if rung.get('start', 'E') == 'inj':
            P, R = e['P0'], e['R0']; Pdag = e.get('P0dag', e['Pdag']); Rdag = csr(Pdag.T)
        else:
            P, R, Pdag, Rdag = e['P'], e['R'], e['Pdag'], e['Rdag']
        dual = rung.get('dual', 'inj')
        if dual != 'inj' and 'C' in e:                         # non-injective exact left inverse P0^dag = [Z, I - Z W]
            P, R, Pdag = dual_cf(P, R, e['C'], dual); Rdag = csr(Pdag.T)
        k, drop = rung.get('k', 1), rung.get('drop', 0.0)
        Rgal = rung.get('R', 'E')                              # 'E': E's R (mapped by tR);  'PT': R = P'^T
        P1 = flow_P(A, P, Pdag, M, k, rung.get('tP', 0), drop, rung.get('reproj', False))
        R1 = csr(P1.T) if Rgal == 'PT' else flow_R(A, R, P1, Pdag, M, k, rung.get('tR', 0), drop)
        L = Level(); L.A, L.P, L.R, L.Pdag = A, P1, R1, Pdag
        L.dual = dual if 'C' in e else 'inj'
        if L.dual != 'inj':
            Fm = np.ones(A.shape[0], bool); Fm[e['C']] = False; L.ZF = csr(Pdag[:, np.flatnonzero(Fm)])
            L.biorth = float(abs(Pdag @ P1 - sp.identity(P1.shape[1])).max())   # ||P0^dag P' - I||_max (drop breaks it)
        L.sm = 'twin' if rung.get('twin') else rung.get('smoother', 'fcj' if method == 'AIR' else 'gs'); L.D = d
        L.nu, L.nupost, L.wf = rung.get('nu', k), rung.get('nupost', 0), wf
        L.Mfull = not (rung.get('Mf', 'F') == 'F' and 'C' in e)
        L.isC = np.zeros(A.shape[0], bool)
        if 'C' in e: L.isC[e['C']] = True
        L.Fi, L.Ci = np.flatnonzero(~L.isC), np.flatnonzero(L.isC)
        L.AF, L.AC = csr(A[L.Fi]), csr(A[L.Ci])
        L.cr = bool(rung.get('cr', 0)); levs.append(L)
        A = csr(R1 @ A @ P1); A.eliminate_zeros()
    lu = spla.splu(sp.csc_matrix(A)); return levs, lu, A


def opcx(levs, Ac): return (sum(L.A.nnz for L in levs) + Ac.nnz) / levs[0].A.nnz


class Solver:
    def __init__(self, levs, lu, Ac):
        self.levs, self.lu, self.Ac = levs, lu, Ac; self.nnz0 = levs[0].A.nnz; self.work = 0.0
        self.luw = lu.L.nnz + lu.U.nnz

    def smooth(self, L, x, b, post):
        x0 = x
        if L.sm == 'twin':                                    # twin smoother M' = Q Q^dagger M, the flow's M
            nu = L.nupost if post else L.nu
            if nu == 0: return x
            x = x.copy()
            for _ in range(nu):
                if not L.Mfull and L.dual != 'inj':           # CF, non-injective dual: d = M_F r, x += d - P (Z d_F)
                    dF = L.wf * (b[L.Fi] - L.AF @ x) / L.D[L.Fi]; x[L.Fi] += dF; x = x - L.P @ (L.ZF @ dF)
                    self.work += L.AF.nnz + 3 * len(L.Fi) + L.ZF.nnz + L.P.nnz + len(x)
                elif not L.Mfull:                             # CF: Q^dagger M_F = 0  ->  plain F-relaxation
                    x[L.Fi] += L.wf * (b[L.Fi] - L.AF @ x) / L.D[L.Fi]; self.work += L.AF.nnz + 3 * len(L.Fi)
                else:                                         # aggregation: d = M r - P (Pdag M r)
                    dd = L.wf * (b - L.A @ x) / L.D; dd = dd - L.P @ (L.Pdag @ dd); x = x + dd
                    self.work += L.A.nnz + L.P.nnz + L.Pdag.nnz + 4 * len(x)
            return x
        if L.sm == 'gs':                                      # symmetric Gauss-Seidel
            x = x.copy(); pyamg.relaxation.relaxation.gauss_seidel(L.A, x, b, iterations=1, sweep='symmetric')
            self.work += 2 * (L.A.nnz + len(x))
        elif L.sm == 'fcj':                                   # AIR default: post-smoothing only, F, F, C Jacobi (w=1)
            if not post: return x
            x = x.copy()
            for idx, Ar in ((L.Fi, L.AF), (L.Fi, L.AF), (L.Ci, L.AC)):
                x[idx] += (b[idx] - Ar @ x) / L.D[idx]; self.work += Ar.nnz + 2 * len(idx)
        else:                                                 # weighted Jacobi 2/3
            x = x + (2 / 3) * (b - L.A @ x) / L.D; self.work += L.A.nnz + 2 * len(x)
        if L.cr:                                              # non-Markovian rung: correction d -> Q Q^dagger d
            d = x - x0; x = x0 + d - L.P @ (L.Pdag @ d); self.work += L.P.nnz + L.Pdag.nnz + 2 * len(x)
        return x

    def cyc(self, l, b, x):
        L = self.levs[l]
        x = self.smooth(L, x, b, False)
        r = b - L.A @ x; self.work += L.A.nnz + len(x)
        rc = L.R @ r; self.work += L.R.nnz
        if l + 1 == len(self.levs): ec = self.lu.solve(rc); self.work += self.luw
        else: ec = self.cyc(l + 1, rc, np.zeros_like(rc))
        x = x + L.P @ ec; self.work += L.P.nnz + len(x)
        return self.smooth(L, x, b, True)

    def solve(self, b, tol=1e-8, maxit=100):
        x = np.zeros_like(b); nb = np.linalg.norm(b); res, wus = [1.0], [0.0]
        for _ in range(maxit):
            x = self.cyc(0, b, x); res.append(np.linalg.norm(b - self.levs[0].A @ x) / nb); wus.append(self.work / self.nnz0)
            if res[-1] < tol or not np.isfinite(res[-1]) or res[-1] > 1e6: break
        return x, res, wus


def run(A, method, rung, tol=1e-8, maxit=100, seed=0, hist=False):
    b = A @ np.random.default_rng(seed).standard_normal(A.shape[0])
    try:
        levs, lu, Ac = build(A, method, rung)
        x, res, wus = Solver(levs, lu, Ac).solve(b, tol, maxit)
        ok = res[-1] < tol; cyc = len(res) - 1
        rho = (res[-1] / res[max(cyc // 2, 1)]) ** (1 / max(cyc - max(cyc // 2, 1), 1)) if cyc > 2 else res[-1]
        out = dict(ok=bool(ok), cyc=cyc, wu=float(wus[-1]), oc=float(opcx(levs, Ac)), rho=float(min(rho, 9.9)), nlev=len(levs) + 1)
        if hist: out.update(res=[float(v) for v in res], wus=[float(v) for v in wus])
        return out
    except Exception as ex:
        return dict(ok=False, err=repr(ex)[:120])


LADDER = {                                                     # E and its approximate Markovian twins E(P', R, M')
    'E': dict(),                                               # literature method, native smoother
    'tw inj k2': dict(twin=1, start='inj', tP=1, k=2, nu=2),   # injection (4.2), W = (I+T_ff)T_fc (4.3), R injection
    'tw inj k3': dict(twin=1, start='inj', tP=1, k=3, nu=3, drop=0.05),
    'tw inj k2 R1': dict(twin=1, start='inj', tP=1, k=2, nu=2, tR=1, drop=0.05),   # + restriction towards (3.4)
    'tw E k1': dict(twin=1, tP=1, k=1, nu=1, drop=0.05),       # flow of E's P (4.5), twin smoother, E's R
    'tw E k2': dict(twin=1, tP=1, k=2, nu=2, drop=0.05),
    'tw E k2 R1': dict(twin=1, tP=1, k=2, nu=2, tR=1, drop=0.05),
    'tw E k2 R1 post': dict(twin=1, tP=1, k=2, nu=2, nupost=1, tR=1, drop=0.05),
}
