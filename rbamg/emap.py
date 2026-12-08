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


def cr_augment(A, C, target=0.5, nu=4, maxit=6, frac=0.5, seed=0):
    """compatible-relaxation augmentation of a C-set: run symmetric F-point GS on A_ff e = 0 from a random start; while
       the observed rate (||e_nu|| / ||e_{nu-1}||) exceeds target, add a maximal independent set (graph of A) of the
       F points with |e_i| >= frac * max|e| to C (greedy by |e|)."""
    n = A.shape[0]; C = np.array(sorted(C)); rng = np.random.default_rng(seed); G = csr(abs(A)); G.data[:] = 1
    for _ in range(maxit):
        F = np.setdiff1d(np.arange(n), C); Aff = csr(A[F][:, F]); Lo, Up = sp.tril(Aff, format='csr'), sp.triu(Aff, format='csr')
        e = rng.random(len(F)) - .5; nrm = []
        for _ in range(nu):
            e = e - spla.spsolve_triangular(Lo, Aff @ e, lower=True); e = e - spla.spsolve_triangular(Up, Aff @ e, lower=False)
            nrm.append(np.linalg.norm(e))
        if nrm[-1] / max(nrm[-2], 1e-300) < target or nrm[-1] < 1e-14: break
        a = np.abs(e) / np.abs(e).max(); cand = F[np.argsort(-a)][: int((a >= frac).sum())]
        taken = np.zeros(n, bool); blocked = np.zeros(n, bool)
        for i in cand:
            if not blocked[i]: taken[i] = True; blocked[G.indices[G.indptr[i]:G.indptr[i + 1]]] = True
        C = np.array(sorted(np.r_[C, np.flatnonzero(taken)]))
    return C


# ---------------------------------------------------------------- literature methods E (one-level setups)
def setup_E(A, method, B=None):
    """returns dict(P, R, Pdag, Rdag, P0inj, R0inj) for one level of method E on A (B: near-nullspace, aggregation)"""
    n = A.shape[0]
    if method.endswith('+cr'):                                # E's split augmented by compatible relaxation (twin-only use)
        e = setup_E(A, method[:-3], B); C0 = e['C']; C = cr_augment(A, C0)
        new = np.setdiff1d(C, C0); P = sp.lil_matrix(e['P'])
        P = csr(sp.hstack([csr(sp.diags(np.where(np.isin(np.arange(n), new), 0.0, 1.0)) @ e['P']),
                           csr((np.ones(len(new)), (new, np.arange(len(new)))), shape=(n, len(new)))]))
        order = np.argsort(np.r_[C0, new]); P = csr(P[:, order]); nc = len(C)   # columns ordered by C (sorted)
        Sc = csr((np.ones(nc), (C, np.arange(nc))), shape=(n, nc))
        return dict(P=P, R=csr(P.T), Pdag=csr(Sc.T), Rdag=Sc, P0=Sc, R0=csr(Sc.T), C=C, ncr=len(new))
    if method in ('RS', 'RSd', 'AIR'):
        if method == 'RS':  ml = pyamg.ruge_stuben_solver(A, max_levels=2, max_coarse=1, keep=True)
        if method == 'RSd': ml = pyamg.ruge_stuben_solver(A, max_levels=2, max_coarse=1, keep=True, interpolation='direct')
        if method == 'AIR': ml = pyamg.air_solver(A, max_levels=2, max_coarse=1, keep=True)
        L = ml.levels[0]; C = np.flatnonzero(L.splitting); nc = len(C)
        Sc = csr((np.ones(nc), (C, np.arange(nc))), shape=(n, nc))         # injection on C-points
        return dict(P=csr(L.P), R=csr(L.R), Pdag=csr(Sc.T), Rdag=Sc, P0=Sc, R0=csr(Sc.T), C=C)
    if method == 'GMG':                                       # geometric MG on an m x m grid: bilinear P, coarse points (odd, odd)
        m = int(round(np.sqrt(n)))
        if m * m != n or m % 2: raise ValueError('GMG needs an even square grid')
        mc = m // 2; rows, cols, vals = [], [], []
        for i in range(m):                                    # 1D linear interpolation: coarse j at fine 2j+1
            if i % 2 == 1: rows.append(i); cols.append((i - 1) // 2); vals.append(1.0)
            else:
                for jc in ((i - 2) // 2 if i >= 2 else None, i // 2 if i // 2 < mc else None):
                    if jc is not None and 0 <= jc < mc: rows.append(i); cols.append(jc); vals.append(0.5)
        P1 = sp.csr_matrix((vals, (rows, cols)), shape=(m, mc)); P = csr(sp.kron(P1, P1))   # row-major (i, j) -> i*m + j
        C = np.array([(2 * a + 1) * m + (2 * b + 1) for a in range(mc) for b in range(mc)])
        Sc = csr((np.ones(len(C)), (C, np.arange(len(C)))), shape=(n, len(C)))
        return dict(P=P, R=csr(P.T), Pdag=csr(Sc.T), Rdag=Sc, P0=Sc, R0=csr(Sc.T), C=C)
    if method in ('PWr', 'SAr', 'UAr'):                       # aggregation P with a pointwise dual: one root per aggregate
        if method == 'PWr': P = csr(pyamg.aggregation.pairwise_solver(A, max_levels=2, max_coarse=1).levels[0].P)
        else:
            ml = pyamg.smoothed_aggregation_solver(A, max_levels=2, max_coarse=1, keep=True, smooth=None)
            P = csr(ml.levels[0].AggOp)
        agg = csr(P).tocsc(); d = A.diagonal(); nc = P.shape[1]
        # root = aggregate member with the largest diagonal (ties: first)
        C = np.array([agg.indices[agg.indptr[j]:agg.indptr[j + 1]][np.argmax(d[agg.indices[agg.indptr[j]:agg.indptr[j + 1]]])] for j in range(nc)])
        P = csr(P); P.data[:] = 1.0                           # piecewise constant, unit rows at all members (incl. roots)
        Sc = csr((np.ones(nc), (C, np.arange(nc))), shape=(n, nc))
        return dict(P=P, R=csr(P.T), Pdag=csr(Sc.T), Rdag=Sc, P0=Sc, R0=csr(Sc.T), C=C)
    if method == 'PW':                                        # Notay pairwise (double pairwise) aggregation, P piecewise constant
        ml = pyamg.aggregation.pairwise_solver(A, max_levels=2, max_coarse=1)
        P = csr(ml.levels[0].P); T = csr(P @ sp.diags(1 / np.sqrt(np.asarray(P.multiply(P).sum(axis=0)).ravel())))
        return dict(P=P, R=csr(P.T), Pdag=csr(T.T), Rdag=T, P0=T, R0=csr(T.T), P0dag=csr(T.T), agg=True)
    if method in ('SA', 'SAem', 'RN', 'UA'):
        kw = dict(max_levels=2, max_coarse=1, keep=True) if B is None else dict(max_levels=2, max_coarse=1, keep=True, B=B)
        if method in ('SA', 'UA'):
            ml = pyamg.smoothed_aggregation_solver(A, smooth=None if method == 'UA' else 'jacobi', **kw)
            L = ml.levels[0]; T = csr(L.T); P = csr(L.P); R = csr(L.R)
            return dict(P=P, R=R, Pdag=csr(T.T), Rdag=T, P0=T, R0=csr(T.T), P0dag=csr(T.T), Bc=ml.levels[1].B, agg=True)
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
def flow_P(A, P, Pdag, M, k, steps, drop, reproj=False, safe=False):
    """reproj: after truncating an increment X, apply Q again (X <- X - P Pdag X) so that Pdag X = 0 and
       Pdag P' = I hold exactly (only matters for non-injective duals; injection increments have zero C-rows).
       safe: stop the Neumann series at the first increment whose Frobenius norm grows (the flow iteration
       I - M A on the complement is not contractive in norm on this level, e.g. non-M-matrix coarse operators)."""
    for _ in range(steps):
        S = P; X = P; P_ = P; nx = np.inf
        for _ in range(k):                                    # X <- Q T X = T X - P (Pdag T X)
            TX = X - M @ (A @ X); X = csr(TX - P @ (Pdag @ TX))
            if drop:
                X = row_drop(X, drop)
                if reproj: X = csr(X - P_ @ (Pdag @ X))
            if safe:
                nn = sp.linalg.norm(X)
                if not np.isfinite(nn) or nn > nx: break
                nx = nn
            S = S + X
        if drop and reproj: D = row_drop(csr(S - P_), drop); P = csr(P_ + D - P_ @ (Pdag @ D))
        else: P = row_drop(csr(S), drop) if drop else csr(S)
    return P


def pattern_project(X, mask, T):
    """restrict X to the pattern 'mask' (n x nc, structural) and enforce T^T X = 0 exactly on it:
       X_ic -= t_i s_(a(i),c) / w_(a(i),c),  s = sum_{i in a} t_i X_ic,  w = sum_{i in a, (i,c) in mask} t_i^2
       (T has one nonzero per row: aggregation with a scalar near-nullspace)"""
    Mk = mask.tocoo(); r, c = Mk.row, Mk.col
    Xc = csr(X); vals = np.asarray(Xc[r, c]).ravel()
    Tc = csr(T); agg = Tc.indices[Tc.indptr[:-1]]; t = Tc.data[Tc.indptr[:-1]]
    key = agg[r].astype(np.int64) * Mk.shape[1] + c
    uk, inv = np.unique(key, return_inverse=True)
    sk = np.bincount(inv, t[r] * vals, len(uk)); wk = np.bincount(inv, t[r] ** 2, len(uk))
    vals = vals - t[r] * sk[inv] / wk[inv]
    return csr((vals, (r, c)), shape=Mk.shape)


def flow_P_pattern(A, P, T, M, k, steps, ring=1):
    """flow (4.5) with increments kept on the pattern of |A|^ring |T| and T^T X = 0 enforced there (exact P0^dag P' = I)"""
    Ab = csr(abs(A)); Ab.data[:] = 1; mask = csr(abs(T)); mask.data[:] = 1
    for _ in range(ring): mask = csr(Ab @ mask); mask.data[:] = 1
    mask = csr(mask + abs(csr(P)).sign())
    Pd = csr(T.T)
    for _ in range(steps):
        S = P; X = P
        for _ in range(k):
            TX = X - M @ (A @ X); X = csr(TX - P @ (Pd @ TX)); X = pattern_project(X, mask, T); S = S + X
        P = csr(S); P.eliminate_zeros()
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
    levs, A, B = [], csr(A0), None
    while A.shape[0] > coarsest and len(levs) < maxlev:
        e = setup_E(A, method, B); B = e.get('Bc')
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
        if rung.get('flowM', 'jac').startswith('fgs') and 'C' in e:   # truncated Neumann series of F-point GS (D_ff+L_ff)^-1, zero on C
            p = int(rung['flowM'][3:] or 3); Fm = np.ones(A.shape[0]); Fm[e['C']] = 0
            Di = sp.diags(Fm / d); Nl = csr(-Di @ sp.tril(A, -1) @ sp.diags(Fm))
            M = Di; Tk = Di
            for _ in range(p - 1): Tk = csr(Nl @ Tk); M = M + Tk
            M = csr(M)
        elif rung.get('flowM', 'jac').startswith('gs'):          # truncated Neumann series of forward GS (D+L)^-1
            p = int(rung['flowM'][2:] or 3); Di = sp.diags(1 / d); Nl = csr(-Di @ sp.tril(A, -1))
            M = Di; Tk = Di
            for _ in range(p - 1): Tk = csr(Nl @ Tk); M = M + Tk
            M = csr(M)
        if rung.get('start', 'E') == 'inj':
            P, R = e['P0'], e['R0']; Pdag = e.get('P0dag', e['Pdag']); Rdag = csr(Pdag.T)
        else:
            P, R, Pdag, Rdag = e['P'], e['R'], e['Pdag'], e['Rdag']
        dual = rung.get('dual', 'inj')
        if dual != 'inj' and 'C' in e:                         # non-injective exact left inverse P0^dag = [Z, I - Z W]
            P, R, Pdag = dual_cf(P, R, e['C'], dual); Rdag = csr(Pdag.T)
        k, drop = rung.get('k', 1), rung.get('drop', 0.0)
        Rgal = rung.get('R', 'E')                              # 'E': E's R (mapped by tR);  'PT': R = P'^T
        while True:
            if rung.get('pat') and e.get('agg'):
                P1 = flow_P_pattern(A, P, e['P0'], M, k, rung.get('tP', 0), rung['pat'])
            else: P1 = flow_P(A, P, Pdag, M, k, rung.get('tP', 0), drop, rung.get('reproj', False), rung.get('safe', False))
            R1 = csr(P1.T) if Rgal == 'PT' else flow_R(A, R, P1, Pdag, M, k, rung.get('tR', 0), drop)
            if not rung.get('kback') or k <= 1: break
            dc = (R1 @ A @ P1).diagonal()                      # kback: coarse diagonal must stay positive (A has a positive
            if np.all(np.isfinite(dc)) and dc.min() > 1e-8 * abs(dc).max(): break   # diagonal); else shorten the flow
            k -= 1
        L = Level(); L.A, L.P, L.R, L.Pdag = A, P1, R1, Pdag
        L.dual = dual if 'C' in e else 'inj'
        if L.dual != 'inj':
            Fm = np.ones(A.shape[0], bool); Fm[e['C']] = False; L.ZF = csr(Pdag[:, np.flatnonzero(Fm)])
            L.biorth = float(abs(Pdag @ P1 - sp.identity(P1.shape[1])).max())   # ||P0^dag P' - I||_max (drop breaks it)
        L.twgs = bool(rung.get('twgs', 0))                   # twin smoother M' = (I - P' P0^dag) M_GS (exact GS sweep)
        L.sm = 'twin' if rung.get('twin') else rung.get('smoother', 'fcj' if method == 'AIR' else 'gs'); L.D = d
        L.nu, L.nupost, L.wf = rung.get('nu', k), rung.get('nupost', 0), wf
        L.Mfull = not (rung.get('Mf', 'F') == 'F' and 'C' in e)
        L.isC = np.zeros(A.shape[0], bool)
        if 'C' in e: L.isC[e['C']] = True
        L.Fi, L.Ci = np.flatnonzero(~L.isC), np.flatnonzero(L.isC)
        L.AF, L.AC = csr(A[L.Fi]), csr(A[L.Ci])
        L.cr = bool(rung.get('cr', 0)); levs.append(L)
        A = csr(R1 @ A @ P1); A.eliminate_zeros()
        if rung.get('sparsify'): A = sparsify_lump(A, rung['sparsify'])
    lu = spla.splu(sp.csc_matrix(A)); return levs, lu, A


def sparsify_lump(A, tol):
    """non-Galerkin coarse sparsification: drop symmetric pairs a_ij with |a_ij| < tol*sqrt(|a_ii a_jj|), add a_ij to
       a_ii and a_jj (row sums, hence the constant near-nullspace, preserved)"""
    A = sp.coo_matrix(A); d = A.diagonal(); off = A.row != A.col
    small = off & (np.abs(A.data) < tol * np.sqrt(np.abs(d[A.row] * d[A.col])))
    add = np.zeros(A.shape[0]); np.add.at(add, A.row[small], A.data[small])
    keep = ~small
    B = sp.csr_matrix((A.data[keep], (A.row[keep], A.col[keep])), shape=A.shape) + sp.diags(add)
    B = csr(B); B.eliminate_zeros(); return B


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
                if L.twgs and L.dual == 'inj' and not L.Mfull:   # injection dual: M' = F-point GS (forward pre / backward post)
                    pyamg.relaxation.relaxation.gauss_seidel_indexed(L.A, x, b, L.Fi if not post else L.Fi[::-1], iterations=1)
                    self.work += L.AF.nnz + 2 * len(L.Fi)
                    continue
                if L.twgs:                                    # d = (D+L)^-1 r (forward, pre) / (D+U)^-1 r (backward, post)
                    xg = x.copy(); pyamg.relaxation.relaxation.gauss_seidel(L.A, xg, b, iterations=1, sweep='backward' if post else 'forward')
                    dd = xg - x; x = xg - L.P @ (L.Pdag @ dd)
                    self.work += L.A.nnz + L.Pdag.nnz + L.P.nnz + 3 * len(x)
                    continue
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
    'tw JG': dict(twin=1, twgs=1, tP=1, k=2, nu=1, nupost=1, tR=1, drop=0.05),           # Jacobi flow, F-GS smoother
    'tw FGS': dict(twin=1, twgs=1, flowM='fgs3', tP=1, k=2, nu=1, nupost=1, tR=1, drop=0.05),   # F-GS flow and smoother
}
SWEEP2 = ['E', 'tw E k2 R1 post', 'tw JG', 'tw FGS']
