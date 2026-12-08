"""E -> E' for aggregation methods with the complement Q chosen directly (no dual P0^dagger needed).

Objects (one level):
  T   (n x nc)  aggregation of E, column a = b|_a / ||b|_a||          (b = near-nullspace, 1 for scalar problems)
  Q   (n x nq)  sparse basis of ker T^T: one column per edge (i,j) of a spanning tree of each aggregate's graph in A,
                q_ij = (b_j e_i - b_i e_j) / sqrt(b_i^2 + b_j^2)      (2 nonzeros, T^T q = 0), nq = n - nc
  A_Q = Q^T A Q (sparse, SPD for SPD A)
Twin E_Q = E(P', P'^T, M'):
  smoother  M' = Q N Q^T,  N = Gauss-Seidel on A_Q (forward pre, backward post): range M' in range Q, so M' = Q Q^dag M'
  flow      P <- P - Q Y,  Y = drop(w D_Q^-1 Q^T A P)  (k steps): P' - P0 in range Q exactly, whatever the truncation
  fixed pt  Q^T A P* = 0  ->  P* = (I - Q A_Q^-1 Q^T A) P0, range P* = A^-1 range T  (energy-optimal for aggregates)
  2-grid limit (R = P*^T): rho_Q = rho(I - N A_Q)  (compatible relaxation on ker T^T)
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, pyamg
from scipy.sparse.csgraph import minimum_spanning_tree, connected_components

csr = sp.csr_matrix


def aggregates(A, kind, b):
    """0/1 aggregation operator (n x nc) of the literature method"""
    if kind in ('SA', 'UA'):
        ml = pyamg.smoothed_aggregation_solver(A, B=b.reshape(-1, 1), max_levels=2, max_coarse=1, keep=True)
        return csr(ml.levels[0].AggOp)
    if kind == 'SA25':                                        # SA aggregation on a strength graph (theta = 0.25)
        ml = pyamg.smoothed_aggregation_solver(A, B=b.reshape(-1, 1), strength=('symmetric', {'theta': 0.25}), max_levels=2, max_coarse=1, keep=True)
        return csr(ml.levels[0].AggOp)
    if kind == 'PW':                                          # Notay double pairwise (aggregates of ~4)
        P = csr(pyamg.aggregation.pairwise_solver(A, max_levels=2, max_coarse=1).levels[0].P); P.data[:] = 1; return P
    if kind == 'PW2':                                         # single pairwise pass (aggregates of ~2)
        P = csr(pyamg.aggregation.pairwise_solver(A, max_levels=2, max_coarse=1, aggregate=('pairwise', {'theta': 0.25, 'matchings': 1})).levels[0].P)
        P.data[:] = 1; return P
    raise ValueError(kind)


def build_TQ(A, Agg, b):
    """T (weighted, normalized) and the spanning-tree difference basis Q of ker T^T"""
    Agg = csr(Agg); Agg = csr(Agg[:, np.flatnonzero(np.diff(Agg.tocsc().indptr) > 0)])   # drop empty aggregates
    n, nc = Agg.shape; empty = np.flatnonzero(np.diff(Agg.indptr) == 0)
    if len(empty):                                            # unaggregated points -> singleton aggregates
        Agg = csr(sp.hstack([Agg, csr((np.ones(len(empty)), (empty, np.arange(len(empty)))), shape=(n, len(empty)))])); nc = Agg.shape[1]
    agg = Agg.indices                                         # aggregate of each point (one nonzero per row)
    T = csr((b, (np.arange(n), agg)), shape=(n, nc)); nrm = np.sqrt(np.bincount(agg, b ** 2, nc))
    T = csr(T @ sp.diags(1 / nrm))
    Ac = sp.coo_matrix(A); keep = (Ac.row < Ac.col) & (agg[Ac.row] == agg[Ac.col]) & (Ac.data != 0)
    W = sp.coo_matrix((1.0 / (np.abs(Ac.data[keep]) + 1e-300), (Ac.row[keep], Ac.col[keep])), shape=(n, n))
    F = sp.coo_matrix(minimum_spanning_tree(W.tocsr()))       # spanning forest inside aggregates, strong edges preferred
    I, J = list(F.row), list(F.col)
    ncomp, lab = connected_components(csr((np.ones(len(I)), (I, J)), shape=(n, n)), directed=False)
    if len(I) < n - nc:                                       # aggregate disconnected in A's graph: join its components
        first = {}
        for i in range(n):
            key = (agg[i], lab[i])
            if key not in first: first[key] = i
        rep = {}
        for (a, l), i in first.items():
            if a in rep: I.append(rep[a]); J.append(i)
            else: rep[a] = i
    I, J = np.array(I, dtype=int), np.array(J, dtype=int); s = np.sqrt(b[I] ** 2 + b[J] ** 2); nq = len(I)
    Q = csr((np.r_[b[J] / s, -b[I] / s], (np.r_[I, J], np.r_[np.arange(nq), np.arange(nq)])), shape=(n, nq))
    assert nq == n - nc, (nq, n, nc)
    qa = agg[I]; o = np.argsort(qa, kind='stable'); Q = csr(Q[:, o])
    return T, Q, nrm, qa[o]


def build_TQ_core(A, Agg, b, radius=1, theta=0.25):
    """intermediate complement: coarse variable a = b-weighted average over a core S_a (root + in-aggregate strong
       neighbours within graph distance `radius`; radius 0 = root only).  Q = [e_i, i not in a core] + star differences
       (b_j e_r - b_r e_j)/|.| inside each core (columns sorted by aggregate).  Phi_a x = sum_{S_a} b_i x_i / sum_{S_a} b_i^2."""
    if radius == 'all': return build_TQ(A, Agg, b)
    Agg = csr(Agg); Agg = csr(Agg[:, np.flatnonzero(np.diff(Agg.tocsc().indptr) > 0)])
    n, nc = Agg.shape; empty = np.flatnonzero(np.diff(Agg.indptr) == 0)
    if len(empty):
        Agg = csr(sp.hstack([Agg, csr((np.ones(len(empty)), (empty, np.arange(len(empty)))), shape=(n, len(empty)))])); nc = Agg.shape[1]
    agg = Agg.indices
    T = csr((b, (np.arange(n), agg)), shape=(n, nc)); nrm = np.sqrt(np.bincount(agg, b ** 2, nc)); T = csr(T @ sp.diags(1 / nrm))
    C = sp.coo_matrix(A); off = C.row != C.col
    rmax = np.zeros(n); np.maximum.at(rmax, C.row[off], np.abs(C.data[off]))
    strong = off & (agg[C.row] == agg[C.col]) & (np.abs(C.data) >= theta * rmax[C.row])
    S = csr((np.ones(strong.sum()), (C.row[strong], C.col[strong])), shape=(n, n))   # in-aggregate strong graph
    deg = np.diff(S.indptr)
    order = np.lexsort((-deg, agg)); first = np.r_[0, np.flatnonzero(np.diff(agg[order])) + 1]
    root = order[first]                                       # per aggregate: point with most strong in-aggregate links
    core = np.zeros(n, bool); core[root] = True; rootof = np.full(n, -1); rootof[root] = root
    front = root.copy()
    for _ in range(radius):                                   # grow cores along strong in-aggregate edges
        nb = S[front].tocoo(); new = nb.col[~core[nb.col]]; src = front[nb.row[~core[nb.col]]]
        new, ix = np.unique(new, return_index=True); core[new] = True; rootof[new] = rootof[src[ix]]; front = new
    rows, cols, vals, lab = [], [], [], []; c = 0
    for i in np.flatnonzero(~core):                           # unit vectors at non-core points
        rows.append(i); cols.append(c); vals.append(1.0); lab.append(agg[i]); c += 1
    for j in np.flatnonzero(core & (rootof != np.arange(n))): # star differences inside cores
        r = rootof[j]; s = np.sqrt(b[r] ** 2 + b[j] ** 2)
        rows += [r, j]; cols += [c, c]; vals += [b[j] / s, -b[r] / s]; lab.append(agg[j]); c += 1
    Q = csr((vals, (rows, cols)), shape=(n, c)); lab = np.array(lab, dtype=int)
    assert c == n - nc, (c, n, nc)
    o = np.argsort(lab, kind='stable'); return T, csr(Q[:, o]), nrm, lab[o]


def drop_cols(X, tol):
    """drop entries |x_ij| < tol * max_i |x_ij| (column-relative), no lumping"""
    if tol <= 0: return X
    X = sp.csc_matrix(X); X.eliminate_zeros()
    cm = np.zeros(X.shape[1]); np.maximum.at(cm, np.repeat(np.arange(X.shape[1]), np.diff(X.indptr)), np.abs(X.data))
    keep = np.abs(X.data) >= tol * np.repeat(cm, np.diff(X.indptr)); X.data[~keep] = 0; X.eliminate_zeros(); return csr(X)


FL = [0]                                                      # setup flop counter (multiply-adds of sparse products)
def mm(X, Y):
    X, Y = csr(X), csr(Y); FL[0] += int(np.diff(Y.indptr)[X.indices].sum()) if X.nnz else 0; return csr(X @ Y)


class Lev: pass


def block_parts(AQ, qa):
    """per-aggregate blocks of A_Q (Q columns sorted by aggregate): D_B, block-lower (D_B + L_B), block-upper (D_B + U_B)"""
    C = sp.coo_matrix(AQ); same = qa[C.row] == qa[C.col]
    DB = csr((C.data[same], (C.row[same], C.col[same])), shape=AQ.shape)
    low = csr((C.data[~same & (C.row > C.col)], (C.row[~same & (C.row > C.col)], C.col[~same & (C.row > C.col)])), shape=AQ.shape)
    up = csr((C.data[~same & (C.row < C.col)], (C.row[~same & (C.row < C.col)], C.col[~same & (C.row < C.col)])), shape=AQ.shape)
    return DB, csr(DB + low), csr(DB + up)


def block_inv(DB, qa):
    """explicit inverse of the block-diagonal D_B (blocks are small: aggregate size - 1)"""
    rows, cols, vals = [], [], []; DBd = DB.tocsr(); starts = np.r_[0, np.flatnonzero(np.diff(qa)) + 1, len(qa)]
    for s0, s1 in zip(starts[:-1], starts[1:]):
        Bi = np.linalg.inv(DBd[s0:s1, s0:s1].toarray()); ii, jj = np.meshgrid(np.arange(s0, s1), np.arange(s0, s1), indexing='ij')
        rows.append(ii.ravel()); cols.append(jj.ravel()); vals.append(Bi.ravel())
    return csr((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=DB.shape)


def build(A, kind='SA', k=2, drop=0.05, P0='T', coarsest=100, maxlev=12, flowM='bjac', N='bgs', ring=None, core='all'):
    """multilevel twin E_Q; P0 = 'T' (unsmoothed aggregation) or 'SA' (E's smoothed P: (I - w D^-1 A) T)"""
    levs = []; A = csr(A); b = np.ones(A.shape[0]); FL[0] = 0
    while A.shape[0] > coarsest and len(levs) < maxlev:
        Agg = aggregates(A, kind, b)
        T, Q, nrm, qa = build_TQ_core(A, Agg, b, core)
        if T.shape[1] >= 0.9 * A.shape[0] or Q.shape[1] == 0: break
        AQ = mm(mm(Q.T, A), Q); dQ = AQ.diagonal()
        from pyamg.util.linalg import approximate_spectral_radius
        DB, LB, UB = block_parts(AQ, qa)
        Dinv = block_inv(DB, qa) if (flowM == 'bjac' or N == 'bjac') else sp.diags(1 / dQ)
        if flowM != 'bjac': Dfl = sp.diags(1 / dQ)
        else: Dfl = Dinv
        w = 4 / (3 * approximate_spectral_radius(csr(mm(Dfl, AQ))))
        P = T
        if P0 == 'SA':
            d = A.diagonal(); wa = 4 / (3 * approximate_spectral_radius(csr(sp.diags(1 / d) @ A)))
            P = csr(T - wa * mm(sp.diags(1 / d), mm(A, T)))
        if ring is not None:                                  # fixed pattern for Y: Q columns touching |A|^ring T
            G = csr(abs(A)); G.data[:] = 1; S = csr(abs(T)); S.data[:] = 1
            for _ in range(ring): S = csr(G @ S); S.data[:] = 1
            Qb = csr(abs(Q)); Qb.data[:] = 1; Ymask = csr(Qb.T @ S); Ymask.data[:] = 1
        for _ in range(k):                                    # flow in Q-coordinates: P <- P - Q drop(w D_Q^-1 Q^T A P)
            Y = csr(w * mm(Dfl, mm(Q.T, mm(A, P))))
            if ring is not None: Y = csr(Y.multiply(Ymask)); Y.eliminate_zeros()
            P = csr(P - mm(Q, drop_cols(Y, drop)))
        L = Lev(); L.A, L.Q, L.AQ, L.P, L.T = A, Q, csr(AQ), P, T; L.R = csr(P.T); L.N = N
        if N == 'bgs':                                        # block GS: LU of block-triangular parts (natural order, fill only in blocks)
            L.lul = spla.splu(sp.csc_matrix(LB), permc_spec='NATURAL'); L.luu = spla.splu(sp.csc_matrix(UB), permc_spec='NATURAL')
            L.nwork = L.lul.L.nnz + L.lul.U.nnz                   # cost of one block sweep
        levs.append(L)
        A = mm(mm(L.R, A), P); A.eliminate_zeros(); b = nrm   # coarse near-nullspace: P* b_c ~ b with b_c = ||b|_a||
    return levs, spla.splu(sp.csc_matrix(A)), A, FL[0]


class Solver:
    def __init__(self, levs, lu, Ac):
        self.levs, self.lu, self.Ac = levs, lu, Ac; self.work = 0.0; self.nnz0 = levs[0].A.nnz

    def smooth(self, L, x, b, post):                          # x <- x + Q N Q^T (b - A x), N = GS on A_Q
        r = b - L.A @ x; g = L.Q.T @ r
        if L.N == 'bgs':
            y = (L.luu if post else L.lul).solve(g); self.work += L.A.nnz + 2 * L.Q.nnz + L.nwork + 2 * len(x)
        else:
            y = np.zeros(L.AQ.shape[0])
            pyamg.relaxation.relaxation.gauss_seidel(L.AQ, y, g, iterations=1, sweep='backward' if post else 'forward')
            self.work += L.A.nnz + 2 * L.Q.nnz + L.AQ.nnz + 2 * len(x)
        return x + L.Q @ y

    def cyc(self, l, b, x):
        if l == len(self.levs): return self.lu.solve(b)
        L = self.levs[l]; x = self.smooth(L, x, b, False)
        r = b - L.A @ x; rc = L.R @ r; self.work += L.A.nnz + L.R.nnz
        ec = self.cyc(l + 1, rc, np.zeros(L.P.shape[1])); x = x + L.P @ ec; self.work += L.P.nnz
        return self.smooth(L, x, b, True)

    def solve(self, b, tol=1e-8, maxit=200):
        x = np.zeros_like(b); nb = np.linalg.norm(b); res, wus = [1.0], [0.0]
        for _ in range(maxit):
            x = self.cyc(0, b, x); res.append(np.linalg.norm(b - self.levs[0].A @ x) / nb); wus.append(self.work / self.nnz0)
            if res[-1] < tol or not np.isfinite(res[-1]) or res[-1] > 1e6: break
        return x, res, wus


def opcx(levs, Ac):
    return (sum(L.A.nnz for L in levs) + Ac.nnz) / levs[0].A.nnz


def run(A, kind='SA', tol=1e-8, maxit=200, **kw):
    b = A @ np.random.default_rng(0).standard_normal(A.shape[0])
    levs, lu, Ac, fl = build(A, kind, **kw); x, res, wus = Solver(levs, lu, Ac).solve(b, tol, maxit)
    return dict(ok=bool(res[-1] < tol), cyc=len(res) - 1, wu=float(wus[-1]), setup=fl / A.nnz, oc=opcx(levs, Ac),
                nlev=len(levs) + 1, Pnnz=levs[0].P.nnz / levs[0].P.shape[1])


def cr_rate(A, kind='SA'):
    """two-grid limit rho_Q = rho of symmetric GS on A_Q = Q^T A Q (power iteration)"""
    b = np.ones(A.shape[0]); Agg = aggregates(csr(A), kind, b); T, Q, _, _ = build_TQ(csr(A), Agg, b); AQ = csr(Q.T @ A @ Q)
    Lo, Up = sp.tril(AQ, format='csr'), sp.triu(AQ, format='csr')
    G = lambda x: (lambda y: y - spla.spsolve_triangular(Up, AQ @ y, lower=False))(x - spla.spsolve_triangular(Lo, AQ @ x, lower=True))
    ev = spla.eigs(spla.LinearOperator(AQ.shape, matvec=G, dtype=float), k=1, which='LM', tol=1e-3, maxiter=3000, return_eigenvectors=False)
    return float(abs(ev[0])), Agg.shape[1] / A.shape[0]
