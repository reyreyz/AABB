"""Multilevel E' (recursive twin) and multilevel baselines.

Twin hierarchy, level l with operator A_l (A_0 = A):
  1. run the literature method's own two-level setup on A_l (pyamg, max_levels=2) -> splitting / aggregates, P_E, R_E
  2. complement Q_l, start P0_l (C/F: P_E; aggregation: tentative T with near-kernel B_l), R0_l
  3. sparse transfer flow (recommended fixed rule, same as the two-grid study):
       RS/RSd v3 : k=2 from P_E, drop 0.02, row-sum;   R k=2 drop 0.01 (R = P^T if A_l symmetric)
       SA/UA/PW v5: k=4 from T,  drop 0.05, multiplicative rescale preserving P (Phi B_l);  R as above
       AIR v9    : P k=1 from P_E drop 0.05 row-sum;  R k=1 from R_E drop 0.01, per-row budget nnz(R_E row)
  4. A_{l+1} = R_l A_l P_l (Galerkin, sparse), B_{l+1} = Phi_l B_l;  stop when n <= max_coarse (sparse LU there).
Smoothers per level (as in the two-grid study): symmetric (a f, q f | q b, a b), nonsymmetric (a f, q b | q f, a b),
AIR (- | q f, q f, C f);  a = line-block GS on A_l, q = line-block GS on A_Q, C = line GS on the C points.

Baselines (full pyamg hierarchies, same max_coarse, sparse LU on the coarsest level):
  ML-E      : the method as shipped (default smoothers)
  ML-E_blk  : same hierarchy, line-block GS on A_l at every level (AIR: on the F points), sweeps (f,f | f,f) / (- | f,f)
  ML-E_blkfull (AIR): line-block GS on all of A_l
  ML-E_ff   : point GS, 2 forward sweeps pre and post (AIR: post only, F points)
  ML-E_best = the best of these per problem.

The transfer flow is computed in column chunks with sparse storage between steps (columns of the flow are independent;
the row rescale is applied after each step from row sums accumulated over the chunks), so it runs at any size.
"""
import os, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, pyamg, warnings
# cycle configuration (env RBCYCLE): 'hybrid' = the earlier method as used (sweeps on A and complement sweeps on both sides);
# 'tpt' = one sweep per side (propagators, rightmost first; T, T' line-block GS on A, on Q^T A Q).  env RBTPT:
#         'fb' (default): T_b C T'_f for RS, RSd, SA, UA, PW; AIR: env RBAIRPOST 'none' -> C T'_f, 'fc' -> fc_jacobi after T'_f.
#         'analog': SPD T_b C T'_f, nonsymmetric T_b C T'_b, AIR T_C C T'_f.
#         'theory': T_b T_f C T'_f^2 (two CR sweeps before, forward then backward sweep on A after); AIR: C T'_f.
#                   Matched baseline: T_b T_f C T_f^2 on pyamg's hierarchy; AIR: pyamg's default.
#         Matched baseline (ml_matched): pyamg's hierarchy with T_f C T_b; AIR: pyamg's default (no pre, F, F, C Jacobi after).
# env RBFMODE: coarse filter mode used by twin_auto ('path' as before, or 'galerkin').
CYCLE = os.environ.get('RBCYCLE', 'hybrid'); TPT = os.environ.get('RBTPT', 'fb'); AIRPOST = os.environ.get('RBAIRPOST', 'fc'); FMODE_AUTO = os.environ.get('RBFMODE', 'path')
PAIR = os.environ.get('RBPAIR', '')   # 'ff': T on A ordered F first with the F-lines of A_Q (paired_solver), ours and matched
import twogrid as TG, twogrid_blk as TB, emap_q as EQ
warnings.filterwarnings('ignore')
csr = sp.csr_matrix


# ------------------------------------------------------------------ line-block GS helpers
def line_solver(M, theta=0.5, cap=128, lab=None):
    """returns apply(r, d): block-lower ('f') / block-upper ('b') solve of the strength-line splitting of M
    (lab given: these line labels, blocks ordered by label, instead of the strength lines of M)"""
    M = csr(M); lab = TB.strong_labels(M, theta, cap) if lab is None else np.asarray(lab); perm = np.argsort(lab, kind='stable')
    _, LB, UB = EQ.block_parts(M[perm][:, perm], lab[perm])
    ll = spla.splu(sp.csc_matrix(LB), permc_spec='NATURAL'); lu = spla.splu(sp.csc_matrix(UB), permc_spec='NATURAL')
    def apply(r, d):
        y = np.empty_like(r); y[perm] = (ll if d == 'f' else lu).solve(r[perm]); return y
    n = M.shape[0]                                    # multiply-adds of one triangular solve with the stored factors
    apply.cost = {'f': ll.L.nnz + ll.U.nnz - n, 'b': lu.L.nnz + lu.U.nnz - n}
    # efficient in-place block GS: off-block entries read once + solve with an LU of the diagonal blocks (fill-reducing order)
    Mp = sp.coo_matrix(M[perm][:, perm]); inb = lab[perm][Mp.row] == lab[perm][Mp.col]
    D = sp.csc_matrix((Mp.data[inb], (Mp.row[inb], Mp.col[inb])), shape=M.shape); fd = spla.splu(D)
    apply.cost_eff = M.nnz - D.nnz + fd.L.nnz + fd.U.nnz - n
    apply.diag_nnz = D.nnz
    return apply


FJAC = float(os.environ.get('RBFJAC', '0'))
DSCALE = float(os.environ.get('RBDSCALE', '1'))   # multiplies the transfer drop tolerances; 0: no dropping (global flow)
NOFILT = os.environ.get('RBNOFILT', '') == '1'      # 1: twin_auto tries only delta = 0 (no coarse filter)
# RBFJAC > 0: the F-relaxation T'_f uses point Jacobi on A_Q with this weight instead of line-block GS


def jac_solver(M, w):
    """apply(r, d) = w D^{-1} r (point Jacobi on M); cost_eff = nnz(M) (residual on M + scaling)"""
    M = csr(M); dinv = w / M.diagonal(); n = M.shape[0]
    def apply(r, d): return dinv * r
    apply.cost = {'f': n, 'b': n}; apply.cost_eff = M.nnz; apply.diag_nnz = n
    return apply


def paired_solver(A, Q, theta=0.5, cap=128):
    """line-block GS on A paired exactly with the complement sweep on A_Q = Q^T A Q (RBPAIR=ff).  Q has one nonzero per
    column (unit vectors, possibly scaled), at the F rows.  Order F first, the F-lines are the strength lines of A_Q (the
    lines of line_solver(A_Q)), the C-lines are those of A_cc.  M = block-lower part of A in this order is block lower
    triangular in [F; C], so Q^T M^{-1} = L_Q^{-1} Q^T (up to the diagonal scaling of Q) and
        Qbar T_f Q = I - L_Q^{-1} A_Q,
    the CR operator of T'_f = I - Q L_Q^{-1} Q^T A: T'_f is the twin of this T_f."""
    A = csr(A); n = A.shape[0]; Qc = sp.csc_matrix(Q); assert np.all(np.diff(Qc.indptr) == 1)
    F = Qc.indices; C = np.setdiff1d(np.arange(n), F)
    labF = TB.strong_labels(csr(Q.T @ A @ Q), theta, cap); lab = np.empty(n, int); lab[F] = labF
    if len(C): lab[C] = TB.strong_labels(A[C][:, C], theta, cap) + labF.max() + 1
    return line_solver(A, theta, cap, lab=lab)


def sweep_cost(A, ap, Q=None, rows=None):
    """multiply-adds of ONE in-place block-GS sweep x_I <- D_II^{-1}(b_I - sum_{J != I} M_IJ x_J) on the matrix M that the
    line solver ap was built for (ap.cost_eff = off-block nnz(M) + LU solve of the diagonal blocks):
      M = A                                : ap.cost_eff
      M = A[rows][:, rows] (C/F subset)    : couplings to the other rows nnz(A[rows]) - nnz(M), + ap.cost_eff
      M = A_Q = Q^T A Q, Q = selection*diag: as a subset, + |rows| scalings
      M = A_Q, general Q                   : residual nnz(A) + Q^T r nnz(Q) + ap.cost_eff + prolongation nnz(Q)"""
    A = csr(A); rn = np.diff(A.indptr); nM = ap.cost_eff
    if rows is not None: return rn[rows].sum() - (A[rows][:, rows]).nnz + nM
    if Q is None: return nM
    Q = sp.csc_matrix(Q)
    if np.all(np.diff(Q.indptr) == 1):
        sel = Q.indices; return rn[sel].sum() - (A[sel][:, sel]).nnz + nM + len(sel)
    return A.nnz + 2 * Q.nnz + nM


# ------------------------------------------------------------------ complement with a near-kernel vector B
def complement_B(A, meth, ml, B):
    n = A.shape[0]
    if meth in ('RS', 'RSd', 'AIR'):
        C = np.flatnonzero(ml.levels[0].splitting); F = np.setdiff1d(np.arange(n), C)
        Q = csr((np.ones(len(F)), (F, np.arange(len(F)))), shape=(n, len(F)))
        P0 = csr((np.ones(len(C)), (C, np.arange(len(C)))), shape=(n, len(C)))
        return Q, P0, csr(P0.T), C
    if meth == 'PW': Agg = csr(ml.levels[0].P); Agg.data[:] = 1
    else: Agg = csr(ml.levels[0].AggOp)
    T, Q, _, qa = EQ.build_TQ_core(A, Agg, B, 0)
    return Q, T, csr(T.T), None


# ------------------------------------------------------------------ sparse, chunked transfer flow
def flow_sparse(A, Q, X0, M, Bm, k, drop, keep_rows, cvec=None, budget=None, chunk=384, theta=0.5, cap=128):
    """X_{j+1} = X0 - Q Y_{j+1},  Y_{j+1} = Y_j + N_B (Bm - M Y_j)  (N_B: symmetric line-block GS on M), then drop
    |x_ij| < drop * max_i |x_ij| on rows outside keep_rows (budget: also keep the budget[j] largest of column j), then
    (cvec given) multiplicative row rescale x_i *= (X c)_i,pre / (X c)_i,post on non-core rows; Y recovered from X."""
    N1 = line_solver(M, theta, cap); M = csr(M)
    def N(R):
        if FJAC > 0: return sp.diags(FJAC / M.diagonal()) @ R                            # RBFJAC: one F-Jacobi step
        Z = N1(R, 'f'); return Z + N1(R - M @ Z, 'b')
    X0 = sp.csc_matrix(X0); Bm = sp.csc_matrix(Bm); Qc = csr(Q); QtQ = spla.splu(sp.csc_matrix(Q.T @ Q))
    n, nc = X0.shape; Y = sp.csc_matrix((Q.shape[1], nc)); X = None
    for _ in range(k):
        blocks, s0, s1 = [], np.zeros(n), np.zeros(n)
        for c0 in range(0, nc, chunk):
            cs = slice(c0, min(c0 + chunk, nc))
            Yc = Y[:, cs].toarray(); Yc = Yc + N(Bm[:, cs].toarray() - M @ Yc)
            Xc = X0[:, cs].toarray() - Qc @ Yc; Xs = np.abs(Xc)
            small = (Xs < drop * Xs.max(axis=0, keepdims=True)) & ~keep_rows[:, None]
            if budget is not None:
                topk = np.zeros_like(small)
                for jj, j in enumerate(range(cs.start, cs.stop)):
                    c = np.where(keep_rows, -np.inf, Xs[:, jj]); kk = max(int(budget[j]) - int((Xc[keep_rows, jj] != 0).sum()), 0)
                    if kk > 0: topk[np.argpartition(-c, min(kk, n - 1))[:kk], jj] = True
                small &= ~topk
            if cvec is not None: s0 += Xc @ cvec[cs]
            Xc[small] = 0
            if cvec is not None: s1 += Xc @ cvec[cs]
            blocks.append(sp.csc_matrix(Xc))
        X = sp.hstack(blocks, format='csc')
        if cvec is not None:
            ok = (~keep_rows) & (np.abs(s1) > 1e-14); f = np.ones(n); f[ok] = s0[ok] / s1[ok]; X = sp.csc_matrix(sp.diags(f) @ X)
        D = (Qc.T @ (X0 - X)).tocsc(); yb = []
        for c0 in range(0, nc, chunk):
            Yc = QtQ.solve(D[:, c0:min(c0 + chunk, nc)].toarray()); Yc[np.abs(Yc) < 1e-15 * max(np.abs(Yc).max(), 1e-300)] = 0
            yb.append(sp.csc_matrix(Yc))
        Y = sp.hstack(yb, format='csc')
    X = csr(X); X.eliminate_zeros(); return X


# ------------------------------------------------------------------ one twin level
def is_sym(A): return bool(abs(A - A.T).max() <= 1e-12 * abs(A).max())


def twin_level(A, meth, B, local=False, pcap=False, capf=1.0, capfix=None):
    """returns dict(P, R, Q, C, sym, Bc) for the recommended sparse rule on A with near-kernel B"""
    A = csr(A); sym = is_sym(A); ml = TG.ml_E(A, meth) if meth not in ('SA', 'UA') else \
        pyamg.smoothed_aggregation_solver(A, B=B.reshape(-1, 1), max_levels=2, max_coarse=1, keep=True, coarse_solver='splu',
                                          **({} if meth == 'SA' else dict(smooth=None)))
    Q, P0, R0, C = complement_B(A, meth, ml, B)
    def flow(A_, Q_, X0, *a, **k):
        a = (a[0], a[1], a[2], a[3] * DSCALE) + tuple(a[4:])
        if DSCALE == 0: return flow_sparse(A_, Q_, X0, *a, **k)
        if pcap:                                     # cap column j at capf x nnz of the literature method's own column (C/F: P_E / R_E^T;
            Z = sp.csc_matrix(X0)                    #   aggregation: one smoothing step of T, i.e. nnz(|A| |T|)[:, j])
            if meth in ('SA', 'UA', 'PW'): G = csr(abs(A_)); G.data[:] = 1; Zb = csr(abs(Z)); Zb.data[:] = 1; Z = sp.csc_matrix(G @ Zb)
            k['colcap'] = np.ceil(capf * np.diff(Z.indptr)).astype(int) if capfix is None else np.full(Z.shape[1], int(capfix))
        return flow_local(A_, Q_, X0, *a, **k)[0] if (local or pcap) else flow_sparse(A_, Q_, X0, *a, **k)
    Phi = TG.phi_of(Q, P0); keep = np.zeros(A.shape[0], bool); keep[np.unique(Phi.indices)] = True
    AQ = csr(Q.T @ A @ Q); AQT = csr(AQ.T)
    if meth in ('RS', 'RSd', 'AIR'):
        PE, RE = csr(ml.levels[0].P), csr(ml.levels[0].R)
        if meth == 'AIR':
            P = flow(A, Q, PE, AQ, Q.T @ (A @ PE), 1, 0.05, keep, cvec=np.ones(PE.shape[1]))
            RT = flow(A, Q, RE.T, AQT, Q.T @ (A.T @ RE.T), 1, 0.01, keep, budget=np.diff(RE.indptr))
            return dict(P=P, R=csr(RT.T), Q=Q, C=C, sym=sym, Bc=None, AQ=AQ)
        S0, T0 = PE, RE; cv = np.ones(PE.shape[1]); k, dp = 2, 0.02; Bc = None
    else:
        S0, T0 = P0, R0; Bc = np.asarray(Phi @ B).ravel(); cv = Bc; k, dp = 4, 0.05
    P = flow(A, Q, S0, AQ, Q.T @ (A @ S0), k, dp, keep, cvec=cv)
    R = csr(P.T) if sym else csr(flow(A, Q, T0.T, AQT, Q.T @ (A.T @ T0.T), k, 0.01, keep).T)
    return dict(P=P, R=R, Q=Q, C=C, sym=sym, Bc=Bc, AQ=AQ)


def _filter_path(A, C, drop, paths=False):
    """symmetric A. A dropped off-diagonal a_ij > 0 contributes -a(e_i-e_j)(e_i-e_j)^T; removing it and adding a to a_ii, a_jj
    gives A + a(e_i-e_j)(e_i-e_j)^T >= A.  A dropped a_ij = -w < 0 is the edge w(e_i-e_j)(e_i-e_j)^T; it is rerouted through
    a kept common neighbour k using (u+v)(u+v)^T <= (1+t)uu^T + (1+1/t)vv^T  (u = e_i-e_k, v = e_k-e_j), i.e. edge (i,k)
    gains w(1+t), edge (k,j) gains w(1+1/t), t = c_ik/c_kj (equal relative growth).  Hence A_f >= A (coarse correction cannot
    overshoot) and A_f 1 = A 1 (constants kept).  Edges with no common neighbour are kept."""
    n = A.shape[0]; r, c, v = C.row, C.col, C.data
    up = drop & (r < c); keepm = ~drop & (r != c)
    K = csr((np.where(v[keepm] < 0, -v[keepm], 0.0), (r[keepm], c[keepm])), shape=(n, n)); K.eliminate_zeros(); K.sort_indices()
    keys = np.repeat(np.arange(n), np.diff(K.indptr)).astype(np.int64) * n + K.indices; kv = K.data
    di, dj, dv = r[up], c[up], v[up]
    dD = np.zeros(n); rows, cols, vals = [], [], []
    pos = dv > 0                                      # positive entries: pair lumping
    np.add.at(dD, di[pos], dv[pos]); np.add.at(dD, dj[pos], dv[pos])
    ng = np.flatnonzero(~pos); I, J, W = di[ng], dj[ng], -dv[ng]
    deg = np.diff(K.indptr)[I]; E = np.repeat(np.arange(len(ng)), deg)
    off = np.repeat(K.indptr[I], deg) + (np.arange(deg.sum()) - np.repeat(np.cumsum(deg) - deg, deg))
    kk = K.indices[off]; cik = kv[off]; q = J[E].astype(np.int64) * n + kk
    p = np.clip(np.searchsorted(keys, q), 0, len(keys) - 1); ckj = np.where(keys[p] == q, kv[p], 0.0)
    sc = np.minimum(cik, ckj); o = np.lexsort((-sc, E)); first = np.r_[True, E[o][1:] != E[o][:-1]][:len(o)]
    sel = o[first]; sel = sel[sc[sel] > 0]; e = E[sel]
    found = np.zeros(len(ng), bool); found[e] = True
    i_, j_, k_, w_ = I[e], J[e], kk[sel], W[e]; t = cik[sel] / ckj[sel]
    gik, gkj = w_ * (1 + t), w_ * (1 + 1 / t)
    for (a_, b_, g) in ((i_, k_, gik), (k_, j_, gkj)):
        rows += [a_, b_]; cols += [b_, a_]; vals += [-g, -g]; np.add.at(dD, a_, g); np.add.at(dD, b_, g)
    np.add.at(dD, i_, -w_); np.add.at(dD, j_, -w_)
    kd = ~drop; nf = ng[~found]                       # restore unrerouted negative entries (both triangles)
    rows += [di[nf], dj[nf]]; cols += [dj[nf], di[nf]]; vals += [dv[nf], dv[nf]]
    B = csr((v[kd], (r[kd], c[kd])), shape=(n, n))
    if rows: B = B + csr((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    B = csr(B + sp.diags(dD))
    if not paths: return B
    kk_up = np.full(len(di), -1); kk_up[ng[e]] = k_     # for each dropped upper pair (di, dj): the rerouting node, -1 if none
    return B, (di, dj, kk_up)


def _filter_path_ns(A, drop_fn):
    """nonsymmetric A = S + K (S symmetric, K skew).  A pair {i,j} is dropped when both a_ij and a_ji are small (drop_fn).
    S: the symmetric path rerouting above (S_f >= S in the Loewner order, S_f 1 = S 1).  K: each dropped skew pair
    kappa (e_i e_j^T - e_j e_i^T) is rerouted through the same node k as kappa (e_i e_k^T - e_k e_i^T) + kappa (e_k e_j^T - e_j e_k^T)
    (row and column sums kept, x^T K_f x = 0); kept in place where S found no rerouting node.  Hence
    x^T A_f x >= x^T A x for all x, A_f 1 = A 1 and 1^T A_f = 1^T A."""
    A = csr(A); n = A.shape[0]
    U = abs(A) + abs(A.T); U = sp.coo_matrix(U); r, c = U.row, U.col               # union pattern
    aij = np.asarray(A[r, c]).ravel(); aji = np.asarray(A[c, r]).ravel()
    sv, kv = (aij + aji) / 2, (aij - aji) / 2
    dr = drop_fn(r, c, aij) & drop_fn(c, r, aji) & (r != c)                           # pair-symmetric drop mask
    Sc = sp.coo_matrix((sv, (r, c)), shape=(n, n))
    Sf, (di, dj, kk) = _filter_path(A, Sc, dr, paths=True)
    keepK = ~dr & (r != c)                                                            # skew part of kept pairs
    rows, cols, vals = [r[keepK]], [c[keepK]], [kv[keepK]]
    key = r.astype(np.int64) * n + c; o = np.argsort(key); ks = key[o]
    kap = kv[o[np.searchsorted(ks, di.astype(np.int64) * n + dj)]]                    # skew value of each dropped pair (i<j)
    rt = kk >= 0
    i_, j_, k_, q = di[rt], dj[rt], kk[rt], kap[rt]                                   # rerouted: i->k, k->j
    rows += [i_, k_, k_, j_]; cols += [k_, i_, j_, k_]; vals += [q, -q, q, -q]
    nr = ~rt                                                                          # not rerouted: keep in place
    rows += [di[nr], dj[nr]]; cols += [dj[nr], di[nr]]; vals += [kap[nr], -kap[nr]]
    Kf = csr((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    return csr(Sf + Kf)


STRONG_ABS = True          # bounded redistribution weights (fix: signed weights blew up on mixed-sign rows)
DROP_MIN = True            # contrast-safe drop criterion (fix: geometric mean dropped large entries next to jumps)


def filter_lump(A, tol, mode='abs'):
    """drop off-diagonal a_ij with |a_ij| < tol * sqrt(m_i m_j), m_i = max_k!=i |a_ik| (symmetric criterion).
    mode 'sum': add a_ij to a_ii (row sums kept; can lower the energy -> coarse correction may overshoot).
    mode 'abs': add |a_ij| to a_ii (each dropped pair adds |a|(e_i + s e_j)(e_i + s e_j)^T >= 0, so the filtered operator is
                >= the Galerkin one in the Loewner order for symmetric A: the coarse correction cannot overshoot)."""
    A = csr(A, copy=True); A.sum_duplicates(); A.sort_indices(); C = sp.coo_matrix(A, copy=True); off = C.row != C.col; a = np.abs(C.data) * off
    mx = np.zeros(A.shape[0]); np.maximum.at(mx, C.row, a)
    ref = np.minimum(mx[C.row], mx[C.col]) if DROP_MIN else np.sqrt(mx[C.row] * mx[C.col])
    drop = off & (a < tol * ref)                     # DROP_MIN: small in BOTH rows (the geometric mean drops, next to a
    if mode == 'path' and is_sym(A):                 # SPD- and constant-preserving rerouting (edge-Laplacian view):
        return _filter_path(A, C, drop)
    if mode == 'pathns':                             # symmetric levels as 'path'; nonsymmetric: symmetric part rerouted,
        if is_sym(A): return _filter_path(A, C, drop)    # skew part rerouted along the same paths (see _filter_path_ns)
        ref_of = lambda i, j: np.minimum(mx[i], mx[j]) if DROP_MIN else np.sqrt(mx[i] * mx[j])
        return _filter_path_ns(A, lambda i, j, a_: np.abs(a_) < tol * ref_of(i, j))
    if mode in ('strong', 'path'):                             # distribute the dropped mass of row i over its kept strong couplings,
        n = A.shape[0]; dsum = np.bincount(C.row[drop], C.data[drop], n)          # proportionally to a_ik (row sums kept,
        st = off & ~drop & (a >= 0.25 * mx[C.row])                                  # diagonal untouched); then symmetrise
        wv = np.abs(C.data) if STRONG_ABS else C.data                                # STRONG_ABS: weights |a_ik| / sum|a_ik| <= 1
        ssum = np.bincount(C.row[st], wv[st], n); val = C.data.copy()               # (signed weights blow up when strong couplings
        ok = st & (np.abs(ssum[C.row]) > 1e-300); val[ok] += dsum[C.row[ok]] * wv[ok] / ssum[C.row[ok]]   # of mixed sign nearly cancel)
        nos = np.abs(ssum) <= 1e-300; keep = ~drop
        B = csr((val[keep], (C.row[keep], C.col[keep])), shape=A.shape) + sp.diags(np.where(nos, dsum, 0))
        if is_sym(A): B = (B + B.T) / 2
        return csr(B)
    lump = np.bincount(C.row[drop], (np.abs(C.data) if mode == 'abs' else C.data)[drop], A.shape[0])
    B = csr((C.data[~drop], (C.row[~drop], C.col[~drop])), shape=A.shape); return csr(B + sp.diags(lump))


class TwinML:
    def __init__(self, A, meth, max_coarse=50, max_levels=12, local=False, pcap=False, afilt=0.0, capf=1.0, cap0=False, fmode='abs', capfix=None, lv0=None):
        A = csr(A); self.meth = meth; self.L = []; B = np.ones(A.shape[0])
        while A.shape[0] > max_coarse and len(self.L) < max_levels - 1:
            if lv0 is not None and not self.L: lv = lv0                # level 0 shared between hierarchies (auto fallback)
            else: lv = twin_level(A, meth, B, local, (pcap or capfix is not None) and (cap0 or len(self.L) >= 1), capf, capfix)
            lv['A'] = A
            Ac = csr(lv['R'] @ A @ lv['P']); Ac.data[np.abs(Ac.data) < 1e-14 * np.abs(Ac.data).max()] = 0; Ac.eliminate_zeros()
            if afilt > 0:
                if fmode == 'galerkin':                            # filter only where it cannot amplify the error: A symmetric and
                    Pl, Rl = lv['P'], lv['R']                      # R = P^T (then A_f >= P^T A P gives ||I - P A_f^-1 P^T A||_A <= 1)
                    gal = lv['sym'] and abs(Rl - Pl.T).max() <= 1e-12 * max(abs(Pl).max(), 1e-300)
                    if gal: Ac = filter_lump(Ac, afilt, 'path')
                else: Ac = filter_lump(Ac, afilt, fmode)
            self.L.append(lv)
            if Ac.shape[0] >= 0.97 * A.shape[0]: A = Ac; break     # stalled coarsening
            A = Ac; B = lv['Bc'] if lv['Bc'] is not None else np.ones(A.shape[0])
        self.Acoarse = A; self.lu = spla.splu(sp.csc_matrix(A))
        for lv in self.L:                                          # smoothers
            A_ = lv['A']; lv['sa'] = paired_solver(A_, lv['Q']) if PAIR == 'ff' else line_solver(A_); lv['sq'] = jac_solver(lv['AQ'], FJAC) if FJAC > 0 else line_solver(lv['AQ'])
            if meth == 'AIR':
                C = lv['C']; lv['sc'] = line_solver(A_[C][:, C]); lv['pre'] = []; lv['post'] = [('q', 'f'), ('q', 'f'), ('C', 'f')]
            elif lv['sym']: lv['pre'], lv['post'] = [('a', 'f'), ('q', 'f')], [('q', 'b'), ('a', 'b')]
            else: lv['pre'], lv['post'] = [('a', 'f'), ('q', 'b')], [('q', 'f'), ('a', 'b')]
            if CYCLE == 'tpt':          # one sweep per side: the one-sweep analogs of the hybrid cycle (inner sweep before, outer after)
                if TPT in ('fonly', 'fpost', 'fpost1'):   # equal comparison: C T'_f^2 (AIR: C T'_f); 'fpost' adds T_b T_f after, 'fpost1' T_f; baseline the same
                    lv['pre'], lv['post'] = ([('q', 'f')] if (meth == 'AIR' and TPT != 'fpost1') else [('q', 'f')] * 2), {'fpost': [('a', 'f'), ('a', 'b')], 'fpost1': [('a', 'f')]}.get(TPT, [])
                    continue
                if TPT == 'theory':     # theory-consistent pre-smoothing: T_b T_f C T'_f^2 (two CR sweeps before, alternating sweeps on A after);
                    if meth == 'AIR': lv['pre'], lv['post'] = [('q', 'f')], []                  # AIR: C T'_f (the talk's rule)
                    else: lv['pre'], lv['post'] = [('q', 'f')] * 2, [('a', 'f'), ('a', 'b')]
                    continue
                if TPT == 'analog':     # per-type analogs: SPD T_b C T'_f, nonsymmetric T_b C T'_b, AIR T_C C T'_f
                    if meth == 'AIR': lv['pre'], lv['post'] = [('q', 'f')], [('C', 'f')]
                    elif lv['sym']: lv['pre'], lv['post'] = [('q', 'f')], [('a', 'b')]
                    else: lv['pre'], lv['post'] = [('q', 'b')], [('a', 'b')]
                elif meth == 'AIR' and AIRPOST == 'none': lv['pre'], lv['post'] = [('q', 'f')], []   # C T'_f (talk's injection logic)
                elif meth == 'AIR':     # 'fb' (default): T_b C T'_f for every method; AIR: fc_jacobi (F, F, C Jacobi) after T'_f
                    lv['F'] = np.setdiff1d(np.arange(A_.shape[0]), lv['C']); lv['Dinv'] = 1.0 / A_.diagonal()
                    lv['pre'], lv['post'] = [('q', 'f')], [('J', 'F'), ('J', 'F'), ('J', 'C')]
                else: lv['pre'], lv['post'] = [('q', 'f')], [('a', 'b')]

    def _sm(self, lv, op, x, b):
        kind, d = op; r = b - lv['A'] @ x
        if kind == 'a': return x + lv['sa'](r, d)
        if kind == 'q': return x + lv['Q'] @ lv['sq'](lv['Q'].T @ r, d)
        if kind == 'J':                                               # Jacobi (omega = 1) on the F or the C rows (fc_jacobi)
            idx = lv['F'] if d == 'F' else lv['C']; x = x.copy(); x[idx] += lv['Dinv'][idx] * r[idx]; return x
        y = np.zeros_like(x); C = lv['C']; y[C] = lv['sc'](r[C], d); return x + y

    def cycle(self, x, b, l=0):
        if l == len(self.L): return self.lu.solve(b)
        lv = self.L[l]
        for op in lv['pre']: x = self._sm(lv, op, x, b)
        r = b - lv['A'] @ x; x = x + lv['P'] @ self.cycle(np.zeros(lv['P'].shape[1]), lv['R'] @ r, l + 1)
        for op in lv['post']: x = self._sm(lv, op, x, b)
        return x

    def stats(self):
        n0 = self.L[0]['A'].nnz; As = [lv['A'] for lv in self.L] + [self.Acoarse]
        W = 0.0
        for lv in self.L:
            A_ = lv['A']; nn = A_.nnz
            if self.meth == 'AIR':
                nC = len(lv['C']); sm = (2 * (A_.shape[0] - nC) + nC) / A_.shape[0]
            else: sm = 4.0
            W += (sm + 1) * nn + lv['P'].nnz + lv['R'].nnz
        W += self.Acoarse.nnz
        # Wnom (the W above): old nominal count, 1 nnz(A_l) per sweep -- undercounts the complement sweeps on A_Q.
        # W: multiply-adds of an efficient (in-place block GS) implementation of exactly this cycle, see sweep_cost.
        # Wexec: multiply-adds this code executes (residual + splu triangular solves, whose L factor fills: L_IJ = A_IJ U_JJ^-1).
        We = Wx = float(self.Acoarse.nnz)
        for lv in self.L:
            A_ = lv['A']; nn = A_.nnz; t = nn + lv['P'].nnz + lv['R'].nnz; We += t; Wx += t
            for kind, d in lv['pre'] + lv['post']:
                if kind == 'a': We += sweep_cost(A_, lv['sa']); Wx += nn + lv['sa'].cost[d]
                elif kind == 'q': We += sweep_cost(A_, lv['sq'], lv['Q']); Wx += nn + 2 * lv['Q'].nnz + lv['sq'].cost[d]
                elif kind == 'J':
                    rs = np.diff(A_.indptr)[lv['F'] if d == 'F' else lv['C']].sum(); We += rs; Wx += nn + rs
                else: We += sweep_cost(A_, lv['sc'], rows=lv['C']); Wx += nn + lv['sc'].cost[d]
        return dict(levels=len(As), oc=sum(a.nnz for a in As) / n0, gc=sum(a.shape[0] for a in As) / As[0].shape[0],
                    W=We / n0, Wexec=Wx / n0, Wnom=W / n0, nnzP=np.mean([lv['P'].nnz / lv['P'].shape[1] for lv in self.L]), nc_last=self.Acoarse.shape[0])


# ------------------------------------------------------------------ baselines
def ml_full(A, meth, max_coarse=50):
    kw = dict(max_coarse=max_coarse, keep=True, coarse_solver='splu')
    if meth == 'RS': return pyamg.ruge_stuben_solver(A, **kw)
    if meth == 'RSd': return pyamg.ruge_stuben_solver(A, interpolation='direct', **kw)
    if meth == 'AIR': return pyamg.air_solver(A, **kw)
    if meth == 'SA': return pyamg.smoothed_aggregation_solver(A, **kw)
    if meth == 'UA': return pyamg.smoothed_aggregation_solver(A, smooth=None, **kw)
    if meth == 'PW': return pyamg.aggregation.pairwise_solver(A, max_coarse=max_coarse, coarse_solver='splu')


def set_blk(ml, meth, full=False):
    for lev in ml.levels[:-1]:
        A_ = csr(lev.A)
        if meth == 'AIR' and not full:
            F = np.flatnonzero(lev.splitting == 0); ap = line_solver(A_[F][:, F])
            def mk(ds, A_=A_, F=F, ap=ap):
                def f(_, x, b):
                    for d in ds: r = b - A_ @ x; x[F] += ap(r[F], d)
                return f
            sw = ((), ('f', 'f')); lev.sweep_ops = A_.nnz + ap.cost['f']; lev.sweep_eff = sweep_cost(A_, ap, rows=F)
        else:
            ap = line_solver(A_); lev.sweep_ops = A_.nnz + ap.cost['f']; lev.sweep_eff = sweep_cost(A_, ap)
            def mk(ds, A_=A_, ap=ap):
                def f(_, x, b):
                    for d in ds: x += ap(b - A_ @ x, d)
                return f
            sw = ((), ('f', 'f')) if meth == 'AIR' else (('f', 'f'), ('f', 'f'))
        lev.presmoother = mk(sw[0]); lev.postsmoother = mk(sw[1])
    return ml


def set_ff(ml, meth):
    from pyamg.relaxation.relaxation import gauss_seidel_indexed, gauss_seidel
    for lev in ml.levels[:-1]:
        if meth == 'AIR':
            F = np.flatnonzero(lev.splitting == 0).astype(np.int32)
            lev.presmoother = lambda A, x, b: None
            lev.postsmoother = (lambda F: lambda A, x, b: gauss_seidel_indexed(A, x, b, F, iterations=2, sweep='forward'))(F)
        else:
            f = lambda A, x, b: gauss_seidel(A, x, b, iterations=2, sweep='forward'); lev.presmoother = f; lev.postsmoother = f
    return ml


def ml_work(ml, meth, sm_kind):
    """work per V-cycle in nnz(A_0): smoothing sweeps + residual + transfers, + coarsest nnz"""
    n0 = ml.levels[0].A.nnz; W = 0.0
    for lev in ml.levels[:-1]:
        A_ = lev.A; nn = A_.nnz
        if meth == 'AIR':
            nC = int(lev.splitting.sum()); sm = (2 * (A_.shape[0] - nC) + nC) / A_.shape[0]
            if sm_kind == 'blkfull': sm = 2.0
        else: sm = 4.0
        W += (sm + 1) * nn + lev.P.nnz + lev.R.nnz
    W += ml.levels[-1].A.nnz
    # W: multiply-adds of an efficient implementation.  pyamg point GS / Jacobi sweeps: nnz of the swept rows; blk sweeps:
    # in-place block GS (sweep_cost); AIR blk / ff smooth F only (2 F sweeps), AIR default: F, F, C (fc_jacobi).
    # Wexec: as executed here (blk: residual + splu triangular solve, lev.sweep_ops).
    We = Wx = float(ml.levels[-1].A.nnz)
    for lev in ml.levels[:-1]:
        A_ = csr(lev.A); nn = A_.nnz; t = nn + lev.P.nnz + lev.R.nnz; We += t; Wx += t
        rn = np.diff(A_.indptr)
        if sm_kind in ('blk', 'blkfull'):
            ns = 2 if meth == 'AIR' else 4; Wx += ns * lev.sweep_ops
            We += ns * lev.sweep_eff
        elif meth == 'AIR':
            F = lev.splitting == 0; nF = rn[F].sum(); nC = rn[~F].sum(); w = 2 * nF + (nC if sm_kind == 'E' else 0); We += w; Wx += w
        else: We += 4 * nn; Wx += 4 * nn
    As = [lev.A for lev in ml.levels]
    return dict(levels=len(As), oc=sum(a.nnz for a in As) / n0, gc=sum(a.shape[0] for a in As) / As[0].shape[0], W=We / n0,
                Wexec=Wx / n0, Wnom=W / n0)


# ------------------------------------------------------------------ measurement
def rho_estimate(cyc, n, k=15, skip=5, seed=3):
    """cheap asymptotic-factor estimate: k cycles on b = 0 from a random error, rho ~ (|e_k| / |e_skip|)^(1/(k-skip))"""
    e = np.random.default_rng(seed).standard_normal(n); z = np.zeros(n); nrm = []
    for i in range(k):
        e = cyc(e, z); nrm.append(np.linalg.norm(e))
        if not np.isfinite(nrm[-1]) or nrm[-1] > 1e8 * nrm[0]: return np.inf
        if nrm[-1] == 0.0: return 0.0                 # exact cycle (error annihilated); 0/0 would give nan and be rejected
    return (nrm[-1] / nrm[skip - 1]) ** (1.0 / (k - skip))


def twin_auto(A, meth, tols=(.005, .001), rho_acc=0.3, k=15, max_coarse=50, local=True, verbose=False):
    """multilevel E' with automatic fill control.  Cascade over coarse-filter tolerances (then no filtering):
    build the hierarchy, estimate rho with k cycles; accept the first with rho <= rho_acc; otherwise keep the candidate with the
    least estimated work to 1e-8, W * log(1e-8)/log(rho).  Level 0 is set up once and shared.  Extra setup cost: at most
    len(tols) extra hierarchies (len(tols)+1 in all) and (len(tols)+1)*k cycles.  Returns (TwinML, info)."""
    A = csr(A); lv0 = twin_level(A, meth, np.ones(A.shape[0]), local); cand = []
    if NOFILT: tols = ()
    for tol in tuple(tols) + (0.0,):
        try:
            T = TwinML(A, meth, max_coarse=max_coarse, local=local, afilt=tol, fmode=FMODE_AUTO, lv0=lv0)
            r = rho_estimate(T.cycle, A.shape[0], k); W = T.stats()['W']
        except (RuntimeError, ValueError, np.linalg.LinAlgError):    # e.g. filtered coarsest operator singular
            if tol == 0.0: raise
            if verbose: print('  auto: tol %g  failed' % tol)
            continue
        wk = W * np.log(1e-8) / np.log(r) if r < 1 else np.inf; cand.append((wk, tol, r, T))
        if verbose: print('  auto: tol %g  rho_est %.3g  W %.1f  est work %.0f' % (tol, r, W, wk))
        if r <= rho_acc: break
    # accepted -> the accepted candidate (as documented); else the least estimated work among all tried
    wk, tol, r, T = cand[-1] if cand[-1][2] <= rho_acc else min(cand, key=lambda c: c[0])
    return T, dict(tol=tol, rho_est=r, tried=[(c[1], c[2]) for c in cand])


def measure(cyc, A, it=120, tol=1e-8, maxit=200, seed=1):
    """rho: asymptotic factor of the error map (b = 0, power iteration); iters: cycles to ||r|| <= tol ||b||, x0 = 0"""
    n = A.shape[0]; z = np.zeros(n)
    rho = TG.rho_power(lambda e: cyc(e, z), n, it=it, seed=seed)
    b = np.random.default_rng(seed + 7).standard_normal(n); x = np.zeros(n); nb = np.linalg.norm(b); its = None     # None: not converged within maxit (or diverged)
    for i in range(1, maxit + 1):
        x = cyc(x, b); rr = np.linalg.norm(b - A @ x)
        if not np.isfinite(rr) or rr > 1e10 * nb: its = None; break
        if rr <= tol * nb: its = i; break
    return rho, its


def level_Q(A_, meth, lev):
    """Q of one pyamg level (unit vectors at its F points / non-root points), as complement_B builds it"""
    class _V: levels = [lev]
    return complement_B(csr(A_), meth, _V, np.ones(A_.shape[0]))[0]


def ml_matched(A, meth, max_coarse=50, ml=None):
    """matched baseline for CYCLE 'tpt': pyamg's own hierarchy with T_f before and T_b after the coarse correction,
    T = one line-block GS sweep on A, forward / backward (RS, RSd, SA, UA, PW); AIR: pyamg's default (no pre, fc_jacobi after).
    Returns (ml, W per cycle in work units, counted as TwinML.stats 'W': in-place sweeps)."""
    ml = ml_full(A, meth, max_coarse) if ml is None else ml; n0 = ml.levels[0].A.nnz; W = 0.0   # ml: e.g. a two-level pyamg hierarchy
    for lev in ml.levels[:-1]:
        A_ = csr(lev.A); rn = np.diff(A_.indptr); W += A_.nnz + lev.P.nnz + lev.R.nnz
        if TPT in ('fonly', 'fpost', 'fpost1'):   # same pre (T'_f^2, AIR T'_f) and post (none / T_b T_f) as ours
            Qm = csr(level_Q(A_, meth, lev)); AQm = csr(Qm.T @ A_ @ Qm); sq = jac_solver(AQm, FJAC) if FJAC > 0 else line_solver(AQm); npre = 1 if (meth == 'AIR' and TPT != 'fpost1') else 2
            def f(_, x, b, A_=A_, Qm=Qm, sq=sq, npre=npre):
                for _k in range(npre): x += Qm @ sq(Qm.T @ (b - A_ @ x), 'f')
            lev.presmoother = f; W += npre * sweep_cost(A_, sq, Q=Qm)
            if TPT in ('fpost', 'fpost1'):
                ap = paired_solver(A_, Qm) if PAIR == 'ff' else line_solver(A_); dirs = ('f', 'b') if TPT == 'fpost' else ('f',)
                def g(_, x, b, A_=A_, ap=ap, dirs=dirs):
                    for d in dirs: x += ap(b - A_ @ x, d)
                lev.postsmoother = g; W += len(dirs) * sweep_cost(A_, ap)
            else: lev.postsmoother = lambda *a: None
        elif meth == 'AIR':
            Cm = lev.splitting.astype(bool); W += 2 * rn[~Cm].sum() + rn[Cm].sum()
        else:
            ap = paired_solver(A_, level_Q(A_, meth, lev)) if PAIR == 'ff' else line_solver(A_)
            if TPT == 'theory':                  # matched to T_b T_f C T'_f^2: T_b T_f C T_f^2 on pyamg's hierarchy
                def f(_, x, b, A_=A_, ap=ap):
                    for _k in range(2): x += ap(b - A_ @ x, 'f')
                def g(_, x, b, A_=A_, ap=ap):
                    for d in ('f', 'b'): x += ap(b - A_ @ x, d)
                lev.presmoother = f; lev.postsmoother = g; W += 4 * sweep_cost(A_, ap); continue
            def f(_, x, b, A_=A_, ap=ap): x += ap(b - A_ @ x, 'f')
            def g(_, x, b, A_=A_, ap=ap): x += ap(b - A_ @ x, 'b')
            lev.presmoother = f; lev.postsmoother = g; W += 2 * sweep_cost(A_, ap)
    return ml, (W + ml.levels[-1].A.nnz) / n0


def pyamg_cycle(ml):
    return lambda x, b: ml.solve(b, x0=x, tol=1e-300, maxiter=1, cycle='V', accel=None)


# ------------------------------------------------------------------ O(n) transfer flow: local subdomain solves
def _bfs(Gi, Gp, seeds, radius, mark):
    """multi-source BFS on the graph (CSR indptr Gp, indices Gi) up to `radius` hops; returns (points, dist) and leaves mark clean"""
    pts = [np.asarray(seeds)]; mark[pts[0]] = True; front = pts[0]; dist = [np.zeros(len(front), int)]
    for r in range(1, radius + 1):
        if len(front) == 0: break
        nb = np.concatenate([Gi[Gp[i]:Gp[i + 1]] for i in front]) if len(front) < 64 else \
             Gi[np.concatenate([np.arange(Gp[i], Gp[i + 1]) for i in front])]
        nb = np.unique(nb); nb = nb[~mark[nb]]; mark[nb] = True; pts.append(nb); dist.append(np.full(len(nb), r)); front = nb
    P = np.concatenate(pts); mark[P] = False; return P, np.concatenate(dist)


def _clusters(Gi, Gp, home, c, n):
    """greedy compact clusters of ~c columns: BFS from the first unassigned column's home point, collecting unassigned columns"""
    nc = len(home); owner = -np.ones(n, int); owner[home] = np.arange(nc)          # home points are distinct for C/F and roots
    by_pt = {}
    for j, h in enumerate(home): by_pt.setdefault(h, []).append(j)
    assigned = np.zeros(nc, bool); mark = np.zeros(n, bool); out = []
    for s in range(nc):
        if assigned[s]: continue
        got = [s]; assigned[s] = True; vis = [home[s]]; mark[home[s]] = True; front = np.array([home[s]])
        while len(got) < c and len(front):
            nb = np.unique(Gi[np.concatenate([np.arange(Gp[i], Gp[i + 1]) for i in front])]); nb = nb[~mark[nb]]; mark[nb] = True; vis.append(nb); front = nb
            for p in nb:
                for j in by_pt.get(p, ()):
                    if not assigned[j] and len(got) < c: got.append(j); assigned[j] = True
        mark[np.concatenate([np.atleast_1d(v) for v in vis])] = False; out.append(np.array(got))
    return out


def _sub(M, rows, cols, lk):
    """M[rows][:, cols] for CSR M and distinct cols, in O(nnz(M[rows]) + |cols|): lk is a reusable int array of length
    M.shape[1] filled with -1 (scipy's minor-axis fancy indexing allocates O(M.shape[1]) per call -> O(n^2) over all chunks)"""
    lk[cols] = np.arange(len(cols)); S = M[rows]; loc = lk[S.indices]; keep = loc >= 0
    cnt = np.bincount(np.repeat(np.arange(len(rows)), np.diff(S.indptr))[keep], minlength=len(rows))
    out = sp.csr_matrix((S.data[keep], loc[keep], np.r_[0, np.cumsum(cnt)]), shape=(len(rows), len(cols)))
    lk[cols] = -1; return out


def flow_local(A, Q, X0, M, Bm, k, drop, keep_rows, cvec=None, budget=None, c=48, d0=4, theta=0.5, cap=128, tau=0.1, colcap=None):
    """same iteration as flow_sparse, but each chunk of ~c spatially clustered columns is solved on a local subdomain:
    the Q-unknowns whose points lie within d graph hops (of A) of the chunk's home points, zero outside.  If any column
    keeps a value >= drop * (column max) on the outermost ring, d is doubled for that chunk (so the result matches the
    global flow up to the drop tolerance).  Cost O(n) for bounded d."""
    A = csr(A); M = csr(M); Qc = csr(Q); Qcsc = sp.csc_matrix(Q); n, nc = X0.shape; nQ = Q.shape[1]
    G = csr(abs(A) + abs(A.T)); Gp, Gi = G.indptr, G.indices                     # symmetrised graph (coarse operators need not be)
    lab = TB.strong_labels(M, theta, cap); perm = np.argsort(lab, kind='stable'); pos = np.empty(nQ, int); pos[perm] = np.arange(nQ)
    _, LB, UB = EQ.block_parts(M[perm][:, perm], lab[perm]); LB = csr(LB); UB = csr(UB)
    X0 = sp.csc_matrix(X0); X0r = csr(X0); Bm = csr(Bm); QtQ = csr(Q.T @ Q)
    lkQ = -np.ones(nQ, np.int64); lkC = -np.ones(nc, np.int64)
    home = np.array([X0.indices[X0.indptr[j] + np.argmax(np.abs(X0.data[X0.indptr[j]:X0.indptr[j + 1]]))] for j in range(nc)])
    CL = _clusters(Gi, Gp, home, c, n); mark = np.zeros(n, bool)
    Y = sp.csc_matrix((nQ, nc)); X = None; dloc = {i: d0 for i in range(len(CL))}; stats = []
    for _ in range(k):
        cols_r, cols_c, cols_v = [], [], []; s0, s1 = np.zeros(n), np.zeros(n); Ynew = []; Yr = csr(Y)
        for ci, J in enumerate(CL):
            d = dloc[ci]
            while True:
                pts, dist = _bfs(Gi, Gp, home[J], d, mark)
                Sq = np.unique(Qc[pts].indices); Sq = Sq[np.argsort(pos[Sq])]          # local Q-unknowns, in global line order
                Lp = pos[Sq]; LBs = sp.csc_matrix(_sub(LB, Lp, Lp, lkQ)); UBs = sp.csc_matrix(_sub(UB, Lp, Lp, lkQ)); Ms = _sub(M, Sq, Sq, lkQ)
                ll = spla.splu(LBs, permc_spec='NATURAL'); lu = spla.splu(UBs, permc_spec='NATURAL')
                Yc = _sub(Yr, Sq, J, lkC).toarray(); Bc_ = _sub(Bm, Sq, J, lkC).toarray()
                Rr = Bc_ - Ms @ Yc
                if FJAC > 0: Yc = Yc + (FJAC / Ms.diagonal())[:, None] * Rr               # RBFJAC: one F-Jacobi step, as the relaxation
                else: Z = ll.solve(Rr); Yc = Yc + Z + lu.solve(Rr - Ms @ Z)
                rows = np.unique(np.r_[Qcsc[:, Sq].indices, X0[:, J].indices])            # fine rows touched
                Xc = _sub(X0r, rows, J, lkC).toarray() - _sub(Qc, rows, Sq, lkQ) @ Yc
                if d >= 4 * n: break
                ring = np.zeros(n, bool); ring[pts[dist == dist.max()]] = True
                cm = np.abs(Xc).max(axis=0); rb = ring[rows]
                if len(pts) >= n or not rb.any() or (np.abs(Xc[rb]) < tau * drop * cm).all(): break
                d *= 2
            dloc[ci] = d; stats.append(len(Sq))
            Xs = np.abs(Xc); small = (Xs < drop * Xs.max(axis=0, keepdims=True)) & ~keep_rows[rows][:, None]
            if budget is not None:
                topk = np.zeros_like(small)
                for jj, j in enumerate(J):
                    cc = np.where(keep_rows[rows], -np.inf, Xs[:, jj]); kk = max(int(budget[j]) - int((Xc[keep_rows[rows], jj] != 0).sum()), 0)
                    if kk > 0: topk[np.argpartition(-cc, min(kk, len(rows) - 1))[:kk], jj] = True
                small &= ~topk
            if colcap is not None:                       # hard cap: at most colcap[j] entries per column (core entries count, are kept)
                kr = keep_rows[rows]
                for jj, j in enumerate(J):
                    kept = np.flatnonzero(~small[:, jj] & ~kr & (Xc[:, jj] != 0)); room = max(int(colcap[j]) - int((Xc[kr, jj] != 0).sum()), 0)
                    if len(kept) > room: small[kept[np.argsort(-Xs[kept, jj])[room:]], jj] = True
            if cvec is not None: s0[rows] += Xc @ cvec[J]
            Xc[small] = 0
            if cvec is not None: s1[rows] += Xc @ cvec[J]
            r_, c_ = np.nonzero(Xc); cols_r.append(rows[r_]); cols_c.append(J[c_]); cols_v.append(Xc[r_, c_])
        X = sp.csc_matrix((np.concatenate(cols_v), (np.concatenate(cols_r), np.concatenate(cols_c))), shape=(n, nc))
        if cvec is not None:
            ok = (~keep_rows) & (np.abs(s1) > 1e-14); f = np.ones(n); f[ok] = s0[ok] / s1[ok]; X = sp.csc_matrix(sp.diags(f) @ X)
        D = csr(Qc.T @ (X0 - X)); Y = sp.csc_matrix(spla.spsolve(sp.csc_matrix(QtQ), sp.csc_matrix(D)) if not (abs(QtQ - sp.identity(nQ)).max() < 1e-14) else D)
        Y.eliminate_zeros()
    X = csr(X); X.eliminate_zeros(); return X, dict(mean_sub=float(np.mean(stats)), max_sub=int(np.max(stats)), dmax=int(max(dloc.values())))
