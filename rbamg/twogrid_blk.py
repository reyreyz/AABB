"""Strength-based block smoothers for the two-grid study.

Twin:  x <- x - Q M_B^{-1} Q^T A x,  M_B = block-lower part of A_Q (block GS), blocks = connected components of the
       mutually-strong graph of A_Q:  |a_ij| >= theta max_{k != i} |a_ik|  and  the same with i, j swapped,
       components larger than cap are split along BFS order.  (C/F: A_Q = A_FF, so blocks are strong F-F lines.)
E_blk: E's own hierarchy with the same construction on A (block GS on A), sweeps matched -- the fair baseline.
Block identity: rho(E') = rho(S_Q,post S_Q,pre), S_Q = I - M_B^{-1} A_Q, so a better A_Q smoother is all that matters."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components, breadth_first_order
import twogrid as TG
csr = sp.csr_matrix


def strong_labels(M, theta=0.5, cap=128, maxdeg=2):
    """maxdeg = 2: each point keeps its (at most) 2 strongest strong neighbours -> mutual graph has degree <= 2,
    so every block is a chain/cycle (line relaxation, tridiagonal-like cost) and never a 2D patch"""
    M = csr(M); C = sp.coo_matrix(M); off = C.row != C.col
    a = np.abs(C.data) * off; mx = np.zeros(M.shape[0]); np.maximum.at(mx, C.row, a)
    s = off & (a >= theta * mx[C.row]) & (a > 0)
    if maxdeg is not None:                             # rank strong entries within each row, keep the top maxdeg
        o = np.lexsort((-a, C.row)); rk = np.zeros(len(a), int); r_s = C.row[o]
        first = np.r_[0, np.flatnonzero(np.diff(r_s)) + 1]; pos = np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)]))
        so = s[o]; cs = np.cumsum(so) ; base = np.repeat(np.r_[0, cs][first], np.diff(np.r_[first, len(o)]))
        rank = cs - base                                # 1-based rank among strong entries of the row (by strength)
        keep = np.zeros(len(a), bool); keep[o] = so & (rank <= maxdeg); s = keep
    S = csr((np.ones(s.sum()), (C.row[s], C.col[s])), shape=M.shape); S = S.multiply(S.T)     # mutually strong
    nc, lab = connected_components(S, directed=False)
    out = np.empty_like(lab); nxt = 0
    order_ = np.argsort(lab, kind='stable'); starts = np.r_[0, np.cumsum(np.bincount(lab, minlength=nc))]   # O(n log n), was O(n * nc)
    for c in range(nc):
        idx = order_[starts[c]:starts[c + 1]]
        if len(idx) <= cap: out[idx] = nxt; nxt += 1; continue
        sub = S[idx][:, idx]; order = []; seen = np.zeros(len(idx), bool)
        for st in range(len(idx)):
            if seen[st]: continue
            o = breadth_first_order(sub, st, directed=False, return_predecessors=False); seen[o] = True; order += list(o)
        for k in range(0, len(order), cap): out[idx[order[k:k + cap]]] = nxt; nxt += 1
    return out


def block_smoother(M, lab):
    """returns sweep(e, d) for error e under b = 0: e <- e - M_B^{-1} M e, M_B = block lower ('f') / upper ('b')"""
    perm = np.argsort(lab, kind='stable'); Mp = csr(M)[perm][:, perm]; lp = lab[perm]
    from emap_q import block_parts
    _, LB, UB = block_parts(Mp, lp)
    ll = spla.splu(sp.csc_matrix(LB), permc_spec='NATURAL'); lu = spla.splu(sp.csc_matrix(UB), permc_spec='NATURAL')
    def sweep(e, d):
        r = (M @ e)[perm]; y = np.empty_like(e); y[perm] = (ll if d == 'f' else lu).solve(r); return e - y
    return sweep


def twin_blk(A, Q, P0, R0, sweeps, theta=0.5, cap=128):
    """E' with exact limit transfers and block GS on A_Q (strength blocks).  returns rho, mean block size"""
    A = csr(A); AQ = csr(Q.T @ A @ Q); lab = strong_labels(AQ, theta, cap)
    luQ = spla.splu(sp.csc_matrix(AQ))
    P = P0.toarray() - Q @ luQ.solve((Q.T @ (A @ P0)).toarray())
    R = R0.toarray() - (luQ.solve((R0 @ (A @ Q)).toarray().T, trans='T')).T @ Q.T
    Aci = np.linalg.inv(R @ (A @ P))
    def step(e):
        for d in sweeps[0]: e = e - Q @ _corr(e, d)
        e = e - P @ (Aci @ (R @ (A @ e)))
        for d in sweeps[1]: e = e - Q @ _corr(e, d)
        return e
    from emap_q import block_parts
    perm = np.argsort(lab, kind='stable'); AQp = AQ[perm][:, perm]; _, LB, UB = block_parts(AQp, lab[perm])
    ll = spla.splu(sp.csc_matrix(LB), permc_spec='NATURAL'); lu = spla.splu(sp.csc_matrix(UB), permc_spec='NATURAL')
    def _corr(e, d):                                   # N_B Q^T A e
        r = (Q.T @ (A @ e))[perm]; y = np.empty(Q.shape[1]); y[perm] = (ll if d == 'f' else lu).solve(r); return y
    return TG.rho_power(step, A.shape[0]), Q.shape[1] / (lab.max() + 1)


def E_blk(A, ml, sweeps, theta=0.5, cap=128, Fonly=None):
    """E's hierarchy with block GS on A (strength blocks of A), given sweeps; Fonly: restrict to F points (AIR)"""
    A = csr(A); lev = ml.levels[0]
    lab = strong_labels(A, theta, cap) if Fonly is None else None
    if Fonly is None:
        perm = np.argsort(lab, kind='stable'); Ap = A[perm][:, perm]
        from emap_q import block_parts
        _, LB, UB = block_parts(Ap, lab[perm])
        ll = spla.splu(sp.csc_matrix(LB), permc_spec='NATURAL'); lu = spla.splu(sp.csc_matrix(UB), permc_spec='NATURAL')
        def _apply(r, d):
            y = np.empty_like(r); y[perm] = (ll if d == 'f' else lu).solve(r[perm]); return y
    else:
        F = Fonly; AF = A[F][:, F]; labF = strong_labels(AF, theta, cap); perm = np.argsort(labF, kind='stable')
        from emap_q import block_parts
        _, LB, UB = block_parts(AF[perm][:, perm], labF[perm])
        ll = spla.splu(sp.csc_matrix(LB), permc_spec='NATURAL'); lu = spla.splu(sp.csc_matrix(UB), permc_spec='NATURAL')
        def _apply(r, d):
            y = np.zeros_like(r); yF = np.empty(len(F)); yF[perm] = (ll if d == 'f' else lu).solve(r[F][perm]); y[F] = yF; return y
    def mk(ds):
        def f(A_, x, b):
            for d in ds: x += _apply(b - A @ x, d)
        return f
    lev.presmoother = mk(sweeps[0]); lev.postsmoother = mk(sweeps[1])
    return TG.rho_E(A, ml)


def twin_projblk(A, Q, P0, R0, sweeps, theta=0.5, cap=128, Fonly=None):
    """E' with exact limit transfers and the paper's projected smoother M' = (I - P* Phi) M_B, M_B = line-block GS on A
    (strength lines of A; Fonly: lines of A_FF on the F points, as in AIR's F-relaxation).  Phi Q = 0, Phi P0 = I."""
    A = csr(A); AQ = csr(Q.T @ A @ Q); luQ = spla.splu(sp.csc_matrix(AQ))
    P = P0.toarray() - Q @ luQ.solve((Q.T @ (A @ P0)).toarray())
    R = R0.toarray() - (luQ.solve((R0 @ (A @ Q)).toarray().T, trans='T')).T @ Q.T
    Aci = np.linalg.inv(R @ (A @ P)); Phi = TG.phi_of(Q, P0)
    from emap_q import block_parts
    idx = np.arange(A.shape[0]) if Fonly is None else Fonly
    As = A[idx][:, idx]; lab = strong_labels(As, theta, cap); perm = np.argsort(lab, kind='stable')
    _, LB, UB = block_parts(As[perm][:, perm], lab[perm])
    ll = spla.splu(sp.csc_matrix(LB), permc_spec='NATURAL'); lu = spla.splu(sp.csc_matrix(UB), permc_spec='NATURAL')
    def sw(e, d):                                     # e <- e - (I - P* Phi) M_B A e
        r = (A @ e)[idx][perm]; ys = np.empty(len(idx)); ys[perm] = (ll if d == 'f' else lu).solve(r)
        y = np.zeros_like(e); y[idx] = ys; return e - (y - P @ (Phi @ y))
    def step(e):
        for d in sweeps[0]: e = sw(e, d)
        e = e - P @ (Aci @ (R @ (A @ e)))
        for d in sweeps[1]: e = sw(e, d)
        return e
    return TG.rho_power(step, A.shape[0])


def twin_mixed(A, Q, P0, R0, pre, post, theta=0.5, cap=128, Fonly=None, Conly=None, PR=None, slow=0, slow_it=60, count=None, tol=1e-8, maxit=1000):
    """E' with limit transfers and a sequence of sweeps, each ('q', d): line-block GS on A_Q (stays in range Q), or
    ('p', d): projected line-block GS on A (Fonly: lines of A_FF on F points), M' = (I - P* Phi) M_B."""
    from emap_q import block_parts
    A = csr(A); AQ = csr(Q.T @ A @ Q)
    if PR is None:
        luQ = spla.splu(sp.csc_matrix(AQ))
        P = P0.toarray() - Q @ luQ.solve((Q.T @ (A @ P0)).toarray())
        R = R0.toarray() - (luQ.solve((R0 @ (A @ Q)).toarray().T, trans='T')).T @ Q.T
    else: P, R = PR                                    # e.g. k-step flows (sparse transfers); Phi P = I still holds
    Aci = np.linalg.inv(R @ (A @ P)); Phi = TG.phi_of(Q, P0)
    def lines(M):
        lab = strong_labels(M, theta, cap); perm = np.argsort(lab, kind='stable'); _, LB, UB = block_parts(M[perm][:, perm], lab[perm])
        return perm, spla.splu(sp.csc_matrix(LB), permc_spec='NATURAL'), spla.splu(sp.csc_matrix(UB), permc_spec='NATURAL')
    pq, lq, uq = lines(AQ)
    dQ = AQ.diagonal()
    idx = np.arange(A.shape[0]) if Fonly is None else Fonly; pa, la, ua = lines(A[idx][:, idx])
    if Conly is not None: pc, lc, uc = lines(A[Conly][:, Conly])
    pA, lA, uA = (pa, la, ua) if Fonly is None else lines(A)
    def sw(e, op):
        kind, d = op
        if kind == 'a':                                # unprojected line-block GS on all of A (A-stable for SPD)
            r = (A @ e)[pA]; y = np.empty_like(e); y[pA] = (lA if d == 'f' else uA).solve(r); return e - y
        if kind == 'C':                                # unprojected C-point line GS (AIR's C-relaxation)
            r = (A @ e)[Conly][pc]; ys = np.empty(len(Conly)); ys[pc] = (lc if d == 'f' else uc).solve(r)
            y = np.zeros_like(e); y[Conly] = ys; return e - y
        if kind == 'c':                                # projected C-point line GS: y on C, e <- e - (y - P* Phi y)
            r = (A @ e)[Conly][pc]; ys = np.empty(len(Conly)); ys[pc] = (lc if d == 'f' else uc).solve(r)
            y = np.zeros_like(e); y[Conly] = ys; return e - (y - P @ (Phi @ y))
        if kind == 'j':                                # point Jacobi on A_Q (the paper's F-relaxation for Q = Q0), weight 1
            return e - Q @ ((Q.T @ (A @ e)) / dQ)
        if kind == 'q':
            r = (Q.T @ (A @ e))[pq]; y = np.empty(Q.shape[1]); y[pq] = (lq if d == 'f' else uq).solve(r); return e - Q @ y
        r = (A @ e)[idx][pa]; ys = np.empty(len(idx)); ys[pa] = (la if d == 'f' else ua).solve(r)
        y = np.zeros_like(e); y[idx] = ys; return e - (y - P @ (Phi @ y))
    def step(e):
        for op in pre: e = sw(e, op)
        e = e - P @ (Aci @ (R @ (A @ e)))
        for op in post: e = sw(e, op)
        return e
    if slow:                                           # bootstrap: subspace iteration on the two-grid error map, returns its slowest modes
        V = np.random.default_rng(3).standard_normal((A.shape[0], slow))
        for _ in range(slow_it):
            V = np.column_stack([step(V[:, j]) for j in range(slow)]); V, _ = np.linalg.qr(V)
        return V
    rho = TG.rho_power(step, A.shape[0])
    if count is None: return rho
    e = np.array(count, float); r0 = np.linalg.norm(A @ e)   # count = exact solution x*: zero initial guess, error e = x*, residual A e
    for k in range(1, maxit + 1):                      # measured cycles until ||A e_k|| <= tol ||A e_0||  (None if not reached)
        e = step(e)
        if np.linalg.norm(A @ e) <= tol * r0: return rho, k
    return rho, None


def flow_PR(A, Q, P0, R0, k, theta=0.5, cap=128, drop=1e-3):
    """k steps of the transfer flow toward P*, R*:  P_k = P0 - Q Y_k,  Y_{j+1} = Y_j + N_B (Q^T A P0 - A_Q Y_j), Y_0 = 0,
    N_B = symmetric line-block GS on A_Q (forward then backward = 2 sweeps per step); R_k analogous with A^T.
    After each step entries below drop * column max are removed (sparse transfers).  returns P_k, R_k, nnz/col of P_k."""
    from emap_q import block_parts
    A = csr(A); AQ = csr(Q.T @ A @ Q)
    def solver(M):
        lab = strong_labels(M, theta, cap); perm = np.argsort(lab, kind='stable'); _, LB, UB = block_parts(M[perm][:, perm], lab[perm])
        ll = spla.splu(sp.csc_matrix(LB), permc_spec='NATURAL'); lu = spla.splu(sp.csc_matrix(UB), permc_spec='NATURAL')
        def N(Rr):                                     # symmetric block GS on M applied to block of residual columns
            Z = np.empty_like(Rr); Z[perm] = ll.solve(Rr[perm]); Rr2 = Rr - M @ Z; W = np.empty_like(Rr); W[perm] = lu.solve(Rr2[perm]); return Z + W
        return N
    def run(M, B):
        N = solver(M); Y = np.zeros_like(B)
        for _ in range(k):
            Y = Y + N(B - M @ Y)
            Y[np.abs(Y) < drop * np.abs(Y).max(axis=0, keepdims=True)] = 0
        return Y
    Yp = run(AQ, (Q.T @ (A @ P0)).toarray()); Yr = run(csr(AQ.T), (Q.T @ (A.T @ R0.T)).toarray())
    P = P0.toarray() - Q @ Yp; R = (R0.T.toarray() - Q @ Yr).T
    return P, R, (np.abs(P) > 0).sum() / P.shape[1]


def flow_PR_pdrop(A, Q, P0, R0, k, theta=0.5, cap=128, drop=1e-2, rowsum=False, dropR=None, rowsumR=None, kR=None, rowwise=False, wdrop=False, Bc=None, bc_rcond=1e-10, bc_mult=False, Pphi=None, Rbudget=None, Pbudget=None):
    """Bc (n_c x r): after dropping, each non-core row gets the minimum-norm correction on its kept pattern that restores
    (X Bc)_i to its pre-drop value (multi-vector generalisation of the row-sum rescale; applied to P only).
    wdrop: compare entries in the energy scale |x_ij| sqrt(a_ii) (relative to its column max) instead of |x_ij|.
    as flow_PR but the dropping acts on the transfer itself: entries of P (R^T) below drop * column max are removed
    on rows outside the support of Phi (so Phi P = I is kept); Y is then recovered from P = P0 - Q Y (least squares,
    exact since the kept P stays in P0 + range Q on the dropped rows only when they are Q-unit rows)."""
    from emap_q import block_parts
    A = csr(A); AQ = csr(Q.T @ A @ Q); Phi = TG.phi_of(Q, P0 if Pphi is None else Pphi); core = np.unique(Phi.indices)   # Pphi: start P0 need not satisfy Phi P0 = I (e.g. SA's smoothed P_E)
    keep_rows = np.zeros(A.shape[0], bool); keep_rows[core] = True
    QtQ = spla.splu(sp.csc_matrix(Q.T @ Q)); dsq = np.sqrt(np.abs(A.diagonal()))
    def solver(M):
        lab = strong_labels(M, theta, cap); perm = np.argsort(lab, kind='stable'); _, LB, UB = block_parts(M[perm][:, perm], lab[perm])
        ll = spla.splu(sp.csc_matrix(LB), permc_spec='NATURAL'); lu = spla.splu(sp.csc_matrix(UB), permc_spec='NATURAL')
        def N(Rr):
            Z = np.empty_like(Rr); Z[perm] = ll.solve(Rr[perm]); Rr2 = Rr - M @ Z; W = np.empty_like(Rr); W[perm] = lu.solve(Rr2[perm]); return Z + W
        return N
    def run(M, B, X0, k=k, drop=drop, rowsum=rowsum, Bc=None, budget=None):
        N = solver(M); Y = np.zeros_like(B)
        for _ in range(k):
            Y = Y + N(B - M @ Y); X = X0 - Q @ Y
            Xs = np.abs(X) * dsq[:, None] if wdrop else np.abs(X)        # energy scale: |x_ij| sqrt(a_ii)
            ref = Xs.max(axis=1, keepdims=True) if rowwise else Xs.max(axis=0, keepdims=True)   # row-wise = classical AMG truncation
            small = (Xs < drop * ref) & ~keep_rows[:, None]
            if budget is not None:                       # per-column budget: also keep the budget[j] largest entries of column j (union with the threshold rule)
                small_t = small; small = np.zeros_like(small)
                for j in range(X.shape[1]):
                    c = np.where(keep_rows, -np.inf, Xs[:, j]); kk = max(int(budget[j]) - int((X[keep_rows, j] != 0).sum()), 0)   # budget counts core entries too
                    if kk < c.size: small[np.argpartition(-c, kk)[kk:], j] = True
                small &= ~keep_rows[:, None]; small &= small_t
            if rowsum: s0 = X.sum(axis=1)               # row sums before dropping (near-kernel 1_c -> P 1_c)
            if Bc is not None: T = X @ Bc                # targets (X Bc)_i before dropping
            X[small] = 0
            if Bc is not None and bc_mult:              # multiplicative: x_i *= (T_i / (x_i . c)), single vector c = Bc[:, 0]
                s1 = X @ Bc[:, 0]; ok = (~keep_rows) & (np.abs(s1) > 1e-14); X[ok] *= (T[ok, 0] / s1[ok])[:, None]
            elif Bc is not None:                        # min-norm row fix on kept pattern J:  x_J += r C_J^+ ,  C_J = Bc[J]
                for i in np.flatnonzero(~keep_rows):
                    J = np.flatnonzero(X[i]); r = T[i] - X[i, J] @ Bc[J]
                    if J.size: X[i, J] += r @ np.linalg.pinv(Bc[J], rcond=bc_rcond)
            elif rowsum:                                  # rescale kept weights on non-core rows to keep the row sum
                s1 = X.sum(axis=1); ok = (~keep_rows) & (np.abs(s1) > 1e-14); X[ok] *= (s0[ok] / s1[ok])[:, None]
            Y = QtQ.solve(Q.T @ (X0 - X))
        return X0 - Q @ Y
    P = run(AQ, (Q.T @ (A @ P0)).toarray(), P0.toarray(), Bc=Bc, budget=Pbudget)   # Pbudget: per-column nnz budget (e.g. nnz of E's P_E columns), union with threshold
    RT = run(csr(AQ.T), (Q.T @ (A.T @ R0.T)).toarray(), R0.T.toarray(), k if kR is None else kR,
             drop if dropR is None else dropR, rowsum if rowsumR is None else rowsumR,
             budget=None if Rbudget is None else np.diff(sp.csr_matrix(R0).indptr) if isinstance(Rbudget, str) else Rbudget)   # Rbudget='R0': nnz of each row of R0
    return P, RT.T, (np.abs(P) > 1e-14).sum() / P.shape[1]


def flow_PR_pattern(A, Q, P0, R0, k_pat=2, k_more=10, theta=0.5, cap=128, drop=0.05, rowsum_final=False, sym=True):
    """pattern-restricted flow: pattern S of P from flow_PR_pdrop(k_pat, drop, row-sum); then k_more further flow steps
    X <- X - mask_S( Q N_B Q^T A X ) (core rows fixed), i.e. block-GS iteration toward the energy minimiser on S with Phi X = I.
    returns P, R (R = P^T if sym), nnz/col"""
    from emap_q import block_parts
    Pk, Rk, _ = flow_PR_pdrop(A, Q, P0, R0, k_pat, theta, cap, drop=drop, rowsum=True)
    A = csr(A); AQ = csr(Q.T @ A @ Q); Phi = TG.phi_of(Q, P0); core = np.zeros(A.shape[0], bool); core[np.unique(Phi.indices)] = True
    lab = strong_labels(AQ, theta, cap); perm = np.argsort(lab, kind='stable'); _, LB, UB = block_parts(AQ[perm][:, perm], lab[perm])
    ll = spla.splu(sp.csc_matrix(LB), permc_spec='NATURAL'); lu = spla.splu(sp.csc_matrix(UB), permc_spec='NATURAL')
    def N(Rr):
        Z = np.empty_like(Rr); Z[perm] = ll.solve(Rr[perm]); Rr2 = Rr - AQ @ Z; W = np.empty_like(Rr); W[perm] = lu.solve(Rr2[perm]); return Z + W
    def refine(X, M):
        mask = (np.abs(X) > 0) & ~core[:, None]; cnt = np.maximum(mask.sum(axis=1, keepdims=True), 1)
        for _ in range(k_more):
            D = (Q @ N(Q.T @ (M @ X))) * mask
            if rowsum_final: D = (D - D.sum(axis=1, keepdims=True) / cnt) * mask   # keep row sums (near-kernel 1) fixed
            X = X - D
        return X
    P = refine(Pk.copy(), A)
    R = P.T if sym else refine(Rk.T.copy(), csr(A.T)).T
    return P, R, (np.abs(P) > 0).sum() / P.shape[1]


def smoothed_candidates(A, Phi, r=6, sweeps=20, seed=0, ones=True):
    """near-kernel candidates: r random vectors after `sweeps` symmetric GS sweeps on A x = 0; returns Bc = Phi B (n_c x r[+1])."""
    from pyamg.relaxation.relaxation import gauss_seidel
    A = csr(A); rng = np.random.default_rng(seed); B = rng.standard_normal((A.shape[0], r)); b = np.zeros(A.shape[0])
    for j in range(r):
        x = np.ascontiguousarray(B[:, j]); gauss_seidel(A, x, b, iterations=sweeps, sweep='symmetric'); B[:, j] = x / np.abs(x).max()
    if ones: B = np.column_stack([np.ones(A.shape[0]), B])
    return np.asarray(Phi @ B)


def ridge_refit(A, Q, P0, P, V, Phi, lam=1e-2, w1=None):
    """bootstrap refit (cf. Brandt-Livne, ridge-regularised LS interpolation): on each non-core row i, with the pattern J_i of P fixed,
    x_i = argmin sum_v (v_i - x . (Phi v)_J)^2 + lam ||x - p_i||^2  (+ optional heavy weight w1 on a near-kernel vector);
    then projected back to P0 + range Q (Phi P = I kept)."""
    V = V / np.abs(V).max(axis=0, keepdims=True); C = np.asarray(Phi @ V); Vt = V; core = np.zeros(A.shape[0], bool); core[np.unique(Phi.indices)] = True
    X = P.copy()
    for i in np.flatnonzero(~core):
        J = np.flatnonzero(P[i])
        if not J.size: continue
        Cj = C[J].T; t = Vt[i]                           # rows: test vectors; cols: kept coarse entries
        if w1 is not None: Cj = np.vstack([Cj, w1[0] * w1[1][J]]); t = np.append(t, w1[0] * 1.0)
        G = Cj.T @ Cj; sc = max(np.trace(G) / J.size, 1e-30)
        X[i, J] = P[i, J] + np.linalg.solve(G + lam * sc * np.eye(J.size), Cj.T @ (t - Cj @ P[i, J]))
    QtQ = spla.splu(sp.csc_matrix(Q.T @ Q)); P0d = P0.toarray() if sp.issparse(P0) else P0
    return P0d - Q @ QtQ.solve(Q.T @ (P0d - X))


def cr_rate(A, Q, ops=(('q', 'f'), ('q', 'f'), ('q', 'b'), ('q', 'b')), theta=0.5, cap=128):
    """mock cycle in the A-orthogonal form: rate of complement relaxation y <- y - N_B (A_Q y) (line-block GS on A_Q = Q^T A Q),
    i.e. compatible relaxation with the coarse variables Phi e = 0 held fixed. Needs only the sparse A_Q (no P*)."""
    from emap_q import block_parts
    AQ = csr(Q.T @ csr(A) @ Q); lab = strong_labels(AQ, theta, cap); perm = np.argsort(lab, kind='stable')
    _, LB, UB = block_parts(AQ[perm][:, perm], lab[perm])
    ll = spla.splu(sp.csc_matrix(LB), permc_spec='NATURAL'); lu = spla.splu(sp.csc_matrix(UB), permc_spec='NATURAL')
    def step(y):
        for _, d in ops:
            r = (AQ @ y)[perm]; z = np.empty_like(y); z[perm] = (ll if d == 'f' else lu).solve(r); y = y - z
        return y
    return TG.rho_power(step, AQ.shape[0])
