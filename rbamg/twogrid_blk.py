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
    for c in range(nc):
        idx = np.flatnonzero(lab == c)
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


def twin_mixed(A, Q, P0, R0, pre, post, theta=0.5, cap=128, Fonly=None, Conly=None):
    """E' with limit transfers and a sequence of sweeps, each ('q', d): line-block GS on A_Q (stays in range Q), or
    ('p', d): projected line-block GS on A (Fonly: lines of A_FF on F points), M' = (I - P* Phi) M_B."""
    from emap_q import block_parts
    A = csr(A); AQ = csr(Q.T @ A @ Q); luQ = spla.splu(sp.csc_matrix(AQ))
    P = P0.toarray() - Q @ luQ.solve((Q.T @ (A @ P0)).toarray())
    R = R0.toarray() - (luQ.solve((R0 @ (A @ Q)).toarray().T, trans='T')).T @ Q.T
    Aci = np.linalg.inv(R @ (A @ P)); Phi = TG.phi_of(Q, P0)
    def lines(M):
        lab = strong_labels(M, theta, cap); perm = np.argsort(lab, kind='stable'); _, LB, UB = block_parts(M[perm][:, perm], lab[perm])
        return perm, spla.splu(sp.csc_matrix(LB), permc_spec='NATURAL'), spla.splu(sp.csc_matrix(UB), permc_spec='NATURAL')
    pq, lq, uq = lines(AQ)
    idx = np.arange(A.shape[0]) if Fonly is None else Fonly; pa, la, ua = lines(A[idx][:, idx])
    if Conly is not None: pc, lc, uc = lines(A[Conly][:, Conly])
    def sw(e, op):
        kind, d = op
        if kind == 'c':                                # projected C-point line GS: y on C, e <- e - (y - P* Phi y)
            r = (A @ e)[Conly][pc]; ys = np.empty(len(Conly)); ys[pc] = (lc if d == 'f' else uc).solve(r)
            y = np.zeros_like(e); y[Conly] = ys; return e - (y - P @ (Phi @ y))
        if kind == 'q':
            r = (Q.T @ (A @ e))[pq]; y = np.empty(Q.shape[1]); y[pq] = (lq if d == 'f' else uq).solve(r); return e - Q @ y
        r = (A @ e)[idx][pa]; ys = np.empty(len(idx)); ys[pa] = (la if d == 'f' else ua).solve(r)
        y = np.zeros_like(e); y[idx] = ys; return e - (y - P @ (Phi @ y))
    def step(e):
        for op in pre: e = sw(e, op)
        e = e - P @ (Aci @ (R @ (A @ e)))
        for op in post: e = sw(e, op)
        return e
    return TG.rho_power(step, A.shape[0])
