"""Local O(n) version of QR + moves + P/R flow (Poisson 2D, 5-point, Dirichlet, red-black GS).

Objects
  A sparse; half-steps S_c = 1 - Pi_c D^{-1} A (c = colour, A-self-adjoint, idempotent); T = S_odd S_even, T* = S_even S_odd,
  G = T T* = S_odd S_even S_odd: sparse, columns of radius 3.
Phase 1  local QR   : greedy max residual  r_i^2 = K_ii - K_iS K_SS^{-1} K_Si,  K = G^T G,  S = chosen points with |i - s|_inf <= rq;
                      priority queue, after each pick only the residuals within rq are recomputed.            cost O(n)
Phase 2  local moves: F_loc(C) = sum_{i in F} min_p |V_i - p V_{N_i}|^2 / |V_i|^2,  V = T^k Z (m smoothed test vectors),
                      N_i = C within |.|_inf <= 1.  A move changes only the terms within distance 1 of moved points.
                      global exchanges first: removal cost a_c = dF(C - c), insertion gain b_f = dF(C + f), kept for all points,
                      updated only within distance 2 of each change; pair the 8 cheapest removals with the 8 best insertions.
                      then local sweeps: swaps, crowded swaps, window shifts, reseeds (clear a window of radius 2-3,
                      greedy refill of the same count), domain shifts; local Delta F_loc.  cost O(n) per sweep
P0       : LS interpolation of the rows of [V, w 1] on N_i (constant reproduced)
Phase 3  P/R flow   : (best iterate on 32 held-out probes is returned)  F = log E|A^{1/2} E z|^2, E = T (1 - P (RAP)^{-1} R A) T,  z = L^{-T} D^{-1/2} xi  (cov z = A^{-1}),
                      fresh probes each step; analytic masked gradients; Adam.                                  cost O(n) + sparse LU
Usage: python local_flow.py N [perturb]"""
import sys, time, json, heapq
import numpy as np
import scipy.sparse as sp, scipy.sparse.linalg as spla

N = int(sys.argv[1]) if len(sys.argv) > 1 else 31
pert = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
n = N * N; ij = np.stack(np.unravel_index(np.arange(n), (N, N)), 1)
full = np.flatnonzero((ij[:, 0] % 2 == 1) & (ij[:, 1] % 2 == 1)); nc = len(full)
import os
PROB = os.environ.get("PROB", "poisson")                           # poisson | aniso | jump | convdiff
e = np.ones(N); L1 = sp.diags([-e[:-1], 2 * e, -e[:-1]], [-1, 0, 1]); I1 = sp.eye(N)


def build(prob):
    if prob == "poisson":
        return (sp.kron(L1, I1) + sp.kron(I1, L1)).tocsr()
    if prob == "aniso":                                            # -u_ii - eps u_jj, eps = 0.01: strong along the first index
        return (sp.kron(L1, I1) + 0.01 * sp.kron(I1, L1)).tocsr()
    if prob == "jump":                                             # -div(k grad u), k = 1000 on a square inclusion, harmonic edge means
        k = np.ones(n); inc = (ij[:, 0] >= N // 3) & (ij[:, 0] < 2 * N // 3 + 1) & (ij[:, 1] >= N // 4) & (ij[:, 1] < N // 2 + 2)
        k[inc] = 1000.0; rows, cols, vals = [], [], []; diag = np.zeros(n)
        for p in range(n):
            for dd in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                q = ij[p] + dd
                if (q < 0).any() or (q >= N).any(): diag[p] += k[p]; continue      # Dirichlet edge
                qi = q[0] * N + q[1]; w = 2 * k[p] * k[qi] / (k[p] + k[qi])
                diag[p] += w; rows.append(p); cols.append(qi); vals.append(-w)
        return (sp.csr_matrix((vals, (rows, cols)), shape=(n, n)) + sp.diags(diag)).tocsr()
    if prob == "convdiff":                                         # -lap u + b.grad u, upwind, b = 4 (cos 30, sin 30) per mesh width
        bx, by = 4 * np.cos(np.pi / 6), 4 * np.sin(np.pi / 6)
        U1 = sp.diags([-e[:-1], e], [-1, 0])                       # backward difference (b > 0)
        return (sp.kron(L1, I1) + sp.kron(I1, L1) + bx * sp.kron(U1, I1) + by * sp.kron(I1, U1)).tocsr()


A = globals().get("A_OVERRIDE"); A = build(PROB) if A is None else A.tocsr()   # coarse levels: A_l injected by ml_full.py
Dg = A.diagonal(); I = sp.eye(n, format="csr")
SYM = abs(A - A.T).max() < 1e-12                                   # energy metric if symmetric, Euclidean otherwise
Mmet = A if SYM else I
COL = globals().get("COLOUR_OVERRIDE"); COL = ij.sum(1) % 2 if COL is None else COL   # colour of each point (default red-black)
S = {c: (I - sp.diags((COL == c) / Dg) @ A).tocsr() for c in range(COL.max() + 1)}
T, Ts = S[0], S[0]
for c in range(1, COL.max() + 1): T = S[c] @ T; Ts = Ts @ S[c]     # T = S_{K-1}...S_0,  T* = S_0...S_{K-1}
T = T.tocsr(); Ts = Ts.tocsr() if SYM else T.T.tocsr()             # T* (A-adjoint, or transpose)
G = (T @ Ts).tocsr()
G.data[np.abs(G.data) < 1e-15] = 0; G.eliminate_zeros()
timing = {}
TRACE = None                                                       # set to a dict to record QR order, moves, flow snapshots


def window(i, r):                                                  # grid points with |j - i|_inf <= r
    a, b = ij[i]; x = np.arange(max(a - r, 0), min(a + r, N - 1) + 1); y = np.arange(max(b - r, 0), min(b + r, N - 1) + 1)
    return (x[:, None] * N + y[None, :]).ravel()


# ---------------- phase 1: local pivoted QR ----------------
def local_qr(G, nc, rq=6, pert=0.0, tol=None):
    """Greedy local pivoted QR on K = G^T G.  tol: stop when the pivot r^2 / max_i K_ii < tol (n_c chosen by QR)."""
    t0 = time.time()
    if pert:
        G = G.copy(); G.data *= 1 + pert * np.random.default_rng(0).standard_normal(G.nnz)
    K = (G.T @ G).tocsr(); d = K.diagonal(); scale = d.max()
    picked = np.zeros(n, bool); ver = np.zeros(n, int); r2 = d.copy()
    key = lambda v: round(v / scale, 10)                           # ties at 1e-10 relative, broken by lowest index (as LAPACK)
    heap = [(-key(r2[i]), i, 0) for i in range(n)]; heapq.heapify(heap); C = []
    piv = []
    while len(C) < nc and heap:
        _, i, v = heapq.heappop(heap)
        if picked[i] or v != ver[i]: continue
        if tol is not None and r2[i] / scale < tol: break
        picked[i] = True; C.append(i); piv.append(float(r2[i] / scale))
        for j in window(i, rq):
            if picked[j]: continue
            Sj = window(j, rq); Sj = Sj[picked[Sj]]
            KSS = K[Sj][:, Sj].toarray(); kS = K[j, Sj].toarray().ravel()
            r2[j] = d[j] - kS @ np.linalg.solve(KSS, kS); ver[j] += 1
            heapq.heappush(heap, (-key(r2[j]), j, ver[j]))
    timing["qr"] = time.time() - t0
    if TRACE is not None: TRACE["qr_order"] = list(C)
    timing["qr_pivots"] = piv
    return np.sort(np.array(C))


# ---------------- phase 2: local F and moves ----------------
rng = np.random.default_rng(3); m, ksm = 24, 6
V = rng.standard_normal((n, m))
for _ in range(ksm): V = T @ V                                     # smoothed test vectors
V /= np.linalg.norm(V, axis=0)
Vi = np.hstack([V, np.full((n, 1), 10.0 / np.sqrt(n))])         # for P only: + near-kernel constant (weight 10), rows reproduce constants
Vn2 = np.sum(V ** 2, 1) + 1e-300
nbr1 = [window(i, 1) for i in range(n)]


def r_point(i, isC):                                               # LS interpolation error at F point i
    if isC[i]: return 0.0
    Nn = nbr1[i][isC[nbr1[i]]]
    if len(Nn) == 0: return 1.0
    X = V[Nn].T; p = np.linalg.lstsq(X, V[i], rcond=None)[0]
    return float(np.sum((V[i] - X @ p) ** 2) / Vn2[i])


def delta(isC, r, rem, add):
    """Delta F_loc of C <- C - rem + add; returns (delta, affected, new r on affected)."""
    ch = np.concatenate([rem, add]).astype(int)
    aff = np.unique(np.concatenate([nbr1[c] for c in ch]))
    isC[rem] = False; isC[add] = True
    new = np.array([r_point(i, isC) for i in aff])
    isC[add] = False; isC[rem] = True
    return float(new.sum() - r[aff].sum()), aff, new


def apply(isC, r, rem, add, aff, new, kind=""):
    isC[rem] = False; isC[add] = True; r[aff] = new
    if TRACE is not None: TRACE.setdefault("moves", []).append((kind, np.asarray(rem).tolist(), np.asarray(add).tolist(), float(r.sum())))


def components(C):
    pos = -np.ones(n, int); pos[C] = np.arange(len(C)); par = np.arange(len(C))
    def root(k):
        while par[k] != k: par[k] = par[par[k]]; k = par[k]
        return k
    for k, c in enumerate(C):
        for dd in ((0, 2), (2, 0)):
            q = ij[c] + dd
            if (q < N).all() and pos[q[0] * N + q[1]] >= 0: par[root(k)] = root(pos[q[0] * N + q[1]])
    lab = np.array([root(k) for k in range(len(C))])
    return [C[lab == l] for l in np.unique(lab)]


DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))


def shift(pts, dd):
    q = ij[pts] + dd
    if (q < 0).any() or (q >= N).any(): return None
    return q[:, 0] * N + q[:, 1]


def moves(C, maxrounds=200, log=None):
    t0 = time.time()
    isC = np.zeros(n, bool); isC[C] = True
    r = np.array([r_point(i, isC) for i in range(n)])
    hist = [float(r.sum())]; nmov = {"exchange": 0, "swap": 0, "window": 0, "reseed": 0, "domain": 0}
    cost = np.array([delta(isC, r, np.array([i]), np.array([], int))[0] if isC[i] else
                     delta(isC, r, np.array([], int), np.array([i]))[0] for i in range(n)])
    ver = np.zeros(n, int)
    hC = [(cost[i], i, 0) for i in np.flatnonzero(isC)]; hF = [(cost[i], i, 0) for i in np.flatnonzero(~isC)]
    heapq.heapify(hC); heapq.heapify(hF)
    def refresh(pts):                                              # O(1) local update of removal / insertion costs
        for i in np.unique(np.concatenate([window(p, 2) for p in pts])):
            cost[i] = (delta(isC, r, np.array([i]), np.array([], int))[0] if isC[i] else
                       delta(isC, r, np.array([], int), np.array([i]))[0])
            ver[i] += 1; heapq.heappush(hC if isC[i] else hF, (cost[i], i, ver[i]))
    def top(h, want, k=8):                                         # k best valid heap entries (lazy deletion)
        out = []
        while h and len(out) < k:
            c_, i, v = heapq.heappop(h)
            if v == ver[i] and isC[i] == want and all(i != o[1] for o in out): out.append((c_, i, v))
        for e_ in out: heapq.heappush(h, e_)
        return [o[1] for o in out]
    def exchanges():
        k = 0
        while True:
            rem = top(hC, True); add = top(hF, False)
            best = (-1e-12, None)
            for c in rem:
                for f in add:
                    if cost[c] + cost[f] > best[0] + 0.5: continue
                    dl, aff, new = delta(isC, r, np.array([c]), np.array([f]))
                    if dl < best[0]: best = (dl, (c, f, aff, new))
            if best[1] is None: return k
            c, f, aff, new = best[1]; apply(isC, r, np.array([c]), np.array([f]), aff, new, "exchange"); refresh([c, f]); k += 1
    for rnd in range(maxrounds):
        improved = False
        k = exchanges(); nmov["exchange"] += k; improved |= k > 0
        thr = np.quantile(r[~isC], 0.9)
        for f in np.argsort(r)[::-1]:                              # local sweep over badly interpolated F points
            if r[f] < thr: break
            if isC[f]: continue
            best = (-1e-12, None)
            W2 = window(f, 2); W4 = window(f, 4)
            cs = list(W2[isC[W2]])
            for c in W4[isC[W4]]:                                  # crowded C points nearby
                w1 = nbr1[c]; 
                if isC[w1].sum() > 1 and c not in cs: cs.append(c)
            for c in cs:
                dl, aff, new = delta(isC, r, np.array([c]), np.array([f]))
                if dl < best[0]: best = (dl, ("swap", np.array([c]), np.array([f]), aff, new))
            for rad in (1, 2, 3):
                Wp = window(f, rad); pts = Wp[isC[Wp]]
                if len(pts) == 0: continue
                for dd in DIRS:
                    q = shift(pts, dd)
                    if q is None: continue
                    rest = np.setdiff1d(q, pts)
                    if isC[rest].any(): continue
                    rem = np.setdiff1d(pts, q)
                    dl, aff, new = delta(isC, r, rem, rest)
                    if dl < best[0]: best = (dl, ("window", rem, rest, aff, new))
            if best[1] is None:                                    # reseed: clear window, greedy refill (same count)
                for rad in (2, 3):
                    Wp = window(f, rad); old = Wp[isC[Wp]]; k = len(old)
                    if k == 0: continue
                    isC[old] = False; new_ = []
                    for _ in range(k):
                        cand = Wp[~isC[Wp]]
                        gains = []
                        for c in cand:
                            isC[c] = True
                            gains.append(sum(r_point(i, isC) for i in window(c, 2) if (np.abs(ij[i] - ij[f]).max() <= rad + 2)))
                            isC[c] = False
                        # pick the point minimising the local F_loc around it
                        c = cand[int(np.argmin(np.array(gains) - np.array([sum(r_point(i, isC) for i in window(c_, 2)
                                 if (np.abs(ij[i] - ij[f]).max() <= rad + 2)) for c_ in cand])))]
                        isC[c] = True; new_.append(c)
                    isC[new_] = False; isC[old] = True
                    rem = np.setdiff1d(old, new_); add = np.setdiff1d(new_, old)
                    if len(rem) == 0: continue
                    dl, aff, new = delta(isC, r, rem, add)
                    if dl < best[0]: best = (dl, ("reseed", rem, add, aff, new))
            if best[1] is not None:
                kind, rem, add, aff, new = best[1]; apply(isC, r, rem, add, aff, new, kind); nmov[kind] += 1; improved = True
                refresh(np.concatenate([rem, add]))
        # domain shifts (every domain, the largest included: it may be the wrong phase)
        comps = sorted(components(np.flatnonzero(isC)), key=len)
        for comp in comps:
            if not isC[comp].all(): continue
            best = (-1e-12, None)
            for dd in DIRS:
                qq = ij[comp] + dd; ok = ((qq >= 0) & (qq < N)).all(1)    # points leaving the grid are dropped
                q = qq[ok, 0] * N + qq[ok, 1]
                rem = np.setdiff1d(comp, q); add = np.setdiff1d(q, comp)
                coll = add[isC[add]]; add = add[~isC[add]]
                k = len(coll) + int((~ok).sum())                   # lost points: collisions + left the grid
                if k:                                              # refill lost points at worst nearby F points
                    isC[rem] = False; isC[add] = True
                    region = np.unique(np.concatenate([window(c, 2) for c in comp]))
                    cand = region[~isC[region]]
                    rr = np.array([r_point(i, isC) for i in cand]); isC[add] = False; isC[rem] = True
                    add = np.concatenate([add, cand[np.argsort(rr)[::-1][:k]]])
                dl, aff, new = delta(isC, r, rem, add)
                if dl < best[0]: best = (dl, (rem, add, aff, new))
            if best[1] is not None:
                rem, add, aff, new = best[1]; apply(isC, r, rem, add, aff, new, "domain"); nmov["domain"] += 1; improved = True
                refresh(np.concatenate([rem, add]))
        hist.append(float(r.sum()))
        if log: log(rnd, hist[-1], int(np.isin(np.flatnonzero(isC), full).sum()), nmov)
        if not improved: break
    timing["moves"] = time.time() - t0
    return np.flatnonzero(isC), r, hist, nmov


def ls_interp(C):
    isC = np.zeros(n, bool); isC[C] = True; col = -np.ones(n, int); col[C] = np.arange(len(C))
    rows, cols, vals = list(C), list(range(len(C))), [1.0] * len(C)
    for i in np.flatnonzero(~isC):
        Nn = nbr1[i][isC[nbr1[i]]]
        if len(Nn) == 0: continue
        p = np.linalg.lstsq(Vi[Nn].T, Vi[i], rcond=None)[0]           # LS interpolation of the test vectors + constant
        rows += [i] * len(Nn); cols += col[Nn].tolist(); vals += p.tolist()
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, len(C)))


# ---------------- phase 3: P/R flow on the probe measure ----------------
luA = spla.splu(A.tocsc(), permc_spec="NATURAL", diag_pivot_thresh=0) if SYM else None   # A = L U, U = diag(U) L^T


def probes(k, rng):                                                # z = L^{-T} D_U^{-1/2} xi,  cov z = A^{-1}  (Euclidean: z = xi)
    if not SYM: return rng.standard_normal((n, k))
    xi = rng.standard_normal((n, k)) / np.sqrt(luA.U.diagonal())[:, None]
    return spla.spsolve_triangular(luA.L.T.tocsr(), xi, lower=False)


def F_and_grad(P, R, Z):
    Ac = (R @ A @ P).tocsc(); lu = spla.splu(Ac)
    u = T @ Z; w = lu.solve(R @ (A @ u)); e1 = u - P @ w; y = T @ e1; Ay = Mmet @ y
    loss = float(np.sum(y * Ay))
    g1 = 2 * (T.T @ Ay); lam = lu.solve(P.T @ g1, trans="T")
    a = A.T @ (R.T @ lam) - g1; b = A @ e1                       # A^T for non-symmetric A
    Pc, Rc = P.tocoo(), R.tocoo()
    gP = np.sum(a[Pc.row] * w[Pc.col], 1); gR = -np.sum(lam[Rc.row] * b[Rc.col], 1)
    return loss, gP / loss, gR / loss, Pc, Rc                    # gradients of log loss


def normEA(P, R, it=60, rng=np.random.default_rng(9)):
    """||E||_A^2 = top eigenvalue of E^T A E x = lam A x (Lanczos), rho(E) by Arnoldi."""
    lu = spla.splu((R @ A @ P).tocsc())
    E = lambda x: T @ (T @ x - P @ lu.solve(R @ (A @ (T @ x))))
    Et = lambda x: T.T @ (T.T @ x - A.T @ (R.T @ lu.solve(P.T @ (T.T @ x), trans="T")))   # E^T
    op = spla.LinearOperator((n, n), matvec=lambda x: Et(Mmet @ E(x)))
    if SYM:
        Minv = spla.LinearOperator((n, n), matvec=luA.solve)
        lam = spla.eigsh(op, k=1, M=A, Minv=Minv, which="LM", return_eigenvectors=False, tol=1e-8)[0]
    else:                                                          # Euclidean 2-norm
        lam = spla.eigsh(op, k=1, which="LM", return_eigenvectors=False, tol=1e-8)[0]
    nE = float(np.sqrt(lam))
    rho = float(np.abs(spla.eigs(spla.LinearOperator((n, n), matvec=E), k=1, which="LM", return_eigenvectors=False)[0]))
    return nE, rho


def flow(P, R, steps=200, k=16, lr0=3e-3, pg=True, seed=0):
    t0 = time.time(); rng = np.random.default_rng(seed)
    P = P.tocoo(); R = R.tocoo(); pdat, rdat = P.data.copy(), R.data.copy()
    fixP = (P.row < 0); 
    isC = np.zeros(n, bool); isC[C] = True
    fixP = isC[P.row]                                              # keep P_C = I
    fixR = isC[R.col]
    mP = vP = np.zeros_like(pdat); mR = vR = np.zeros_like(rdat); hist = []
    Zv = probes(32, np.random.default_rng(seed + 1000))               # held-out probes: keep the best (P, R)
    def val(pd_, rd_):
        Pm_ = sp.csr_matrix((pd_, (P.row, P.col)), shape=P.shape); Rm_ = sp.csr_matrix((rd_, (R.row, R.col)), shape=R.shape)
        return F_and_grad(Pm_, Rm_ if pg else Pm_.T.tocsr(), Zv)[0]
    best = (val(pdat, rdat), pdat.copy(), rdat.copy())
    for t in range(steps):
        Pm = sp.csr_matrix((pdat, (P.row, P.col)), shape=P.shape); Rm = sp.csr_matrix((rdat, (R.row, R.col)), shape=R.shape)
        Z = probes(k, rng); lr = lr0 * 0.1 ** (t / steps)
        loss, gP, gR, Pc, Rc = F_and_grad(Pm, Rm if pg else Pm.T.tocsr(), Z)
        # coo order of Pm/Rm equals construction order after csr->coo? map via dict
        if t == 0:                                                 # map csr->coo order once (pattern fixed)
            oP = np.lexsort((P.col, P.row)); iP = np.empty_like(oP); iP[oP] = np.arange(len(oP))
            oR = np.lexsort((R.col, R.row)); iR = np.empty_like(oR); iR[oR] = np.arange(len(oR))
        gP = gP[iP]
        if pg: gR = gR[iR]
        gP[fixP] = 0; gR[fixR] = 0
        mP = 0.9 * mP + 0.1 * gP; vP = 0.999 * vP + 0.001 * gP ** 2
        pdat = pdat - lr * (mP / (1 - 0.9 ** (t + 1))) / (np.sqrt(vP / (1 - 0.999 ** (t + 1))) + 1e-12)
        if pg:
            mR = 0.9 * mR + 0.1 * gR; vR = 0.999 * vR + 0.001 * gR ** 2
            rdat = rdat - lr * (mR / (1 - 0.9 ** (t + 1))) / (np.sqrt(vR / (1 - 0.999 ** (t + 1))) + 1e-12)
        if t % 25 == 0: hist.append((t, float(np.log(loss / k))))
        if t % 20 == 19 or t == steps - 1:
            v_ = val(pdat, rdat)
            if v_ < best[0]: best = (v_, pdat.copy(), rdat.copy())
        if TRACE is not None and t % 10 == 0:
            TRACE.setdefault("flow_" + ("pg" if pg else "gal"), []).append((t, pdat.copy(), rdat.copy(), P.row, P.col, R.row, R.col))
    pdat, rdat = best[1], best[2]
    Pm = sp.csr_matrix((pdat, (P.row, P.col)), shape=P.shape); Rm = sp.csr_matrix((rdat, (R.row, R.col)), shape=R.shape)
    timing["flow_" + ("pg" if pg else "gal")] = time.time() - t0
    return Pm, (Rm if pg else Pm.T.tocsr()), hist


if __name__ == "__main__":
    out = {"N": N, "n": n, "perturb": pert}
    C = local_qr(G, nc, pert=pert)
    out["qr"] = {"overlap": int(np.isin(C, full).sum()), "sec": timing["qr"]}
    print("QR", out["qr"], flush=True)
    isC0 = np.zeros(n, bool); isC0[full] = True
    out["F_loc full"] = float(sum(r_point(i, isC0) for i in range(n)))
    C, r, hist, nmov = moves(C, log=lambda *a: print("  round", *a, flush=True))
    out["moves"] = {"overlap": int(np.isin(C, full).sum()), "F_loc": float(r.sum()), "F_loc_hist": hist, "n": nmov, "sec": timing["moves"]}
    print("moves", out["moves"], "F_loc(full)", out["F_loc full"], flush=True)
    P = ls_interp(C)
    out["LS interp"] = dict(zip(("normEA", "rho"), normEA(P, P.T.tocsr())))
    print("LS", out["LS interp"], flush=True)
    for pg in (False, True):
        Pf, Rf, h = flow(P, P.T.tocsr(), pg=pg)
        key = "flow_pg" if pg else "flow_gal"
        out[key] = {**dict(zip(("normEA", "rho"), normEA(Pf, Rf))), "hist": h, "sec": timing[key]}
        print(key, out[key], flush=True)
    out["timing"] = timing
    json.dump(out, open(f"results/local_flow_N{N}_{pert:g}.json", "w"), indent=1)
