"""Multilevel version of the local algorithm, level by level.
Level l:  A_l;  colours c_0..c_{K-1} (fine: red-black; coarse: greedy, largest colour relaxed last);
  S_c = 1 - Pi_c D^{-1} A,  T = S_{K-1}...S_0 (pre),  T' = S_0...S_{K-1} (post),  G = T T'
  QR with pivoting on G (perturbed 1e-6): n_c = #pivots with r_k^2 / r_0^2 > tol   (numerical rank)
  P pattern: row i in F -> C-points among the A-graph neighbours of i (else distance 2)
  P: least squares on smoothed vectors [T^6 Z, const];  then two-grid flow  F = log sum |M^{1/2} T'(1 - P A_c^{-1} R A) T z|^2
  A_{l+1} = R A P  (R = P^T for symmetric A; Petrov-Galerkin R from the flow otherwise)
V-cycle: pre T, coarse correction, post T'.  Reference: pyamg Ruge-Stueben hierarchy, run through the same V-cycle/smoother.
Usage: PROB=poisson|aniso|jump|convdiff python ml_flow.py N [tol]"""
import os, sys, json, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, scipy.linalg as sla
import pyamg
from pyamg.graph import vertex_coloring

N = int(sys.argv[1]); TOL = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-10
TOL0 = float(os.environ.get("TOL0", "0")) or None                      # level-0 tolerance (default: same as TOL)
PROB = os.environ.get("PROB", "poisson"); FLOW = int(os.environ.get("FLOW", "300"))
n0 = N * N; ij = np.array([(i, j) for i in range(N) for j in range(N)])
e = np.ones(N); L1 = sp.diags([-e[:-1], 2 * e, -e[:-1]], [-1, 0, 1]); I1 = sp.eye(N)


def build(prob):
    if prob == "poisson": return (sp.kron(L1, I1) + sp.kron(I1, L1)).tocsr()
    if prob == "aniso": return (sp.kron(L1, I1) + 0.01 * sp.kron(I1, L1)).tocsr()
    if prob == "jump":
        k = np.ones(n0); inc = (ij[:, 0] >= N // 3) & (ij[:, 0] < 2 * N // 3 + 1) & (ij[:, 1] >= N // 4) & (ij[:, 1] < N // 2 + 2)
        k[inc] = 1000.0; rows, cols, vals = [], [], []; diag = np.zeros(n0)
        for p in range(n0):
            for dd in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                q = ij[p] + dd
                if (q < 0).any() or (q >= N).any(): diag[p] += k[p]; continue
                qi = q[0] * N + q[1]; w = 2 * k[p] * k[qi] / (k[p] + k[qi]); diag[p] += w; rows.append(p); cols.append(qi); vals.append(-w)
        return (sp.csr_matrix((vals, (rows, cols)), shape=(n0, n0)) + sp.diags(diag)).tocsr()
    if prob == "convdiff":
        bx, by = 4 * np.cos(np.pi / 6), 4 * np.sin(np.pi / 6); U1 = sp.diags([-e[:-1], e], [-1, 0])
        return (sp.kron(L1, I1) + sp.kron(I1, L1) + bx * sp.kron(U1, I1) + by * sp.kron(I1, U1)).tocsr()


A0 = build(PROB); SYM = abs(A0 - A0.T).max() < 1e-12


def clean(A):                                                      # drop round-off fill
    A = A.tocsr(); A.data[np.abs(A.data) < 1e-13 * np.abs(A.data).max()] = 0; A.eliminate_zeros(); return A


def colours(A, fine):
    if fine: col = ij.sum(1) % 2                                      # red-black, colour 1 last
    else:
        Sg = (abs(A) + abs(A.T)).tocsr(); col = vertex_coloring(Sg, method="LDF")
        cnt = np.bincount(col); order = np.argsort(cnt)                 # largest colour gets the highest index -> relaxed last
        col = np.argsort(order)[col]
    return [np.flatnonzero(col == c) for c in range(col.max() + 1)]


def smoother_mats(A, cols):
    n = A.shape[0]; D = A.diagonal(); I = sp.eye(n, format="csr")
    S = [(I - sp.diags(np.isin(np.arange(n), c) / D) @ A).tocsr() for c in cols]
    T = I; Tp = I
    for Sc in S: T = Sc @ T                                          # T = S_{K-1} ... S_0
    for Sc in S[::-1]: Tp = Sc @ Tp                                  # T' = S_0 ... S_{K-1}
    return T.tocsr(), Tp.tocsr()


def qr_chart(G, tol):
    Gd = G.toarray(); Gd *= 1 + 1e-6 * np.random.default_rng(0).standard_normal(Gd.shape) * (Gd != 0)
    _, Rq, piv = sla.qr(Gd, mode="economic", pivoting=True)
    r2 = np.abs(np.diag(Rq)) ** 2 / np.abs(Rq[0, 0]) ** 2; nc = int((r2 > tol).sum())
    return np.sort(piv[:nc]), r2


def pattern(A, C):
    n = A.shape[0]; isC = np.zeros(n, bool); isC[C] = True; Ab = (abs(A) + abs(A.T)).tocsr(); A2 = (Ab @ Ab).tocsr(); pat = []
    for i in range(n):
        if isC[i]: pat.append(np.array([i])); continue
        nb = Ab.indices[Ab.indptr[i]:Ab.indptr[i + 1]]; nb = nb[isC[nb]]
        if len(nb) == 0: nb = A2.indices[A2.indptr[i]:A2.indptr[i + 1]]; nb = nb[isC[nb]]
        pat.append(nb)
    return pat


def ls_P(A, T, C, pat, rng):
    n = A.shape[0]; Vt = rng.standard_normal((n, 24))
    for _ in range(6): Vt = T @ Vt
    Vt /= np.linalg.norm(Vt, axis=0); Vt = np.hstack([Vt, np.full((n, 1), 10 / np.sqrt(n))])
    cidx = -np.ones(n, int); cidx[C] = np.arange(len(C)); rows, cl, vals = [], [], []
    for i in range(n):
        nb = pat[i]
        if cidx[i] >= 0: rows.append(i); cl.append(cidx[i]); vals.append(1.0); continue
        if len(nb) == 0: continue
        p = np.linalg.lstsq(Vt[nb].T, Vt[i], rcond=None)[0]; rows += [i] * len(nb); cl += cidx[nb].tolist(); vals += p.tolist()
    return sp.csr_matrix((vals, (rows, cl)), shape=(n, len(C)))


def two_grid_flow(A, T, Tp, P, C, steps, pg, seed=0):
    n = A.shape[0]; M = A if SYM else sp.eye(n, format="csr"); rng = np.random.default_rng(seed)
    if SYM: Lc = np.linalg.cholesky(A.toarray())                       # z = L^{-T} xi: cov z = A^{-1}
    prb = lambda k: sla.solve_triangular(Lc.T, rng.standard_normal((n, k)), lower=False) if SYM else rng.standard_normal((n, k))
    isC = np.zeros(n, bool); isC[C] = True
    P = P.tocoo(); R = P.T.tocoo()
    def mk(pd, rd): return sp.csr_matrix((pd, (P.row, P.col)), shape=P.shape), sp.csr_matrix((rd, (R.row, R.col)), shape=R.shape)
    def F_grad(Pm, Rm, Z):
        lu = spla.splu((Rm @ A @ Pm).tocsc()); u = T @ Z; w = lu.solve(Rm @ (A @ u)); e1 = u - Pm @ w; y = Tp @ e1; My = M @ y
        loss = float(np.sum(y * My)); g1 = 2 * (Tp.T @ My); lam = lu.solve(Pm.T @ g1, trans="T")
        a = A.T @ (Rm.T @ lam) - g1; b = A @ e1                       # grad_P = (A^T R^T lam - g) w^T,  grad_R = -lam (A e)^T
        gP = np.sum(a[P.row] * w[P.col], 1); gR = -np.sum(lam[R.row] * b[R.col], 1); return loss, gP / loss, gR / loss
    pd, rd = P.data.copy(), R.data.copy(); fixP = isC[P.row]; fixR = isC[R.col]
    Zv = prb(32); best = (F_grad(*mk(pd, rd if pg else pd), Zv)[0], pd.copy(), rd.copy())
    mP = vP = np.zeros_like(pd); mR = vR = np.zeros_like(rd)
    for t in range(steps):
        Pm, Rm = mk(pd, rd if pg else pd); Rm = Rm if pg else Pm.T.tocsr()
        _, gP, gR = F_grad(Pm, Rm, prb(16)); gP[fixP] = 0; gR[fixR] = 0; lr = 3e-3 * 0.1 ** (t / max(steps, 1))
        mP = 0.9 * mP + 0.1 * gP; vP = 0.999 * vP + 0.001 * gP ** 2; pd = pd - lr * (mP / (1 - 0.9 ** (t + 1))) / (np.sqrt(vP / (1 - 0.999 ** (t + 1))) + 1e-12)
        if pg: mR = 0.9 * mR + 0.1 * gR; vR = 0.999 * vR + 0.001 * gR ** 2; rd = rd - lr * (mR / (1 - 0.9 ** (t + 1))) / (np.sqrt(vR / (1 - 0.999 ** (t + 1))) + 1e-12)
        if t % 20 == 19:
            Pm, Rm = mk(pd, rd); v_ = F_grad(Pm, Rm if pg else Pm.T.tocsr(), Zv)[0]
            if v_ < best[0]: best = (v_, pd.copy(), rd.copy())
    Pm, Rm = mk(best[1], best[2]); return Pm, (Rm if pg else Pm.T.tocsr())


def tg_norm(A, T, Tp, P, R):                                         # two-grid rho
    lu = spla.splu((R @ A @ P).tocsc()); n = A.shape[0]
    E = lambda x: Tp @ (T @ x - P @ lu.solve(R @ (A @ (T @ x))))
    return float(abs(spla.eigs(spla.LinearOperator((n, n), matvec=E), k=1, which="LM", return_eigenvectors=False, tol=1e-8)[0]))


def hierarchy(kind, tol=TOL, max_coarse=40):
    levels = []; A = A0; t0 = time.time()
    if kind == "RS":
        ml = pyamg.ruge_stuben_solver(A0, strength=("classical", {"theta": 0.25}), max_coarse=max_coarse, keep=True)
        for l, lv in enumerate(ml.levels[:-1]):
            cols = colours(lv.A, l == 0); T, Tp = smoother_mats(lv.A, cols)
            levels.append(dict(A=lv.A.tocsr(), P=lv.P.tocsr(), R=lv.R.tocsr(), T=T, Tp=Tp, ncol=len(cols)))
        levels.append(dict(A=ml.levels[-1].A.tocsr())); return levels
    l = 0
    while A.shape[0] > max_coarse:
        cols = colours(A, l == 0); T, Tp = smoother_mats(A, cols); G = (T @ Tp).tocsr()
        C, r2 = qr_chart(G, TOL0 if (l == 0 and TOL0) else tol)
        if len(C) >= A.shape[0] - 1: break
        pat = pattern(A, C); P = ls_P(A, T, C, pat, np.random.default_rng(3 + l)); R = P.T.tocsr()
        info = dict(n=A.shape[0], nc=len(C), ncol=len(cols), last_colour=len(cols[-1]), nnz_row=round(A.nnz / A.shape[0], 1),
                    P_nnz_row=round(P.nnz / A.shape[0], 2), tg_LS=tg_norm(A, T, Tp, P, R))
        if kind == "flow" and FLOW:
            P, R = two_grid_flow(A, T, Tp, P, C, FLOW, pg=not SYM, seed=l); info["tg_flow"] = tg_norm(A, T, Tp, P, R)
        print(kind, "level", l, info, f"{time.time() - t0:.0f}s", flush=True)
        levels.append(dict(A=A, P=P, R=R, T=T, Tp=Tp, ncol=len(cols), info=info))
        A = clean(R @ A @ P); l += 1
    levels.append(dict(A=A)); return levels


def vcycle(levels, l, b, x):
    L = levels[l]; A = L["A"]
    if l == len(levels) - 1: return spla.spsolve(A.tocsc(), b)
    x = smooth(L, b, x, pre=True); r = b - A @ x
    x = x + L["P"] @ vcycle(levels, l + 1, L["R"] @ r, np.zeros(L["P"].shape[1]))
    return smooth(L, b, x, pre=False)


def smooth(L, b, x, pre):                                            # multicolour GS: x <- x + Pi_c D^{-1}(b - A x), colours in order (pre) / reversed (post)
    A = L["A"]; D = A.diagonal()
    if "cols" not in L: L["cols"] = colours(A, A.shape[0] == n0)
    for c in (L["cols"] if pre else L["cols"][::-1]):
        r = b[c] - A[c] @ x; x = x.copy(); x[c] += r / D[c]
    return x


def measure(levels):
    n = n0; Ecyc = lambda x: vcycle(levels, 0, np.zeros(n), x)
    rho = float(abs(spla.eigs(spla.LinearOperator((n, n), matvec=Ecyc), k=1, which="LM", return_eigenvectors=False, tol=1e-6)[0]))
    x = np.random.default_rng(9).standard_normal(n); nr = []
    for _ in range(30): x = Ecyc(x); nr.append(np.linalg.norm(x))
    fac = float((nr[-1] / nr[-11]) ** 0.1)
    nn = [lv["A"].shape[0] for lv in levels]; nz = [lv["A"].nnz for lv in levels]
    return dict(rho=rho, factor=fac, levels=len(levels), sizes=nn, nnz_row=[round(z / s, 1) for z, s in zip(nz, nn)],
                grid_cx=round(sum(nn) / nn[0], 3), op_cx=round(sum(nz) / nz[0], 3), digits_per_work=round(-np.log10(max(rho, 1e-16)) / (sum(nz) / nz[0]), 3))


out = {"prob": PROB, "N": N, "tol": TOL, "tol0": TOL0}
for kind in ("RS", "LS", "flow"):
    lv = hierarchy(kind); out[kind] = measure(lv)
    if kind != "RS": out[kind]["per_level"] = [L["info"] for L in lv[:-1]]
    print(PROB, kind, {k: v for k, v in out[kind].items() if k != "per_level"}, flush=True)
json.dump(out, open(f"results/ml_flow_{PROB}_N{N}_tau{TOL:g}" + (f"_tol0{TOL0:g}" if TOL0 else "") + ".json", "w"), indent=1)
