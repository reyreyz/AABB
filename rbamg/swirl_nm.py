"""Swirl (-eps Lap u + b.grad u, b = (2y(1-x^2), -2x(1-y^2)) at (2X-1,2Y-1), unit square, upwind, eps=1e-2), m = 2^l - 1.
Bilinear P, R = P^T, Jacobi omega=0.8 on all points, nu pre/post sweeps, memory k = nu.  Non-Markovian cycle (handoff eqs 7-9):
  G_0 = H = Qb S P, G_j = K G_{j-1} (K = Qb S Q);  P' = P + Q sum_j G_j;  y = sum_i G_{k-1-i} (x_C^(k) - x_C^(i));  h = Q y;
  (R A P') e_c = R (b - A x - A h);  x <- x + P' e_c + h.
Variants:  usual (Markovian), exact, trunc:tol (each G_j truncated, the SAME G~_j used in P', A_c and y: Galerkin stays exact),
filt:tol (exact P' and y, A_c = R A P' filtered |a_ij| < tol |a_ii|, lumped).
usage: python swirl_nm.py out.jsonl mode(tg|ml) m variant [nu]"""
import sys, json, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
import os
csr = sp.csr_matrix; OM = 0.8; MC = int(os.environ.get('SWMC', '3'))   # coarsest grid solved directly when m <= MC
FREL = int(os.environ.get('SWFREL', '99'))   # option 4: levels l >= FREL relax F-points only (x_C fixed => h = 0, P' = swept W)
NUD = int(os.environ.get('SWNUD', '0')); MD = int(os.environ.get('SWMD', '15'))   # option 3: nu = NUD on levels with m <= MD
AHAT = int(os.environ.get('SWAHAT', '0'))   # 1: Algorithm 1 literally on history levels: R -> R Ahat A^-1 = R diag(w/d) (coarse op R Ahat P', residual R (bhat - Ahat y))
MARKC = int(os.environ.get('SWMARKC', '0')); OMF = float(os.environ.get('SWOMF', '1.0')); FPOST = int(os.environ.get('SWFPOST', '0')); FFILT = float(os.environ.get('SWFFILT', '0'))

def swirl(m, eps=1e-2):
    h = 1 / (m + 1); R, C, V = [], [], []
    for j in range(m):
        for i in range(m):
            p = j * m + i; x, y = 2 * (i + 1) * h - 1, 2 * (j + 1) * h - 1; bx, by = 2 * y * (1 - x * x), -2 * x * (1 - y * y)
            R.append(p); C.append(p); V.append(4 * eps / h**2 + (abs(bx) + abs(by)) / h)
            for a, b, c in ((i - 1, j, max(bx, 0)), (i + 1, j, max(-bx, 0)), (i, j - 1, max(by, 0)), (i, j + 1, max(-by, 0))):
                if 0 <= a < m and 0 <= b < m: R.append(p); C.append(b * m + a); V.append(-eps / h**2 - c / h)
    return csr((V, (R, C)), shape=(m * m, m * m))

def bilinear(m):
    mc = (m - 1) // 2; R, C, V = [], [], []
    for I in range(mc):
        for i, w in ((2 * I, .5), (2 * I + 1, 1.), (2 * I + 2, .5)): R.append(i); C.append(I); V.append(w)
    P1 = csr((V, (R, C)), shape=(m, mc)); return csr(sp.kron(P1, P1)), mc

def trunc(G, tol):                                     # drop |g_ij| < tol * max_j |g_ij| (row-wise), no lumping
    if tol <= 0: return csr(G)
    G = sp.coo_matrix(G); mx = np.zeros(G.shape[0]); np.maximum.at(mx, G.row, abs(G.data)); k = abs(G.data) >= tol * mx[G.row]
    return csr((G.data[k], (G.row[k], G.col[k])), shape=G.shape)

def filt(A, tol):                                      # drop |a_ij| < tol |a_ii|, lump onto the diagonal
    A = sp.coo_matrix(A); d = np.zeros(A.shape[0]); d[A.row[A.row == A.col]] = A.data[A.row == A.col]
    k = (A.row == A.col) | (abs(A.data) >= tol * abs(d[A.row])); lump = np.bincount(A.row[~k], A.data[~k], A.shape[0])
    return csr(csr((A.data[k], (A.row[k], A.col[k])), shape=A.shape) + sp.diags(lump))

class Level:
    def __init__(s, A, m, var, nu, lev=0):
        s.A, s.d, s.nu = csr(A), A.diagonal(), nu; P, s.mc = bilinear(m); n, nc = P.shape
        s.fr = lev >= FREL
        if MARKC and lev >= 1: var = 'usual'                 # SWMARKC=1: Markovian (P, full Jacobi, nu pre/post) below the finest level
        g = np.arange(m); odd = (g % 2 == 1); C2 = np.flatnonzero(np.outer(odd, odd).ravel()); s.C = C2   # C-rows of P are unit rows
        s.F = np.setdiff1d(np.arange(n), C2); s.P, s.R = P, csr(P.T); s.var = var; s.G = []
        s.w = np.full(n, OM)                                   # sweep weights per point: 0 on C for F-relaxation
        if s.fr: s.w[:] = OMF; s.w[C2] = 0
        if var == 'usual': s.Pp = P
        else:
            S = csr(sp.eye(n) - sp.diags(s.w / s.d) @ s.A); W = P[s.F]
            Scc, Scf, Sfc, Sff = S[C2][:, C2], S[C2][:, s.F], S[s.F][:, C2], S[s.F][:, s.F]
            K = csr(Sff - W @ Scf); H = csr(Sfc + Sff @ W - W @ Scc - W @ Scf @ W)
            tol = float(var.split(':')[1]) if var.startswith('trunc') else 0.
            G = trunc(H, tol)
            for j in range(nu): s.G.append(G); G = trunc(K @ G, tol) if j < nu - 1 else None
            Q = csr((np.ones(len(s.F)), (s.F, np.arange(len(s.F)))), shape=(n, len(s.F)))
            s.Q = Q; s.Pp = csr(P + Q @ sum(s.G))
            if AHAT and not s.fr: s.R = csr(s.R @ sp.diags(s.w / s.d))
        Ac = csr(s.R @ s.A @ s.Pp)
        s.Ac = filt(Ac, float(var.split(':')[1])) if var.startswith('filt') else Ac
        if s.fr and FFILT > 0: s.Ac = filt(s.Ac, FFILT)      # safe: no history term on F-relaxed levels

    def wu(s):                                         # nnz touched per cycle at this level (coarse solve excluded)
        return (s.nu + (FPOST if s.fr else s.nu) + 2) * s.A.nnz + s.R.nnz + s.Pp.nnz + sum(G.nnz for G in s.G) + (s.A.nnz if s.G else 0)

def build(A, m, var, nu, mode):
    L = []
    while True:
        L.append(Level(A, m, var, NUD if (NUD and m <= MD) else nu, len(L))); A, m = L[-1].Ac, L[-1].mc
        if mode == 'tg' or m <= MC: break
    return L, spl.splu(sp.csc_matrix(A))

def cycle(L, lu, l, x, b):
    if l == len(L): return lu.solve(b)
    g = L[l]; hist = [x]
    for _ in range(g.nu): x = x + g.w * (b - g.A @ x) / g.d; hist.append(x)
    h = 0
    if g.G and not g.fr:
        y = sum(g.G[g.nu - 1 - i] @ (hist[-1] - hist[i])[g.C] for i in range(g.nu)); h = g.Q @ y
    rc = g.R @ (b - g.A @ (x + h))
    x = x + g.Pp @ cycle(L, lu, l + 1, np.zeros(len(rc)), rc) + h
    for _ in range(FPOST if g.fr else g.nu): x = x + g.w * (b - g.A @ x) / g.d
    return x

if __name__ == '__main__':
    out, mode, m, var = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; nu = int(sys.argv[5]) if len(sys.argv) > 5 else 6
    A = swirl(m, float(os.environ.get('SWEPS', '1e-2'))); t0 = time.time(); L, lu = build(A, m, var, nu, mode); st = time.time() - t0
    oc = sum(g.A.nnz for g in L) / A.nnz + L[-1].Ac.nnz / A.nnz
    wu = (sum(g.wu() for g in L) + lu.L.nnz + lu.U.nnz) / A.nnz
    b = np.zeros(A.shape[0]); x = np.random.default_rng(0).random(A.shape[0]); e = [np.linalg.norm(x)]
    for it in range(30):
        x = cycle(L, lu, 0, x, b); e.append(np.linalg.norm(x))
        if e[-1] < 1e-13 * e[0] or not e[-1] < 1e10 * e[0]: break
    fac = (e[-1] / e[min(5, len(e) - 2)]) ** (1 / (len(e) - 1 - min(5, len(e) - 2))) if len(e) > 2 else float('nan')
    o = dict(markc=MARKC, ahat=AHAT, mode=mode, nud=NUD, md=MD, frel=FREL, omf=OMF, fpost=FPOST, ffilt=FFILT, eps=float(os.environ.get('SWEPS', '1e-2')), mc_direct=MC, m=m, var=var, nu=nu, levels=len(L), factor=fac, oc=oc, wu_cycle=wu, wu_digit=(wu / -np.log10(fac) if 0 < fac < 1 else None),
             cycles=len(e) - 1, hist=[v / e[0] for v in e], setup=st, nnzAc_row=L[-1].Ac.nnz / L[-1].Ac.shape[0])
    print(json.dumps(o)); open(out, 'a').write(json.dumps(o) + '\n')
