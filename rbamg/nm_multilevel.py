"""Explicit non-Markovian multilevel V-cycle: paper Algorithm 3.1 (corrected) on every level, coarse solve replaced by one
recursive cycle.  Setup per level as in the two-grid study (nm_twogrid.py): the baseline method's own coarsening on that level's
matrix, base P = pyamg's P (C/F) or tentative P0 (aggregation), R-hat = pyamg's R, T = forward line-block GS (exact pairing).
Sparse ingredients, as for the twin:  P' = P + Q (W + K W + ...) with W = Qb T P, built by applying T to the columns (chunked line
solves) and dropping entries below DROP x (column max) after each application;  A_sigma = Rh A P' filtered at tol 0.005 ('path').
The cycle itself is exact Algorithm 3.1: k sweeps, the stored iterates, the history recursion y <- K y + W d^(l) applied
matrix-free (one T per step), h = Q y, coarse rhs Rh (r - A h), return x^(k) + P' s + h.  No post-smoothing.
usage: RBPAIR=ff python nm_multilevel.py out.jsonl m [k] [drop]"""
import os, sys, json, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
assert os.environ.get('RBPAIR') == 'ff'
import ml_twin as MT, ml_twin_run as RR, twogrid as TG, pyamg
from rbamg_section_data_tags import TAG
csr = sp.csr_matrix
out, m = sys.argv[1], int(sys.argv[2]); k = int(sys.argv[3]) if len(sys.argv) > 3 else 2; DROP = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
EXP = os.environ.get('RBNMEXACTP', '') == '1'          # apply P' to the coarse correction exactly, matrix-free (P' s = P s + Q sum_j K^j W s);
#                                                      the dropped P' is then used only in A_sigma = Rh A P'
POST = os.environ.get('RBNMPOST', '') == '1'          # optional: the twin's post-sweeps T_f, T_b after the algorithm's return

def drop_cols(X, tol):                                    # keep |x_ij| >= tol * max_i |x_ij|
    X = sp.csc_matrix(X); X.eliminate_zeros(); mx = np.zeros(X.shape[1]); a = np.abs(X.data)
    col = np.repeat(np.arange(X.shape[1]), np.diff(X.indptr)); np.maximum.at(mx, col, a)
    keep = a >= tol * mx[col]; return csr((X.data[keep], (X.indices[keep], col[keep])), shape=X.shape)

def apply_T(A, Msol, X, tol, chunk=96):                   # T X = X - M (A X), column chunks, dropped
    X = sp.csc_matrix(X); AX = sp.csc_matrix(A @ X); blocks = []
    for c0 in range(0, X.shape[1], chunk):
        Z = X[:, c0:c0 + chunk].toarray() - Msol(AX[:, c0:c0 + chunk].toarray()); blocks.append(drop_cols(Z, tol))
    return csr(sp.hstack(blocks))

def level(A, meth, B):
    n = A.shape[0]
    ml = TG.ml_E(A, meth) if meth not in ('SA', 'UA') else pyamg.smoothed_aggregation_solver(A, B=B.reshape(-1, 1), max_levels=2,
          max_coarse=1, keep=True, coarse_solver='splu', **({} if meth == 'SA' else dict(smooth=None)))
    Q, P0, _, _ = MT.complement_B(A, meth, ml, B); Q = csr(Q)
    cf = meth in ('RS', 'RSd', 'AIR'); P = csr(ml.levels[0].P) if cf else csr(P0); Rh = csr(ml.levels[0].R)
    if cf:
        C = np.flatnonzero(ml.levels[0].splitting); Pb = csr((np.ones(len(C)), (np.arange(len(C)), C)), shape=(len(C), n))
    else: Pb = csr(TG.phi_of(Q, P0))
    Qp = csr(sp.diags(1 / np.asarray(Q.multiply(Q).sum(0)).ravel()) @ Q.T)              # left inverse of Q
    Qb = csr(Qp - Qp @ P @ Pb)                                                            # [Pb; Qb] = [P Q]^{-1}
    sa = MT.paired_solver(A, Q); Msol = lambda R_: sa(R_, 'f')
    W = csr(Qb @ apply_T(A, Msol, P, DROP)); Pp = P + Q @ W; Y = W
    for j in range(1, k):                                                                 # P' = P + Q sum_{j<k} K^j W
        Y = drop_cols(Qb @ apply_T(A, Msol, Q @ Y, DROP), DROP); Pp = Pp + Q @ Y
    Pp = csr(Pp); Ac = MT.filter_lump(csr(Rh @ A @ Pp), 0.005, 'path')
    Bc = np.asarray(Pb @ B).ravel()
    return dict(A=A, Q=Q, P=P, Pb=Pb, Qb=Qb, Pp=Pp, Rh=Rh, Msol=Msol, sa=sa), Ac, Bc

class NM:
    def __init__(self, A, meth):
        self.L = []; B = np.ones(A.shape[0]); t = time.time()
        while A.shape[0] > 50 and len(self.L) < 12:
            lv, Ac, B = level(csr(A), meth, B); self.L.append(lv)
            if Ac.shape[0] >= 0.97 * A.shape[0]: A = Ac; break
            A = Ac
        self.Ac = A; self.lu = spla.splu(sp.csc_matrix(A)); self.setup = time.time() - t
    def cycle(self, x, b, l=0):
        if l == len(self.L): return self.lu.solve(b)
        lv = self.L[l]; A, M = lv['A'], lv['Msol']; xs = [x]
        for _ in range(k): xs.append(xs[-1] + M(b - A @ xs[-1]))                          # k sweeps, iterates stored
        y = np.zeros(lv['Q'].shape[1])
        for i in range(k):                                                                # y <- K y + W d^(i) = Qb T (Q y + P d^(i))
            z = lv['Q'] @ y + lv['P'] @ (lv['Pb'] @ (xs[k] - xs[i])); y = lv['Qb'] @ (z - M(A @ z))
        h = lv['Q'] @ y; r = b - A @ xs[k]
        s = self.cycle(np.zeros(lv['Pp'].shape[1]), lv['Rh'] @ (r - A @ h), l + 1)
        if EXP:                                                                           # Horner: y <- K y + W s, k times
            y = np.zeros(lv['Q'].shape[1]); Ps = lv['P'] @ s
            for i in range(k): z = lv['Q'] @ y + Ps; y = lv['Qb'] @ (z - M(A @ z)) if i < k - 1 else lv['Qb'] @ (z - M(A @ z))
            x = xs[k] + Ps + lv['Q'] @ y + h
        else: x = xs[k] + lv['Pp'] @ s + h
        if POST:
            for d in ('f', 'b'): x = x + lv['sa'](b - A @ x, d)
        return x
    def stats(self):
        n0 = self.L[0]['A'].nnz; W = 0.0; oc = (sum(lv['A'].nnz for lv in self.L) + self.Ac.nnz) / n0
        for lv in self.L:
            A = lv['A']; nn = A.nnz; sw = nn + MT.sweep_cost(A, lv['sa'])                 # one sweep: residual + block solve
            hist = sw + lv['Q'].nnz + lv['P'].nnz + lv['Pb'].nnz + lv['Qb'].nnz           # one history step
            W += k * sw + k * hist + 2 * nn + lv['Rh'].nnz + lv['Pp'].nnz + 2 * A.shape[0] + (2 * sw if POST else 0) + (k * hist if EXP else 0)
        return dict(levels=len(self.L) + 1, oc=oc, W=W / n0, nnzPp=sum(lv['Pp'].nnz for lv in self.L) / sum(lv['Pp'].shape[1] for lv in self.L))

done = {(o['tag'], o['m']) for o in map(json.loads, open(out))} if os.path.exists(out) else set()
for key, tag in TAG.items():
    if (tag, m) in done: continue
    fam, prob, meth = key; g, kw = RR.G[fam][prob]; A = csr(g(m, **kw)); n = A.shape[0]
    S = NM(A, meth); st = S.stats(); rng = np.random.default_rng(11); xs = rng.standard_normal(n); b = A @ xs; x = np.zeros(n)
    r0 = np.linalg.norm(b); hist = []
    for it in range(1, 201):
        x = S.cycle(x, b); rr = np.linalg.norm(b - A @ x) / r0; hist.append(rr)
        if rr < 1e-8 or not np.isfinite(rr) or rr > 1e8: break
    conv = bool(hist[-1] < 1e-8); rho = float((hist[-1] / hist[max(0, len(hist) - 6)]) ** (1 / min(5, len(hist) - 1))) if len(hist) > 1 else 0.0
    o = dict(exactP=EXP, post=POST, tag=tag, fam=fam, prob=prob, method=meth, m=m, n=n, k=k, drop=DROP, its=it, conv=conv, rho=rho, setup=S.setup, **st)
    open(out, 'a').write(json.dumps(o) + '\n')
    print('m %d %-9s its %3d conv %d rho %.3f  WU/cycle %.1f  WU %.0f  oc %.2f  levels %d  nnz(P\')/col %.1f  setup %.1fs' % (m, tag, it, conv, rho,
          st['W'], st['W'] * it, st['oc'], st['levels'], st['nnzPp'], S.setup), flush=True)
