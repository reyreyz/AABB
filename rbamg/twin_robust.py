"""Robust Markovian twins: the Example-1 structure on general operators, with a family of truncations.

Two-grid being twinned (per level):  C/F splitting (PyAMG classical strength + RS), starting interpolation P0 = [W0; I],
F-relaxation smoother M = [D_F^{-1} 0; 0 0] (F-Jacobi) or [(D_FF - L_FF)^{-1} 0; 0 0] (F-Gauss-Seidel), injection
restriction R = P# = [0 I].  Its twin (Q = F-injection, Q# = [I -W0]) has  T_Q = T_F  and
        P' = [W_k; I],   W_{j+1} = trunc( W_j - M_FF (A_FF W_j + A_FC) ),     A_c = R A P' = A_CC + A_CF W_k .
Robustness (A a nonsingular M-matrix with A 1 >= 0, 0 <= W0 <= W* = -A_FF^{-1} A_FC):
    every truncation below keeps W_j >= 0 and W_j 1 <= W* 1 (dropping: W_j <= W*; lumping: row sums equal to the
    untruncated iterate's), hence A_c has non-positive off-diagonals and A_c 1 >= S 1 >= 0 (S the Schur complement):
    A_c is again an M-matrix with A_c 1 >= 0, on every level, whatever the truncation.
Truncations (applied after every relaxation sweep of W):
    none                       exact relaxation-built W_k
    drop(tau)                  zero |w_ij| < tau max_j |w_ij|                       (row sums decrease)
    lump(tau)                  same, dropped mass added to the row's largest entry (row sums kept)
    pmax(p)                    keep the p largest entries per row, lump the rest
    pattern(d)                 keep only C-points within graph distance d of the F-point (strength graph), lump the rest
    + coarse filter(tc)        drop |a_ij| < tc |a_ii| from A_c, add to the diagonal (row sums kept; Example 1's filt)
Cycle: pre-relaxation string over {F, G, C} (F = F-Jacobi sweep, G = F-Gauss-Seidel sweep, C = C-Jacobi sweep),
injection residual, coarse correction x_C += e, x_F += W e; work = every nonzero touched / nnz(A_0)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, warnings
warnings.filterwarnings('ignore')
from pyamg.strength import classical_strength_of_connection
from pyamg.classical.split import RS
from pyamg.classical.interpolate import one_point_interpolation, direct_interpolation, classical_interpolation
from pyamg.relaxation.relaxation import gauss_seidel_indexed, gauss_seidel
from pyamg.util.utils import filter_matrix_rows
from twin_setup_kernels import _gs_rows

csr = lambda X: sp.csr_array(X)


def csr32(A):
    A = sp.csr_array(A); A.sum_duplicates(); A.eliminate_zeros(); A.sort_indices()
    A.indices = A.indices.astype(np.int32); A.indptr = A.indptr.astype(np.int32)
    return A


# ------------------------------------------------------------------------------------------------ truncations
def _rows(X):
    X = csr(X); X.sum_duplicates(); return X, np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))


def _lump(X, keep, r):
    """keep the masked entries; add each row's dropped sum to its largest kept entry (row sums preserved)"""
    lost = np.zeros(X.shape[0]); np.add.at(lost, r[~keep], X.data[~keep])
    d = np.where(keep, X.data, 0.0); a = np.where(keep, np.abs(X.data), -1.0)
    order = np.lexsort((-a, r)); first = order[np.r_[True, r[order][1:] != r[order][:-1]]]   # largest per row
    ok = keep[first]; d[first[ok]] += lost[r[first[ok]]]
    Y = sp.csr_array((d[keep], (r[keep], X.indices[keep])), shape=X.shape); return Y


def truncate(W, spec, dist=None):
    kind = spec.get('kind', 'none')
    if kind == 'none' or W.nnz == 0: return csr(W)
    X, r = _rows(W); av = np.abs(X.data)
    mx = np.zeros(X.shape[0]); np.maximum.at(mx, r, av)
    if kind in ('drop', 'lump'):
        keep = av >= spec['tau'] * mx[r]
        return csr(sp.csr_array((X.data[keep], (r[keep], X.indices[keep])), shape=X.shape)) if kind == 'drop' else csr(_lump(X, keep, r))
    if kind == 'pmax':
        p = spec['p']; order = np.lexsort((-av, r)); rank = np.empty_like(order)
        start = X.indptr[r[order]]; rank[order] = np.arange(len(order)) - start
        keep = rank < p
        if 'tau' in spec: keep &= av >= spec['tau'] * mx[r]
        return csr(_lump(X, keep, r))
    if kind == 'pattern':                                # dist: F x C boolean pattern (graph distance <= d)
        keep = np.asarray(dist[r, X.indices]).ravel() != 0
        return csr(_lump(X, keep, r))
    raise ValueError(kind)


def distance_pattern(S, F, C, d):
    """F x C pattern of C-points within graph distance d of each F-point in the (symmetrised) strength graph"""
    G = csr((abs(S) + abs(S).T) > 0).astype(float) + sp.eye_array(S.shape[0])
    Z = csr(G[F]); Gd = Z
    for _ in range(d - 1): Gd = csr((Gd @ G) > 0).astype(float)
    return csr(Gd[:, C] > 0)


# ------------------------------------------------------------------------------------------------ hierarchy
class Level:
    def __init__(self, A, C, F):
        self.A = csr32(A); self.C, self.F = C, F
        self.AF = csr32(A[F]); self.AC = csr32(A[C])          # F-rows and C-rows of A (full width)
        self.Acf = csr(A[C][:, F]); self.Acc = csr(A[C][:, C])
        d = A.diagonal(); self.dF = 1 / d[F]; self.dC = 1 / d[C]
        self.Fi = F.astype(np.int32); self.Ci = C.astype(np.int32)


def gmres_roots(Aff, dF, v, k):
    """roots of the degree-k GMRES residual polynomial of X = D_FF^{-1} A_FF from start v (harmonic Ritz values),
    Leja-ordered; complex roots come in conjugate pairs"""
    nf = len(v); V = np.zeros((nf, k + 1)); Hh = np.zeros((k + 1, k)); V[:, 0] = v / np.linalg.norm(v)
    for j in range(k):
        w = dF * (Aff @ V[:, j])
        for i in range(j + 1): Hh[i, j] = V[:, i] @ w; w -= Hh[i, j] * V[:, i]
        Hh[j + 1, j] = np.linalg.norm(w)
        if Hh[j + 1, j] < 1e-14 * abs(Hh[:j + 1, j]).max(): k = j + 1; Hh = Hh[:k + 1, :k]; break
        V[:, j + 1] = w / Hh[j + 1, j]
    Hk = Hh[:k, :k]; ek = np.zeros(k); ek[-1] = 1
    th = np.linalg.eigvals(Hk + Hh[k, k - 1] ** 2 * np.outer(np.linalg.solve(Hk.T, ek), ek))
    th = [t for t in th if t.imag >= -1e-12 * abs(t)]           # one of each conjugate pair
    out = [max(th, key=abs)]; th.remove(out[0])
    while th:
        t = max(th, key=lambda z: np.prod([abs(z - u) for u in out])); out.append(t); th.remove(t)
    return out


def _relax_build(Acur, lv, W, F, C, k, relax, omega, trunc, dist, droptol):
    """k truncated F-relaxation sweeps on the interpolation equation A_FF W = -A_FC (C-rows held at I);
    relax 'P': the degree-k GMRES polynomial of D_FF^{-1} A_FF instead of k stationary sweeps (Krylov twin)"""
    n, nc = Acur.shape[0], len(C); perm = np.concatenate([F, C]); ip_ = np.argsort(perm)
    if relax == 'P' and k > 0:
        Aff = csr(Acur[F][:, F]); Afc = csr(Acur[F][:, C]); DF = sp.diags_array(lv.dF)
        res = lambda W: csr(DF @ csr(Aff @ W + Afc))             # D^{-1}(A_FF W + A_FC) = X (W - W*)
        g = np.random.default_rng(0).standard_normal(nc)
        for t in gmres_roots(Aff, lv.dF, res(W) @ g, k):
            r = res(W)
            if abs(t.imag) <= 1e-12 * abs(t):                     # real root: e <- (I - X/t) e
                W = csr(W - r / t.real)
            else:                                                 # pair: e <- (I - 2Re(t)/|t|^2 X + X^2/|t|^2) e
                a, c = 2 * t.real / abs(t) ** 2, 1 / abs(t) ** 2
                W = csr(W - a * r + c * csr(DF @ csr(Aff @ r)))
            W = truncate(W, trunc, dist)
        return W
    for _ in range(k):
        Yn = csr(csr(sp.vstack([W, sp.eye_array(nc)]))[ip_])
        if relax == 'J':
            W = csr(W - sp.diags_array(omega * lv.dF) @ (lv.AF @ Yn))
        else:
            Yn.sort_indices()
            ip, ix, dd = _gs_rows(Acur.indptr.astype(np.int64), Acur.indices.astype(np.int64), Acur.data.astype(float),
                                  Yn.indptr.astype(np.int64), Yn.indices.astype(np.int64), Yn.data.astype(float),
                                  nc, F.astype(np.int64), droptol, True)
            W = csr(sp.csr_array((dd, ix, ip), shape=(n, nc))[F])
        W = truncate(W, trunc, dist)
    return W


def build(A, theta=0.25, norm='min', W0='direct', k=2, relax='J', omega=1.0, trunc=None, droptol=0.0,
          filt=None, pre='FF', post='', rmode='inj', kz=None, max_coarse=20, max_levels=25, oc_cap=8.0):
    """returns dict(levels, lu, Ac, nnz0); relax = 'J' (F-Jacobi) or 'G' (F-Gauss-Seidel) for building W;
    rmode = 'inj' (R = P#, A_c = A_CC + A_CF W), 'gal' (R = P'^T, A_c = P'^T A P', SPD problems) or
    'pg' (Petrov-Galerkin twin: R' = [Z^T I], Z built from A^T exactly as W is from A; A_c = R' A P')"""
    trunc = trunc or {'kind': 'none'}
    A = csr32(A); levels = []; Acur = A; tot = A.nnz
    while len(levels) < max_levels and Acur.shape[0] > max_coarse:
        if filt is not None and levels:
            Acur = csr32(Acur.copy()); filter_matrix_rows(Acur, filt, diagonal=True, lump=True); Acur = csr32(Acur)
        if levels:
            tot += Acur.nnz
            if tot > oc_cap * A.nnz: raise RuntimeError('operator complexity above cap')
        S = classical_strength_of_connection(Acur, theta=theta, norm=norm)
        spl = RS(S, second_pass=True); C, F = np.flatnonzero(spl == 1), np.flatnonzero(spl == 0)
        if len(C) == 0 or len(F) == 0: break
        lv = Level(Acur, C, F)
        if W0 == 'onepoint': P0 = one_point_interpolation(Acur, S, spl)
        elif W0 == 'classical': P0 = classical_interpolation(Acur, S, spl)
        else: P0 = direct_interpolation(Acur, S, spl)
        W = csr(csr(P0)[F])
        dist = distance_pattern(S, F, C, trunc['d']) if trunc.get('kind') == 'pattern' else None
        W = _relax_build(Acur, lv, W, F, C, k, relax, omega, trunc, dist, droptol)
        if rmode == 'pg':                                 # left twin: same construction on A^T
            AT = csr32(Acur.T); ST = classical_strength_of_connection(AT, theta=theta, norm=norm)
            if W0 == 'onepoint': R0 = one_point_interpolation(AT, ST, spl)
            elif W0 == 'classical': R0 = classical_interpolation(AT, ST, spl)
            else: R0 = direct_interpolation(AT, ST, spl)
            lvT = Level(AT, C, F)
            distT = distance_pattern(ST, F, C, trunc['d']) if trunc.get('kind') == 'pattern' else None
            Z = _relax_build(AT, lvT, csr(csr(R0)[F]), F, C, kz if kz is not None else k, relax, omega, trunc, distT, droptol)
            Z.eliminate_zeros(); lv.ZT = csr32(Z.T)
        W.eliminate_zeros(); lv.W = csr32(W); lv.pre, lv.post = pre, post; lv.rmode = rmode
        levels.append(lv)
        if rmode == 'inj':
            Acur = csr32(lv.Acc + lv.Acf @ lv.W)          # injection restriction: A_c = A_CC + A_CF W
        elif rmode == 'pg':                               # A_c = Z^T (A_FF W + A_FC) + A_CF W + A_CC
            Aff, Afc = csr(Acur[F][:, F]), csr(Acur[F][:, C])
            Acur = csr32(lv.ZT @ csr(Aff @ lv.W + Afc) + lv.Acf @ lv.W + lv.Acc)
        else:                                             # Galerkin: A_c = W^T (A_FF W + A_FC) + A_CF W + A_CC
            lv.WT = csr32(lv.W.T)
            Aff, Afc = csr(Acur[F][:, F]), csr(Acur[F][:, C])
            Acur = csr32(lv.WT @ csr(Aff @ lv.W + Afc) + lv.Acf @ lv.W + lv.Acc)
    lu = spla.splu(sp.csc_array(Acur))
    return dict(levels=levels, lu=lu, lunnz=lu.L.nnz + lu.U.nnz, Ac=Acur, nnz0=A.nnz)


class Solver:
    def __init__(self, H): self.H = H; self.work = 0.0

    def _relax(self, lv, x, b, s):
        if s == 'F':
            r = b[lv.F] - lv.AF @ x; self.work += lv.AF.nnz; x[lv.F] += lv.dF * r
        elif s == 'G':
            gauss_seidel_indexed(lv.A, x, b, lv.Fi); self.work += lv.AF.nnz
        elif s == 'B':                                       # backward F-Gauss-Seidel (adjoint of G)
            gauss_seidel_indexed(lv.A, x, b, lv.Fi, sweep='backward'); self.work += lv.AF.nnz
        elif s == 'C':
            r = b[lv.C] - lv.AC @ x; self.work += lv.AC.nnz; x[lv.C] += lv.dC * r
        elif s == 'H':                                       # Gauss-Seidel over the C-points
            gauss_seidel_indexed(lv.A, x, b, lv.Ci); self.work += lv.AC.nnz
        elif s == 'K':                                       # backward Gauss-Seidel over the C-points (adjoint of H)
            gauss_seidel_indexed(lv.A, x, b, lv.Ci, sweep='backward'); self.work += lv.AC.nnz
        elif s == 'S':                                       # forward Gauss-Seidel, all points
            gauss_seidel(lv.A, x, b); self.work += lv.A.nnz
        elif s == 'T':                                       # backward Gauss-Seidel, all points (adjoint of S)
            gauss_seidel(lv.A, x, b, sweep='backward'); self.work += lv.A.nnz

    def cycle(self, b, x, l=0):
        H = self.H
        if l == len(H['levels']):
            self.work += H['lunnz']; return H['lu'].solve(b)
        lv = H['levels'][l]
        zero = x is None
        if zero: x = np.zeros(len(b))
        for i, s in enumerate(lv.pre):
            if zero and i == 0 and s in 'F':                # x = 0: first F-sweep is a diagonal scaling (G: triangular solve)
                x[lv.F] = lv.dF * b[lv.F]; self.work += len(lv.F)
            else: self._relax(lv, x, b, s)
        if lv.rmode == 'inj':
            rc = b[lv.C] - lv.AC @ x; self.work += lv.AC.nnz   # injection: C-rows of the residual only
        else:
            RT = lv.WT if lv.rmode == 'gal' else lv.ZT
            r = b - lv.A @ x; rc = r[lv.C] + RT @ r[lv.F]; self.work += lv.A.nnz + RT.nnz + len(lv.C)
        e = self.cycle(rc, None, l + 1)
        x[lv.C] += e; x[lv.F] += lv.W @ e; self.work += lv.W.nnz + len(lv.C)
        for s in lv.post: self._relax(lv, x, b, s)
        return x

    def solve(self, b, tol=1e-10, maxit=300):
        A = self.H['levels'][0].A if self.H['levels'] else self.H['Ac']
        nb = np.linalg.norm(b); x = None; res = [1.0]; wus = [0.0]; self.work = 0.0
        for _ in range(maxit):
            x = self.cycle(b, None if x is None else x.copy())
            res.append(np.linalg.norm(b - A @ x) / nb); wus.append(self.work / self.H['nnz0'])
            if res[-1] < tol or not np.isfinite(res[-1]) or res[-1] > 1e8: break
        cyc = len(res) - 1; ok = res[-1] < tol
        return dict(ok=bool(ok), cyc=cyc, wu=wus[-1] if ok else float('inf'), wus=wus, res=res, x=x,
                    fac=float((res[-1] / res[min(2, cyc - 1)]) ** (1 / max(cyc - min(2, cyc - 1), 1))) if cyc > 1 else res[-1])


def complexity(H):
    Ls = H['levels']; z0 = H['nnz0']
    return (sum(l.A.nnz for l in Ls) + H['Ac'].nnz) / z0, len(Ls) + 1


def mmatrix_check(H):
    """on every level: max positive off-diagonal (relative to the diagonal) and min row sum / diagonal"""
    out = []
    for M in [l.A for l in H['levels']] + [H['Ac']]:
        M = csr(M); d = M.diagonal(); X = M - sp.diags_array(d); X.eliminate_zeros()
        rr = np.repeat(np.arange(M.shape[0]), np.diff(X.indptr))
        pos = (X.data / d[rr]).max() if X.nnz else 0.0
        out.append((float(max(pos, 0.0)), float((np.asarray(M.sum(axis=1)).ravel() / d).min()), float(d.min())))
    return out
