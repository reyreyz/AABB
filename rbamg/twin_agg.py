"""Twins beyond F-relaxation: aggregation complement (non-pointwise splitting) with complement relaxation.

On every level (PyAMG's smoothed-aggregation pipeline for the splitting itself):
    strength (symmetric), standard aggregation, near-kernel B -> tentative P0 = fit_candidates (P0^T P0 = I, block diagonal)
    B = [P0 Q],  Q = local orthonormal complement of P0 in each aggregate,  P0# = P0^T,  Q# = Q^T,
    QQ# = I - P0 P0^T                                    (aggregate-local projector, Q never formed)
Complement relaxation (the twin smoother):  T_Q = I - QQ# M A,   M = omega D^{-1} / rho(D^{-1} A)   (relax 'J')
Twin interpolation (truncated):
    P_{j+1} = Trunc( P_j - (I - P0 P0^T) M A P_j ),   P' = P_k          (P0^T P_j = I is kept by every step)
Compare smoothed aggregation:  P_SA = (I - M A) P0   -- the same update WITHOUT the projection.  Iterating it collapses
every column onto the lowest mode of MA; the projected iteration instead converges (when the complement relaxation
K = I - Q^T M A Q contracts) to the ideal interpolation of this splitting:
    Q^T M A P_inf = 0  <=>  M A P_inf in range(P0)  <=>  P_inf = (MA)^{-1} P0 (P0^T (MA)^{-1} P0)^{-1}.
Restriction: 'gal' R = P'^T (SPD) or 'pg' R' = P_k(A^T)^T, the same construction on A^T (Petrov-Galerkin twin).
Coarse operator A_c = R A P'.  Cycle: V(1,1), symmetric Gauss-Seidel pre and post (as PyAMG's SA).
Work = every nonzero touched / nnz(A_0); coarsest level: sparse LU, charged nnz(L)+nnz(U)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, warnings
warnings.filterwarnings('ignore')
from pyamg.strength import symmetric_strength_of_connection
from pyamg.aggregation.aggregate import standard_aggregation
from pyamg.aggregation.tentative import fit_candidates
from pyamg.relaxation.relaxation import gauss_seidel
from pyamg.util.linalg import approximate_spectral_radius


def csr(X): return sp.csr_array(X)


def truncate_agg(P, Bc, B, spec):
    """row truncation of P keeping P Bc = B (first candidate): drop |p| < tau*rowmax, keep <= pmax, dropped mass
    (weighted by Bc) lumped onto the row's largest kept entry"""
    if spec is None or spec.get('kind', 'none') == 'none': return csr(P)
    tau, pmax = spec.get('tau', 0.0), spec.get('pmax', None)
    P = csr(P); P.sort_indices(); ip, ix, dd = P.indptr, P.indices, P.data.copy()
    b = Bc[:, 0]; rows, cols, vals = [], [], []
    for i in range(P.shape[0]):
        s, e = ip[i], ip[i + 1]
        if e == s: continue
        c, v = ix[s:e], dd[s:e]; a = np.abs(v); keep = a >= tau * a.max()
        if pmax is not None and keep.sum() > pmax:
            o = np.argsort(-a); keep = np.zeros(len(v), bool); keep[o[:pmax]] = True
        lost = (v[~keep] * b[c[~keep]]).sum()
        kc, kv = c[keep], v[keep].copy(); j = np.argmax(np.abs(kv)); kv[j] += lost / b[kc[j]]
        rows.append(np.full(len(kc), i)); cols.append(kc); vals.append(kv)
    return csr(sp.csr_array((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=P.shape))


def twin_interp(A, P0, Bc, B, k, omega, trunc, rho=None):
    """P_k = Trunc((I - (I - P0 P0^T) M A) P_{k-1}),  M = omega D^-1 / rho(D^-1 A)"""
    Dinv = 1.0 / A.diagonal()
    if rho is None: rho = approximate_spectral_radius(csr(sp.diags_array(Dinv) @ A))
    w = omega / rho; P0T = csr(P0.T); P = csr(P0)
    for _ in range(k):
        X = csr(sp.diags_array(w * Dinv) @ (A @ P))            # M A P_j
        P = csr(P - X + P0 @ csr(P0T @ X))                     # P_j - (I - P0 P0^T) M A P_j
        P = truncate_agg(P, Bc, B, trunc); P.eliminate_zeros()
    return P


def sa_interp(A, P0, omega, rho=None):
    Dinv = 1.0 / A.diagonal()
    if rho is None: rho = approximate_spectral_radius(csr(sp.diags_array(Dinv) @ A))
    return csr(P0 - sp.diags_array(omega / rho * Dinv) @ (A @ P0))


class Level: pass


def build(A, B=None, k=1, omega=4.0 / 3.0, trunc=None, rmode='gal', interp='twin', improve=4, max_coarse=20,
          max_levels=20, oc_cap=8.0, theta=0.0):
    """interp = 'twin' (projected, k steps), 'sa' (one unprojected Jacobi smoothing step = PyAMG SA), 'ua' (P0)"""
    A = csr(A); n = A.shape[0]
    B = np.ones((n, 1)) if B is None else np.asarray(B, float)
    if improve:                                               # PyAMG: 4 symmetric GS sweeps on B, finest level only
        for _ in range(improve):
            for j in range(B.shape[1]): gauss_seidel(A, B[:, j], np.zeros(n), sweep='symmetric')
    levels, Acur, tot = [], A, A.nnz
    while len(levels) < max_levels and Acur.shape[0] > max_coarse:
        S = symmetric_strength_of_connection(Acur, theta)
        Agg, _ = standard_aggregation(S)
        if Agg.shape[1] in (0, Acur.shape[0]): break
        P0, Bc = fit_candidates(Agg, B); P0 = csr(P0)
        lv = Level(); lv.A = Acur; lv.rmode = rmode
        if interp == 'ua': P = P0
        elif interp == 'sa': P = sa_interp(Acur, P0, omega)
        else: P = twin_interp(Acur, P0, Bc, B, k, omega, trunc)
        lv.P = P
        if rmode == 'pg' and interp != 'ua':
            AT = csr(Acur.T)
            R = sa_interp(AT, P0, omega) if interp == 'sa' else twin_interp(AT, P0, Bc, B, k, omega, trunc)
            lv.R = csr(R.T)
        else: lv.R = csr(P.T)
        levels.append(lv)
        Acur = csr(lv.R @ (Acur @ P)); Acur.sort_indices(); B = Bc
        tot += Acur.nnz
        if tot > oc_cap * A.nnz: raise RuntimeError('operator complexity above cap')
    lu = spla.splu(sp.csc_array(Acur))
    return dict(levels=levels, Ac=Acur, lu=lu, lunnz=lu.L.nnz + lu.U.nnz, nnz0=A.nnz)


def complexity(H):
    return (sum(l.A.nnz for l in H['levels']) + H['Ac'].nnz) / H['nnz0'], len(H['levels']) + 1


class Solver:
    def __init__(self, H): self.H = H; self.work = 0.0

    def cycle(self, b, x, l=0):
        H = self.H
        if l == len(H['levels']): self.work += H['lunnz']; return H['lu'].solve(b)
        lv = H['levels'][l]; A = lv.A
        if x is None: x = np.zeros(len(b))
        gauss_seidel(A, x, b, sweep='symmetric'); self.work += 2 * A.nnz
        r = b - A @ x; self.work += A.nnz + lv.R.nnz
        e = self.cycle(lv.R @ r, None, l + 1)
        x += lv.P @ e; self.work += lv.P.nnz
        gauss_seidel(A, x, b, sweep='symmetric'); self.work += 2 * A.nnz
        return x

    def solve(self, b, tol=1e-10, maxit=300):
        x = np.zeros(len(b)); nb = np.linalg.norm(b); res = [1.0]; wus = [0.0]
        for it in range(maxit):
            x = self.cycle(b, x); rr = np.linalg.norm(b - self.H['levels'][0].A @ x) / nb
            res.append(rr); wus.append(self.work / self.H['nnz0'])
            if rr < tol or not np.isfinite(rr) or rr > 1e8: break
        ok = res[-1] < tol; cyc = len(res) - 1
        fac = (res[-1] / res[max(0, cyc - 5)]) ** (1.0 / min(5, cyc)) if cyc > 0 else 1.0
        return dict(ok=bool(ok), cyc=cyc, wu=wus[-1] if ok else float('inf'), wus=wus, res=res, fac=fac)
