"""Matrix-free, adjoint-based optimisation of ||E^k|| for multilevel AMG cycles.

Notation (level l = 0 finest, L-1 coarsest):
    A_{l+1} = R_l A_l P_l                     Galerkin coarse operator
    T_l^pre = I - M_l^pre A_l,  T_l^post = I - M_l^post A_l
    B_l                                        one cycle (V/W/F) as an operator, x = B_l b
    E = I - B_0 A_0                            error propagator,  X := E^k
Parameters theta = nonzero values of {P_l, R_l, M_l^pre, M_l^post} on fixed patterns.

Nothing n x n is ever formed: E, E^T act on blocks V in R^{n x r} at O(k r nnz) cost,
and reverse-mode AD gives d/dtheta of any scalar of E^k V at <= ~3x that cost,
independent of the number of parameters.
"""
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


# ----------------------------------------------------------------------------
# sparse patterns (static, numpy) + values (traced, jax)
# ----------------------------------------------------------------------------
class Pat:
    """Fixed sparsity pattern: entries (rows[e], cols[e]) of an m x n matrix."""

    def __init__(self, rows, cols, shape):
        o = np.lexsort((cols, rows))                     # row-major order
        self.rows = np.asarray(rows)[o].astype(np.int32)
        self.cols = np.asarray(cols)[o].astype(np.int32)
        self.shape = tuple(shape)
        self.order = o                                   # to permute values given in input order

    @property
    def nnz(self):
        return len(self.rows)

    def T(self):
        return Pat(self.cols, self.rows, self.shape[::-1])


def spmm(pat, v, X):
    """Y = S X  with S = sparse(pat, v):  Y_i = sum_e [rows_e=i] v_e X_{cols_e}."""
    return jax.ops.segment_sum(v[:, None] * X[pat.cols], pat.rows,
                               num_segments=pat.shape[0], indices_are_sorted=True)


def spmmT(pat, v, X):
    """Y = S^T X."""
    return jax.ops.segment_sum(v[:, None] * X[pat.rows], pat.cols, num_segments=pat.shape[1])


def to_dense(pat, v):
    return jnp.zeros(pat.shape, v.dtype).at[pat.rows, pat.cols].add(v)


def galerkin_structure(Rp, Ap, Pp):
    """Enumerate all triples R[I,i] A[i,j] P[j,J] -> (I,J) of A_c = R A P.
    Returns pattern of A_c and index arrays so that
        Ac_vals = segsum(R_v[iR] * A_v[iA] * P_v[iP], iC)."""
    nc, n = Rp.shape
    # CSC of R (entries grouped by fine column i), CSR of P (grouped by fine row j)
    oR = np.argsort(Rp.cols, kind="stable"); cR = np.bincount(Rp.cols, minlength=n)
    ptrR = np.concatenate([[0], np.cumsum(cR)])
    oP = np.argsort(Pp.rows, kind="stable"); cP = np.bincount(Pp.rows, minlength=n)
    ptrP = np.concatenate([[0], np.cumsum(cP)])
    i, j = Ap.rows, Ap.cols
    cnt = cR[i] * cP[j]                                   # triples per A entry
    kk = np.repeat(np.arange(Ap.nnz), cnt)
    off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    a, b = off // cP[j[kk]], off % cP[j[kk]]
    iR = oR[ptrR[i[kk]] + a]
    iP = oP[ptrP[j[kk]] + b]
    key = Rp.rows[iR].astype(np.int64) * nc + Pp.cols[iP]
    uniq, iC = np.unique(key, return_inverse=True)
    Acp = Pat(uniq // nc, uniq % nc, (nc, nc))           # uniq already row-major sorted
    return Acp, iR, kk, iP, iC


# ----------------------------------------------------------------------------
# model problem: 2D (anisotropic) Poisson, geometric coarsening, bilinear P
# ----------------------------------------------------------------------------
def poisson2d(N, eps=1.0, bc="dirichlet", shift=0.0):
    """5-point  -eps u_xx - u_yy (+ shift u),  x along the first grid index.
    bc='dirichlet': N x N interior points;  bc='periodic': N x N torus (shift > 0 removes the
    constant null space)."""
    idx = np.arange(N * N).reshape(N, N)
    r, c, v = [idx.ravel()], [idx.ravel()], [np.full(N * N, 2 + 2 * eps + shift)]
    for (di, dj, w) in [(1, 0, -eps), (-1, 0, -eps), (0, 1, -1.0), (0, -1, -1.0)]:
        I, J = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
        if bc == "periodic":
            m = np.ones_like(I, bool)
            r.append(idx[I, J].ravel()); c.append(idx[(I + di) % N, (J + dj) % N].ravel())
            v.append(np.full(m.sum(), w)); continue
        m = (I + di >= 0) & (I + di < N) & (J + dj >= 0) & (J + dj < N)
        r.append(idx[I[m], J[m]]); c.append(idx[I[m] + di, J[m] + dj]); v.append(np.full(m.sum(), w))
    r, c, v = map(np.concatenate, (r, c, v))
    p = Pat(r, c, (N * N, N * N))
    return p, v[p.order]


def bilinear(N, bc="dirichlet"):
    """P: (N x N fine) <- (Nc x Nc coarse).
    dirichlet: N = 2 Nc + 1, coarse (I,J) at fine (2I+1, 2J+1);
    periodic : N = 2 Nc,     coarse (I,J) at fine (2I, 2J), indices mod N."""
    per = bc == "periodic"
    Nc, o = (N // 2, 0) if per else ((N - 1) // 2, 1)
    w = {-1: 0.5, 0: 1.0, 1: 0.5}
    r, c, v = [], [], []
    for I in range(Nc):
        for J in range(Nc):
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    fi, fj = 2 * I + o + di, 2 * J + o + dj
                    if per:
                        fi, fj = fi % N, fj % N
                    r.append(fi * N + fj); c.append(I * Nc + J)
                    v.append(w[di] * w[dj])
    p = Pat(r, c, (N * N, Nc * Nc))
    return p, np.asarray(v)[p.order]


class Hierarchy:
    """Static structure + initial parameters of an L-level method."""

    def __init__(self, N, L, eps=1.0, tie_R=False, smoother="rbgs", bc="dirichlet", shift=0.0,
                 normalize_P=False):
        if bc == "periodic":
            assert N % 2 ** (L - 1) == 0, "periodic: N divisible by 2^(L-1)"
        else:
            assert (N + 1) % 2 ** (L - 1) == 0, "dirichlet: N = 2^m - 1 with enough levels"
        self.L, self.tie_R, self.bc, self.N, self.normP = L, tie_R, bc, N, normalize_P
        self.Ap0, self.Av0 = poisson2d(N, eps, bc, shift)
        self.Apat, self.Ppat, self.Rpat, self.gal = [self.Ap0], [], [], []
        theta = {"P": [], "R": [], "Mpre": [], "Mpost": []}
        Ap, Av, Nl = self.Ap0, self.Av0, N
        for l in range(L - 1):
            Pp, Pv = bilinear(Nl, bc)
            Rp = Pp.T()                                   # R pattern = P^T pattern
            Rv = Pv[Rp.order]
            Acp, iR, iA, iP, iC = galerkin_structure(Rp, Ap, Pp)
            Mpre, Mpost = init_smoother(Ap, Av, Nl, smoother if l == 0 else "jacobi")
            theta["P"].append(jnp.asarray(Pv)); theta["Mpre"].append(jnp.asarray(Mpre))
            theta["Mpost"].append(jnp.asarray(Mpost))
            if not tie_R:
                theta["R"].append(jnp.asarray(Rv))
            self.Ppat.append(Pp); self.Rpat.append(Rp)
            self.gal.append((iR, iA, iP, iC, Acp.nnz))
            Av = np.bincount(iC, Rv[iR] * Av[iA] * Pv[iP], minlength=Acp.nnz)
            Ap, Nl = Acp, (Nl // 2 if bc == "periodic" else (Nl - 1) // 2)
            self.Apat.append(Ap)
        self.theta0 = theta
        self.n = N * N
        # R = P^T when tied: value of R entry e = value of P entry Rp.order[e]
        self.Rperm = [Rp.order for Rp in self.Rpat]

    # -- parameters -> operators ------------------------------------------------
    def Pvals(self, th, l):
        """Effective P_l values; normalize_P: P <- P / rowsum(P), so P 1_c = 1 (constants exact)."""
        Pv = th["P"][l]
        if not self.normP:
            return Pv
        pat = self.Ppat[l]
        rs = jax.ops.segment_sum(Pv, pat.rows, num_segments=pat.shape[0], indices_are_sorted=True)
        return Pv / rs[pat.rows]

    def operators(self, th):
        """A_l values by Galerkin recursion, plus R_l, P_l values (tied / normalised as set)."""
        A = [jnp.asarray(self.Av0)]
        R, P = [], []
        for l in range(self.L - 1):
            Pv = self.Pvals(th, l)
            Rv = Pv[self.Rperm[l]] if self.tie_R else th["R"][l]
            iR, iA, iP, iC, m = self.gal[l]
            # A_{l+1} = R_l A_l P_l  (entrywise triple sums on the fixed pattern)
            A.append(jax.ops.segment_sum(Rv[iR] * A[l][iA] * Pv[iP], iC, num_segments=m))
            R.append(Rv); P.append(Pv)
        Ainv = jnp.linalg.inv(to_dense(self.Apat[-1], A[-1]))   # coarsest: direct solve
        return A, R, P, Ainv


def init_smoother(Ap, Av, N, kind, omega=0.8):
    """M on the pattern of A.  'rbgs': exact red-black Gauss-Seidel (fits pattern of a 5-pt A);
    'jacobi': omega D^{-1}."""
    r, c = Ap.rows, Ap.cols
    d = np.zeros(Ap.shape[0]); d[r[r == c]] = Av[r == c]
    if kind == "jacobi":
        M = np.where(r == c, omega / d[r], 0.0)
        return M, M.copy()
    red = ((np.arange(Ap.shape[0]) // N + np.arange(Ap.shape[0]) % N) % 2 == 0)
    # pre (red then black):  M = [[Dr^-1, 0], [-Db^-1 A_br Dr^-1, Db^-1]]
    Mpre = np.where(r == c, 1 / d[r], np.where(~red[r] & red[c], -Av / (d[r] * d[c]), 0.0))
    # post (black then red): M = [[Dr^-1, -Dr^-1 A_rb Db^-1], [0, Db^-1]]
    Mpost = np.where(r == c, 1 / d[r], np.where(red[r] & ~red[c], -Av / (d[r] * d[c]), 0.0))
    return Mpre, Mpost


# ----------------------------------------------------------------------------
# the cycle  x = B_l b   (solver form, so no A^{-1} is ever needed)
# ----------------------------------------------------------------------------
def make_E(H, kind="V", nu=(1, 1), k=1, remat=True):
    """Returns X(theta, V) = E^k V and XT(theta, U) = (E^k)^T U."""
    L = H.L

    def mg(ops, th, l, b, x, kd):
        A, R, P, Ainv = ops
        if l == L - 1:
            return Ainv @ b                                       # exact coarsest solve
        Ap = H.Apat[l]
        Amul = lambda Y: spmm(Ap, A[l], Y)
        for s in range(nu[0]):                                    # x <- x + M_pre (b - A x)
            x = spmm(Ap, th["Mpre"][l], b) if (x is None) else x + spmm(Ap, th["Mpre"][l], b - Amul(x))
        if x is None:
            x = jnp.zeros_like(b)
        rc = spmm(H.Rpat[l], R[l], b - Amul(x))                  # r_c = R (b - A x)
        if kd == "V":
            xc = mg(ops, th, l + 1, rc, None, "V")
        elif kd == "W":
            xc = mg(ops, th, l + 1, rc, None, "W")
            xc = mg(ops, th, l + 1, rc, xc, "W")
        else:  # F: an F-cycle followed by a V-cycle on the coarse level
            xc = mg(ops, th, l + 1, rc, None, "F")
            xc = mg(ops, th, l + 1, rc, xc, "V")
        x = x + spmm(H.Ppat[l], P[l], xc)                         # x <- x + P x_c
        for s in range(nu[1]):                                    # x <- x + M_post (b - A x)
            x = x + spmm(Ap, th["Mpost"][l], b - Amul(x))
        return x

    def E1(ops, th, V):
        # E V = V - B_0 A_0 V   (error after one cycle, zero initial guess, b = A e)
        return V - mg(ops, th, 0, spmm(H.Ap0, ops[0][0], V), None, kind)

    E1c = jax.checkpoint(E1) if remat else E1

    def X(th, V):
        ops = H.operators(th)
        return jax.lax.fori_loop(0, k, lambda i, Y: E1c(ops, th, Y), V)   # E^k V

    def XT(th, U):
        _, vjp = jax.vjp(lambda V: X(th, V), jnp.zeros_like(U))
        return vjp(U)[0]                                          # (E^k)^T U  (adjoint cycle)

    return X, XT
