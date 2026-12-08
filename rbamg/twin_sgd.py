"""O(n) stochastic-gradient optimization of ||E||_p for the twins over a sparsity pattern.

Objects (one level, C/F split, unknown values w of W on a fixed pattern S, optional feedback Z on a pattern):
    P = [W; I] (P y: F-rows W y, C-rows y),   Q y = [y; 0] + P (Z y),   Q# v = v_F - W v_C   (Q# P = 0, Q# Q0 = I)
    M = omega D^{-1} on ALL points,   T_Q = I - Q Q# M A,   P' = T_Q^k P,   R = P^T,   A_c = R A P'
    E z = x - P' A_c^{-1} R A x,  x = T_Q^k z          (= (I - Pi') Q K^k Q# z, the non-Markovian scheme: twin identity)
Every factor is applied matrix-free: sparse matvecs with A and segment sums over the pattern -> O(nnz) per application.
Coarse solve: GMRES, preconditioned by a PyAMG V-cycle on A_c(w0) (O(n_c) per iteration); differentiated implicitly through
lax.custom_linear_solve, the transposed solve preconditioned by a V-cycle on A_c(w0)^T.
Stochastic objectives (Rademacher probes z, fresh each step):
    'S2'  : ||E||_{S_2}^2 / n = E_z ||E z||^2 / n                    (Hutchinson, Frobenius)
    'S4'  : ||E||_{S_4}^4 / n = E_z ||E^T E z||^2 / n                (E^T by a vector-Jacobian product)
    'pow' : E_z ||E^m z||^2 / n,  m = 2                              (spectral-radius surrogate)
Optimizer: Adam on w (and z-values), started from W0 restricted to S.  Cost per step: (#probes) x O(n)."""
import numpy as np, scipy.sparse as sp, time, warnings
warnings.filterwarnings('ignore')
import jax, jax.numpy as jnp
from jax.experimental import sparse as jsp
jax.config.update('jax_enable_x64', True)
import pyamg


class TwinE:
    def __init__(self, A, F, C, pat, W0, k=2, omega=2.0 / 3.0, Zpat=None, prec='auto', gmres_tol=1e-9, restart=20, maxiter=6, Vpat=None, V0=None, left_twin=False):
        A = sp.csr_array(A); self.n, self.nf, self.nc, self.k = A.shape[0], len(F), len(C), k
        self.A = jsp.BCOO.from_scipy_sparse(A); self.AT = jsp.BCOO.from_scipy_sparse(sp.csr_array(A.T))
        self.F, self.C = jnp.array(F), jnp.array(C)
        self.Dinv = jnp.array(omega / A.diagonal())
        pat = sp.csr_array(pat); r, c = pat.nonzero(); self.wr, self.wc = jnp.array(r), jnp.array(c)
        self.w0 = np.asarray(sp.csr_array(W0)[r, c]).ravel()
        if Zpat is not None:
            zr, zc = sp.csr_array(Zpat).nonzero(); self.zr, self.zc = jnp.array(zr), jnp.array(zc)   # Z: C x F
        else: self.zr = None
        self.left_twin = left_twin                            # R' = (T~_Q^k P_V)^T, T~_Q = I - Q~0 Q~# M A^T (Theorem 3 left twin)
        if Vpat is not None:                                   # Petrov-Galerkin: R = [V; I]^T, V on its own pattern (F x C)
            vr, vc = sp.csr_array(Vpat).nonzero(); self.vr, self.vc = jnp.array(vr), jnp.array(vc)
            self.v0 = np.asarray(sp.csr_array(V0)[vr, vc]).ravel()
        else: self.vr = None
        self.tol, self.restart, self.maxiter = gmres_tol, restart, maxiter
        self.th0 = np.concatenate([self.w0] + ([np.zeros(len(self.zr))] if Zpat is not None else []) + ([self.v0] if Vpat is not None else []))
        self.set_prec(self.th0, prec)

    # ------------------------------------------------------------------ pattern operators (segment sums: O(|S|))
    def split(self, th):
        nw = len(self.wr); nz = len(self.zr) if self.zr is not None else 0
        return th[:nw], (th[nw:nw + nz] if self.zr is not None else None)
    def vpart(self, th):
        if self.vr is None: return None
        return th[len(th) - len(self.vr):]
    def Wv(self, w, y): return jax.ops.segment_sum(w * y[self.wc], self.wr, num_segments=self.nf)
    def WTv(self, w, x): return jax.ops.segment_sum(w * x[self.wr], self.wc, num_segments=self.nc)
    def Zv(self, z, x): return jax.ops.segment_sum(z * x[self.zc], self.zr, num_segments=self.nc)
    def P(self, w, y): return jnp.zeros(self.n).at[self.F].add(self.Wv(w, y), unique_indices=True).at[self.C].add(y, unique_indices=True)
    def Vv(self, th, y):                                       # V y (F x C pattern; V = W when R is not a parameter)
        v = self.vpart(th)
        if v is None: w, _ = self.split(th); return self.Wv(w, y)
        return jax.ops.segment_sum(v * y[self.vc], self.vr, num_segments=self.nf)
    def VTv(self, th, x):
        v = self.vpart(th)
        if v is None: w, _ = self.split(th); return self.WTv(w, x)
        return jax.ops.segment_sum(v * x[self.vr], self.vc, num_segments=self.nc)
    def TQtT(self, th, r):
        """(T~_Q)^T r = r - A M Q~#^T (r_F),  Q~#^T y = [y on F; -V^T y on C]"""
        y = r[self.F]; u = jnp.zeros(self.n).at[self.F].add(y, unique_indices=True).at[self.C].add(-self.VTv(th, y), unique_indices=True)
        return r - self.A @ (self.Dinv * u)
    def R(self, th, r):
        if self.left_twin == 'thm3':                           # Theorem 3: R' = R0 (A T_Q A^{-1})^k = R0 (I - A Q Q# M)^k, so R'A = R0 A T_Q^k
            w, _ = self.split(th)
            for _ in range(self.k): r = r - self.A @ self.Q(th, self.Qsh(w, self.Dinv * r))
        elif self.left_twin:                                   # mirror on A^T: R' r = P_V^T (T~_Q^T)^k r  (unstable for non-normal A)
            for _ in range(self.k): r = self.TQtT(th, r)
        return r[self.C] + self.VTv(th, r[self.F])
    def Q(self, th, y):
        w, z = self.split(th); v = jnp.zeros(self.n).at[self.F].add(y, unique_indices=True)
        return v if z is None else v + self.P(w, self.Zv(z, y))
    def Qsh(self, w, v): return v[self.F] - self.Wv(w, v[self.C])
    def TQ(self, th, v):
        w, _ = self.split(th); return v - self.Q(th, self.Qsh(w, self.Dinv * (self.A @ v)))
    def TQk(self, th, v):
        for _ in range(self.k): v = self.TQ(th, v)
        return v
    def Ac(self, th, v):
        w, _ = self.split(th); return self.R(th, self.A @ self.TQk(th, self.P(w, v)))

    # ------------------------------------------------------------------ coarse solve (implicitly differentiated)
    def set_prec(self, th, prec):
        """V-cycle preconditioners on the assembled A_c(th) and its transpose (scipy / PyAMG, outside the gradient)"""
        th = np.asarray(th); w, z = self.split(th)
        Ac = sp.csr_array(self.assemble_Ac(w, z, self.vpart(th)))
        sym = abs(Ac - Ac.T).max() < 1e-10 * abs(Ac).max()
        kind = ('RS' if sym else 'AIR') if prec == 'auto' else prec
        mk = (lambda B: pyamg.ruge_stuben_solver(sp.csr_matrix(B), max_coarse=50)) if kind == 'RS' else \
             (lambda B: pyamg.air_solver(sp.csr_matrix(B), max_coarse=50))
        mlA, mlT = mk(Ac), mk(Ac.T)
        self.MA = mlA.aspreconditioner(cycle='V'); self.MT = mlT.aspreconditioner(cycle='V'); self.prec_kind = kind
        rng = np.random.default_rng(0); B = rng.standard_normal((Ac.shape[0], 3))   # does one V-cycle contract?
        q = max(np.linalg.norm(B[:, j] - Ac @ (self.MA @ B[:, j])) / np.linalg.norm(B[:, j]) for j in range(3))
        qT = max(np.linalg.norm(B[:, j] - Ac.T @ (self.MT @ B[:, j])) / np.linalg.norm(B[:, j]) for j in range(3))
        if not (q < 0.9 and qT < 0.9):                         # unstable AMG on this A_c: exact sparse LU (n_c^{1.5} in 2D, not O(n))
            import scipy.sparse.linalg as spla
            lu = spla.splu(sp.csc_matrix(Ac)); self.MA = spla.LinearOperator(Ac.shape, matvec=lu.solve)
            self.MT = spla.LinearOperator(Ac.shape, matvec=lambda b: lu.solve(b, trans='T')); self.prec_kind = 'LU'
        self.Ac_sp = Ac

    def assemble_Ac(self, w, z, v=None):
        """A_c = R A T_Q^k P with scipy sparse products (setup only)"""
        Asp = self._Asp()
        F, C = np.asarray(self.F), np.asarray(self.C); n, nf, nc = self.n, self.nf, self.nc
        W = sp.csr_array((w, (np.asarray(self.wr), np.asarray(self.wc))), shape=(nf, nc))
        SF = sp.csr_array((np.ones(nf), (F, np.arange(nf))), shape=(n, nf)); SC = sp.csr_array((np.ones(nc), (C, np.arange(nc))), shape=(n, nc))
        P = SF @ W + SC; Qsh = SF.T - W @ SC.T
        Q = SF if z is None else SF + P @ sp.csr_array((z, (np.asarray(self.zr), np.asarray(self.zc))), shape=(nc, nf))
        D = sp.diags_array(np.asarray(self.Dinv))
        Pp = P
        for _ in range(self.k): Pp = Pp - Q @ (Qsh @ (D @ (Asp @ Pp)))
        Vm = W if v is None else sp.csr_array((v, (np.asarray(self.vr), np.asarray(self.vc))), shape=(nf, nc))
        Rt = SF @ Vm + SC
        if self.left_twin == 'thm3':                           # R'^T = (I - M Q#^T Q^T A^T)^k R0^T
            for _ in range(self.k): Rt = Rt - D @ (Qsh.T @ (Q.T @ (Asp.T @ Rt)))
        elif self.left_twin:                                   # R'^T = T~_Q^k P_V,  T~_Q = I - Q~0 Q~# M A^T
            QshV = SF.T - Vm @ SC.T
            for _ in range(self.k): Rt = Rt - SF @ (QshV @ (D @ (Asp.T @ Rt)))
        return Rt.T @ (Asp @ Pp)

    def _Asp(self):
        if not hasattr(self, '_A_sp'):
            d = self.A; self._A_sp = sp.csr_array((np.asarray(d.data), (np.asarray(d.indices[:, 0]), np.asarray(d.indices[:, 1]))), shape=d.shape)
        return self._A_sp

    def _cb(self, M):
        sd = jax.ShapeDtypeStruct((self.nc,), jnp.float64)
        return lambda v: jax.pure_callback(lambda u: np.asarray(M @ np.asarray(u), dtype=np.float64), sd, v, vmap_method='sequential')

    def coarse_solve(self, th, b):
        mv = lambda v: self.Ac(th, v)
        MA, MT = self._cb(self.MA), self._cb(self.MT)
        kw = dict(tol=self.tol, restart=self.restart, maxiter=self.maxiter, solve_method='incremental')
        solve = lambda f, rhs: jax.scipy.sparse.linalg.gmres(f, rhs, M=MA, **kw)[0]
        tsolve = lambda f, rhs: jax.scipy.sparse.linalg.gmres(f, rhs, M=MT, **kw)[0]
        return jax.lax.custom_linear_solve(mv, b, solve=solve, transpose_solve=tsolve)

    # ------------------------------------------------------------------ twin error and objectives
    def E(self, th, z, with_res=False):
        w, _ = self.split(th); x = self.TQk(th, z)
        b = self.R(th, self.A @ x); e = self.coarse_solve(th, b)
        y = x - self.TQk(th, self.P(w, e))
        if not with_res: return y
        res = jnp.linalg.norm(self.Ac(jax.lax.stop_gradient(th), jax.lax.stop_gradient(e)) - jax.lax.stop_gradient(b)) / jnp.linalg.norm(jax.lax.stop_gradient(b))
        return y, res                                    # true relative coarse residual (certifies the solve)

    def loss_res(self, th, Z, kind='S2', m=2):
        """loss and the worst true coarse residual over the probes (first application of E per probe)"""
        out, worst = 0.0, 0.0
        for j in range(Z.shape[1]):
            z = Z[:, j]; y, res = self.E(th, z, with_res=True); worst = jnp.maximum(worst, res)
            if kind == 'pow':
                for _ in range(m - 1): y = self.E(th, y)
            elif kind == 'S4':
                _, vjp = jax.vjp(lambda u: self.E(th, u), z); y = vjp(y)[0]
            out = out + jnp.sum(y ** 2)
        return out / (Z.shape[1] * self.n), worst

    def loss(self, th, Z, kind='S2', m=2):
        out = 0.0
        for j in range(Z.shape[1]):
            z = Z[:, j]
            if kind == 'S2': y = self.E(th, z)
            elif kind == 'pow':
                y = z
                for _ in range(m): y = self.E(th, y)
            else:                                              # S4: ||E^T E z||^2,  E^T via vjp
                Ez, vjp = jax.vjp(lambda u: self.E(th, u), z); y = vjp(Ez)[0]
            out = out + jnp.sum(y ** 2)
        return out / (Z.shape[1] * self.n)

    def row_scale(self, th0, frac=0.1):
        w = np.abs(th0[:len(self.wr)]); r = np.asarray(self.wr); mx = np.zeros(self.nf); np.maximum.at(mx, r, w)
        out = [np.maximum(w, frac * mx[r])]
        if self.zr is not None: out.append(np.full(len(self.zr), frac * w[w > 0].mean()))
        if self.vr is not None:
            v = np.abs(th0[len(th0) - len(self.vr):]); rv = np.asarray(self.vr); mv = np.zeros(self.nf); np.maximum.at(mv, rv, v)
            out.append(np.maximum(v, frac * mv[rv]))
        return np.concatenate(out)

    def rho(self, th, its=60, nv=3, seed=1):
        """rho(E) ~ (||E^its v|| / ||E^{its/2} v||)^{2/its}, max over nv random starts (robust to complex pairs)"""
        Ef = jax.jit(lambda v: self.E(th, v, with_res=True)); rng = np.random.default_rng(seed); best = 0.0
        for _ in range(nv):
            v = rng.standard_normal(self.n); v /= np.linalg.norm(v); L = 0.0; Lh = 0.0
            for j in range(1, its + 1):
                u, res = Ef(jnp.array(v)); u = np.asarray(u)
                if not float(res) < 1e-6: return float('inf')          # uncertified coarse solve: no estimate
                nu = max(np.linalg.norm(u), 1e-300); L += np.log(nu); v = u / nu
                if j == its // 2: Lh = L
            best = max(best, float(np.exp((L - Lh) / (its - its // 2))))
        return best


def adam(T, th0, kind='S2', steps=200, probes=4, lr=0.01, m=2, seed=0, log_every=25, refresh=0, verbose=True, lr_end=0.1, avg=0.2, scaling='global', res_tol=1e-6):
    """Adam, step lr*scale*cosine(it) decaying to lr*lr_end; scale = mean |w0| (W is O(1) interpolation weights);
    Step rejection: the loss also returns the true coarse residual ||A_c e - b||/||b||; a step whose next evaluation is
    uncertified (residual > res_tol or non-finite loss) is undone, the preconditioner rebuilt and lr halved.
    returns the Polyak average of the iterates over the last avg*steps steps (variance reduction).
    scaling='row': per-parameter step scale s_i = max(|th0_i|, 0.1 * max_{j in row(i)} |th0_j|) (rows of W, V: F-points; of Z:
    C-points, Z scaled by 0.1 mean|w0|) -- keeps weak-connection weights (e.g. 1e-6 across a coefficient jump) from being
    moved by O(mean|w|) steps"""
    th = jnp.array(th0); mom = jnp.zeros_like(th); vel = jnp.zeros_like(th); b1, b2, eps = 0.9, 0.999, 1e-12
    vg = jax.jit(jax.value_and_grad(lambda t, Z: T.loss_res(t, Z, kind, m), has_aux=True))
    key = jax.random.PRNGKey(seed); scale = float(np.mean(np.abs(np.asarray(th0)[np.abs(np.asarray(th0)) > 0]))) if np.any(th0) else 1.0
    if scaling == 'row': scale = jnp.array(T.row_scale(np.asarray(th0)))
    hist = []; t0 = time.time(); tha = jnp.zeros_like(th); na = 0; a0 = int((1 - avg) * steps)
    th_prev = th; lr_fac = 1.0; nrej = 0
    for it in range(1, steps + 1):
        key, sub = jax.random.split(key)
        Z = jax.random.rademacher(sub, (T.n, probes), dtype=jnp.float64)
        (f, res), g = vg(th, Z)
        if not (float(res) < res_tol and np.isfinite(float(f))):  # uncertified coarse solve: undo the last step, rebuild, halve lr
            nrej += 1; th = th_prev; lr_fac *= 0.5; T.set_prec(np.asarray(th), 'auto')
            (f, res), g = vg(th, Z)
        else: lr_fac = min(1.0, lr_fac * 1.05)                   # accepted step: recover the step size
        th_prev = th
        mom = b1 * mom + (1 - b1) * g; vel = b2 * vel + (1 - b2) * g ** 2
        lrt = lr * lr_fac * (lr_end + (1 - lr_end) * 0.5 * (1 + np.cos(np.pi * (it - 1) / steps)))
        th = th - lrt * scale * (mom / (1 - b1 ** it)) / (jnp.sqrt(vel / (1 - b2 ** it)) + eps)
        hist.append(float(f))
        if it > a0: tha = tha + th; na += 1
        if refresh and it % refresh == 0: T.set_prec(np.asarray(th), 'auto')
        if verbose and (it % log_every == 0 or it == 1):
            print('    step %4d  loss %.4e  (%.2fs/step)' % (it, float(np.mean(hist[-log_every:])), (time.time() - t0) / it), flush=True)
    adam.nrej = nrej
    return np.asarray(tha / na if na else th), hist, (time.time() - t0) / steps


def adam_block(T, th0, m=4, steps=400, r=4, fresh=2, lr=0.03, seed=0, refresh=50, lr_end=0.1, avg=0.2, res_tol=1e-6, verbose=False):
    """Saddle flow  min_theta max_{V in Gr(r,n)} sum_j ||E^m v_j||^2  (Grassmann note, sections 5 and 11), O(n r) per step.
    Probe block Z = [V | fresh unit Rademacher columns]; one reverse sweep of psi(theta, Z) = sum_j ||E^m z_j||^2 gives
        d psi / d theta                 -> Adam descent step on theta (W, Z-feedback, V-restriction values on their patterns)
        d psi / d Z = 2 (E^m)^T E^m Z   -> ascent: V <- orth(top-r columns), one subspace-iteration step on (E^m)^T E^m.
    A localized slow mode, invisible to Hutchinson probes (weight ~1/n), is tracked by V with weight ~1.
    Certified coarse solves with step rejection as in adam()."""
    th = jnp.array(th0); mom = jnp.zeros_like(th); vel = jnp.zeros_like(th); b1, b2, eps = 0.9, 0.999, 1e-12
    def psi(t, Z):
        val, res = T.loss_res(t, Z, 'pow', m)          # = sum_j ||E^m z_j||^2 / (ncol n), worst coarse residual
        return val * T.n, res                          # unit columns: psi = mean_j ||E^m z_j||^2
    vg = jax.jit(jax.value_and_grad(psi, argnums=(0, 1), has_aux=True))
    key = jax.random.PRNGKey(seed); scale = float(np.mean(np.abs(np.asarray(th0)[np.abs(np.asarray(th0)) > 0])))
    V = np.linalg.qr(np.random.default_rng(seed).standard_normal((T.n, r)))[0]
    hist = []; t0 = time.time(); tha = jnp.zeros_like(th); na = 0; a0 = int((1 - avg) * steps)
    th_prev = th; lr_fac = 1.0; nrej = 0
    for it in range(1, steps + 1):
        key, sub = jax.random.split(key)
        Zf = np.asarray(jax.random.rademacher(sub, (T.n, fresh), dtype=jnp.float64)) / np.sqrt(T.n)
        Z = jnp.array(np.hstack([V, Zf]))
        (f, res), (g, gZ) = vg(th, Z)
        if not (float(res) < res_tol and np.isfinite(float(f))):
            nrej += 1; th = th_prev; lr_fac *= 0.5; T.set_prec(np.asarray(th), 'auto')
            (f, res), (g, gZ) = vg(th, Z)
        else: lr_fac = min(1.0, lr_fac * 1.05)
        th_prev = th
        gZ = np.asarray(gZ); order = np.argsort(-np.linalg.norm(gZ, axis=0))[:r]   # ascent in span V (power step)
        V = np.linalg.qr(gZ[:, order])[0]
        mom = b1 * mom + (1 - b1) * g; vel = b2 * vel + (1 - b2) * g ** 2
        lrt = lr * lr_fac * (lr_end + (1 - lr_end) * 0.5 * (1 + np.cos(np.pi * (it - 1) / steps)))
        th = th - lrt * scale * (mom / (1 - b1 ** it)) / (jnp.sqrt(vel / (1 - b2 ** it)) + eps)
        hist.append(float(f))
        if it > a0: tha = tha + th; na += 1
        if refresh and it % refresh == 0: T.set_prec(np.asarray(th), 'auto')
        if verbose and (it % 50 == 0 or it == 1): print('    step %4d  psi %.4e  (%.2fs/step)' % (it, float(f), (time.time() - t0) / it), flush=True)
    adam_block.nrej = nrej
    return np.asarray(tha / na if na else th), hist, (time.time() - t0) / steps
