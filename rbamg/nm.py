"""Explicit non-Markovian cycle (Algorithm 3.1 of the paper), two-level (exact, dense) and multilevel (sparsified).

Basis on a level with operator A (pyamg's own two-level setup on A):
  X  = pyamg's P (RS, RSd, AIR) or the tentative P (SA, UA, PW, as the flow of our method starts from it)
  Q  = the complement used everywhere else (unit vectors at the F / non-root points, complement_B)
  exact duals of [X Q]:  Pbar v = X_C^{-1} v_C,   Qbar v = D_Q^{-1} (v_F - X_F Pbar v)   (C = rows outside Q)
  R  = pyamg's R;  T = one forward sweep of the paired line-block GS (F first), the relaxation of the matched baseline.
  K = Qbar T Q, H = Qbar T X,  P' = X + Q sum_{l<k} K^l H = sum_{l=0}^{k} (Q Qbar T)^l X       (paper eq. 6.1)
Cycle (k sweeps, history, one coarse correction, no post-smoothing):
  x^(0..k) by k sweeps of T;  d^(l) = Pbar (x^(k) - x^(l));  y <- K y + H d^(l) = Qbar T (Q y + X d^(l)), l < k;  h = Q y
  coarse equation R A P' eps = R r(x^(k) + h)          ('A' form: R absorbs M, paper Sec. 7)
                  R M^{-1} A P' eps = R M^{-1} r(...)  ('Ahat' form: the paper's R Ahat P', eq. 3.15)
  x <- x^(k) + h + P' eps.
Two-level error propagator: E = (I - P' (R A P')^{-1} R A) Q K^k Qbar  (A form; Ahat form with R -> R M^{-1}).
Markovian references on the same level:  Ms (static P', k sweeps, no history), Mp (pyamg's own P, R, k sweeps)."""
import os, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, scipy.linalg as sla, pyamg
assert os.environ.get('RBCYCLE') == 'tpt' and os.environ.get('RBPAIR') == 'ff', 'set the pair environment'
import ml_twin as MT, twogrid as TG
csr = sp.csr_matrix
CF = ('RS', 'RSd', 'AIR')


def pyamg_two_level(A, meth, B):
    if meth in ('SA', 'UA'):
        return pyamg.smoothed_aggregation_solver(A, B=B.reshape(-1, 1), max_levels=2, max_coarse=1, keep=True,
                                                 coarse_solver='splu', **({} if meth == 'SA' else dict(smooth=None)))
    return TG.ml_E(A, meth)


class Level:
    """basis, duals, relaxation and history operators of one level (P' is set by build_P)"""
    def __init__(self, A, meth, B, k, rmode='E', _adj=None):
        A = csr(A); self.A, self.meth, self.k, self.n = A, meth, k, A.shape[0]
        if _adj is None:
            ml = pyamg_two_level(A, meth, B); Q, P0, _, _ = MT.complement_B(A, meth, ml, B)
            self.PE, self.R = csr(ml.levels[0].P), csr(ml.levels[0].R)
            self.X = self.PE if meth in CF else csr(P0)
        else:                                          # adjoint level: A^T, start X = R_E^T (C/F) or the tentative P
            Q, P0, X = _adj; self.PE = self.R = None; self.X = X
        self.rmode, self._P0 = rmode, P0
        Qc = sp.csc_matrix(Q); assert np.all(np.diff(Qc.indptr) == 1)
        self.Q, self.F, self.qs = csr(Q), Qc.indices, Qc.data
        self.C = np.setdiff1d(np.arange(self.n), self.F); assert len(self.C) == self.X.shape[1]
        XC = sp.csc_matrix(self.X[self.C]); self.XCnnz = XC.nnz; self.luXC = spla.splu(XC); self.XF = csr(self.X[self.F])
        self.Bc = np.asarray(TG.phi_of(Q, P0) @ B).ravel() if (meth not in CF and B is not None) else np.ones(self.X.shape[1])
        self.sa = MT.paired_solver(A, Q); self.sw = MT.sweep_cost(A, self.sa)

    # duals and operators (v: vector or column block)
    def Pbar(self, v): return self.luXC.solve(np.ascontiguousarray(v[self.C]))
    def Qbar(self, v):
        w = v[self.F] - self.XF @ self.Pbar(v)
        return w / (self.qs if w.ndim == 1 else self.qs[:, None])
    def Qy(self, y):
        z = np.zeros((self.n,) + y.shape[1:]); z[self.F] = y * (self.qs if y.ndim == 1 else self.qs[:, None]); return z
    def T(self, v): return v - self.sa(self.A @ v, 'f')
    def sweep(self, x, b): return x + self.sa(b - self.A @ x, 'f')

    def Pprime_block(self, cs):
        """exact columns cs of P' = sum_{l=0}^{k} (Q Qbar T)^l X"""
        Z = self.X[:, cs].toarray(); S = Z.copy()
        for _ in range(self.k):
            TZ = self.T(Z); Z = TZ - self.X @ self.Pbar(TZ); S += Z
        return S

    def build_P(self, dense, drop=None, chunk=512):
        nc = self.X.shape[1]
        if dense:
            self.P = np.hstack([self.Pprime_block(slice(c0, min(c0 + chunk, nc))) for c0 in range(0, nc, chunk)]); return
        drop = drop if drop is not None else (0.02 if self.meth in CF else 0.05)
        keep = np.zeros(self.n, bool); keep[self.C] = True; s0 = np.zeros(self.n); s1 = np.zeros(self.n); blocks = []
        for c0 in range(0, nc, chunk):                  # drop small entries per column (C rows kept), then rescale the rows
            cs = slice(c0, min(c0 + chunk, nc)); S = self.Pprime_block(cs); s0 += S @ self.Bc[cs]   # so that P' Bc is kept
            Sa = np.abs(S); S[(Sa < drop * Sa.max(axis=0, keepdims=True)) & ~keep[:, None]] = 0; s1 += S @ self.Bc[cs]
            blocks.append(sp.csc_matrix(S))
        P = sp.hstack(blocks, format='csr'); ok = (~keep) & (np.abs(s1) > 1e-14); f = np.ones(self.n); f[ok] = s0[ok] / s1[ok]
        P = csr(sp.diags(f) @ P); P.eliminate_zeros(); self.P = P
        if self.R is None: return
        # restriction for the multilevel hierarchy:  'E' pyamg's R;  'Pt' P'^T;  'flow' the same construction on A^T
        # started from R_E^T (C/F) or the tentative P (aggregation), = P'^T when A is symmetric and R_E = P_E^T
        if self.rmode == 'Pt' or (self.rmode == 'flow' and MT.is_sym(self.A) and self.meth != 'AIR'): self.R = csr(P.T)
        elif self.rmode == 'flow':
            Xr = csr(self.R.T) if self.meth in CF else csr(self._P0)
            adj = Level(self.A.T, self.meth, None, self.k, _adj=(self.Q, self._P0, Xr)); adj.Bc = self.Bc
            adj.build_P(dense=False, drop=0.01 if self.meth in CF else 0.05, chunk=chunk); self.R = csr(adj.P.T)

    # cycle pieces
    def history(self, x, b):
        """k sweeps from x; returns (x^(k), h)"""
        pb = []
        for _ in range(self.k): pb.append(self.Pbar(x)); x = self.sweep(x, b)
        pk = self.Pbar(x); y = np.zeros(len(self.F))
        for d0 in pb: y = self.Qbar(self.T(self.Qy(y) + self.X @ (pk - d0)))
        return x, self.Qy(y)

    def work(self, form='A', kind='NM'):
        """multiply-adds of one visit (pre-sweeps, history, residual, transfers), coarse part excluded"""
        A = self.A; base = self.k * self.sw + A.nnz + self.R.nnz + (self.P.nnz if sp.issparse(self.P) else np.count_nonzero(self.P))
        if form == 'Ahat': base += self.sw
        if kind == 'Mp': return self.k * self.sw + A.nnz + self.R.nnz + self.PE.nnz
        if kind == 'Ms': return base
        qbar = self.XF.nnz + self.XCnnz + len(self.F)
        return base + (self.k + 1) * self.XCnnz + self.k * (self.X.nnz + self.sw + qbar) + self.n


def restrict(lv, r, form):
    return lv.R @ (r if form == 'A' else lv.sa(r, 'f'))


class TwoLevel:
    """exact two-level: dense P', dense coarse LU (form 'A' or 'Ahat'); kinds NM, Ms, Mp"""
    def __init__(self, A, meth, k, form='A'):
        self.lv = lv = Level(A, meth, np.ones(A.shape[0]), k); lv.build_P(dense=True); self.form = form
        AP = lv.A @ lv.P
        self.lu = sla.lu_factor(lv.R @ (AP if form == 'A' else lv.sa(AP, 'f')))
        APE = (lv.A @ lv.PE).toarray(); self.luE = sla.lu_factor(lv.R @ (APE if form == 'A' else lv.sa(APE, 'f')))

    def cycle(self, kind):
        lv, f = self.lv, self.form
        def NM(x, b):
            xk, h = lv.history(x, b); xk = xk + h
            return xk + lv.P @ sla.lu_solve(self.lu, restrict(lv, b - lv.A @ xk, f))
        def Ms(x, b):
            for _ in range(lv.k): x = lv.sweep(x, b)
            return x + lv.P @ sla.lu_solve(self.lu, restrict(lv, b - lv.A @ x, f))
        def Mp(x, b):
            for _ in range(lv.k): x = lv.sweep(x, b)
            return x + lv.PE @ sla.lu_solve(self.luE, restrict(lv, b - lv.A @ x, f))
        return dict(NM=NM, Ms=Ms, Mp=Mp)[kind]

    def W(self, kind):
        lv = self.lv
        return lv.work(self.form, kind) / lv.A.nnz     # fine level only (two-level: the exact coarse solve is not counted)


class MultiLevel:
    """non-Markovian V-cycle: Algorithm 3.1 on every level, sparsified P', A_c = R A P' (filtered), sparse LU at the bottom.
    kind 'NM' (history) or 'Ms' (same hierarchy, static P', no history)"""
    def __init__(self, A, meth, k=2, afilt=0.0, max_coarse=50, max_levels=12, lv0=None, rmode='E', post=()):
        A = csr(A); self.L = []; self.post = tuple(post); B = np.ones(A.shape[0])
        while A.shape[0] > max_coarse and len(self.L) < max_levels - 1:
            if lv0 is not None and not self.L: lv = lv0
            else: lv = Level(A, meth, B, k, rmode); lv.build_P(dense=False)
            Ac = csr(lv.R @ A @ lv.P); Ac.data[np.abs(Ac.data) < 1e-14 * np.abs(Ac.data).max()] = 0; Ac.eliminate_zeros()
            if afilt > 0: Ac = MT.filter_lump(Ac, afilt, MT.FMODE_AUTO)
            self.L.append(lv)
            if Ac.shape[0] >= 0.97 * A.shape[0]: A = Ac; break
            A = Ac; B = lv.Bc
        self.Acoarse = A; self.lu = spla.splu(sp.csc_matrix(A))

    def cycle_fn(self, kind):
        def cyc(x, b, l=0):
            if l == len(self.L): return self.lu.solve(b)
            lv = self.L[l]
            if kind == 'NM': x, h = lv.history(x, b); x = x + h
            else:
                for _ in range(lv.k): x = lv.sweep(x, b)
            rc = lv.R @ (b - lv.A @ x); x = x + lv.P @ cyc(np.zeros(lv.P.shape[1]), rc, l + 1)
            for d in self.post: x = x + lv.sa(b - lv.A @ x, d)
            return x
        return lambda x, b: cyc(x, b)

    def stats(self, kind):
        n0 = self.L[0].A.nnz; As = [lv.A for lv in self.L] + [self.Acoarse]
        W = sum(lv.work('A', kind) + len(self.post) * lv.sw for lv in self.L) + self.Acoarse.nnz
        return dict(levels=len(As), oc=sum(a.nnz for a in As) / n0, W=W / n0,
                    nnzP=float(np.mean([lv.P.nnz / lv.P.shape[1] for lv in self.L])))


def nm_auto(A, meth, k=2, tols=(.005, .001), rho_acc=0.3, nit=15, rmode='E', post=()):
    """automatic coarse filter, as twin_auto: first tolerance with estimated factor <= rho_acc, else least estimated work"""
    A = csr(A); lv0 = Level(A, meth, np.ones(A.shape[0]), k, rmode); lv0.build_P(dense=False); cand = []
    for tol in tuple(tols) + (0.0,):
        try:
            H = MultiLevel(A, meth, k, afilt=tol, lv0=lv0, rmode=rmode, post=post); r = MT.rho_estimate(H.cycle_fn('NM'), A.shape[0], nit)
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            if tol == 0.0: raise
            continue
        W = H.stats('NM')['W']; wk = W * np.log(1e-8) / np.log(r) if r < 1 else np.inf; cand.append((wk, tol, r, H))
        if r <= rho_acc: break
    wk, tol, r, H = cand[-1] if cand[-1][2] <= rho_acc else min(cand, key=lambda c: c[0])
    return H, dict(tol=tol, rho_est=r)


def spectral_radius(cyc, n, tol=1e-8):
    """|lambda_max| of the error map e -> cyc(e, 0) (ARPACK), with power iteration as fallback"""
    z = np.zeros(n); op = spla.LinearOperator((n, n), matvec=lambda v: cyc(np.asarray(v, float).ravel(), z), dtype=float)
    try:
        ev = spla.eigs(op, k=3, which='LM', tol=tol, maxiter=3000, ncv=40, return_eigenvectors=False,
                       v0=np.random.default_rng(5).standard_normal(n))
        return float(np.max(np.abs(ev))), 'eigs'
    except Exception:
        return TG.rho_power(lambda e: cyc(e, z), n, it=200), 'power'
