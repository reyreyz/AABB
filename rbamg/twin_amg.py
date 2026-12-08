"""Markovian twins of PyAMG's production solvers (Ruge-Stueben, smoothed aggregation, AIR).

For a base hierarchy {A_l, P_l, R_l, smoother S_l} built exactly as PyAMG builds it, the twin at each level uses
    B = [P0 Q],  P0# , Q#   (P0 = the base's "anchor" interpolation, B^{-1} = [P0#; Q#])
        CF methods (RS, AIR):  P0 = P = [W; I] (CF order),  Q = F-injection,  P0# v = v_C,  Q# v = v_F - W v_C
        SA:                    P0 = T (tentative, orthonormal columns),  Q = local orthonormal complement,
                               P0# = T^T,  Q Q# = I - T T^T  (never formed: aggregate-local projection)
    smoother  T_Q = I - Q Q# M A     i.e.  x <- x + Q Q# (S(x) - x)       (S = the base's own smoother, M its matrix)
    P'        = P0 + Q S_k,   S_k = sum_{l<k} K^l H,  K = Q# T~ Q,  H = Q# T~ P0      (T~ = sparse Jacobi-type
                approximation of T; every partial sum is truncated: drop |w| < tau max|w| per row, keep <= pmax,
                rescale the row to its original row sum)
    R'        = base R  ('base')  or  P'^T  ('Pp')
    A_c'      = R' A P'    -> the next level is split / aggregated again from A_c' by the base's own algorithm.
With exact coarse solve, T~ = T and tau = 0 this is E_N = (I - P'(R'AP')^{-1}R'A) T_Q^k (the twin identity).

Solve phase: one V-cycle = base pre/post positions with S or T_Q; work = every nonzero touched / nnz(A_0) (same rule
as pyamg_exact.ExactCycle; pinv coarse solve charged n_c^2)."""
import numpy as np, scipy.sparse as sp, warnings
from copy import deepcopy
warnings.filterwarnings('ignore')
import pyamg
from pyamg.multilevel import MultilevelSolver
from pyamg.relaxation.utils import relaxation_as_linear_operator
from pyamg.strength import classical_strength_of_connection, symmetric_strength_of_connection
from pyamg.classical import split
from pyamg.classical.interpolate import classical_interpolation, direct_interpolation, one_point_interpolation, local_air
from pyamg.aggregation.aggregate import standard_aggregation
from pyamg.aggregation.tentative import fit_candidates
from pyamg.aggregation.smooth import jacobi_prolongation_smoother
from pyamg.relaxation.smoothing import change_smoothers
from pyamg.util.linalg import approximate_spectral_radius

csr = lambda X: sp.csr_array(X)

BASE = {
    'RS': dict(strength=('classical', {'theta': 0.25}), CF=('RS', {'second_pass': False}), interp='classical',
               pre=('gauss_seidel', {'sweep': 'symmetric'}), post=('gauss_seidel', {'sweep': 'symmetric'}),
               max_coarse=10, max_levels=30),
    'AIR': dict(strength=('classical', {'theta': 0.3, 'norm': 'min'}), CF=('RS', {'second_pass': True}),
                interp='one_point', restrict=('air', {'theta': 0.05, 'degree': 2}), pre=None,
                post=('fc_jacobi', {'omega': 1.0, 'iterations': 1, 'withrho': False, 'f_iterations': 2, 'c_iterations': 1}),
                max_coarse=20, max_levels=20),
    'SA': dict(pre=('block_gauss_seidel', {'sweep': 'symmetric'}), post=('block_gauss_seidel', {'sweep': 'symmetric'}),
               improve=('block_gauss_seidel', {'sweep': 'symmetric', 'iterations': 4}), omega=4.0 / 3.0,
               max_coarse=10, max_levels=10),
}


def truncate_rows(X, tau=0.0, pmax=None, ref_rowsum=None):
    """classical interpolation truncation: per row drop |x| < tau*max|x|, keep the pmax largest, rescale the kept
    entries so the row sum equals ref_rowsum (default: the row sum before truncation)"""
    X = csr(X); X.sum_duplicates()
    if (tau <= 0 and pmax is None) or X.nnz == 0: return X
    rs = np.asarray(X.sum(axis=1)).ravel() if ref_rowsum is None else ref_rowsum
    ip, ix, d = X.indptr, X.indices, X.data
    R, Cc, V = [], [], []
    for i in range(X.shape[0]):
        a, b = ip[i], ip[i + 1]
        if a == b: continue
        dv, cv = d[a:b], ix[a:b]; av = np.abs(dv)
        keep = av >= tau * av.max()
        idx = np.flatnonzero(keep)
        if pmax is not None and len(idx) > pmax: idx = idx[np.argsort(-av[idx])[:pmax]]
        kv = dv[idx]; s = kv.sum()
        if abs(s) > 1e-12 * av.max(): kv = kv * (rs[i] / s)
        else: kv = kv.copy(); kv[np.argmax(np.abs(kv))] += rs[i] - s
        R.append(np.full(len(idx), i)); Cc.append(cv[idx]); V.append(kv)
    if not R: return sp.csr_array(X.shape)
    return sp.csr_array((np.concatenate(V), (np.concatenate(R), np.concatenate(Cc))), shape=X.shape)


class Lev:  # one level of our hierarchy
    pass


def _strength(A, spec):
    fn, kw = spec
    return classical_strength_of_connection(A, **kw) if fn == 'classical' else symmetric_strength_of_connection(A, **kw)


def build(A, base='RS', twin=None):
    """twin = None (exact PyAMG base) or dict(rep=1, droptol=0., tau=0., pmax=None, R='base'|'Pp'|'PG', smoother='TQ'|'base')"""
    np.random.seed(0); cfg = BASE[base]; A = csr(A); A.sum_duplicates(); A.sort_indices()
    levels = []; B = np.ones((A.shape[0], 1))
    while len(levels) < cfg['max_levels'] - 1 and A.shape[0] > cfg['max_coarse']:
        L = Lev(); L.A = A
        if base in ('RS', 'AIR'):
            C = _strength(A, cfg['strength'])
            spl = split.RS(C, **cfg['CF'][1])
            nf = np.sum(spl)
            if nf == len(spl) or nf == 0: break
            P = classical_interpolation(A, C, spl) if cfg['interp'] == 'classical' else one_point_interpolation(A, C, spl)
            P = csr(P)
            R = csr(P.T) if base == 'RS' else csr(local_air(A, spl, **cfg['restrict'][1]))
            L.splitting = spl.astype(bool); L.kind = 'CF'; L.Cp_ = None
            Cp, Fp = np.flatnonzero(spl == 1), np.flatnonzero(spl == 0)
            L.Cp, L.Fp = Cp, Fp
            W = csr(P[Fp]); L.W = W                              # P = [W; I] in CF order (rows of C-points = I)
            assert abs(csr(P[Cp]) - sp.eye_array(len(Cp))).sum() < 1e-12
            if twin is not None:
                Pp = twin_P(A, L, P, cfg, twin)
                L.P = Pp; L.R = R if twin.get('R', 'base') == 'base' else csr(Pp.T)
                if twin.get('R') == 'PG':                    # Petrov-Galerkin twin: the same smoother-twin on A^T
                    AT = csr(A.T); AT.sort_indices(); CT = _strength(AT, cfg['strength'])
                    PT = csr(classical_interpolation(AT, CT, spl) if cfg['interp'] == 'classical' else one_point_interpolation(AT, CT, spl))
                    LT = Lev(); LT.A = AT; LT.kind = 'CF'; LT.Cp, LT.Fp = Cp, Fp; LT.W = csr(PT[Fp]); LT.splitting = L.splitting
                    L.R = csr(twin_P(AT, LT, PT, cfg, twin).T)
            else:
                L.P, L.R = P, R
        else:  # SA
            C = symmetric_strength_of_connection(A)
            Agg, _ = standard_aggregation(C)
            if len(levels) == 0:                         # PyAMG improves the candidates on the finest level only
                B = relaxation_as_linear_operator(cfg['improve'], A, np.zeros((A.shape[0], 1))) @ B
            T, Bc = fit_candidates(Agg, B)
            T = csr(T)
            Psa = csr(jacobi_prolongation_smoother(A, T, C, B, omega=cfg['omega']))
            L.kind = 'SA'; L.Tt = T; L.TtT = csr(T.T)
            if twin is not None:
                Pp = twin_P(A, L, T, cfg, twin)
                L.P = Pp; L.R = csr(Psa.T) if twin.get('R', 'base') == 'base' else csr(Pp.T)
            else:
                L.P, L.R = Psa, csr(Psa.T)
            B = Bc
        levels.append(L)
        A = csr(L.R @ A @ L.P); A.sum_duplicates(); A.sort_indices()
    Lc = Lev(); Lc.A = A; levels.append(Lc)
    # smoothers through PyAMG's own machinery
    pl = []
    for L in levels:
        l = MultilevelSolver.Level(); l.A = L.A
        if hasattr(L, 'P'): l.P, l.R = L.P, L.R
        if hasattr(L, 'splitting'): l.splitting = L.splitting
        pl.append(l)
    ml = MultilevelSolver(pl); change_smoothers(ml, cfg['pre'], cfg['post'])
    return dict(levels=levels, ml=ml, base=base, twin=twin, cfg=cfg)


def twin_P(A, L, P0, cfg, tw):
    """P' = T_Q^rep P0 computed column-block-wise with the base smoother itself (twin_setup_kernels), where one
    T_Q = I - QQ# M A is one smoother call followed by the projection QQ#; in-sweep dropping droptol, final
    truncation (tau, pmax, row sums kept).  rep = 1, droptol = tau = 0 gives the exact twin of one V-cycle's smoothing."""
    from twin_setup_kernels import smoother_apply
    rep, dt, tau, pmax = tw.get('rep', 1), tw.get('droptol', 0.0), tw.get('tau', 0.0), tw.get('pmax', None)
    specs = [s for s in (cfg['pre'], cfg['post']) if s is not None]
    spl = getattr(L, 'splitting', None)
    Y = csr(P0)
    for _ in range(rep):
        for spec in specs:
            D = csr(smoother_apply(spec, A, Y, spl, dt) - Y)
            if L.kind == 'CF':                         # QQ# D : F rows get D_F - W D_C, C rows nothing
                DF = csr(D[L.Fp] - L.W @ D[L.Cp])
                S = sp.csr_array((np.ones(len(L.Fp)), (L.Fp, np.arange(len(L.Fp)))), shape=(A.shape[0], len(L.Fp)))
                Y = csr(Y + S @ DF)
            else:                                      # (I - T T^T) D
                Y = csr(Y + D - L.Tt @ (L.TtT @ D))
    if L.kind == 'CF':
        WF = truncate_rows(Y[L.Fp], tau, pmax)
        S = sp.csr_array((np.ones(len(L.Fp)), (L.Fp, np.arange(len(L.Fp)))), shape=(A.shape[0], len(L.Fp)))
        Sc = sp.csr_array((np.ones(len(L.Cp)), (L.Cp, np.arange(len(L.Cp)))), shape=(A.shape[0], len(L.Cp)))
        Y = csr(S @ WF + Sc)                           # C rows: identity (P# P' = I)
    else:
        Y = truncate_rows(Y, tau, pmax)
    Y.eliminate_zeros(); return Y


# ----------------------------------------------------------------------------------------------- solve phase
class Cycle:
    def __init__(self, H):
        self.H = H; self.ml = H['ml']; self.work = 0.0; self.nnz0 = H['levels'][0].A.nnz
        tw = H['twin']; self.TQ = tw is not None and tw.get('smoother', 'TQ') == 'TQ'
        self.rows = [np.diff(L.A.indptr) for L in H['levels']]

    def smooth_cost(self, spec, l):
        if spec is None: return 0
        kind, opt = spec if isinstance(spec, tuple) else (spec, {})
        L = self.H['levels'][l]; nnz = L.A.nnz; it = opt.get('iterations', 1)
        if kind in ('gauss_seidel', 'block_gauss_seidel'):
            return it * nnz * (2 if opt.get('sweep', 'forward') == 'symmetric' else 1)
        if kind == 'fc_jacobi':
            s = L.splitting; rw = self.rows[l]
            return it * (opt.get('f_iterations', 1) * rw[~s].sum() + opt.get('c_iterations', 1) * rw[s].sum())
        if kind == 'jacobi': return it * nnz
        raise ValueError(kind)

    def _smooth(self, l, x, b, which):
        L = self.H['levels'][l]; ml = self.ml.levels[l]
        spec = self.H['cfg'][which]
        if spec is None: return
        fn = ml.presmoother if which == 'pre' else ml.postsmoother
        if not self.TQ:
            fn(L.A, x, b); self.work += self.smooth_cost(spec, l); return
        x0 = x.copy(); fn(L.A, x, b); self.work += self.smooth_cost(spec, l)
        d = x - x0                                         # d = M r  (the base smoother's correction)
        if L.kind == 'CF':                                 # x <- x0 + Q Q# d  :  F-points get d_F - W d_C
            x[:] = x0; x[L.Fp] += d[L.Fp] - L.W @ d[L.Cp]
            self.work += len(L.Fp) + L.W.nnz
        else:                                              # x <- x0 + (I - T T^T) d
            x[:] = x0 + d - L.Tt @ (L.TtT @ d)
            self.work += L.A.shape[0] + 2 * L.Tt.nnz

    def _cyc(self, l, x, b):
        Ls = self.H['levels']; L = Ls[l]
        self._smooth(l, x, b, 'pre')
        r = b - L.A @ x; self.work += L.A.nnz
        cb = L.R @ r; self.work += L.R.nnz
        if l == len(Ls) - 2:
            cx = np.asarray(self.ml.coarse_solver(Ls[-1].A, cb)); self.work += Ls[-1].A.shape[0] ** 2
        else:
            cx = np.zeros_like(cb); self._cyc(l + 1, cx, cb)
        x += L.P @ cx; self.work += L.P.nnz
        self._smooth(l, x, b, 'post')

    def cycle(self, b, x=None):
        x = np.zeros_like(b) if x is None else x.copy(); self._cyc(0, x, b); return x

    def wu(self): return self.work / self.nnz0


def complexities(H):
    Ls = H['levels']; n0, z0 = Ls[0].A.shape[0], Ls[0].A.nnz
    return sum(L.A.shape[0] for L in Ls) / n0, sum(L.A.nnz for L in Ls) / z0, len(Ls)


def solve(H, b, tol=1e-10, maxit=300):
    """stationary V-cycles from x0 = 0 until ||r||/||b|| < tol; returns dict"""
    C = Cycle(H); A = H['levels'][0].A; nb = np.linalg.norm(b); x = np.zeros_like(b); res = [1.0]; wus = [0.0]
    for _ in range(maxit):
        x = C.cycle(b, x); res.append(np.linalg.norm(b - A @ x) / nb); wus.append(C.wu())
        if res[-1] < tol or not np.isfinite(res[-1]) or res[-1] > 1e10: break
    ok = res[-1] < tol; cyc = len(res) - 1
    fac = (res[-1] / res[min(3, cyc - 1)]) ** (1 / max(cyc - min(3, cyc - 1), 1)) if cyc > 1 else res[-1]
    gc, oc, nl = complexities(H)
    return dict(ok=bool(ok), cyc=cyc, wu=wus[-1] if ok else np.inf, wu_cycle=C.wu() / cyc, fac=float(fac),
                gc=gc, oc=oc, nlev=nl, res=res, wus=wus, x=x)


if __name__ == '__main__':   # check 1: our base hierarchies give PyAMG's iterates
    import sys
    from twin_amg_problems import PROBLEMS
    A1 = PROBLEMS['Poisson 2D'](40); A2 = PROBLEMS['stagnation'](40)
    SOLVER = dict(RS=pyamg.ruge_stuben_solver, SA=pyamg.smoothed_aggregation_solver, AIR=pyamg.air_solver)
    for base, A in (('RS', A1), ('SA', A1), ('AIR', A2), ('RS', A2)):
        b = A @ np.random.default_rng(1).standard_normal(A.shape[0])
        H = build(A, base); C = Cycle(H); x = None
        for _ in range(3): x = C.cycle(b, x)
        ml = SOLVER[base](A); y = ml.solve(b, x0=np.zeros_like(b), tol=1e-300, maxiter=3, accel=None)
        print('%-4s levels ours %d pyamg %d   ||x_ours - x_pyamg||/||x|| = %.1e   WU/cycle %.2f  pyamg cycle_complexity %.2f'
              % (base, len(H['levels']), len(ml.levels), np.linalg.norm(x - y) / np.linalg.norm(y), C.wu() / 3, ml.cycle_complexity()))
