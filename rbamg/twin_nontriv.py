"""Non-trivial Markovian twins: Example 1's mechanism without injections.

Objects on one level (C/F split, P = [W; I] in F/C block form):
    B = [P Q],  Q = Q0 + P Z,   B^{-1} = [P#; Q#],  Q# = [I, -W],  P# = [-Z, I + Z W]
    smoother matrix M (F-Jacobi, Jacobi on all points, or F/C-Jacobi), complementary smoother
        T_Q = I - G A,   G = Q Q# M
    right twin  P' = T_Q^{dP} P                (relaxation-built interpolation)
    left twin   R' = R0 (I - A G)^{dR},  R0 = [V I]   (relaxation-built restriction, Theorem 3 form)
    A_c = R' A P'
    two-grid error  E = (I - P' A_c^{-1} R' A) T_Q^nu.
Example 1 is the special case Z = 0, V = 0, dR = 0, M = F-Jacobi (all of Q, R0, P# injections).

Cycle (V-cycle, nu pre-sweeps of T_Q, no post-smoothing, exactly as Algorithm A):
    x <- x + G (b - A x)      nu times     (only the rows U = rowsupp(G) change; only r on V = colsupp(G) is needed)
    e <- cycle(R' (b - A x));  x <- x + P' e
Work = every nonzero touched / nnz(A_0); the first sweep from a zero guess reads r = b (free); coarsest: nnz(L+U).
"""
import sys, json, time, itertools, warnings
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
warnings.filterwarnings('ignore')
from pyamg.strength import classical_strength_of_connection
from pyamg.classical.split import RS
from pyamg.classical.interpolate import one_point_interpolation, direct_interpolation, local_air
import sparse_problems as spp
from ml_cycles import filter_diag
import twin_setup_kernels as K

csr = lambda X: sp.csr_matrix(X)
K.LUMP = True


def colsupp(X):
    return np.unique(csr(X).indices)


def rowsupp(X):
    X = csr(X); return np.flatnonzero(np.diff(X.indptr))


def drop_abs(X, tol):
    X = csr(X); X.data[np.abs(X.data) < tol] = 0; X.eliminate_zeros(); return X


def ls_complement(Kc, Bc, q, om, reg=0.0):
    """Z (nC x nF): column j minimizes ||k_j - B z_j||_2 over z_j supported on the q coarse columns of B with the
    largest overlap |B|^T |k_j|  (local least squares, O(nnz) overall)"""
    nf, nc = Kc.shape[0], Bc.shape[1]
    Ov = sp.csc_matrix(abs(Bc).T @ abs(Kc))                                       # overlap weights (nC x nF)
    Br = sp.csr_matrix(Bc)
    rows, cols, vals = [], [], []
    for j in range(nf):
        a, b = Ov.indptr[j], Ov.indptr[j + 1]
        if a == b: continue
        cand, w = Ov.indices[a:b], Ov.data[a:b]
        cand = cand[np.argsort(-w)[:q]]
        kj_i, kj_v = Kc.indices[Kc.indptr[j]:Kc.indptr[j + 1]], Kc.data[Kc.indptr[j]:Kc.indptr[j + 1]]
        Bs = Bc[:, cand]; Bs.sum_duplicates()
        ridx = np.union1d(kj_i, np.unique(Bs.indices))
        Bd = Bs[ridx].toarray(); kd = np.zeros(len(ridx)); kd[np.searchsorted(ridx, kj_i)] = kj_v
        if reg > 0:                                                               # ridge: min ||k - Bz||^2 + reg*||B||^2 ||z||^2
            lam = reg * (Bd * Bd).sum(axis=0).max()
            z = np.linalg.solve(Bd.T @ Bd + lam * np.eye(Bd.shape[1]), Bd.T @ kd)
        else: z = np.linalg.lstsq(Bd, kd, rcond=None)[0]
        rows.append(cand); cols.append(np.full(len(cand), j)); vals.append(om * z)
    if not rows: return sp.csr_matrix((nc, nf))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nc, nf))


class Level:
    pass


def build(A0, cfg, coarsest=150, log=None):
    """cfg keys: theta, tau, W0 ('onept'|'direct'), dP, nu, M ('F'|'J'|'FC'), om, omC, Z ('0'|'jac'),
    R0 ('inj'|'onept'|'air'), dR, drop (row_drop of P', R' in-sweep), acdrop"""
    levs, A, nnz0 = [], csr(A0), A0.nnz
    while A.shape[0] >= coarsest:
        At = csr(filter_diag(A, cfg['tau']))
        Arel = A if not levs else At                              # finest level relaxes with A, coarse levels with A~
        S = classical_strength_of_connection(At, theta=cfg['theta'], norm='min')
        spl = RS(S, second_pass=True)
        F, C = np.flatnonzero(spl == 0), np.flatnonzero(spl == 1)
        if len(C) == 0 or len(F) == 0 or len(C) > 0.9 * A.shape[0]: break
        n, nf, nc = A.shape[0], len(F), len(C)
        SF = sp.csr_matrix((np.ones(nf), (F, np.arange(nf))), shape=(n, nf))
        SC = sp.csr_matrix((np.ones(nc), (C, np.arange(nc))), shape=(n, nc))
        P1 = one_point_interpolation(At, S, spl) if cfg['W0'] == 'onept' else direct_interpolation(At, S, spl)
        W = csr(csr(P1)[F])
        if cfg.get('dA', 0) > 0:                                  # anchor the splitting at a relaxed interpolation P_A = [W_A; I]
            Aff, Afc, dff = csr(At[F][:, F]), csr(At[F][:, C]), At.diagonal()[F]
            for _ in range(cfg['dA']):
                W = csr(W - sp.diags(1 / dff) @ (Aff @ W + Afc))
                if cfg['drop'] > 0: W = csr(K.row_drop(W, cfg['drop']))
        P = csr(SF @ W + SC)
        Qsh = csr(SF.T - W @ SC.T)                                # Q# = [I, -W]
        d = At.diagonal()
        if cfg['M'] == 'F':   Mm = sp.diags(np.where(spl == 0, cfg['om'] / d, 0.0))
        elif cfg['M'] == 'J': Mm = sp.diags(cfg['om'] / d)
        elif cfg['M'] == 'FC': Mm = sp.diags(np.where(spl == 0, cfg['om'], cfg['omC']) / d)
        # R0 = [V I]
        Z = None
        if cfg['R0'] in ('inj', 'Ppt', 'Pt'): R0 = csr(SC.T)
        elif cfg['R0'] == 'onept':
            AT = csr(At.T); ST = classical_strength_of_connection(AT, theta=cfg['theta'], norm='min')
            R0 = csr(csr(one_point_interpolation(AT, ST, spl)).T)
        elif cfg['R0'] == 'directT':                               # R0 = (direct interpolation of A^T)^T
            AT = csr(At.T); ST = classical_strength_of_connection(AT, theta=cfg['theta'], norm='min')
            R0 = csr(csr(direct_interpolation(AT, ST, spl)).T)
        elif cfg['R0'] == 'air':
            R0 = csr(local_air(sp.csr_array(At), spl, theta=cfg.get('airtheta', 0.05), norm='min', degree=cfg.get('airdeg', 1)))
        # complement Q = Q0 + P Z
        if cfg['Z'] == '0': Q = csr(SF)
        elif cfg['Z'] == 'jac':                                   # one Jacobi step towards R0 A Q = 0
            Ac0 = csr(R0 @ At @ P); RAQ = csr(R0 @ At @ SF)
            Z = csr(-sp.diags(cfg.get('zom', 1.0) / Ac0.diagonal()) @ RAQ)
            Z = K.row_drop(Z, cfg.get('zdrop', 0.1)) if cfg.get('zdrop', 0.1) > 0 else Z
            Q = csr(SF + P @ Z)
        elif cfg['Z'] == 'ls' and len(levs) >= cfg.get('zlev', 99): Q = csr(SF)          # complement only on the finest zlev levels
        elif cfg['Z'] == 'ls':                                    # CR-centric complement: min_Z ||K - B Z||_F column by column
            GF0 = csr(Qsh @ Mm)                                   # Q# M  (general M: F-Jacobi or Jacobi on all points)
            Kc = sp.csc_matrix(sp.identity(nf) - GF0 @ (At @ SF))                     # K = Q# T Q0
            Bc = sp.csc_matrix(GF0 @ (At @ P))                                        # B = Q# M A P
            Z = ls_complement(Kc, Bc, cfg.get('zq', 4), cfg.get('zom', 1.0), cfg.get('zreg', 0.0))
            if cfg.get('zdrop', 0) > 0: Z = K.row_drop(csr(Z), cfg['zdrop'])
            Q = csr(SF + P @ Z)
        elif cfg['Z'] == 'l2':                                    # approx. L2-orthogonal complement: Q ~ (I - P (P^T P)^-1 P^T) Q0
            Dc = 1.0 + np.asarray(W.multiply(W).sum(axis=0)).ravel()
            Z = csr(-cfg.get('zom', 1.0) * sp.diags(1.0 / Dc) @ W.T)
            Q = csr(SF + P @ Z)
        GF = csr(Qsh @ Mm); GF.eliminate_zeros()                  # y = Q# M r  (nF x n)
        Zf = Z
        G = csr(Q @ GF); G.eliminate_zeros()                      # assembled only for the setup products
        Pp = P
        for _ in range(cfg['dP']):
            Up = csr(G @ (At @ Pp))
            if cfg.get('pdrop', 0) > 0: Up = drop_abs(Up, cfg['pdrop'] * abs(Pp).max())   # drop tiny updates (not lumped)
            Pp = csr(Pp - Up)
            if cfg['drop'] > 0: Pp = csr(K.row_drop(Pp, cfg['drop']))
        if cfg['R0'] == 'Ppt': R0 = csr(Pp.T)                     # Galerkin restriction R = P'^T
        if cfg['R0'] == 'Pt': R0 = csr(P.T)                       # R = P^T (anchor interpolation)
        Rp = R0
        for _ in range(cfg['dR']):
            Rp = csr(Rp - (Rp @ At) @ G)
            if cfg['drop'] > 0: Rp = csr(K.row_drop(Rp, cfg['drop']))
        Pp.eliminate_zeros(); Rp.eliminate_zeros()
        L = Level(); L.A, L.Pp, L.Rp, L.nu, L.F = Arel, Pp, Rp, cfg['nu'], F
        # factored smoother x <- x + SF y + P (Z y),  y = GF r: rows changed U, residual rows needed V
        L.Z, L.P = Zf, P
        L.U = np.union1d(F, rowsupp(P @ Zf)) if Zf is not None else F
        L.V = colsupp(GF)
        notU = np.setdiff1d(np.arange(n), L.U); L.notU = notU
        L.AVU, L.AVnU = csr(Arel[L.V][:, L.U]), csr(Arel[L.V][:, notU])
        L.GFV = csr(GF[:, L.V])
        if Zf is not None:
            L.PU = csr(P[L.U])                                    # P restricted to the changed rows
            L.posF = np.searchsorted(L.U, F)
        if cfg.get('coord'):                                      # coordinate form: x = P c + Q f
            Am = csr(Arel)
            L.Qsh, L.QshM = Qsh, GF                               # f = Q# x ;  g = Q# M b
            KQ = csr(sp.identity(nf) - GF @ (Am @ Q)); HQ = csr(-(GF @ (Am @ P)))
            if cfg.get('kdrop', 0) > 0: KQ = drop_abs(KQ, cfg['kdrop']); HQ = drop_abs(HQ, cfg['kdrop'])   # absolute, not lumped
            KQ = drop_abs(KQ, cfg.get('ktol', 1e-13)); HQ = drop_abs(HQ, cfg.get('ktol', 1e-13))   # round-off only
            KQ.eliminate_zeros(); HQ.eliminate_zeros(); L.KQ, L.HQ, L.Qm, L.C = KQ, HQ, Q, C
            L.rtrick = (cfg['M'] == 'F' and cfg.get('rtrick', 1)) or cfg.get('gs', 0)    # r_F = D_ff (K_Q f + h - f): free F-residual
            if L.rtrick:
                L.dffr = Arel.diagonal()[F] / cfg['om']; L.RpF, L.RpC = csr(Rp[:, F]), csr(Rp[:, C]); L.AC = csr(Arel[C])
                if cfg.get('fuse') and cfg['dP'] == 0 and Zf is not None:      # zero guess: A_C Q f with (AQ)_C precomputed
                    L.AQC = drop_abs(csr(L.AC @ Q), 1e-13)
        L.gs = cfg.get('gs', 0)                                   # 0 Jacobi, 1 forward GS, 2 symmetric GS on A_QQ = (AQ)_F
        if cfg.get('coord') and L.gs:
            Am = csr(Arel); AQQ = csr((Am @ Q)[F]); AQP = csr((Am @ P)[F])
            L.AQQ, L.AQP, L.Lo, L.Up = AQQ, AQP, csr(sp.tril(AQQ)), csr(sp.triu(AQQ)); L.AF = csr(Am[F])
        L.coord = bool(cfg.get('coord'))
        L.fast = bool(cfg.get('coord') and cfg.get('fast') and cfg['M'] == 'F' and cfg['dP'] == 0 and not L.gs)
        if L.fast:                                                # x = P u + S_F f,  u = c + Z f;  A_C x = (AP)_C u + A_cf f
            L.APC = csr((csr(Arel) @ P)[C]); L.AcfL = csr(csr(Arel)[C][:, F])
        L.RV = colsupp(Rp); L.AR = csr(Arel[L.RV]); L.RpV = csr(Rp[:, L.RV])
        levs.append(L)
        A = csr(Rp @ At @ Pp); A.eliminate_zeros()
        if cfg.get('acdrop', 0) > 0: A = csr(K.row_drop(A, cfg['acdrop']))
        if log: log('  n=%d nc=%d nnz(A)=%d nnz(P\')=%d nnz(R\')=%d nnz(G)=%d' % (n, nc, L.A.nnz, Pp.nnz, Rp.nnz, G.nnz))
    lu = spla.splu(sp.csc_matrix(A))
    return levs, lu, A, nnz0


def cycle(levs, lu, l, b, x, work, nnz0):
    if l == len(levs):
        work[0] += (lu.L.nnz + lu.U.nnz) / nnz0
        return lu.solve(b)
    L = levs[l]; zero = not np.any(x)
    if L.coord and L.gs:
        bF = b[L.F]
        if zero: f = np.zeros(L.AQQ.shape[0]); c = np.zeros(len(L.C)); h = bF
        else:
            f = L.Qsh @ x; c = x[L.C] - (L.Z @ f if L.Z is not None else 0); h = bF - L.AQP @ c
            work[0] += (L.Qsh.nnz + L.AQP.nnz + (L.Z.nnz if L.Z is not None else 0)) / nnz0
        for it in range(L.nu):
            for T_ in ((L.Lo, True),) if L.gs == 1 else ((L.Lo, True), (L.Up, False)):
                r = h - (L.AQQ @ f if (it or not zero or T_[1] is False) else 0)
                if it or not zero or T_[1] is False: work[0] += L.AQQ.nnz / nnz0
                f = f + spla.spsolve_triangular(T_[0], r, lower=T_[1]); work[0] += T_[0].nnz / nnz0
        x = L.P @ c + L.Qm @ f; work[0] += ((L.P.nnz if not zero else 0) + L.Qm.nnz) / nnz0
        rF = h - L.AQQ @ f; work[0] += L.AQQ.nnz / nnz0
        rc = L.RpF @ rF + L.RpC @ (b[L.C] - L.AC @ x); work[0] += (L.RpF.nnz + L.RpC.nnz + L.AC.nnz) / nnz0
        e = cycle(levs, lu, l + 1, rc, np.zeros(len(rc)), work, nnz0)
        x += L.Pp @ e; work[0] += L.Pp.nnz / nnz0
        return x
    if L.coord and L.fast:
        g = L.QshM @ b; work[0] += L.QshM.nnz / nnz0
        if zero: f = np.zeros(L.KQ.shape[0]); c = np.zeros(len(L.C)); h = g
        else:
            f = L.Qsh @ x; c = x[L.C] - (L.Z @ f if L.Z is not None else 0); h = g + L.HQ @ c
            work[0] += (L.Qsh.nnz + L.HQ.nnz + (L.Z.nnz if L.Z is not None else 0)) / nnz0
        for it in range(L.nu):
            if zero and it == 0: f = h.copy()
            else: f = L.KQ @ f + h; work[0] += L.KQ.nnz / nnz0
        rF = L.dffr * (L.KQ @ f + h - f); work[0] += (L.KQ.nnz + len(f)) / nnz0
        u = c + (L.Z @ f if L.Z is not None else 0); work[0] += (L.Z.nnz if L.Z is not None else 0) / nnz0
        rC = b[L.C] - L.APC @ u - L.AcfL @ f; work[0] += (L.APC.nnz + L.AcfL.nnz) / nnz0
        rc = L.RpF @ rF + L.RpC @ rC; work[0] += (L.RpF.nnz + L.RpC.nnz) / nnz0
        e = cycle(levs, lu, l + 1, rc, np.zeros(len(rc)), work, nnz0)
        x = L.P @ (u + e); x[L.F] += f; work[0] += (L.P.nnz + len(f)) / nnz0
        return x
    if L.coord:
        g = L.QshM @ b; work[0] += L.QshM.nnz / nnz0
        if zero: f = np.zeros(L.KQ.shape[0]); c = np.zeros(len(L.C)); h = g
        else:
            f = L.Qsh @ x; c = x[L.C] - (L.Z @ f if L.Z is not None else 0); h = g + L.HQ @ c
            work[0] += (L.Qsh.nnz + L.HQ.nnz + (L.Z.nnz if L.Z is not None else 0)) / nnz0
        for it in range(L.nu):
            if zero and it == 0: f = h.copy()
            else: f = L.KQ @ f + h; work[0] += L.KQ.nnz / nnz0
        if L.rtrick:
            fn = L.KQ @ f + h; rF = L.dffr * (fn - f); work[0] += (L.KQ.nnz + len(f)) / nnz0
        if zero and getattr(L, 'AQC', None) is not None:          # fused: r_C = b_C - (AQ)_C f ; x = S_F f + P (Z f + e)
            rc = L.RpF @ rF + L.RpC @ (b[L.C] - L.AQC @ f); work[0] += (L.RpF.nnz + L.RpC.nnz + L.AQC.nnz) / nnz0
            e = cycle(levs, lu, l + 1, rc, np.zeros(len(rc)), work, nnz0)
            x = L.P @ (L.Z @ f + e); x[L.F] += f; work[0] += (L.P.nnz + L.Z.nnz + len(f)) / nnz0
            return x
        x = L.P @ c + L.Qm @ f; work[0] += ((L.P.nnz if not zero else 0) + L.Qm.nnz) / nnz0
        if L.rtrick:
            rc = L.RpF @ rF + L.RpC @ (b[L.C] - L.AC @ x); work[0] += (L.RpF.nnz + L.RpC.nnz + L.AC.nnz) / nnz0
        else:
            rc = L.RpV @ (b[L.RV] - L.AR @ x); work[0] += (L.AR.nnz + L.RpV.nnz) / nnz0
        e = cycle(levs, lu, l + 1, rc, np.zeros(len(rc)), work, nnz0)
        x += L.Pp @ e; work[0] += L.Pp.nnz / nnz0
        return x
    g = b[L.V] - (L.AVnU @ x[L.notU] if not zero else 0)
    if not zero: work[0] += L.AVnU.nnz / nnz0
    xU = x[L.U]
    for it in range(L.nu):
        if zero and it == 0: r = g
        else: r = g - L.AVU @ xU; work[0] += L.AVU.nnz / nnz0
        y = L.GFV @ r; work[0] += L.GFV.nnz / nnz0
        if L.Z is None: xU += y
        else:
            xU[L.posF] += y; z = L.Z @ y; xU += L.PU @ z; work[0] += (L.Z.nnz + L.PU.nnz) / nnz0
    x[L.U] = xU
    rc = L.RpV @ (b[L.RV] - L.AR @ x); work[0] += (L.AR.nnz + L.RpV.nnz) / nnz0
    e = cycle(levs, lu, l + 1, rc, np.zeros(len(rc)), work, nnz0)
    x += L.Pp @ e; work[0] += L.Pp.nnz / nnz0
    return x


def solve(A, levs, lu, nnz0, b, tol=1e-10, maxit=100):
    x = np.zeros(A.shape[0]); nb = np.linalg.norm(b); res, wus, work = [1.0], [0.0], [0.0]
    for _ in range(maxit):
        x = cycle(levs, lu, 0, b, x, work, nnz0)
        res.append(np.linalg.norm(b - A @ x) / nb); wus.append(work[0])
        if res[-1] < tol or not np.isfinite(res[-1]) or res[-1] > 1e8: break
    return np.array(res), np.array(wus), x


def opcx(levs, Ac, nnz0):
    return (sum(L.A.nnz for L in levs) + Ac.nnz) / nnz0


from twin_amg_problems import ROBUST as _ROB
PROBS = {
    'stagnation': lambda m: spp.cd(m, spp.STAGNATION, 0.0, 'upwind'),
    'curved': lambda m: spp.cd(m, lambda x, y: (1 + 0.5 * y, 0.5 * np.sin(np.pi * x)), 0.0, 'upwind'),
    'jump': lambda m: spp.cd(m, lambda x, y: (np.sign(y) + (y == 0), 0.3 + 0 * x), 1e-6, 'upwind'),
    'recirc4': lambda m: spp.cd(m, spp.RECIRC, 1e-4, 'upwind'),
    'recirc3': lambda m: spp.cd(m, spp.RECIRC, 1e-3, 'upwind'),
    'blayer': lambda m: spp.cd(m, lambda x, y: (np.cos(0.4) + 0 * x, np.sin(0.4) + 0 * y), 1e-2, 'upwind'),
    'lognormal': lambda m: _ROB['lognormal s=2'](m),
    'recirculating': lambda m: _ROB['recirculating'](m),
    'stag3': lambda m: spp.cd(m, spp.STAGNATION, 1e-3, 'upwind'),
}

BASE = dict(theta=0.25, tau=1e-4, W0='onept', dP=3, nu=3, M='F', om=1.0, omC=0.0, Z='0', R0='inj', dR=0, drop=0.0)


def run(prob, m, cfg, tol=1e-10, maxit=100):
    A = csr(PROBS[prob](m)); b = A @ np.random.default_rng(0).standard_normal(A.shape[0])
    t0 = time.time()
    try:
        levs, lu, Ac, nnz0 = build(A, cfg)
        res, wus, _ = solve(A, levs, lu, nnz0, b, tol, maxit)
        ok = res[-1] < tol; cyc = len(res) - 1
        fac = float((res[-1] / res[max(cyc // 2, 1)]) ** (1 / max(cyc - max(cyc // 2, 1), 1))) if cyc > 2 else float(res[-1])
        return dict(prob=prob, m=m, cfg=cfg, ok=bool(ok), cyc=cyc, wu=float(wus[-1]) if ok else None, fac=min(fac, 99.0),
                    oc=opcx(levs, Ac, nnz0), nlev=len(levs) + 1, res=[float(r) for r in res], wus=[float(w) for w in wus],
                    t=time.time() - t0)
    except Exception as e:
        return dict(prob=prob, m=m, cfg=cfg, ok=False, err=repr(e)[:200], t=time.time() - t0)


def nontrivial(cfg):
    """which injections are removed: Q != Q0, R' != injection, M not F-only"""
    return dict(Q=cfg['Z'] != '0', R=cfg['R0'] != 'inj' or cfg['dR'] > 0, M=cfg['M'] != 'F', Psh=cfg['Z'] != '0')


if __name__ == '__main__':
    cfg = dict(BASE); cfg.update(json.loads(sys.argv[3]) if len(sys.argv) > 3 else {})
    for prob in sys.argv[1].split(','):
        for m in map(int, sys.argv[2].split(',')):
            r = run(prob, m, cfg)
            print('%-10s m=%4d ok=%s cyc=%s WU=%s fac=%.3f oc=%.2f (%.1fs) %s' % (prob, m, r['ok'], r.get('cyc'),
                  r.get('wu') and '%.1f' % r['wu'], r.get('fac', 99), r.get('oc', 0), r['t'], r.get('err', '')), flush=True)
