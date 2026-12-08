"""CR-optimal transfer operators on a fixed sparsity pattern (CR-centric twins).

Level objects (C/F order): P_W = [W; I], Q = [I; 0] (F-injection), Q#_W = [I  -W], P# = [0 I] (C-injection);
T = error propagator of the cycle's pre-smoother (it must touch C-points, e.g. full Gauss-Seidel or F/C/F GS).
Compatible-relaxation propagator of the complement (Prop. 3.6 / twin identity):
    K_W = Q#_W T Q = T_FF - W T_CF                                   (affine in W; constant if T_CF = 0, i.e. F-relaxation)
Objective: rho(K_W) on the slow subspace of K_W, with W restricted to a sparsity pattern S (row i: coarse set S_i).
    V_F (n_F x s) : slow subspace of K_W   (power steps V_F <- orth(K_W V_F))
    Y = T [V_F; 0] : then K_W V_F = Y_F - W Y_C
    row i:  w_i = argmin_{supp w in S_i} || Y_F[i,:] - w Y_C[S_i,:] ||^2 + beta^2 (b_F[i] - w b_C[S_i])^2 + lam ||w - w0_i||^2
      (b = near-kernel vector, kept by the weight beta; lam: small ridge towards the starting W0)
Rounds: (power steps, refit) x R.  Petrov-Galerkin: Z^T (restriction) by the same fit on A^T with T replaced by the
propagator of the adjoint smoother sequence.  Coarse operator A_c = R A P_W with R = P_W^T ('gal') or [Z^T I] ('pg');
optional twin steps P' = T_Q^k P_W (k > 0, F-GS construction, as in twin_robust).
The solve phase is twin_robust.Solver (exact work counting)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, warnings
warnings.filterwarnings('ignore')
from pyamg.strength import classical_strength_of_connection
from pyamg.classical.split import RS
from pyamg.classical.interpolate import direct_interpolation, classical_interpolation, one_point_interpolation
from pyamg.util.utils import filter_matrix_rows
import twin_robust as TR
from twin_robust import Level, Solver, csr, csr32, distance_pattern, _relax_build


def smoother_apply(lv, V, seq):
    """columns of V -> T V for the smoother sequence seq (b = 0), using the solver's own relaxations"""
    s = Solver({'levels': []}); out = np.array(V, dtype=float, copy=True); z = np.zeros(V.shape[0])
    for j in range(V.shape[1]):
        x = out[:, j].copy()
        for c in seq: s._relax(lv, x, z, c)
        out[:, j] = x
    return out


def fit_rows(YF, YC, bF, bC, pat, W0, beta, lam, chunk=40000):
    """batched local least squares, one small problem per F-row on its pattern (pat: csr F x C, boolean)"""
    pat = csr(pat); pat.sort_indices(); nf = pat.shape[0]; cnt = np.diff(pat.indptr); p = int(cnt.max())
    W0d = csr(W0); s = YF.shape[1]
    rows, cols, vals = [], [], []
    for a in range(0, nf, chunk):
        b = min(nf, a + chunk); m = b - a
        idx = np.zeros((m, p), np.int64); msk = np.zeros((m, p), bool)
        for t, i in enumerate(range(a, b)):
            c = pat.indices[pat.indptr[i]:pat.indptr[i + 1]]; idx[t, :len(c)] = c; msk[t, :len(c)] = True
        X = YC[idx] * msk[..., None]                                       # m x p x s
        X = np.concatenate([X, (beta * bC[idx] * msk)[..., None]], axis=2)  # near-kernel column
        y = np.concatenate([YF[a:b], (beta * bF[a:b])[:, None]], axis=1)   # m x (s+1)
        w0 = np.asarray(W0d[a:b][np.arange(m)[:, None].repeat(p, 1), idx].todense()) * msk if W0d.nnz else np.zeros((m, p))
        G = np.einsum('mps,mqs->mpq', X, X); sc = np.einsum('mpp->mp', G).max(axis=1, keepdims=True) + 1e-300
        G = G + (lam * sc)[..., None] * np.eye(p)[None] + (~msk)[..., None] * np.eye(p)[None]
        rhs = np.einsum('mps,ms->mp', X, y) + lam * sc * w0
        w = np.linalg.solve(G, rhs[..., None])[..., 0] * msk
        r_, c_ = np.nonzero(msk); rows.append(r_ + a); cols.append(idx[r_, c_]); vals.append(w[r_, c_])
    return csr(sp.csr_array((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=pat.shape))


def cr_optimize(A, lv, W0, pat, seq, s=8, rounds=2, power=3, beta=10.0, lam=1e-3, b=None, seed=0):
    """W minimizing ||K_W V||, V = slow subspace of K_W, on pattern pat; returns W and the estimated rho(K_W) history"""
    F, C = lv.F, lv.C; n = A.shape[0]; rng = np.random.default_rng(seed)
    b = np.ones(n) if b is None else b
    W = csr(W0); VF = rng.standard_normal((len(F), s)); hist = []
    def KV(W, VF):
        Y = np.zeros((n, VF.shape[1])); Y[F] = VF; Y = smoother_apply(lv, Y, seq)
        return Y, Y[F] - W @ Y[C]
    for r in range(rounds + 1):
        for _ in range(power):
            _, KVF = KV(W, VF); nr = np.linalg.norm(KVF, axis=0) / np.linalg.norm(VF, axis=0)
            VF, _ = np.linalg.qr(KVF)
        hist.append(float(np.max(nr)))
        if r == rounds: break
        Y, _ = KV(W, VF)
        W = fit_rows(Y[F], Y[C], b[F], b[C], pat, W0, beta, lam)
    return W, hist


def build(A, theta=0.25, norm='min', W0='direct', pattern='W0', seq='S', pre='S', post='T', rmode='gal', s=8, rounds=2,
          power=3, beta=10.0, lam=1e-3, k=0, trunc=None, droptol=0.01, filt=None, max_coarse=20, max_levels=25, oc_cap=8.0,
          seqT=None, verbose=False):
    """pattern: 'W0' (pattern of the starting interpolation) or 'dist2' (C-points within graph distance 2);
    seq: smoother sequence whose CR propagator is optimized (letters of twin_robust.Solver._relax); seqT: adjoint sequence
    used on A^T for the Petrov-Galerkin Z (default: reversed seq with S<->T, G<->B, H<->K)"""
    adj = {'S': 'T', 'T': 'S', 'G': 'B', 'B': 'G', 'H': 'K', 'K': 'H', 'F': 'F', 'C': 'C'}
    seqT = seqT or ''.join(adj[c] for c in reversed(seq))
    A = csr32(A); levels = []; Acur = A; tot = A.nnz; hist = []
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
        interp = {'onepoint': one_point_interpolation, 'classical': classical_interpolation}.get(W0, direct_interpolation)
        Wst = csr(csr(interp(Acur, S, spl))[F])
        pat = csr(abs(Wst) > 0) if pattern == 'W0' else csr(distance_pattern(S, F, C, 2))
        W, h = cr_optimize(Acur, lv, Wst, pat, seq, s, rounds, power, beta, lam)
        if k > 0:
            dist = distance_pattern(S, F, C, trunc['d']) if trunc and trunc.get('kind') == 'pattern' else None
            W = _relax_build(Acur, lv, W, F, C, k, 'G', 1.0, trunc or {'kind': 'none'}, dist, droptol)
        W.eliminate_zeros(); lv.W = csr32(W); lv.pre, lv.post, lv.rmode = pre, post, rmode
        Aff, Afc = csr(Acur[F][:, F]), csr(Acur[F][:, C])
        if rmode == 'pg':
            AT = csr32(Acur.T); ST = classical_strength_of_connection(AT, theta=theta, norm=norm); lvT = Level(AT, C, F)
            Zst = csr(csr(interp(AT, ST, spl))[F])
            patT = csr(abs(Zst) > 0) if pattern == 'W0' else csr(distance_pattern(ST, F, C, 2))
            Z, hT = cr_optimize(AT, lvT, Zst, patT, seqT, s, rounds, power, beta, lam)
            if k > 0:
                Z = _relax_build(AT, lvT, Z, F, C, k, 'G', 1.0, trunc or {'kind': 'none'}, None, droptol)
            Z.eliminate_zeros(); lv.ZT = csr32(Z.T); RT = lv.ZT
        else:
            lv.WT = csr32(lv.W.T); RT = lv.WT
        hist.append(h)
        if verbose: print('level %d n=%d  rho(K_W) est: %s' % (len(levels), Acur.shape[0], ' -> '.join('%.3f' % x for x in h)), flush=True)
        levels.append(lv)
        Acur = csr32(RT @ csr(Aff @ lv.W + Afc) + lv.Acf @ lv.W + lv.Acc)
    lu = spla.splu(sp.csc_array(Acur))
    return dict(levels=levels, lu=lu, lunnz=lu.L.nnz + lu.U.nnz, Ac=Acur, nnz0=A.nnz, hist=hist)
