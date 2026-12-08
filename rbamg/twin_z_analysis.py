"""Which closed form does the SGD-optimized complement Z resemble?  (two-grid, m=15, twin_sgd.TwinE, blocks WZV)

Objects: P = [W; I], Q = Q0 + P Z (Z: C x F on pat^T), R = [V; I]^T, M = (2/3) D^{-1} on all points, k = 2.
Candidates (all restricted to the pattern of Z, built from the optimized W, V):
  jacR : -diag(R A P)^{-1} (R A Q0)          one Jacobi step to R A Q = 0   (Petrov-Galerkin orthogonal complement)
  jacG : -diag(P^T A P)^{-1} (P^T A Q0)      the same with R = P^T            (A-orthogonal complement)
  l2   : -diag(P^T P)^{-1} W^T              L2-orthogonal complement
  ls   : argmin ||K - B Z||_F per column, B = Q# M A P (CR-centric, K = Q# T Q0)
For each: cosine with Z_opt on the pattern, best scalar alpha, and rho(E) with Z = alpha * candidate (W, V optimized),
and with W0, V0 (only Z changed).
usage: python twin_z_analysis.py <npz> <prob> [m]"""
import sys, numpy as np, scipy.sparse as sp, jax.numpy as jnp
from twin_sgd import TwinE
from twin_sgd_check import setup

csr = lambda X: sp.csr_matrix(X)


def mats(T, th, A0, C, F, pat):
    w, z = T.split(th); v = T.vpart(th)
    nf, nc = len(F), len(C); r, c = pat.nonzero()
    W = sp.csr_matrix((np.asarray(w), (r, c)), shape=(nf, nc))
    V = sp.csr_matrix((np.asarray(v), (r, c)), shape=(nf, nc)) if v is not None else W
    Zp = csr(pat.T); zr, zc = Zp.nonzero()
    Z = sp.csr_matrix((np.asarray(z), (T.zr, T.zc)), shape=(nc, nf)) if z is not None else None
    return W, V, Z


def candidates(A0, C, F, W, V, Zpat):
    n, nf, nc = A0.shape[0], len(F), len(C)
    SF = sp.csr_matrix((np.ones(nf), (F, np.arange(nf))), shape=(n, nf))
    SC = sp.csr_matrix((np.ones(nc), (C, np.arange(nc))), shape=(n, nc))
    P = csr(SF @ W + SC); R = csr((SF @ V + SC).T); A = csr(A0)
    out = {}
    for name, RR in (('jacR', R), ('jacG', csr(P.T))):
        d = (RR @ A @ P).diagonal(); out[name] = csr(-sp.diags(1 / d) @ (RR @ A @ SF))
    Dc = 1 + np.asarray(W.multiply(W).sum(axis=0)).ravel(); out['l2'] = csr(-sp.diags(1 / Dc) @ W.T)
    M = sp.diags((2 / 3) / A.diagonal()); Qsh = csr(SF.T - W @ SC.T)
    Kc = (sp.identity(nf) - Qsh @ M @ A @ SF).toarray(); Bm = (Qsh @ M @ A @ P).toarray()
    Zp = csr(Zpat); Zls = np.zeros((nc, nf))
    for j in range(nf):
        cand = Zp[:, [j]].nonzero()[0]
        if len(cand): Zls[cand, j] = np.linalg.lstsq(Bm[:, cand], Kc[:, j], rcond=None)[0]
    out['ls'] = csr(Zls)
    return {k: csr(v.multiply(Zp != 0)) for k, v in out.items()}


if __name__ == '__main__':
    f, prob = sys.argv[1], sys.argv[2]; m = int(sys.argv[3]) if len(sys.argv) > 3 else 15
    A0, C, F, pat, W0 = setup(prob, m)
    T = TwinE(A0, F, C, pat, W0, k=2, Vpat=pat, V0=W0, Zpat=csr(pat.T))
    th = np.asarray(np.load(f)['best'])
    W, V, Zo = mats(T, th, A0, C, F, pat)
    nw = len(T.wr); nz = len(T.zr)
    def with_z(thb, Zc):
        zz = np.asarray(Zc[T.zr, T.zc]).ravel(); t = np.array(thb, copy=True); t[nw:nw + nz] = zz; return t
    print('%s: rho(opt) %.4f   rho(opt W,V, Z=0) %.4f   rho(W0,V0,Z=0) %.4f' % (prob, T.rho(jnp.array(th)),
          T.rho(jnp.array(with_z(th, Zo * 0))), T.rho(jnp.array(T.th0))))
    print('|Z_opt| rms %.3f, max %.3f, nnz %d' % (np.sqrt(np.mean(Zo.data ** 2)), abs(Zo.data).max(), Zo.nnz))
    W0m, V0m, _ = mats(T, np.asarray(T.th0), A0, C, F, pat)
    for name, Zc in candidates(A0, C, F, W, V, pat.T).items():
        a = np.asarray(Zo[T.zr, T.zc]).ravel(); b = np.asarray(Zc[T.zr, T.zc]).ravel()
        cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30); al = (a @ b) / (b @ b + 1e-30)
        Zc0 = candidates(A0, C, F, W0m, V0m, pat.T)[name]
        best0 = min((T.rho(jnp.array(with_z(T.th0, s * Zc0))), s) for s in (0.25, 0.5, 1.0))
        print('  %-5s cos %+.3f  alpha %+.3f  rho(opt W,V, alpha*Zc) %.4f   rho(W0,V0, s*Zc0) %.4f (s=%.2f)' % (
              name, cos, al, T.rho(jnp.array(with_z(th, al * Zc))), best0[0], best0[1]))
