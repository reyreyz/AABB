"""Multilevel test: Example 2's semi-Markovian S (Alg. 7.2, semi_on.S72) vs its Markovian twin on the SAME hierarchy.
Twin on every level: k F-Jacobi sweeps (weight omega) -> rc = r_C + R_f r_F -> e = cycle(rc) (same refinement)
-> x_C += e, x_F += S_k e with S_k e = sum_{l<k} K^l H e.  No full sweeps, no history, no shift.
Usage: python semi_twin_ml.py m flow(shear|const)"""
import sys, time, numpy as np, scipy.sparse as sp
import sparse_problems as spp
from flows import cd as cdflow
from semi_on import S72

def twin_cycle(L, b, x0, work):
    if hasattr(L, "lu"):
        work[0] += L.lunnz / L.nnz0; return L.lu.solve(b)
    k, w, A, C, F = L.k, L.omega, L.A, L.C, L.F
    if not hasattr(L, "AF"): L.AF = A[F].tocsr()
    x = x0.copy()
    for _ in range(k):
        x[F] += w * (b[F] - L.AF @ x) / L.D[F]
    work[0] += k * L.AF.nnz / L.nnz0
    r = b - A @ x; rc = r[C] + L.Rf @ r[F]
    e = twin_cycle(L.coarse, rc, np.zeros(len(C)), work)
    if L.lev <= L.refine and not hasattr(L.coarse, "lu"):
        for _ in range(L.nref):
            e = e + twin_cycle(L.coarse, rc - L.Asig @ e, np.zeros(len(C)), work); work[0] += L.Asig.nnz / L.nnz0
    v = L.H @ e; s = v.copy()
    for _ in range(k - 1):
        v = L.K @ v; s += v
    x[C] += e; x[F] += s
    work[0] += (A.nnz + L.Rf.nnz + k * L.H.nnz + (k - 1) * L.K.nnz) / L.nnz0
    return x

CFG = dict(L=3, tauR=0.01, split_theta=0.3, tau=1e-2, omega=0.9, k0=2, k1=4, refine=0, nref=2)
m, flow = int(sys.argv[1]), sys.argv[2]
A = sp.csr_matrix(spp.cd(m, spp.SHEAR, spp.eps_for_peclet(m, spp.SHEAR, 20.0, '2', False), 'centered') if flow == 'shear' else cdflow(m, 'const', 20.0)[0])
b = np.random.default_rng(0).standard_normal(A.shape[0]); nb = np.linalg.norm(b)
ml = S72(A, **CFG)
for name in ('S', 'twin'):
    x, work, hist = np.zeros(A.shape[0]), [0.0], [1.0]; t0 = time.time()
    for c in range(60):
        x = ml.cycle(b, x, work) if name == 'S' else twin_cycle(ml, b, x, work)
        hist.append(np.linalg.norm(b - A @ x) / nb)
        if hist[-1] < 1e-8 or not np.isfinite(hist[-1]) or hist[-1] > 1e8: break
    nc = len(hist) - 1; conv = hist[-1] < 1e-8
    f = (hist[-1] / hist[1]) ** (1 / max(nc - 1, 1)) if conv else hist[-1] ** (1 / nc)
    print("| %s | %d | %d | %s | %s | %.3g%s | %s | %.0f | %s | %.2f | %.1fs |" % (flow, m, A.shape[0], name, len(ml.levels()), f,
          '' if conv else (' (diverges)' if hist[-1] > 1 else ' (no conv.)'), nc if conv else '-', work[0] / nc,
          '%.0f' % work[0] if conv else 'inf', ml.op_complexity(), time.time() - t0), flush=True)
