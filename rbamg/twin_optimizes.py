"""Twins as optimizations of a conventional two-grid method E = (I - Pi(P,R)) T^k with fixed P, R, M.
Twin(Q): E' = (I - Pi(P', R)) T_Q^k, T_Q = I - Q Q# M A, P' = P + Q S_k, Q = Q0 + P Z, Q# = Q0# = [-W I], P# = [I 0] - Z Q0#.
Z: 0 (local), sparse least squares min ||K0 + H0 Z||_F on a C-neighbour pattern (distance 1 or 2), dense canonical.
Measures ||E^j||_2 (j = 1..J) and cost per cycle (nnz counts, sparse LU of the coarse operator); work per digit."""
import sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/tmp/claude-0/-home-user-AABB/72d75a69-cd12-59c4-ba81-ce7a8de908cb/scratchpad/tutorial')
import sparse_problems as spp, problems
from pyamg.strength import classical_strength_of_connection
from pyamg.classical.split import RS
from pyamg.classical.interpolate import direct_interpolation
mp = np.linalg.matrix_power
nz = lambda X, tol=1e-12: int((np.abs(X) > tol * max(np.abs(X).max(), 1e-300)).sum())

def run(name, A, omega, k, J=6, theta=0.25):
    A = sp.csr_matrix(A); S = classical_strength_of_connection(A, theta=theta, norm='abs'); spl = RS(S, second_pass=True)
    C, F = np.flatnonzero(spl == 1), np.flatnonzero(spl == 0); perm = np.concatenate([C, F])
    W = sp.csr_matrix(direct_interpolation(A, S, spl)).toarray()[F]
    Ad = A.toarray()[np.ix_(perm, perm)]; nc, n = len(C), Ad.shape[0]; nf = n - nc
    M = omega * np.diag(1 / np.diag(Ad)); T = np.eye(n) - M @ Ad
    P = np.vstack([np.eye(nc), W]); R = P.T
    Q0 = np.vstack([np.zeros((nc, nf)), np.eye(nf)]); Q0sh = np.hstack([-W, np.eye(nf)]); P0sh = np.hstack([np.eye(nc), np.zeros((nc, nf))])
    K0, H0 = Q0sh @ T @ Q0, Q0sh @ T @ P
    lu_nnz = lambda Ac: (lambda L: L.L.nnz + L.U.nnz)(sla.splu(sp.csc_matrix(np.where(np.abs(Ac) > 1e-13 * np.abs(Ac).max(), Ac, 0))))
    cA, cM = nz(Ad), n
    def powers(E):
        out, X = [], np.eye(n)
        for j in range(J): X = E @ X; out.append(np.linalg.norm(X, 2))
        return np.array(out)
    def report(lab, E, cost):
        nrm = powers(E); q = nrm[-1] ** (1 / J); wpd = cost / (-np.log10(q)) if q < 1 else np.inf
        rows.append((lab, nrm[0], nrm[-1], q, cost, wpd))
    rows = []
    # conventional
    Ac = R @ Ad @ P; E = (np.eye(n) - P @ np.linalg.solve(Ac, R @ Ad)) @ mp(T, k)
    report('conventional M (P, R=P^T, Jacobi)', E, k * (cA + cM) + cA + nz(R) + lu_nnz(Ac) + nz(P))
    # twins
    Zs = {'twin, Q0 (Z = 0)': np.zeros((nc, nf))}
    Sabs = np.abs(Ad[np.ix_(C, F)]) + np.abs(Ad[np.ix_(F, C)]).T > 0          # C-F neighbours (distance 1)
    for dist, patt in (('d1', Sabs), ('d2', (Sabs.astype(float) @ (np.abs(Ad[np.ix_(F, F)]) > 0).astype(float) + Sabs) > 0)):
        Z = np.zeros((nc, nf))
        for j in range(nf):
            rows_j = np.flatnonzero(patt[:, j])
            if len(rows_j): Z[rows_j, j] = np.linalg.lstsq(H0[:, rows_j], -K0[:, j], rcond=None)[0]
        Zs['twin, sparse LS Z (%s)' % dist] = Z
    Zs['twin, canonical (dense Z)'] = -np.linalg.solve(P.T @ Ad @ P, P.T @ Ad @ Q0)
    for lab, Z in Zs.items():
        Q = Q0 + P @ Z; Psh = P0sh - Z @ Q0sh; K = K0 + H0 @ Z; H = H0
        Sk = sum(mp(K, l) for l in range(k)) @ H; Pp = P + Q @ Sk
        TQ = np.eye(n) - Q @ Q0sh @ M @ Ad; Acp = R @ Ad @ Pp
        E = (np.eye(n) - Pp @ np.linalg.solve(Acp, R @ Ad)) @ mp(TQ, k)
        # coordinate twin cost: P#, Q#, H, k K, P, Q, residual, R, coarse LU, P'
        cost = nz(Psh) + nz(Q0sh) + nz(H) + k * nz(K) + nz(P) + nz(Q) + cA + nz(R) + lu_nnz(Acp) + nz(Pp)
        report(lab + '  [rho(K)=%.3f]' % np.abs(np.linalg.eigvals(K)).max(), E, cost)
    base = rows[0][4]
    print('\n### %s (n = %d, n_c = %d, k = %d, omega = %.2f)\n' % (name, n, nc, k, omega))
    print('| method | ‖E‖₂ | ‖E^%d‖₂ | factor ‖E^%d‖^(1/%d) | cost/cycle (nnz A) | rel. cost | work per digit (nnz A) |' % (J, J, J))
    print('|---|---|---|---|---|---|---|')
    for lab, n1, nJ, q, cost, wpd in rows:
        print('| %s | %.3g | %.3g | %.3g | %.1f | %.2f | %s |' % (lab, n1, nJ, q, cost / cA, cost / base, '%.1f' % (wpd / cA) if np.isfinite(wpd) else 'diverges'))
m = 31
run('Poisson', spp.cd(m, lambda x, y: (0 * x, 0 * y), 1.0, 'centered'), 2 / 3, 2)
run('Poisson', spp.cd(m, lambda x, y: (0 * x, 0 * y), 1.0, 'centered'), 2 / 3, 1)
run('upwind stagnation (Example 1 type), eps = 1e-3', problems.upwind_2d(m, lambda x, y: (x, -y), 1e-3), 0.8, 2)
run('centered constant flow, Pe 1.5', spp.cd(m, lambda x, y: (np.cos(0.4) + 0 * x, np.sin(0.4) + 0 * y), spp.eps_for_peclet(m, lambda x, y: (np.cos(0.4) + 0 * x, np.sin(0.4) + 0 * y), 1.5, '2', False), 'centered'), 0.8, 2)
run('anisotropic diffusion 0.01 (grid aligned)', spp.cd(m, lambda x, y: (0 * x, 0 * y), 1.0, 'centered') * 0 + sp.csr_matrix(sp.kron(sp.eye(m), sp.diags([-1, 2, -1], [-1, 0, 1], (m, m))) + 0.01 * sp.kron(sp.diags([-1, 2, -1], [-1, 0, 1], (m, m)), sp.eye(m))), 2 / 3, 2)
