"""Quick sweep of the unified propagator (7.4) of latex/unified_propagator_ll.tex over small problems, smoothers and truncations.

Basis: classical C/F splitting (RS), P = direct interpolation, Q = injection onto F points, [Pbar; Qbar] = [P Q]^{-1}, R = P^T.
Every configuration is evaluated with the dense formula; outputs spectral radii.
Usage: python3 unified_sweep.py [m]   (grid m x m, default 9)
"""
import sys, json
import numpy as np, scipy.sparse as sp
import pyamg
from pyamg.gallery import poisson, stencil_grid
from pyamg.gallery.diffusion import diffusion_stencil_2d
from pyamg.classical.split import RS
from pyamg.classical.interpolate import direct_interpolation
from pyamg.strength import classical_strength_of_connection
from unified_propagator_general_check import formula, rN

mp = np.linalg.matrix_power
rho = lambda X: float(max(abs(np.linalg.eigvals(X))))


def convdiff(m, wind, eps=1.0):
    """-eps Lap u + b.grad u, 5-point, first-order upwind, h = 1/(m+1)."""
    h = 1.0 / (m + 1); n = m * m; rows, cols, vals = [], [], []
    idx = lambda i, j: i * m + j
    for i in range(m):
        for j in range(m):
            x, y = (j + 1) * h, (i + 1) * h; bx, by = wind(x, y); p = idx(i, j)
            diag = 4 * eps / h**2 + (abs(bx) + abs(by)) / h
            rows.append(p); cols.append(p); vals.append(diag)
            for di, dj, b in ((0, -1, bx), (0, 1, -bx), (-1, 0, by), (1, 0, -by)):
                ii, jj = i + di, j + dj
                if 0 <= ii < m and 0 <= jj < m:
                    rows.append(p); cols.append(idx(ii, jj)); vals.append(-eps / h**2 - max(b, 0) / h)
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n))


def problems(m):
    return {
        'poisson': poisson((m, m), format='csr'),
        'aniso': stencil_grid(diffusion_stencil_2d(epsilon=0.01, theta=0.0, type='FD'), (m, m), format='csr'),
        'rot-aniso': stencil_grid(diffusion_stencil_2d(epsilon=0.01, theta=np.pi / 6, type='FD'), (m, m), format='csr'),
        'convdiff': convdiff(m, lambda x, y: (40.0, 20.0)),
        'recirc': convdiff(m, lambda x, y: (40.0 * (2 * y - 1) * (1 - x * x), -40.0 * 2 * x * (1 - y * y))),
    }


def smoothers(A):
    D = np.diag(np.diag(A))
    return {'GS': np.tril(A), 'Jac.67': D / (2 / 3), 'Jac1.2': D / 1.2, 'Jac1.5': D / 1.5}


def basis(As, k):
    S = classical_strength_of_connection(As, theta=0.25)
    split = RS(S)
    Pc = direct_interpolation(As, S, split).toarray()
    F = np.where(split == 0)[0]; C = np.where(split == 1)[0]
    n = As.shape[0]; Q = np.zeros((n, len(F))); Q[F, np.arange(len(F))] = 1.0
    G = np.hstack([Pc, Q]); Gi = np.linalg.inv(G)
    return Pc, Q, Gi[:Pc.shape[1]], Gi[Pc.shape[1]:]


def cfg(N, k, roles, cr, clos=True):
    """roles: function m -> 'impl'|'lag'|'drop' for m < N."""
    return dict(N=N, mem=[roles(m) for m in range(N)], clos=[clos] * ((N - 1) // k), cr=cr)


def configs(k):
    allimpl = lambda m: 'impl'; alllag = lambda m: 'lag'; alldrop = lambda m: 'drop'
    half = lambda m: 'impl' if m < (k + 1) // 2 else 'drop'
    halflag = lambda m: 'impl' if m < (k + 1) // 2 else 'lag'
    same = lambda c: (c, c)
    return {
        # name: (cfg_I, cfg_C, kind)   kind 'direct' -> J=0 ; 'sweep' -> report rho(N), E_1, E_3, E_inf
        'Markov':          (*same(cfg(k, k, alldrop, 'drop')), 'direct'),
        'nonMarkov':       (*same(cfg(k, k, allimpl, 'drop')), 'direct'),
        'closure(3.1)':    (*same(cfg(k, k, allimpl, 'impl')), 'direct'),
        'half mem':        (*same(cfg(k, k, half, 'drop')), 'direct'),
        'half mem+clos':   (*same(cfg(k, k, half, 'impl')), 'direct'),
        'ladder N=2k':     (*same(cfg(2 * k, k, allimpl, 'drop')), 'direct'),
        'ladder N=4k':     (*same(cfg(4 * k, k, allimpl, 'drop')), 'direct'),
        'CR lag (5.13)':   (*same(cfg(k, k, allimpl, 'lag')), 'sweep'),
        'all lag (defect)': (*same(cfg(k, k, alllag, 'lag')), 'sweep'),
        'half impl+lag':   (*same(cfg(k, k, halflag, 'lag')), 'sweep'),
        'I impl/C lag':    (cfg(k, k, allimpl, 'lag'), cfg(k, k, alllag, 'lag'), 'sweep'),
        'half mem, CR lag': (*same(cfg(k, k, half, 'lag')), 'sweep'),
    }


def depth(c):
    """Number of powers of Qbar T Q that equation c applies to a vector (Horner): 0 if it uses only P e_sig."""
    used = [m + 1 for m, ro in enumerate(c['mem']) if ro != 'drop']
    if c['cr'] == 'lag' or any(c['clos']): used.append(c['N'])
    return max(used, default=0)


def work(cI, cC, k, J):
    """Fine-level work units per cycle: k sweeps + 1 residual, and per pass (J+1 passes) one WU per power of
    Qbar T Q applied in each equation plus one for the correction; coarse solve not counted. None if the CR
    remainder is implicit (needs a fine-size coupled solve)."""
    if cI['cr'] == 'impl' or cC['cr'] == 'impl':
        return None
    return k + 1 + (J + 1) * (depth(cI) + depth(cC)) + J


def run(m=9, ks=(1, 2, 3), Rmodes=('PT',)):
    out = []
    for pname, As in problems(m).items():
        A = As.toarray(); n = A.shape[0]
        for k in ks:
            P, Q, Pb, Qb = basis(As, k)
            for Rmode in Rmodes:
              Rm = P.T if Rmode == 'PT' else Pb
              for sname, M in smoothers(A).items():
                Mi = np.linalg.inv(M); Ah = Mi @ A; T = np.eye(n) - Ah
                d = dict(n=n, nc=P.shape[1], k=k, A=A, Mi=Mi, Ah=Ah, T=T, P=P, Q=Q, Pb=Pb, Qb=Qb, R=Rm)
                K = Qb @ T @ Q
                row = dict(problem=pname, k=k, smoother=sname, R=Rmode, n=n, nc=P.shape[1], rhoT=rho(T), rhoTk=rho(mp(T, k)),
                           rhoK=rho(K), rhoKk=rho(mp(K, k)))
                for cname, (cI, cC, kind) in configs(k).items():
                    try:
                        if kind == 'direct':
                            E = formula(d, cI, cC, 0)[0]; row[cname] = rho(E)
                            row['W:' + cname] = work(cI, cC, k, 0)
                        else:
                            E1, Nm, B, E0 = formula(d, cI, cC, 1); E3 = formula(d, cI, cC, 3)[0]
                            Einf = np.linalg.solve(np.eye(n) - Nm, B)
                            row[cname] = dict(rhoN=rho(Nm), E0=rho(E0), E1=rho(E1), E3=rho(E3), Einf=rho(Einf),
                                              W0=work(cI, cC, k, 0), W1=work(cI, cC, k, 1), W3=work(cI, cC, k, 3))
                    except np.linalg.LinAlgError:
                        row[cname] = None
                out.append(row)
                print(json.dumps(row), flush=True)
    return out


if __name__ == '__main__':
    m = int(sys.argv[1]) if len(sys.argv) > 1 else 9
    Rmodes = tuple(sys.argv[2].split(',')) if len(sys.argv) > 2 else ('PT',)
    run(m, Rmodes=Rmodes)
