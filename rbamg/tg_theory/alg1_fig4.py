"""Fig. 4 setting with Algorithm 1 in place of the flowed cycle (two-level, exact coarse solve, small n).
Same elements as Fig. 4: pyamg RS hierarchy (P, R, C/F splitting), T = one forward line-block GS sweep on A (M = L^{-1}),
k = 2 pre-sweeps, post-smoothing T_b T_f.  Compared per cycle and per work unit:
  B   matched pyamg two-level      T_b T_f C T_f^2           (C: P (RAP)^{-1} R)
  F   flowed (Fig. 4 method)       T_b T_f C T'_f^2          (two-level TwinML)
  A0  Algorithm 1, eta = rho = 0   (Markovian, Ahat = MA)     + T_b T_f after
  A2  Algorithm 1, eta = rho = k   (fully non-Markovian)      + T_b T_f after
  A2d A2 with P^(l) sparsified (column drop 'drop' as in the flow)
  ...R  the same with R = R' (flowed restriction of the Fig. 4 method) instead of pyamg's R = P^T
usage: RBCYCLE=tpt RBTPT=theory RBFMODE=path python alg1_fig4.py m"""
import sys, os, json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, pyamg
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import ml_twin as MT, ml_twin_run as R

csr = sp.csr_matrix


class Alg1:
    def __init__(self, A, P, Rm, C, k=2, eta=2, rho=2, drop=0.0, post=True):
        n = A.shape[0]; self.A = A = csr(A); self.k, self.eta, self.rho, self.post = k, eta, rho, post
        F = np.setdiff1d(np.arange(n), C); self.ap = ap = MT.line_solver(A)       # M r = ap(r,'f'): forward line-block GS
        Pd = P.toarray(); W = Pd[F]                                               # P = [W; I] (F rows W, C rows I)
        assert np.allclose(Pd[C], np.eye(len(C)))
        Qbar = lambda X: X[F] - W @ X[C]                                          # Qbar = Q^T - W Pbar  (Qbar P = 0, Qbar Q = I)
        Q = lambda Y: (lambda Z: (Z.__setitem__(F, Y), Z)[1])(np.zeros((n,) + Y.shape[1:]))
        T = lambda X: X - ap(A @ X, 'f')                                          # T = I - M A
        Pl = [Pd]                                                                 # line 3: P^(l) = Q Qbar T P^(l-1)
        for l in range(1, max(eta, rho) + 1):
            X = Q(Qbar(T(Pl[-1])))
            if drop > 0: X[np.abs(X) < drop * np.abs(X).max(axis=0, keepdims=True)] = 0
            Pl.append(X)
        self.Pl = [csr(X) for X in Pl]; self.C = C
        self.Pe = csr(sum(Pl[:eta + 1]))                                           # line 4: P_eta (eta_f = eta_c = eta)
        self.Rm = csr(Rm); Ac = self.Rm @ csr(ap(A @ self.Pe.toarray(), 'f'))     # R Ahat P_eta
        self.lu = spla.splu(sp.csc_matrix(Ac)); self.nnzAc = csr(Ac).nnz
        self.sw = MT.sweep_cost(A, ap)
        self.W = (k * self.sw + sum(self.Pl[l].nnz for l in range(1, rho + 1)) + A.nnz + self.sw + self.Rm.nnz
                  + self.Pe.nnz + self.nnzAc + (2 * self.sw if post else 0)) / A.nnz

    def cycle(self, x, b):
        A, ap = self.A, self.ap; xs = [x]
        for _ in range(self.k): xs.append(xs[-1] + ap(b - A @ xs[-1], 'f'))      # lines 5-6 (x_hat recurrence = sweeps on A)
        y = xs[-1].copy(); C = self.C
        for l in range(1, self.rho + 1):                                           # lines 7-9: y += P^(l) Pbar (x^(k) - x^(k-l))
            y += self.Pl[l] @ (xs[-1][C] - xs[-1 - l][C])
        r = ap(b - A @ y, 'f')                                                     # line 10: rhat = bhat - Ahat y
        y = y + self.Pe @ self.lu.solve(self.Rm @ r)                               # line 11 (with '+')
        if self.post:
            for d in ('f', 'b'): y = y + ap(b - A @ y, d)
        return y


def hist(cyc, A, W, xs, maxit=300, tol=1e-10):
    b = A @ xs; x = np.zeros_like(b); e = [1.0]; nx = np.linalg.norm(xs)
    for _ in range(maxit):
        x = cyc(x, b); r = np.linalg.norm(xs - x) / nx; e.append(r)
        if not np.isfinite(r) or r > 1e6 or r < tol: break
    return (np.arange(len(e)) * W).tolist(), e


if __name__ == '__main__':
    m = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    CASES = [('rsrecirc', 'F3 convdiff', 'recirc eps1e-04'), ('rsaniso', 'F1 aniso', 'eps1e-04 th0.39')]
    out = {}
    for tag, fam, name in CASES:
        g, kw = R.G[fam][name]; A = csr(g(m, **kw)); n = A.shape[0]
        xs = np.random.default_rng(11).standard_normal(n); res = {}
        ml = pyamg.ruge_stuben_solver(A, max_levels=2, keep=True, coarse_solver='splu')
        lev = ml.levels[0]; P, Rm = csr(lev.P), csr(lev.R); C = np.flatnonzero(lev.splitting)
        mlb, Wb = MT.ml_matched(A, 'RS', ml=ml); cyc = MT.pyamg_cycle(mlb)
        res['B'] = dict(W=Wb, rho=MT.rho_estimate(cyc, n, 40, 20), h=hist(cyc, A, Wb, xs))
        Tw = MT.TwinML(A, 'RS', max_levels=2, local=True); Wf = Tw.stats()['W']
        res['F'] = dict(W=Wf, rho=MT.rho_estimate(Tw.cycle, n, 40, 20), h=hist(Tw.cycle, A, Wf, xs))
        assert np.array_equal(np.sort(Tw.L[0]['C']), C); Rf = csr(Tw.L[0]['R'])      # flowed R' of the Fig. 4 method
        for key, kw2 in [('A0', dict(eta=0, rho=0)), ('A2', dict(eta=2, rho=2)), ('A2d', dict(eta=2, rho=2, drop=0.02)),
                         ('A0R', dict(eta=0, rho=0, R=Rf)), ('A2R', dict(eta=2, rho=2, R=Rf)), ('A2dR', dict(eta=2, rho=2, drop=0.02, R=Rf))]:
            a = Alg1(A, P, kw2.pop('R', Rm), C, k=2, **kw2)
            res[key] = dict(W=a.W, rho=MT.rho_estimate(a.cycle, n, 40, 20), h=hist(a.cycle, A, a.W, xs),
                            nnzPe=a.Pe.nnz / a.Pe.shape[1], nnzAc=a.nnzAc / A.nnz)
        out[tag] = res
        for q, v in res.items():
            e = np.array(v['h'][1]); its = int(np.argmax(e < 1e-8)) if (e < 1e-8).any() else None
            print(tag, n, q, 'W %.1f' % v['W'], 'rho %.3g' % v['rho'], 'cycles->1e-8', its,
                  'WU->1e-8', None if its is None else round(its * v['W']), {k: round(v[k], 1) for k in ('nnzPe', 'nnzAc') if k in v}, flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(__file__), 'alg1_fig4_m%d.json' % m), 'w'))
