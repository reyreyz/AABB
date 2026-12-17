"""Fig. 4 (cycle T_f C T'_f^2 for both, env RBTPT=fpost1): the pyamg baseline with its coarse operators filtered like ours.
Hierarchy built level by level: pyamg two-level setup on the current A, A_c = filter_lump(RAP, delta, 'path'), recurse on A_c.
delta chosen by the same rule as twin_auto: try .005, .001, 0; accept the first with rho_est <= 0.3, else least estimated work.
Ours is read from latex/data_fpost1/hist_<tag>.dat.  Output latex/data_basefilt/hist_<tag>.dat (wtw etw wB eB wBf eBf).
usage: RBCYCLE=tpt RBTPT=fpost1 RBPAIR=ff RBFMODE=path python fig4_basefilt.py part nparts"""
import sys, os, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, pyamg
import ml_twin as MT, ml_twin_run as R
csr = sp.csr_matrix


def two_level(A, meth):
    kw = dict(max_levels=2, max_coarse=1, keep=True, coarse_solver='splu')
    if meth == 'RS': return pyamg.ruge_stuben_solver(A, **kw)
    if meth == 'AIR': return pyamg.air_solver(A, **kw)
    if meth == 'SA': return pyamg.smoothed_aggregation_solver(A, **kw)
    if meth == 'UA': return pyamg.smoothed_aggregation_solver(A, smooth=None, **kw)
    if meth == 'PW': return pyamg.aggregation.pairwise_solver(A, max_levels=2, max_coarse=1, coarse_solver='splu')


class BaseFilt:
    def __init__(self, A, meth, delta, max_coarse=50):
        self.L = []; n0 = A.nnz; W = 0.0; A = csr(A)
        while A.shape[0] > max_coarse:
            lev = two_level(A, meth).levels[0]; P, Rm = csr(lev.P), csr(lev.R)
            Q = csr(MT.level_Q(A, meth, lev)); sq = MT.line_solver(csr(Q.T @ A @ Q)); ap = MT.paired_solver(A, Q)
            Ac = csr(Rm @ A @ P); Ac = MT.filter_lump(Ac, delta, 'path') if delta > 0 else Ac
            self.L.append(dict(A=A, P=P, R=Rm, Q=Q, sq=sq, ap=ap))
            W += A.nnz + P.nnz + Rm.nnz + 2 * MT.sweep_cost(A, sq, Q=Q) + MT.sweep_cost(A, ap)
            if Ac.shape[0] >= A.shape[0]: break
            A = csr(Ac)
        self.lu = spla.splu(sp.csc_matrix(A)); self.W = (W + A.nnz) / n0

    def _cyc(self, l, x, b):
        if l == len(self.L): return self.lu.solve(b)
        v = self.L[l]; A = v['A']
        for _ in range(2): x = x + v['Q'] @ v['sq'](v['Q'].T @ (b - A @ x), 'f')       # T'_f^2
        x = x + v['P'] @ self._cyc(l + 1, np.zeros(v['P'].shape[1]), v['R'] @ (b - A @ x))   # C
        return x + v['ap'](b - A @ x, 'f')                                              # T_f

    def cycle(self, x, b): return self._cyc(0, x.copy(), b)


def hist(cyc, A, W, xs, maxit=200, tol=1e-10):
    b = A @ xs; x = np.zeros_like(b); e = [1.0]; nx = np.linalg.norm(xs)
    for _ in range(maxit):
        x = cyc(x, b); r = np.linalg.norm(xs - x) / nx; e.append(r)
        if not np.isfinite(r) or r > 1e6 or r < tol: break
    return np.arange(len(e)) * W, np.array(e)


if __name__ == '__main__':
    part, nparts = int(sys.argv[1]), int(sys.argv[2]); m = 256; out = 'latex/data_basefilt'; os.makedirs(out, exist_ok=True)
    CASES = [('rsrecirc', 'F3 convdiff', 'recirc eps1e-04', 'RS'), ('rsaniso', 'F1 aniso', 'eps1e-04 th0.39', 'RS'),
             ('airchk', 'F2 jump', 'checker c1e+02', 'AIR'), ('saaniso', 'F1 aniso', 'eps1e-02 th0.39', 'SA'),
             ('ualogn', 'F2 jump', 'lognormal c1e+02', 'UA'), ('pwrecirc', 'F3 convdiff', 'recirc eps1e+00', 'PW')]
    for tag, fam, name, meth in CASES[part::nparts]:
        g, kw = R.G[fam][name]; A = csr(g(m, **kw)); n = A.shape[0]; xs = np.random.default_rng(11).standard_normal(n)
        cand = []
        for d in (.005, .001, 0.0):
            try: B = BaseFilt(A, meth, d); r = MT.rho_estimate(B.cycle, n, 15)
            except Exception as ex: print(tag, d, 'failed', repr(ex)[:80], flush=True); continue
            wk = B.W * np.log(1e-8) / np.log(r) if r < 1 else np.inf; cand.append((wk, d, r, B))
            print(tag, 'delta', d, 'rho_est %.3g' % r, 'W %.2f' % B.W, flush=True)
            if r <= 0.3: break
        wk, d, r, B = cand[-1] if cand[-1][2] <= 0.3 else min(cand, key=lambda c: c[0])
        wB, eB = hist(B.cycle, A, B.W, xs)
        old = np.genfromtxt('latex/data_fpost1/hist_%s.dat' % tag, skip_header=2)
        cols = [old[:, 0], old[:, 1], old[:, 4], old[:, 5]]; L = max(len(cols[0]), len(wB))
        pad = lambda v: np.r_[v, [np.nan] * (L - len(v))]
        cols = [pad(c[np.isfinite(c)]) for c in cols] + [pad(wB), pad(eB)]
        with open('%s/hist_%s.dat' % (out, tag), 'w') as f:
            f.write('# %s %s %s n=%d; cycle T_f C T\'_f^2 both; Bf = pyamg with filt_delta(RAP) built level by level, delta=%g (auto)\n'
                    'wtw etw wB eB wBf eBf\n' % (meth, fam, name, n, d))
            for row in zip(*cols): f.write(' '.join('nan' if not np.isfinite(v) else '%.6g' % v for v in row) + '\n')
        print('done', tag, 'delta', d, 'W %.2f' % B.W, 'final err %.2e' % eB[-1], 'cycles', len(eB) - 1, flush=True)
