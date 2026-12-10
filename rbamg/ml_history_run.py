"""Error histories vs work units (WU = nnz(A_0) multiply-adds actually executed per V-cycle, ml_work / TwinML.stats 'W') at n = m^2:
x* random, b = A x*, x0 = 0; record ||x* - x_k||_2 / ||x*||_2 per cycle for multilevel E' (twin_auto), ML-E (as shipped)
and ML-E_best (the pyamg variant with the least work to 1e-8 at this n).  Writes latex/data/hist_<tag>.dat.
usage: python ml_history_run.py m part nparts"""
import sys, json, numpy as np, scipy.sparse as sp, ml_twin as MT, ml_twin_run as R
CASES = [('rsrecirc', 'F3 convdiff', 'recirc eps1e-04', 'RS'), ('rsaniso', 'F1 aniso', 'eps1e-04 th0.39', 'RS'),
         ('airchk', 'F2 jump', 'checker c1e+02', 'AIR'), ('saaniso', 'F1 aniso', 'eps1e-02 th0.39', 'SA'),
         ('ualogn', 'F2 jump', 'lognormal c1e+02', 'UA'), ('pwrecirc', 'F3 convdiff', 'recirc eps1e+00', 'PW')]
def hist(cyc, A, W, xs, maxit=200, tol=1e-10):
    b = A @ xs; x = np.zeros_like(b); e = [1.0]; nx = np.linalg.norm(xs)
    for k in range(maxit):
        x = cyc(x, b); r = np.linalg.norm(xs - x) / nx; e.append(r)
        if not np.isfinite(r) or r > 1e6 or r < tol: break
    return np.arange(len(e)) * W, np.array(e)
if __name__ == '__main__':
    m, part, nparts = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    for tag, fam, name, meth in CASES[part::nparts]:
        g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw)); xs = np.random.default_rng(11).standard_normal(A.shape[0])
        T, info = MT.twin_auto(A, meth); out = {'tw': hist(T.cycle, A, T.stats()['W'], xs)}
        kinds = ['E', 'blk'] + (['blkfull'] if meth == 'AIR' else []) + ['ff']; H = {}
        for kind in kinds:
            ml = MT.ml_full(A, meth, 50)
            if kind == 'blk': MT.set_blk(ml, meth)
            if kind == 'blkfull': MT.set_blk(ml, meth, full=True)
            if kind == 'ff': MT.set_ff(ml, meth)
            H[kind] = hist(MT.pyamg_cycle(ml), A, MT.ml_work(ml, meth, kind)['W'], xs)
        def score(h):          # (work to 1e-8 if reached, else inf; then the error reached at 1000 WU, the plotted range)
            w, e = h; i = np.flatnonzero(e <= 1e-8); fin = np.isfinite(e)
            if not fin.all() or e[fin][-1] >= 1e6: return (np.inf, np.inf)
            e1000 = np.exp(np.interp(1000.0, w, np.log(np.maximum(e, 1e-300)))) if w[-1] >= 1000 else (e[-1] if e[-1] <= 1e-8 else np.inf)
            return (w[i[0]] if len(i) else np.inf, e1000)
        bk = min(kinds, key=lambda k: score(H[k]))   # ML-E itself is a candidate
        out['E'] = H['E']; out['best'] = H[bk]
        L = max(len(v[0]) for v in out.values()); cols = []
        for key_ in ('tw', 'E', 'best'):
            w, e = out[key_]; w = np.r_[w, [np.nan] * (L - len(w))]; e = np.r_[e, [np.nan] * (L - len(e))]; cols += [w, e]
        with open('latex/data/hist_%s.dat' % tag, 'w') as f:
            f.write('# %s %s %s n=%d; best=%s; auto tol=%g\nwtw etw wE eE wB eB\n' % (meth, fam, name, A.shape[0], bk, info['tol']))
            for row in zip(*cols): f.write(' '.join('nan' if not np.isfinite(v) else '%.6g' % v for v in row) + '\n')
        print(tag, 'best', bk, 'tol', info['tol'], 'lens', [len(v[0]) for v in out.values()], flush=True)
