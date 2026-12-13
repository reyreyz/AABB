"""Multilevel V-cycle test of the strict theory cycle against the method as used and pyamg as shipped (sample of pairs).

Hierarchy: the method's (TwinML, local flow, coarse filter 0.005 'galerkin' (path on symmetric Galerkin levels only)); the strict variant keeps
the SAME P, R, A_l on every level and changes only the smoothing:
  used    line-block GS: pre (A f, Q f|b), post (Q b|f, A b);  AIR post (Q f, Q f, C f)
  strict  the baseline's T (pyamg's): symmetric pointwise GS on A before and after; AIR: fc_jacobi after (F, F, C Jacobi),
          plus pointwise GS sweeps on A_Q = Q^T A Q in the same places as in 'used' (the theory's CR sweeps)
  pyamg   pyamg's own solver (baseline P, R, T), as shipped
rho by power iteration, cycles to 1e-8 with random b; W per cycle in work units (in-place sweeps, as in TwinML.stats).
usage: python ml_theoryT.py out.jsonl m part nparts
"""
import sys, os, json, time, copy
import numpy as np, scipy.sparse as sp
import ml_twin as MT, ml_twin_run as R

csr = sp.csr_matrix
CASES = [('F1 aniso', 'eps1e+00 th0.00', 'RS'), ('F1 aniso', 'eps1e-04 th0.39', 'RS'), ('F1 aniso', 'eps1e-02 th0.39', 'SA'),
         ('F2 jump', 'lognormal c1e+02', 'UA'), ('F2 jump', 'checker c1e+02', 'AIR'), ('F1 aniso', 'eps1e-04 th0.39', 'AIR'),
         ('F3 convdiff', 'recirc eps1e-04', 'RS'), ('F3 convdiff', 'recirc eps1e+00', 'PW'), ('F5 heatflux', 'eps1e-03', 'RSd'),
         ('F4 transport', 'curved', 'AIR'), ('F4 transport', 'stagnation', 'AIR'), ('F4 transport', 'jump', 'AIR')]


class Strict(MT.TwinML):
    """same hierarchy, the baseline's pointwise T on A plus pointwise CR sweeps on A_Q"""
    def __init__(self, T):
        self.__dict__.update({k: v for k, v in T.__dict__.items() if k != 'L'}); self.L = []
        for lv0 in T.L:
            lv = dict(lv0); A_ = lv['A']
            lv['sa'] = MT.line_solver(A_, theta=2.0); lv['sq'] = MT.line_solver(lv['AQ'], theta=2.0)   # pointwise GS
            if self.meth == 'AIR':
                C = lv['C']; F = np.setdiff1d(np.arange(A_.shape[0]), C); lv['F'] = F
                lv['Dinv'] = 1.0 / A_.diagonal(); lv['pre'] = []; lv['post'] = [('q', 'f'), ('q', 'f'), ('J', 'F'), ('J', 'F'), ('J', 'C')]
            else:
                symGS = [('a', 'f'), ('a', 'b')]                       # pyamg: gauss_seidel sweep='symmetric'
                if lv['sym']: lv['pre'], lv['post'] = symGS + [('q', 'f')], [('q', 'b')] + symGS
                else: lv['pre'], lv['post'] = symGS + [('q', 'b')], [('q', 'f')] + symGS
            self.L.append(lv)

    def _sm(self, lv, op, x, b):
        kind, d = op
        if kind == 'J':                                             # Jacobi (omega = 1) on the F or C rows, as fc_jacobi
            idx = lv['F'] if d == 'F' else lv['C']; r = b - lv['A'] @ x; x = x.copy(); x[idx] += lv['Dinv'][idx] * r[idx]; return x
        return super()._sm(lv, op, x, b)

    def work(self):
        n0 = self.L[0]['A'].nnz; W = float(self.Acoarse.nnz)
        for lv in self.L:
            A_ = lv['A']; W += A_.nnz + lv['P'].nnz + lv['R'].nnz; rn = np.diff(A_.indptr)
            for kind, d in lv['pre'] + lv['post']:
                if kind == 'a': W += MT.sweep_cost(A_, lv['sa'])
                elif kind == 'q': W += MT.sweep_cost(A_, lv['sq'], lv['Q'])
                else: W += rn[lv['F'] if d == 'F' else lv['C']].sum()
        return W / n0


if __name__ == '__main__':
    out, m, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    done = {(d['fam'], d['prob'], d['method'], d['m']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
    for fam, name, meth in CASES[part::nparts]:
        if (fam, name, meth, m) in done: continue
        g, kw = R.G[fam][name]; A = csr(g(m, **kw)); o = dict(fam=fam, prob=name, method=meth, m=m, n=A.shape[0])
        t0 = time.time()
        try:
            T = MT.TwinML(A, meth, max_coarse=50, local=True, afilt=0.005, fmode='galerkin')
            o['used'] = dict(W=T.stats()['W'], levels=len(T.L) + 1); o['used']['rho'], o['used']['its'] = MT.measure(T.cycle, A, it=80)
            S = Strict(T); o['strict'] = dict(W=S.work()); o['strict']['rho'], o['strict']['its'] = MT.measure(S.cycle, A, it=80)
        except Exception as ex: o['err'] = repr(ex)[:200]
        try:
            ml = MT.ml_full(A, meth, 50); st = MT.ml_work(ml, meth, 'E')
            o['pyamg'] = dict(W=st['W']); o['pyamg']['rho'], o['pyamg']['its'] = MT.measure(MT.pyamg_cycle(ml), A, it=80)
        except Exception as ex: o['err_pyamg'] = repr(ex)[:200]
        o['t'] = time.time() - t0
        with open(out, 'a') as fh: fh.write(json.dumps(o) + '\n')
        print(json.dumps(o), flush=True)
