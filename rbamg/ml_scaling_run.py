"""Scaling study (is it O(n)?): multilevel E' (O(n) local-subdomain flow setup) vs ML-E (as shipped) and ML-E_blk at m = 32, 64, 128, 256 (2D, n = m^2).
Per solver: setup time, per-level sizes and nnz, operator/grid complexity, work per cycle W, V-cycle factor rho, cycles to 1e-8, solve time.
usage: python ml_scaling_run.py out.jsonl m part nparts [afilt]   (env FMODE=path|galerkin, EXTRA=1|only adds/uses the AIR extra pairs)
  with afilt > 0: only the twin, with coarse filtering at tol afilt ('path' lumping; 'strong' for nonsymmetric levels)"""
import sys, os, json, time, numpy as np, scipy.sparse as sp, ml_twin as MT, ml_twin_run as R

CASES = [('F1 aniso', 'eps1e+00 th0.00', 'RS'), ('F1 aniso', 'eps1e+00 th0.00', 'PW'),          # Poisson sanity checks
         ('F3 convdiff', 'recirc eps1e-04', 'RS'), ('F1 aniso', 'eps1e-04 th0.39', 'RS'), ('F5 heatflux', 'eps1e-03', 'RSd'),
         ('F2 jump', 'checker c1e+02', 'AIR'), ('F1 aniso', 'eps1e-04 th0.39', 'AIR'),
         ('F1 aniso', 'eps1e-02 th0.39', 'SA'), ('F2 jump', 'lognormal c1e+02', 'UA'), ('F3 convdiff', 'recirc eps1e+00', 'PW')]

EXTRA = [('F1 aniso', 'eps1e-04 th0.00', 'AIR'), ('F2 jump', 'checker c1e+06', 'AIR'), ('F1 aniso', 'eps1e-02 th0.00', 'AIR'),
         ('F2 jump', 'lognormal c1e+06', 'AIR'), ('F2 jump', 'layers c1e+02', 'AIR')]   # AIR pairs where the filter choice matters
FMODE = os.environ.get('FMODE', 'path')          # coarse filter: 'path' (path on symmetric levels, strong otherwise) or 'galerkin'
if os.environ.get('EXTRA') == '1': CASES = CASES + EXTRA
if os.environ.get('EXTRA') == 'only': CASES = EXTRA

def timed_measure(cyc, A, it=80):
    t = time.time(); rho, its = MT.measure(cyc, A, it=it); dt = time.time() - t
    return rho, its, dt / (it + (its or 200))                       # seconds per cycle (power iterations + solve)

if __name__ == '__main__':
    out, m, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); MC = 50
    AUTO = len(sys.argv) > 5 and sys.argv[5] == 'auto'; AF = 0.0 if AUTO or len(sys.argv) <= 5 else float(sys.argv[5])
    done = {(d['fam'], d['prob'], d['method'], d['m']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
    SEL = os.environ.get('CASESEL')
    cases = [c for c in CASES if not SEL or ('%s|%s|%s' % c) in SEL.split(';')]
    for fam, name, meth in cases[part::nparts]:
        if (fam, name, meth, m) in done: continue
        g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw)); o = dict(fam=fam, prob=name, method=meth, m=m, n=A.shape[0], nnzA=A.nnz)
        try:
            t = time.time()
            if AUTO: T, info = MT.twin_auto(A, meth, max_coarse=MC)
            else: T = MT.TwinML(A, meth, max_coarse=MC, local=True, afilt=AF, fmode=FMODE)
            ts = time.time() - t; st = T.stats()
            if AUTO: st['auto'] = info
            st['setup'] = ts; st['sizes'] = [lv['A'].shape[0] for lv in T.L] + [T.Acoarse.shape[0]]
            st['nnz'] = [lv['A'].nnz for lv in T.L] + [T.Acoarse.nnz]; st['nnzP'] = [lv['P'].nnz for lv in T.L]
            st['rho'], st['its'], st['tcyc'] = timed_measure(T.cycle, A); o['tw'] = st
        except Exception as ex: o['tw'] = dict(err=repr(ex)[:150])
        if AF > 0 or AUTO: o['afilt'] = 'auto' if AUTO else AF; o['fmode'] = FMODE
        for kind in (() if AF > 0 or AUTO or os.environ.get('NOBASE') == '1' else ('E', 'blk')):
            try:
                t = time.time(); ml = MT.ml_full(A, meth, MC)
                if kind == 'blk': MT.set_blk(ml, meth)
                ts = time.time() - t; st = MT.ml_work(ml, meth, kind); st['setup'] = ts
                st['sizes'] = [l.A.shape[0] for l in ml.levels]; st['nnz'] = [l.A.nnz for l in ml.levels]
                st['rho'], st['its'], st['tcyc'] = timed_measure(MT.pyamg_cycle(ml), A); o[kind] = st
            except Exception as ex: o[kind] = dict(err=repr(ex)[:150])
        open(out, 'a').write(json.dumps(o) + '\n')
        print(json.dumps({k: ({kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk not in ('sizes', 'nnz', 'nnzP')} if isinstance(v, dict) else v) for k, v in o.items()}), flush=True)
