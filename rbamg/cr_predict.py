"""a-priori predictor: symmetric F-GS CR rate on E's split vs the measured twin convergence factor (m=64 sweep)"""
import json, sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, warnings, emap as E, emap_problems as PP
warnings.filterwarnings('ignore')
src, m, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
R = [json.loads(l) for l in open(src)]
tw = {}
for r in R:
    if r.get('rung') in ('tw JG', 'tw FGS') and r.get('method') in ('RS', 'RSd', 'AIR', 'PWr'):
        key = (r['fam'], r['prob'], r['method'])
        if r.get('ok') and r.get('rho') is not None: tw[key] = min(tw.get(key, 9.9), r['rho'])
        else: tw.setdefault(key, 9.9)
gens = {(f, name): (g, kw) for f, L in PP.FAMILIES.items() for name, g, kw in L}
done = set()
try: done = {(d['fam'], d['prob'], d['method']) for d in map(json.loads, open(out))}
except FileNotFoundError: pass
for key in sorted(tw):
    if key in done or (key[0], key[1]) not in gens: continue
    g, kw = gens[(key[0], key[1])]
    try:
        A = g(m, **kw); e = E.setup_E(A, key[2]); n = A.shape[0]; F = np.setdiff1d(np.arange(n), e['C']); Aff = sp.csr_matrix(A[F][:, F])
        Lo, Up = sp.tril(Aff, format='csr'), sp.triu(Aff, format='csr')
        G = lambda x: (lambda y: y - sla.spsolve_triangular(Up, Aff @ y, lower=False))(x - sla.spsolve_triangular(Lo, Aff @ x, lower=True))
        cr = abs(sla.eigs(sla.LinearOperator(Aff.shape, matvec=G, dtype=float), k=1, which='LM', tol=1e-3, maxiter=2000, return_eigenvectors=False)[0])
    except Exception as ex: cr = float('nan')
    o = dict(fam=key[0], prob=key[1], method=key[2], cr=float(cr), nF=float(len(F) / n), twin_rho=tw[key])
    open(out, 'a').write(json.dumps(o) + '\n'); print(o, flush=True)
