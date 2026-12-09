"""Executed-operation work per cycle (W, nnz(A_0) units) for the scaling study: twin rebuilt at the stored auto tolerance
(so it is the hierarchy whose rho / its are stored), baselines E, blk, ff.  usage: python wops_scal.py out.jsonl part nparts"""
import sys, os, json, scipy.sparse as sp, ml_twin as MT, ml_twin_run as R
out, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
done = {(d['fam'], d['prob'], d['method'], d['m']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
D = sorted((json.loads(l) for l in open('results_ml_scaling_auto.jsonl')), key=lambda d: (d['m'], d['method'], d['prob']))
for d in D[part::nparts]:
    key = (d['fam'], d['prob'], d['method'], d['m'])
    if key in done: continue
    g, kw = R.G[d['fam']][d['prob']]; A = sp.csr_matrix(g(d['m'], **kw)); meth = d['method']; tol = d['tw']['auto']['tol']
    T = MT.TwinML(A, meth, max_coarse=50, local=True, afilt=tol, fmode='path'); st = T.stats()
    o = dict(fam=d['fam'], prob=d['prob'], method=meth, m=d['m'], tw=dict(W=st['W'], Wnom=st['Wnom'], tol=tol, oc=st['oc'], oc_stored=d['tw']['oc']))
    for kind in ['E', 'blk', 'ff']:
        ml = MT.ml_full(A, meth, 50)
        if kind == 'blk': MT.set_blk(ml, meth)
        if kind == 'ff': MT.set_ff(ml, meth)
        w = MT.ml_work(ml, meth, kind); o[kind] = dict(W=w['W'], Wexec=w['Wexec'], Wnom=w['Wnom'])
    with open(out, 'a') as f: f.write(json.dumps(o) + '\n')
    print(key, {k: (round(v['Wnom'], 1), round(v['W'], 1)) for k, v in o.items() if isinstance(v, dict)}, 'oc %.3f/%.3f' % (st['oc'], d['tw']['oc']), flush=True)
