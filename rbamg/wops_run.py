"""Executed-operation work per cycle (W: efficient in-place implementation; Wexec: as executed; Wnom: old 1-nnz-per-sweep; nnz(A_0) units) for the 24-case comparison: twin_auto and every baseline kind.
Setup only (rho / its are unchanged and come from the existing results files).  usage: python wops_run.py out.jsonl m part nparts"""
import sys, os, json, numpy as np, scipy.sparse as sp, ml_twin as MT, ml_twin_run as R
out, m, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
done = {(d['fam'], d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
for fam, name, meth in R.CASES[part::nparts]:
    if (fam, name, meth) in done: continue
    g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw)); o = dict(fam=fam, prob=name, method=meth, m=m)
    try:
        T, info = MT.twin_auto(A, meth); st = T.stats(); o['tw'] = dict(W=st['W'], Wexec=st['Wexec'], Wnom=st['Wnom'], tol=info['tol'])
    except Exception as ex: o['tw'] = dict(err=repr(ex))
    for kind in ['E', 'blk'] + (['blkfull'] if meth == 'AIR' else []) + ['ff']:
        ml = MT.ml_full(A, meth, 50)
        if kind == 'blk': MT.set_blk(ml, meth)
        if kind == 'blkfull': MT.set_blk(ml, meth, full=True)
        if kind == 'ff': MT.set_ff(ml, meth)
        w = MT.ml_work(ml, meth, kind); o[kind] = dict(W=w['W'], Wexec=w['Wexec'], Wnom=w['Wnom'])
    with open(out, 'a') as f: f.write(json.dumps(o) + '\n')
    print(fam, name, meth, {k: (round(v['Wnom'], 1), round(v['W'], 1)) for k, v in o.items() if isinstance(v, dict) and 'W' in v}, flush=True)
