"""Re-time the setup of multilevel E' (twin_auto) for the scaling study after the O(n) fixes (strong_labels grouping,
_sub submatrix extraction); sequential, nothing else running, best of `reps`.  usage: python setup_time_run.py out.jsonl [reps]"""
import sys, os, json, time, scipy.sparse as sp, ml_twin as MT, ml_twin_run as R, ml_scaling_run as S
out = sys.argv[1]; reps = int(sys.argv[2]) if len(sys.argv) > 2 else 2
done = {(d['fam'], d['prob'], d['method'], d['m']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
for m in (32, 64, 128, 256):
    for fam, name, meth in S.CASES:
        if (fam, name, meth, m) in done: continue
        g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw)); ts = []
        for _ in range(reps):
            t = time.time(); T, info = MT.twin_auto(A, meth, max_coarse=50); ts.append(time.time() - t)
        o = dict(fam=fam, prob=name, method=meth, m=m, setup=min(ts), tol=info['tol'], oc=T.stats()['oc'])
        open(out, 'a').write(json.dumps(o) + '\n'); print(json.dumps(o), flush=True)
