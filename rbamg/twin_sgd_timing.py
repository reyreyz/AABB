"""Seconds per SGD step vs n (S2, 4 probes, k=2, distance-2 pattern): demonstrates O(n) cost per step.
usage: python twin_sgd_timing.py out.jsonl prob m1,m2,..."""
import sys, json, time, numpy as np; sys.path.insert(0, '/home/user/AABB/rbamg')
from twin_sgd import TwinE, adam
from twin_sgd_check import setup
if __name__ == '__main__':
    out, prob, ms = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(',')]
    for m in ms:
        t0 = time.time(); A0, C, F, pat, W0 = setup(prob, m); T = TwinE(A0, F, C, pat, W0, k=2); tset = time.time() - t0
        for kind in ('S2', 'S4'):
            adam(T, T.th0, kind=kind, steps=2, probes=4, verbose=False)               # compile
            _, h, s = adam(T, T.th0, kind=kind, steps=10, probes=4, lr=0.05, verbose=False)
            row = dict(prob=prob, m=m, n=T.n, nnzA=int(A0.nnz), nnzW=len(T.w0), kind=kind, s_per_step=s, setup=tset)
            with open(out, 'a') as f: f.write(json.dumps(row) + '\n')
            print('%-16s m=%4d n=%8d |S|=%8d %s  %.3f s/step  (%.2e s/step/n)' % (prob, m, T.n, len(T.w0), kind, s, s / T.n), flush=True)
