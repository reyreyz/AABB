"""Injective vs non-injective duals for the strongest E -> E' cases.
usage: python emap_duals.py out.jsonl ms"""
import sys, json, time, warnings
import emap as E
from emap_cases import CASES
warnings.filterwarnings('ignore')
B = E.LADDER['tw E k2 R1 post']
VARIANTS = [('E', {}), ('twin inj', B),
            ('twin ls', dict(B, dual='ls')), ('twin pg', dict(B, dual='pg')),
            ('twin ls reproj', dict(B, dual='ls', reproj=1)), ('twin pg reproj', dict(B, dual='pg', reproj=1)),
            ('twin ls nodrop', dict(B, dual='ls', drop=0.0)), ('twin pg nodrop', dict(B, dual='pg', drop=0.0))]
out, ms = sys.argv[1], list(map(int, sys.argv[2].split(',')))
for m in ms:
    for key, title, meth, gen, par in CASES:
        A = gen(m, **par)
        for v, rung in VARIANTS:
            if 'nodrop' in v and m > 64: continue
            t0 = time.time(); r = E.run(A, meth, rung, maxit=150)
            r.update(case=key, method=meth, m=m, n=A.shape[0], v=v, t=time.time() - t0)
            open(out, 'a').write(json.dumps(r) + '\n')
            print('%-13s %4d %-15s %-5s %4s %6.0f oc=%.2f %s' % (key, m, v, r.get('ok'), r.get('cyc'), r.get('wu', 0), r.get('oc', 0), r.get('err', '')), flush=True)
