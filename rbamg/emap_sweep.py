"""Sweep: problem families x literature methods E x ladder rungs (emap.LADDER); one JSON row per run.
usage: python emap_sweep.py out.jsonl m [families] [methods]"""
import sys, json, time, warnings
import emap as E, emap_problems as PP
warnings.filterwarnings('ignore')
out, m = sys.argv[1], int(sys.argv[2])
fams = sys.argv[3].split(',') if len(sys.argv) > 3 and sys.argv[3] else list(PP.FAMILIES)
meths = sys.argv[4].split(',') if len(sys.argv) > 4 else ['RS', 'SA', 'AIR', 'RN', 'RSd']
rungs = sys.argv[5].split('|') if len(sys.argv) > 5 else list(E.LADDER)
for f in fams:
    for lab, gen, par in PP.FAMILIES[f]:
        A = gen(m, **par)
        for meth in meths:
            for rn in rungs:
                rung = E.LADDER[rn]
                t0 = time.time(); r = E.run(A, meth, rung)
                r.update(fam=f, prob=lab, m=m, n=A.shape[0], method=meth, rung=rn, t=time.time() - t0)
                open(out, 'a').write(json.dumps(r) + '\n')
            print(f, lab, meth, 'done', flush=True)
