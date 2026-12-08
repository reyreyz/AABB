import sys, json, numpy as np, warnings, emap as E, emap_problems as PP, emap_pwr_scaling as S
warnings.filterwarnings('ignore')
m = int(sys.argv[1])
for name, gen in S.PROBS:
    A = gen(m)
    for v, meth, r in (('PW', 'PW', {}), ('SA', 'SA', {}), ('PW twin k2 R1', 'PWr', S.TW), ('PW twin k4 PT', 'PWr', dict(S.TW, k=4, R='PT'))):
        o = E.run(A, meth, r, maxit=300); o.update(prob=name, m=m, v=v)
        open('results_pw_k4_all.jsonl', 'a').write(json.dumps(o) + '\n')
        print(m, name, v, 'OK ' if o.get('ok') else 'BAD', o.get('cyc'), 'WU %.0f oc %.2f' % (o.get('wu', 0), o.get('oc', 0)), flush=True)
