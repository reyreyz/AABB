"""PW twin flow length k at m=512 (heat flux; aligned aniso) - does k=4/6 restore the rescue?"""
import sys, json, numpy as np, warnings, emap as E, emap_problems as PP, emap_pwr_scaling as S
warnings.filterwarnings('ignore')
m = int(sys.argv[1])
for name, A in (('heatflux', PP.heatflux(m, eps=1e-6)), ('aniso4', PP.aniso(m, eps=1e-4, theta=0.0))):
    for k in (4, 6):
        o = E.run(A, 'PWr', dict(S.TW, k=k), maxit=300); o.update(prob=name, m=m, k=k)
        open('results_emap_pwk.jsonl', 'a').write(json.dumps(o) + '\n')
        print(m, name, 'k=%d' % k, 'OK ' if o.get('ok') else 'BAD', o.get('cyc'), 'WU %.0f oc %.2f' % (o.get('wu', 0), o.get('oc', 0)), flush=True)
