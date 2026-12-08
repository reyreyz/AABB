import json, numpy as np, warnings, emap as E, emap_problems as PP, emap_pwr_scaling as S
warnings.filterwarnings('ignore')
m = 512; A = PP.aniso(m, eps=1e-2, theta=np.pi / 8)
for v, meth, r in (('SA', 'SA', {}), ('PW twin k4 PT', 'PWr', dict(S.TW, k=4, R='PT')), ('PW', 'PW', {})):
    o = E.run(A, meth, r, maxit=300); o.update(prob='aniso2', m=m, v=v)
    open('results_pw_k4_all.jsonl', 'a').write(json.dumps(o) + '\n')
    print(m, 'aniso2', v, 'OK ' if o.get('ok') else 'BAD', o.get('cyc'), 'WU %.0f oc %.2f' % (o.get('wu', 0), o.get('oc', 0)), flush=True)
