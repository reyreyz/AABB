import sys, numpy as np, warnings, emap as E, emap_problems as PP, emap_pwr_scaling as S
warnings.filterwarnings('ignore')
m = int(sys.argv[1]); A = PP.heatflux3d_fe(m, eps=1e-6)
for meth, lab, r in (('RS', 'E', {}), ('SA', 'E', {}), ('PW', 'E', {}), ('AIR', 'E', {}), ('RS', 'tw JG', E.LADDER['tw JG']), ('AIR', 'tw JG', E.LADDER['tw JG']),
                     ('RSd', 'tw JG', E.LADDER['tw JG']), ('PWr', 'PW tw k4 PT', dict(S.TW, k=4, R='PT'))):
    o = E.run(A, meth, r, maxit=300)
    print(m, meth, lab, 'OK ' if o.get('ok') else 'BAD', o.get('cyc'), 'WU %.0f oc %.2f' % (o.get('wu', 0), o.get('oc', 0)), o.get('err', ''), flush=True)
