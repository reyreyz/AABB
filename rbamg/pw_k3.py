import sys, numpy as np, warnings, emap as E, emap_problems as PP, emap_pwr_scaling as S
warnings.filterwarnings('ignore')
m = int(sys.argv[1])
for name, A in (('aniso4', PP.aniso(m, eps=1e-4, theta=0.0)), ('heatflux', PP.heatflux(m, eps=1e-6))):
    for lab, r in (('k4 R1 kb', dict(S.TW, k=4, kback=1)), ('k6 PT kb', dict(S.TW, k=6, R='PT', kback=1)), ('k4 PT kb', dict(S.TW, k=4, R='PT', kback=1))):
        o = E.run(A, 'PWr', r, maxit=300)
        print(m, name, lab, 'OK ' if o.get('ok') else 'BAD', o.get('cyc'), 'WU %.0f oc %.2f' % (o.get('wu', 0), o.get('oc', 0)), o.get('err', ''), flush=True)
