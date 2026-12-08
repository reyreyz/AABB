"""C/F hybrid twin (tw JG) flow length k: k=2 (default) vs 4 vs 6"""
import sys, numpy as np, warnings, emap as E, emap_problems as PP
warnings.filterwarnings('ignore')
m = int(sys.argv[1]); JG = E.LADDER['tw JG']
for name, meth, A in (('heat flux', 'RS', PP.heatflux(m, eps=1e-6)), ('heat flux', 'AIR', PP.heatflux(m, eps=1e-6)),
                      ('rot aniso', 'RS', PP.aniso(m, eps=1e-2, theta=np.pi / 8)), ('stagnation', 'RS', PP.transport(m, kind='stagnation'))):
    for k in (2, 4, 6):
        o = E.run(A, meth, dict(JG, k=k), maxit=300)
        print(m, name, meth, 'k=%d' % k, 'OK ' if o.get('ok') else 'BAD', o.get('cyc'), 'WU %.0f oc %.2f' % (o.get('wu', 0), o.get('oc', 0)), o.get('err', ''), flush=True)
