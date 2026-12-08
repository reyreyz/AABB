import sys, numpy as np, warnings, emap as E, emap_problems as PP
warnings.filterwarnings('ignore')
m = int(sys.argv[1]); JG = E.LADDER['tw JG']
cases = [('aligned aniso 1e-4', lambda: PP.aniso(m, eps=1e-4, theta=0.0)), ('aligned aniso 1e-2', lambda: PP.aniso(m, eps=1e-2, theta=0.0)),
         ('heat flux', lambda: PP.heatflux(m, eps=1e-6)), ('rot aniso', lambda: PP.aniso(m, eps=1e-2, theta=np.pi / 8))]
for name, g in cases:
    A = g()
    for meth, lab, r in (('RS', 'E', {}), ('RS', 'tw JG', JG), ('RS+cr', 'tw JG', JG), ('RS+cr', 'tw JG PT', dict(JG, R='PT'))):
        o = E.run(A, meth, r, maxit=200)
        print(m, name, meth, lab, 'OK ' if o.get('ok') else 'BAD', o.get('cyc'), 'WU %.0f oc %.2f' % (o.get('wu', 0), o.get('oc', 0)), o.get('err', ''), flush=True)
