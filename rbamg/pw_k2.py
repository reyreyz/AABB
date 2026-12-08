import numpy as np, warnings, emap as E, emap_problems as PP, emap_pwr_scaling as S
warnings.filterwarnings('ignore')
for m in (64, 128):
    A = PP.aniso(m, eps=1e-4, theta=0.0)
    for k in (2, 3, 4, 6):
        for ml in (1, 12):
            try:
                levs, lu, Ac = E.build(A, 'PWr', dict(S.TW, k=k, safe=1), maxlev=ml)
                mx = [float(abs(L.P).max()) for L in levs]
                print(m, 'k=%d levels=%d' % (k, len(levs) + 1), 'max|P| per level', ' '.join('%.2g' % v for v in mx), flush=True)
            except Exception as ex: print(m, k, ml, repr(ex)[:80])
