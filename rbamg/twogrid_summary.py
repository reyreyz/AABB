"""summary: rho(E) vs rho(E') for each E' definition; 'best complement' = min over r0/rall for aggregation"""
import json, sys, numpy as np
M = ['RS', 'RSd', 'AIR', 'SA', 'UA', 'PW']
def twin(r, smo, kinds=None):
    ks = kinds or (['cf'] if r['method'] in ('RS', 'RSd', 'AIR') else ['r0', 'rall'])
    v = [r.get('rho_%s_%s' % (k, smo)) for k in ks if r.get('rho_%s_%s' % (k, smo)) is not None]
    return min(v) if v else None
for f in sys.argv[1:]:
    R = [json.loads(l) for l in open(f) if 'err' not in l]; print('\n### ' + f)
    for smo, lab in (('projE', "E' = E(P*, R*, (I - P* Phi) M_E)  [E's own smoother, projected]"), ('proj', "E' with projected GS sweeps"), ('Q', "E' with GS on A_Q")):
        b = t = w = 0; worst = []
        for r in R:
            T = twin(r, smo)
            if T is None: continue
            if T < r['rhoE'] - 2e-3: b += 1
            elif T > r['rhoE'] + 2e-3: w += 1; worst.append('%s %s %s: %.3f -> %.3f' % (r['fam'], r['prob'], r['method'], r['rhoE'], T))
            else: t += 1
        print('%-75s better %3d  tie %3d  worse %3d' % (lab, b, t, w))
        for x in worst: print('      worse:', x)
    print('\n| family | problem | ' + ' | '.join(M) + ' |\n|---|---|' + '---|' * 6)
    rows = {}
    for r in R:
        T = twin(r, 'projE'); rows.setdefault((r['fam'], r['prob']), {})[r['method']] = '%.2f / %s' % (r['rhoE'], ('**%.2f**' if T < r['rhoE'] - 2e-3 else '%.2f') % T)
    for k, v in rows.items(): print('| %s | %s | ' % k + ' | '.join(v.get(mm, '') for mm in M) + ' |')
