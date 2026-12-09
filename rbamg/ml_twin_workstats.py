import json, numpy as np, sys
for f in sys.argv[1:]:
    R = [json.loads(l) for l in open(f)]
    def best(o):
        ks = [k for k in ('E','blk','blkfull','ff') if k in o and 'rho' in o[k]]; return min(ks, key=lambda k: (o[k]['rho'], o[k]['W']))
    T = {k: [] for k in ('WE','WB','WT','ocE','ocB','ocT','itE','itB','itT','totE','totB','totT','dpwB','dpwT')}
    for o in R:
        e, b, t = o['E'], o[best(o)], o['tw']
        for p, s in (('E', e), ('B', b), ('T', t)):
            T['W'+p].append(s['W']); T['oc'+p].append(s['oc']); it = s['its'] if s.get('its') else np.inf; T['it'+p].append(it); T['tot'+p].append(s['W']*it)
        for p, s in (('B', b), ('T', t)): T['dpw'+p].append(-np.log10(max(min(s['rho'],0.9999999), 1e-16))/s['W'])
    A = {k: np.array(v) for k, v in T.items()}; md = lambda x: np.median(x[np.isfinite(x)]); n = len(R)
    print('##', f, n, 'cases')
    print('work per cycle W (nnz(A) units): median  E %.1f  E_best %.1f  E\' %.1f   range E\' %.1f-%.1f' % (md(A['WE']), md(A['WB']), md(A['WT']), A['WT'].min(), A['WT'].max()))
    print('W ratio E\'/E_best: median %.2f  range %.2f-%.2f' % (md(A['WT']/A['WB']), (A['WT']/A['WB']).min(), (A['WT']/A['WB']).max()))
    print('operator complexity: median E %.2f  E_best %.2f  E\' %.2f  max E\' %.2f' % (md(A['ocE']), md(A['ocB']), md(A['ocT']), A['ocT'].max()))
    print('cycles to 1e-8: median E %s  E_best %s  E\' %s ; capped/diverged (200 or none): E %d E_best %d E\' %d' % (md(A['itE']), md(A['itB']), md(A['itT']), (A['itE']>=200).sum(), (A['itB']>=200).sum(), (A['itT']>=200).sum()))
    r = A['totT']/A['totB']; fin = np.isfinite(A['totB'])
    print('total work to 1e-8: median E_best %.0f  E\' %.0f ; ratio E\'/E_best median %.2f, geo-mean %.2f, E\' cheaper on %d/%d; ratio quartiles %s' % (md(A['totB']), md(A['totT']), np.median(r[fin]), np.exp(np.mean(np.log(r[fin]))), (A['totT']<A['totB']).sum(), n, np.round(np.percentile(r[fin],[25,50,75]),2)))
    print('digits per unit work (-log10 rho / W): median E_best %.3f  E\' %.3f ; ratio median %.1fx' % (md(A['dpwB']), md(A['dpwT']), md(A['dpwT']/A['dpwB'])))
    for meth in ['RS','RSd','AIR','SA','UA','PW']:
        ix = [i for i, o in enumerate(R) if o['method']==meth]
        if ix: print('   %-4s W E_best %.1f E\' %.1f | oc E\' %.2f | cycles E_best %s E\' %s | work ratio median %.2f' % (meth, md(A['WB'][ix]), md(A['WT'][ix]), md(A['ocT'][ix]), md(A['itB'][ix]), md(A['itT'][ix]), np.median(r[ix])))
