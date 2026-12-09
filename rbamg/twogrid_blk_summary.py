"""summary of twogrid_blk results: E' (fixed per-method rule) vs E as shipped and vs E with matched sweeps"""
import sys, json
TOL = 2e-3; M = ['RS', 'RSd', 'AIR', 'SA', 'UA', 'PW']
for f in sys.argv[1:]:
    R = [json.loads(l) for l in open(f)]; R = [r for r in R if 'rho_twblk' in r and 'rhoE_blk' in r]
    print('\n### %s  (%d pairs)' % (f, len(R)))
    for ref in ('rhoE', 'rhoE_blk'):
        b = t = 0; w = []
        for r in R:
            d = r['rho_twblk'] - r[ref]
            if d < -TOL: b += 1
            elif d > TOL: w.append('%s %s %s: %.3f -> %.3f' % (r['fam'], r['prob'], r['method'], r[ref], r['rho_twblk']))
            else: t += 1
        print("E' vs %-8s better %3d  tie %3d  worse %3d" % ('E' if ref == 'rhoE' else 'E_blk', b, t, len(w)))
        for x in w: print('      worse:', x)
    print('\ncells: rho_E / rho_E_blk / rho_E\'  (bold E\' where better than both)\n')
    print('| family | problem | ' + ' | '.join(M) + ' |\n|' + '---|' * (len(M) + 2))
    probs = list(dict.fromkeys((r['fam'], r['prob']) for r in R)); D = {(r['fam'], r['prob'], r['method']): r for r in R}
    for fam, p in probs:
        c = []
        for m in M:
            r = D.get((fam, p, m))
            if r is None: c.append(''); continue
            tw = '%.2f' % r['rho_twblk']
            if r['rho_twblk'] < min(r['rhoE'], r['rhoE_blk']) - TOL: tw = '**%s**' % tw
            c.append('%.2f / %.2f / %s' % (r['rhoE'], r['rhoE_blk'], tw))
        print('| %s | %s | %s |' % (fam, p, ' | '.join(c)))
