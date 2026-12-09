"""Pick one twin rule per (method, symmetric?) and report losses vs E_best = min(E as shipped, E_ff, E_blk[, E_blkfull])."""
import sys, json, collections
TOL = 2e-3
def load(f):
    try: return {(r['fam'], r['prob'], r['method']): r for r in map(json.loads, open(f)) if 'err' not in r}
    except FileNotFoundError: return {}
rows = []
for suf in ('m32', 'm12_3d'):
    ff, bk, pb, mx = (load('results_twogrid_%s_%s.jsonl' % (k, suf)) for k in ('ff', 'blk', 'pb', 'mix'))
    for k in bk:
        if k not in pb or k[2] in ('RS', 'RSd') or k not in mx: continue
        a, b, c, d = ff.get(k, {}), bk[k], pb[k], mx[k]
        Es = [b['rhoE'], b['rhoE_blk']] + ([a['rhoE_ff']] if 'rhoE_ff' in a else []) + ([c['rhoE_blkfull']] if 'rhoE_blkfull' in c else [])
        r = dict(key=k, suf=suf, sym=d['sym'], E=b['rhoE'], Eb=min(Es), qblk=b['rho_twblk'], pblk=c['rho_twpb'])
        if 'rho_tw' in a: r['pt'] = a['rho_tw']
        r.update({kk[4:]: v for kk, v in d.items() if kk.startswith('rho_')}); rows.append(r)
for meth in ('AIR', 'SA', 'UA', 'PW'):
    for sym in (True, False):
        R = [r for r in rows if r['key'][2] == meth and r['sym'] == sym]
        if not R: continue
        rules = sorted({k for r in R for k in r if k not in ('key', 'suf', 'sym', 'E', 'Eb')})
        print('\n%s sym=%s (%d problems)' % (meth, sym, len(R)))
        for rule in rules:
            v = [(r[rule], r) for r in R if rule in r]
            w = [(r['key'][1][:18], round(r['Eb'], 3), round(x, 3)) for x, r in v if x > r['Eb'] + TOL]
            b = sum(x < r['Eb'] - TOL for x, r in v)
            gm = __import__('numpy').exp(__import__('numpy').mean([__import__('numpy').log(max(x, 1e-3) / max(r['Eb'], 1e-3)) for x, r in v]))
            print('  %-5s better %2d/%2d worse %d  geo-mean ratio %.2f  %s' % (rule, b, len(v), len(w), gm, w[:4]))
