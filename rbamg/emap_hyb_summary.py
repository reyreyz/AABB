"""Summary of the hybrid sweep: per problem, best literature E (any method) vs best twin (any C/F method or PWr)."""
import json, sys, collections
fn = sys.argv[1]; rows = [json.loads(l) for l in open(fn)]
TW = ('tw E k2 R1 post', 'tw JG', 'tw FGS'); CFm = ('RS', 'AIR', 'RSd', 'PWr')
probs = []; [probs.append((r['fam'], r['prob'])) for r in rows if (r['fam'], r['prob']) not in probs]
wu = lambda r: r['wu'] if r.get('ok') else float('inf')
print('| family | problem | best E (method) | best twin (method, rung) | gain vs best E | per-method gains (E->twin) |')
print('|---|---|---|---|---|---|')
gains = []
for f, p in probs:
    R = [r for r in rows if r['fam'] == f and r['prob'] == p]
    Es = [r for r in R if r['rung'] == 'E' and r['method'] in ('RS', 'AIR', 'RSd', 'PW', 'SA')]
    Ts = [r for r in R if r['rung'] in TW and r['method'] in CFm]
    bE = min(Es, key=wu); bT = min(Ts, key=wu)
    per = []
    for meth in ('RS', 'AIR', 'RSd'):
        e = [r for r in R if r['method'] == meth and r['rung'] == 'E']; t = [r for r in R if r['method'] == meth and r['rung'] in TW]
        if e and t:
            e = e[0]; t = min(t, key=wu)
            per.append('%s %s' % (meth, ('%.1f' % (wu(e) / wu(t))) if wu(t) < float('inf') and wu(e) < float('inf') else ('rescue' if wu(t) < float('inf') else ('-' if wu(e) == float('inf') else 'lost'))))
    pe = [r for r in R if r['method'] == 'PW' and r['rung'] == 'E']; pt = [r for r in R if r['method'] == 'PWr' and r['rung'] in TW]
    if pe and pt:
        pe = pe[0]; pt = min(pt, key=wu)
        per.append('PW %s' % (('%.1f' % (wu(pe) / wu(pt))) if wu(pt) < float('inf') and wu(pe) < float('inf') else ('rescue' if wu(pt) < float('inf') else ('-' if wu(pe) == float('inf') else 'lost'))))
    g = wu(bE) / wu(bT) if wu(bT) < float('inf') else 0
    gains.append(g)
    fmt = lambda r: ('%d/%.0f %s' % (r['cyc'], r['wu'], r['method'])) if r.get('ok') else 'none'
    print('| %s | %s | %s | %s | %s | %s |' % (f, p, fmt(bE), fmt(bT) + (' ' + bT['rung'] if bT.get('ok') else ''),
          ('%.2f' % g) if g < float('inf') else 'rescue', ', '.join(per)))
import numpy as np
g = np.array([x for x in gains if np.isfinite(x) and x > 0])
print('\nproblems: %d; twin better than the best literature E on %d; >=1.5x on %d; >=2x on %d; worse on %d; rescues %d' % (
    len(gains), (g > 1).sum(), (g >= 1.5).sum(), (g >= 2).sum(), (g < 1).sum(), sum(1 for x in gains if not np.isfinite(x))))
