"""When does E -> E' pay off?  Gain of the twin (C/F: 'tw JG', PW: PWr 'tw FGS') vs how hard E finds the problem
(E's cycle count to 1e-8), over the hybrid sweeps.  usage: python emap_rule.py files..."""
import json, sys, numpy as np
for fn in sys.argv[1:]:
    rows = [json.loads(l) for l in open(fn)]; pts = []
    keys = set((r['fam'], r['prob']) for r in rows)
    for meth, tm, rung in (('RS', 'RS', 'tw JG'), ('AIR', 'AIR', 'tw JG'), ('RSd', 'RSd', 'tw JG'), ('PW', 'PWr', 'tw FGS')):
        for key in keys:
            e = [r for r in rows if (r['fam'], r['prob']) == key and r['method'] == meth and r['rung'] == 'E']
            t = [r for r in rows if (r['fam'], r['prob']) == key and r['method'] == tm and r['rung'] == rung]
            if e and t: pts.append((e[0]['cyc'] if e[0]['ok'] else 999, e[0]['ok'], t[0]['ok'], e[0].get('wu', 0) / max(t[0].get('wu', 1), 1e-9)))
    print(fn)
    for lo, hi in ((0, 10), (10, 15), (15, 25), (25, 50), (50, 1000)):
        S = [p for p in pts if lo <= p[0] < hi]
        both = [p[3] for p in S if p[1] and p[2]]; resc = sum(1 for p in S if not p[1] and p[2]); lost = sum(1 for p in S if p[1] and not p[2]); none = sum(1 for p in S if not p[1] and not p[2])
        print('  E cycles [%3d,%4d): n=%2d | both converge %2d, twin cheaper %2d, median gain %.2f | rescues %2d | twin fails %2d | both fail %2d' % (
            lo, hi, len(S), len(both), sum(1 for g in both if g > 1), np.median(both) if both else 0, resc, lost, none))
