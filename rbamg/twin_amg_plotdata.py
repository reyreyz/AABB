"""scaling.jsonl -> latex/pgfplots/data/
     tw_<case>_<variant>.dat      n WU cyc WUcyc oc gain gainlb fac   (nan where the run did not converge)
     tw_<case>_<variant>_cap.dat  n y   runs stopped by the 600-cycle cap (y = marker height at the panel top)
     tw_<case>_<variant>_div.dat  n y   runs that diverged
   gain = WU(base)/WU(twin) when both converge; gainlb = WU_capped(base)/WU(twin) when only the base hit the cap
   (a lower bound on the gain)."""
import sys, json, math
TAG = {('Poisson 2D', 'AIR'): 'poisAIR', ('aniso rotated', 'AIR'): 'anisoAIR', ('aniso rotated eps1e-2', 'AIR'): 'aniso2AIR',
       ('aniso aligned eps1e-3', 'AIR'): 'alignAIR', ('aniso rotated', 'RS'): 'anisoRS', ('Poisson 3D', 'AIR'): 'pois3AIR'}
VT = {'base': 'base', 'tw .02/.05': 'tw', 'tw .01/.02': 'tw', 'tw .1/.2 p3': 'tw', 'tw .05/.1 p4': 'twS',
      'tw .01/.02 R=Pp': 'twPp', 'P only .02/.05': 'Ponly', 'P only .05/.1 p4': 'Ponly'}
CAP = 600
OFF = {'base': 1.0, 'tw': 1.07, 'twS': 1.14, 'twPp': 1.21, 'Ponly': 1.28}   # failure markers: band above every curve
R = [json.loads(l) for l in open(sys.argv[1])]
out = sys.argv[2] if len(sys.argv) > 2 else 'latex/pgfplots/data/'
nan = float('nan')
for (prob, base), tag in TAG.items():
    rows = [r for r in R if r['prob'] == prob and r['base'] == base]
    if not rows: continue
    top0 = 1.10 * max([r['wu'] for r in rows if r.get('ok')] + [r['wus'][-1] for r in rows if not r.get('ok') and r.get('cyc') == CAP])
    bw = {r['m']: r for r in rows if r['v'] == 'base'}
    for v in dict.fromkeys(r['v'] for r in rows):
        rr = sorted([r for r in rows if r['v'] == v], key=lambda r: r['n'])
        f = open(out + 'tw_%s_%s.dat' % (tag, VT[v]), 'w'); fc = open(out + 'tw_%s_%s_cap.dat' % (tag, VT[v]), 'w')
        fd = open(out + 'tw_%s_%s_div.dat' % (tag, VT[v]), 'w')
        f.write('n WU cyc WUcyc oc gain gainlb fac\n'); fc.write('n y\n'); fd.write('n y\n')
        for r in rr:
            ok = r.get('ok', False); b = bw.get(r['m'])
            g = glb = nan
            if ok and b is not None and b.get('ok'): g = b['wu'] / r['wu']
            if ok and b is not None and not b.get('ok') and b.get('cyc') == CAP: glb = b['wus'][-1] / r['wu']
            f.write('%d %s %s %.3f %.3f %s %s %.4f\n' % (r['n'], ('%.2f' % r['wu']) if ok else 'nan', r['cyc'] if ok else 'nan',
                    r.get('wu_cycle', nan), r.get('oc', nan), ('%.3f' % g) if g == g else 'nan',
                    ('%.3f' % glb) if glb == glb else 'nan', min(r.get('fac', nan), 99)))
            if not ok:
                (fc if r.get('cyc') == CAP else fd).write('%d %.2f\n' % (r['n'], top0 * OFF[VT[v]]))
        f.close(); fc.close(); fd.close()
        print('%-9s %-5s' % (tag, VT[v]), [(r['n'], round(r['wu'], 1) if r.get('ok') else ('cap' if r.get('cyc') == CAP else 'div@%d' % r.get('cyc', -1)), r.get('cyc'), round(r.get('oc', 0), 2)) for r in rr])
