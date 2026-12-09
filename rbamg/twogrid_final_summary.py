"""Final two-grid summary.  For each (problem, method):
   E_best = min over E's own smoother options {as shipped, ff point GS, line-block GS (F-lines for AIR), full-A line GS (AIR)}
   twin rules (each FIXED per method, applied to every problem):
     pt   : point GS ff (RS/RSd/SA/UA/PW projected, AIR on A_FF)          [twogrid_ff]
     qblk : line-block GS on A_Q (strength lines of A_Q)                 [twogrid_blk_run]
     pblk : projected line-block GS on A, M' = (I - P* Phi) M_B           [twogrid_pb_run]
usage: python twogrid_final_summary.py m32|m12_3d ...   (suffix of the results files)"""
import sys, json, collections
TOL = 2e-3; M = ['RS', 'RSd', 'AIR', 'SA', 'UA', 'PW']
def load(f):
    try: return {(r['fam'], r['prob'], r['method']): r for r in map(json.loads, open(f)) if 'err' not in r}
    except FileNotFoundError: return {}
for suf in sys.argv[1:]:
    ff, bk, pb = (load('results_twogrid_%s_%s.jsonl' % (k, suf)) for k in ('ff', 'blk', 'pb'))
    rows = []
    for key in bk:
        if key not in pb: continue
        a, b, c = ff.get(key, {}), bk[key], pb[key]
        Es = [b['rhoE'], b['rhoE_blk']] + ([a['rhoE_ff']] if 'rhoE_ff' in a else []) + ([c['rhoE_blkfull']] if 'rhoE_blkfull' in c else [])
        rows.append(dict(key=key, E=b['rhoE'], Eb=min(Es), pt=a.get('rho_tw'), qblk=b['rho_twblk'], pblk=c['rho_twpb']))
    print('\n### %s: %d pairs' % (suf, len(rows)))
    for meth in M:
        R = [r for r in rows if r['key'][2] == meth]
        if not R: continue
        line = []
        for rule in ('pt', 'qblk', 'pblk'):
            v = [(r[rule], r) for r in R if r[rule] is not None]
            b = sum(x < r['Eb'] - TOL for x, r in v); w = [r['key'][1] for x, r in v if x > r['Eb'] + TOL]
            line.append('%s: %d/%d better, %d worse %s' % (rule, b, len(v), len(w), w[:3]))
        print(' %-4s' % meth, ' | '.join(line))
