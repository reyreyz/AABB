"""Do the results change if own-assembled problems are replaced by pyamg-library ones (problems_pyamg.py)?
Per affected case and n: ML-E_best (least rho) rho/its, multilevel E' (auto) rho/its/oc, WU to 1e-8 ratio E'/ML-E_best(least WU),
for the own assembly and the pyamg-library assembly; plus scaling of the two library problems.
Writes results_lib_compare.txt (stdout)."""
import json, os, numpy as np
CAP = 200; key = lambda o: (o['fam'], o['prob'], o['method'])
def load(f): return {key(o): o for o in map(json.loads, open(f))} if os.path.exists(f) else {}
conv = lambda s: bool(s.get('its')) and s['its'] < CAP
its = lambda s: s['its'] if conv(s) else CAP
Wd = lambda s: s.get('Wnom', s['W'])                 # nominal count throughout (newer records store the efficient one as W)
wk = lambda s: Wd(s) * its(s)
V = lambda o: [o[q] for q in ('E', 'blk', 'blkfull', 'ff') if 'rho' in o.get(q, {})]
bR = lambda o: min(V(o), key=lambda s: (s['rho'], Wd(s))); bW = lambda o: min(V(o), key=lambda s: (wk(s), s['rho']))
fmt = lambda s: '%.3f %4s' % (min(s['rho'], 9.999), s['its'] if conv(s) else ('div' if s['rho'] >= 1 else '>200'))
tot = {}
for m in (64, 128):
    OB, OT = load('results_ml_twin_m%d.jsonl' % m), load('results_ml_twin_on_m%d_fauto.jsonl' % m)
    LB, LT = load('results_lib_ml_twin_m%d.jsonl' % m), load('results_lib_ml_twin_m%d_fauto.jsonl' % m)
    print('\n## n = %d^2: own assembly vs pyamg-library assembly' % m)
    print('%-34s | %-11s | %-15s | %-15s | %-13s | %-15s | %-15s | %-13s' % ('case', 'source', "own: ML-E_best", "own: E' auto", 'own: WU ratio', "lib: ML-E_best", "lib: E' auto", 'lib: WU ratio'))
    for k in LT:
        if k not in OT or 'rho' not in LT[k]['tw']: print(k, 'missing/err', LT[k]['tw'].get('err')); continue
        ob, ot, lb, lt = OB[k], OT[k]['tw'], LB[k], LT[k]['tw']
        ro, rl = wk(ot) / wk(bW(ob)), wk(lt) / wk(bW(lb))
        src = {'F2 jump': 'P1 FE', 'F3 convdiff': 'stencil_grid', 'F4 transport': 'advection_2d'}[k[0]]
        print('%-34s | %-11s | %-15s | %-15s | %13.2f | %-15s | %-15s | %13.2f' % ((k[2] + ' ' + k[1])[:34], src, fmt(bR(ob)), fmt(ot) + ' %.2f' % ot['oc'], ro,
              fmt(bR(lb)), fmt(lt) + ' %.2f' % lt['oc'], rl))
        tot.setdefault(m, []).append((ot['rho'] < bR(ob)['rho'], lt['rho'] < bR(lb)['rho'], ro, rl))
    T = tot.get(m, [])
    if T:
        a = np.array(T, float)
        print("summary: rho better own %d/%d, lib %d/%d; WU better own %d/%d, lib %d/%d; median WU ratio own %.2f, lib %.2f" % (
              a[:, 0].sum(), len(a), a[:, 1].sum(), len(a), (a[:, 2] < 1).sum(), len(a), (a[:, 3] < 1).sum(), len(a), np.median(a[:, 2]), np.median(a[:, 3])))
U, F = {(key(o), o['m']): o for o in map(json.loads, open('results_lib_scaling.jsonl'))} if os.path.exists('results_lib_scaling.jsonl') else {}, \
       {(key(o), o['m']): o for o in map(json.loads, open('results_lib_scaling_auto.jsonl'))} if os.path.exists('results_lib_scaling_auto.jsonl') else {}
OU = {(key(o), o['m']): o for o in map(json.loads, open('results_ml_scaling.jsonl'))}; OF = {(key(o), o['m']): o for o in map(json.loads, open('results_ml_scaling_auto.jsonl'))}
for k in sorted({k for (k, m) in F}):
    print('\n## scaling, %s %s %s: E\' auto its/oc/WU (own | lib), ML-E_best its (own | lib)' % k)
    ms = sorted(m for (kk, m) in F if kk == k); n = []
    for m in ms:
        o, l = OF[(k, m)]['tw'], F[(k, m)]['tw']; ob = min((OU[(k, m)][q] for q in ('E', 'blk')), key=wk); lb = min((U[(k, m)][q] for q in ('E', 'blk') if (k, m) in U), key=wk) if (k, m) in U else {}
        print('%7d | own %4s %.2f %6.1f | lib %4s %.2f %6.1f | base own %4s lib %4s' % (m * m, its(o), o['oc'], wk(o), its(l), l['oc'], wk(l), its(ob), its(lb) if lb else '-'))
    if len(ms) > 1:
        nn = np.array(ms, float) ** 2; f = lambda D: np.polyfit(np.log(nn), np.log([wk(D[(k, m)]['tw']) for m in ms]), 1)[0]
        print("  WU exponent: own %.2f, lib %.2f" % (f(OF), f(F)))
