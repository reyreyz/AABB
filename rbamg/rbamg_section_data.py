"""Data tables (pgfplots) for the cleaned-up section latex/sec_rbamg.tex.
  data/scal_<tag>.dat : n, cycles, W, oc, solve WU to 1e-8, setup/n [ms], for E' (auto) and ML-E_best    (10 scaling problems)
  data/rates.dat      : 24 promoted problems at n = 128^2: rho and WU to 1e-8 for ML-E, ML-E_best (least rho / least WU among the pyamg variants) and E' (auto)
  data/scal_fit.tex   : fitted exponents (macros) for the text"""
import json, numpy as np
CAP = 200; key = lambda o: (o['fam'], o['prob'], o['method'])
TAG = {('F1 aniso', 'eps1e+00 th0.00', 'RS'): 'rspois', ('F1 aniso', 'eps1e+00 th0.00', 'PW'): 'pwpois', ('F3 convdiff', 'recirc eps1e-04', 'RS'): 'rsrecirc',
       ('F1 aniso', 'eps1e-04 th0.39', 'RS'): 'rsaniso', ('F5 heatflux', 'eps1e-03', 'RSd'): 'rsdheat', ('F2 jump', 'checker c1e+02', 'AIR'): 'airchk',
       ('F1 aniso', 'eps1e-04 th0.39', 'AIR'): 'airaniso', ('F1 aniso', 'eps1e-02 th0.39', 'SA'): 'saaniso', ('F2 jump', 'lognormal c1e+02', 'UA'): 'ualogn',
       ('F3 convdiff', 'recirc eps1e+00', 'PW'): 'pwrecirc'}
conv = lambda s: bool(s.get('its')) and s['its'] < CAP
its = lambda s: s['its'] if conv(s) else CAP
U = {(key(o), o['m']): o for o in map(json.loads, open('results_ml_scaling.jsonl'))}
F = {(key(o), o['m']): o for o in map(json.loads, open('results_ml_scaling_auto.jsonl'))}
# work per cycle: replace the stored nominal W (1 nnz per sweep) by the in-place-implementation count of ml_twin.sweep_cost
# (results_wops_*.jsonl, same hierarchies: operator complexities checked equal).  rho / cycles are unchanged.
def override(D, wfile, tw_only=False, by_m=True, kinds=('tw', 'E', 'blk', 'blkfull', 'ff')):
    for w in map(json.loads, open(wfile)):
        o = D.get((key(w), w['m']) if by_m else key(w))
        if o is None: continue
        for q in (('tw',) if tw_only else kinds):
            if q in o and q in w and 'W' in w[q]: o[q]['Wnom'] = o[q]['W']; o[q]['W'] = w[q]['W']
override(U, 'results_wops_scaling.jsonl', kinds=('E', 'blk', 'ff')); override(F, 'results_wops_scaling.jsonl', tw_only=True)
# setup times: re-timed after the O(n) fixes, sequentially (results_setup_time.jsonl); the stored ones came from the O(n * nc)
# strong_labels loop and from runs sharing the CPU.  The selector's tolerance must match the stored run.
import os
if os.path.exists('results_setup_time.jsonl'):
    for w in map(json.loads, open('results_setup_time.jsonl')):
        o = F.get((key(w), w['m']))
        if o is None: continue
        assert w['tol'] == o['tw']['auto']['tol'] and abs(w['oc'] - o['tw']['oc']) < 1e-9, (key(w), w['m'], w['tol'], o['tw']['auto']['tol'])
        o['tw']['setup_old'] = o['tw']['setup']; o['tw']['setup'] = w['setup']
best = lambda o: min((o[k] for k in ('E', 'blk') if 'rho' in o.get(k, {})), key=lambda s: (its(s) * s['W'], s['rho']))
fit = lambda x, y: np.polyfit(np.log(x), np.log(y), 1)[0]
ex = {}
for k, tag in TAG.items():
    ms = sorted(m for (kk, m) in F if kk == k)
    with open('latex/data/scal_%s.dat' % tag, 'w') as f:
        f.write('n cyc W oc wu setup cycB wuB convB\n')
        for m in ms:
            t, b = F[(k, m)]['tw'], best(U[(k, m)]); n = m * m
            f.write('%d %d %.3f %.3f %.2f %.4f %d %.2f %d\n' % (n, its(t), t['W'], t['oc'], t['W'] * its(t), t['setup'] / n * 1e3, its(b), b['W'] * its(b), conv(b)))
    n = np.array(ms, float) ** 2; S = [F[(k, m)]['tw'] for m in ms]
    ex[tag] = dict(oc=fit(n, [s['oc'] for s in S]), wu=fit(n, [s['W'] * its(s) for s in S]), setup=fit(n, [s['setup'] for s in S]),
                   cyc0=its(S[0]), cyc1=its(S[-1]))
with open('latex/data/scal_fit.tex', 'w') as f:
    for tag, e in ex.items():
        for q, v in e.items(): f.write('\\expandafter\\def\\csname fit%s%s\\endcsname{%s}\n' % (tag, q, ('%.2f' % v) if isinstance(v, float) else v))
print('exponents:'); [print(' ', t, {q: round(v, 2) for q, v in e.items()}) for t, e in ex.items()]
# 24 promoted problems at n = 128^2
B = {key(o): o for o in map(json.loads, open('results_ml_twin_m128.jsonl'))}
T = {key(o): o for o in map(json.loads, open('results_ml_twin_on_m128_fauto.jsonl'))}
override(B, 'results_wops_m128.jsonl', by_m=False, kinds=('E', 'blk', 'blkfull', 'ff')); override(T, 'results_wops_m128.jsonl', tw_only=True, by_m=False)
ORD = ['RS', 'RSd', 'AIR', 'SA', 'UA', 'PW']
def bestB(o):
    ks = [q for q in ('E', 'blk', 'blkfull', 'ff') if 'rho' in o.get(q, {})]; return o[min(ks, key=lambda q: (o[q]['rho'], o[q]['W']))]
keys = sorted(B, key=lambda k: (ORD.index(k[2]), k[0], k[1]))
with open('latex/data/rates.dat', 'w') as f:
    f.write('idx meth rhoE rhoB rhoT wuE wuB wuT convE convB convT\n')
    for i, k in enumerate(keys, 1):
        e, b, t = B[k]['E'], bestB(B[k]), T[k]['tw']; r = lambda s: min(max(s['rho'], 1e-4), 1.0)
        V = [B[k][q] for q in ('E', 'blk', 'blkfull', 'ff') if 'rho' in B[k].get(q, {})]; bw = min(V, key=lambda s: (s['W'] * its(s), s['rho']))   # least-WU variant
        f.write('%d %d %.4g %.4g %.4g %.1f %.1f %.1f %d %d %d\n' % (i, ORD.index(k[2]), r(e), r(b), r(t), e['W'] * its(e), bw['W'] * its(bw), t['W'] * its(t), conv(e), conv(bw), conv(t)))
print(open('latex/data/rates.dat').read())
