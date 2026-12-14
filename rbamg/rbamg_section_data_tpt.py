"""Data tables (pgfplots) for latex/sec_rbamg.tex with the T' C T configuration (results of ml_tpt_run.py).
  data/scal_<tag>.dat : n, cycles, W, oc, solve WU to 1e-8, setup/n [ms] for ours (twin_auto, T' C T), and cycles / WU / converged
                        for B = the matched pyamg baseline (its own hierarchy, T C T)            (results_tpt_scaling.jsonl)
  data/rates.dat      : 24 promoted pairs at n = 128^2: rho and WU to 1e-8 for E (pyamg as shipped), B (matched) and ours
                        (results_tpt_m128.jsonl)
  data/scal_fit.tex   : fitted exponents (macros) for the text
Same columns as rbamg_section_data.py, so the figures need no change (B now means the matched baseline)."""
import json, numpy as np
import os; PFX = os.environ.get('RBPFX', 'tpt')   # 'thy': theory rerun, 'pair': exact pairing (RBPAIR=ff)
from rbamg_section_data_tags import TAG
import os as _os; DATA = _os.environ.get('RBDATA') or ('latex/data_pair' if _os.environ.get('RBPFX') == 'pair' else 'latex/data')   # exact-pairing data kept apart
CAP = 200; key = lambda o: (o['fam'], o['prob'], o['method'])
conv = lambda s: bool(s.get('its')) and s['its'] < CAP and s.get('rho', 2) < 1
its = lambda s: s['its'] if conv(s) else CAP
DONE = lambda st: os.path.exists('logs_%s/%s.done' % (PFX, st)) if PFX in ('thy', 'pair') else True
if DONE('scal'):
    S_ = {(key(o), o['m']): o for o in map(json.loads, open('results_' + PFX + '_scaling.jsonl'))}
    fit = lambda x, y: np.polyfit(np.log(x), np.log(y), 1)[0]
    ex = {}
    for k, tag in TAG.items():
        ms = sorted(m for (kk, m) in S_ if kk == k)
        with open(DATA + '/scal_%s.dat' % tag, 'w') as f:
            f.write('n cyc W oc wu setup cycB wuB convB ocB\n')
            for m in ms:
                t, b = S_[(k, m)]['tw'], S_[(k, m)]['M']; n = m * m
                f.write('%d %d %.3f %.3f %.2f %.4f %d %.2f %d %.3f\n' % (n, its(t), t['W'], t['oc'], t['W'] * its(t), t['setup'] / n * 1e3, its(b), b['W'] * its(b), conv(b), b['oc']))
        n = np.array(ms, float) ** 2; S = [S_[(k, m)]['tw'] for m in ms]
        ex[tag] = dict(oc=fit(n, [s['oc'] for s in S]), wu=fit(n, [s['W'] * its(s) for s in S]), setup=fit(n, [s['setup'] for s in S]),
                       cyc0=its(S[0]), cyc1=its(S[-1]))
    with open(DATA + '/scal_fit.tex', 'w') as f:
        for tag, e in ex.items():
            for q, v in e.items(): f.write('\\expandafter\\def\\csname fit%s%s\\endcsname{%s}\n' % (tag, q, ('%.2f' % v) if isinstance(v, float) else v))
    print('exponents:'); [print(' ', t, {q: round(v, 2) for q, v in e.items()}) for t, e in ex.items()]
    for k, tag in TAG.items():
        print(' %-9s' % tag, ' '.join('%d:%s/%s(%s|%s)' % (m, its(S_[(k, m)]['tw']), its(S_[(k, m)]['M']), round(S_[(k, m)]['tw']['W'] * its(S_[(k, m)]['tw'])),
              round(S_[(k, m)]['M']['W'] * its(S_[(k, m)]['M']))) for m in sorted(m for (kk, m) in S_ if kk == k)))
if DONE('rates'):
    B = {key(o): o for o in map(json.loads, open('results_' + PFX + '_m128.jsonl'))}
    ORD = ['RS', 'RSd', 'AIR', 'SA', 'UA', 'PW']
    keys = sorted(B, key=lambda k: (ORD.index(k[2]), k[0], k[1]))
    with open(DATA + '/rates.dat', 'w') as f:
        f.write('idx meth rhoE rhoB rhoT wuE wuB wuT convE convB convT\n')
        for i, k in enumerate(keys, 1):
            e, b, t = B[k]['E'], B[k]['M'], B[k]['tw']; r = lambda s: min(max(s['rho'], 1e-4), 1.0)
            f.write('%d %d %.4g %.4g %.4g %.1f %.1f %.1f %d %d %d\n' % (i, ORD.index(k[2]), r(e), r(b), r(t), e['W'] * its(e), b['W'] * its(b), t['W'] * its(t), conv(e), conv(b), conv(t)))
    print(open(DATA + '/rates.dat').read())
    for i, k in enumerate(keys, 1): print(i, k, 'tol', B[k]['tw']['auto']['tol'], 'rho tw %.3g M %.3g E %.3g' % (B[k]['tw']['rho'], B[k]['M']['rho'], B[k]['E']['rho']))
