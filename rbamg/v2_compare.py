"""Compare the auto twin before (v1) and after (v2) the coarse-filter fixes (bounded lumping weights, contrast-safe drop
criterion).  Work per cycle: nominal count on both sides (Wnom where stored, else W) so that only the hierarchy changes."""
import json, os, numpy as np
key = lambda o: (o['fam'], o['prob'], o['method']); CAP = 200
its = lambda s: s['its'] if s.get('its') and s['its'] < CAP else CAP
Wn = lambda s: s.get('Wnom', s['W'])
def load(f, by_m=False): return {(key(o), o['m']) if by_m else key(o): o for o in map(json.loads, open(f))} if os.path.exists(f) else {}
for tag, f1, f2 in (('own', 'results_ml_twin_on_m%d_fauto_v1.jsonl', 'results_ml_twin_on_m%d_fauto.jsonl'),
                    ('lib', 'results_lib_ml_twin_m%d_fauto_v1.jsonl', 'results_lib_ml_twin_m%d_fauto.jsonl')):
    for m in (64, 128):
        A, B = load(f1 % m), load(f2 % m); rows = []
        print('\n## %s, n = %d^2: v1 -> v2   (tol, rho, cycles, oc, WU to 1e-8)' % (tag, m))
        for k in sorted(B, key=lambda k: (k[2], k[0], k[1])):
            if k not in A: continue
            a, b = A[k]['tw'], B[k]['tw']
            if 'rho' not in a or 'rho' not in b: print(k, 'err'); continue
            wa, wb = Wn(a) * its(a), Wn(b) * its(b); rows.append(wb / wa)
            flag = '  <-- worse' if wb > 1.05 * wa else ('  better' if wb < 0.95 * wa else '')
            print('%-4s %-28s | %5g %.3f %4s %.2f %6.1f | %5g %.3f %4s %.2f %6.1f | %.2f%s' % (k[2], k[1][:28], a['auto']['tol'], min(a['rho'], 9.99), its(a), a['oc'], wa,
                  b['auto']['tol'], min(b['rho'], 9.99), its(b), b['oc'], wb, wb / wa, flag))
        if rows: print('WU v2/v1: median %.3f, worse (>5%%) %d, better (<-5%%) %d of %d' % (np.median(rows), sum(r > 1.05 for r in rows), sum(r < .95 for r in rows), len(rows)))
for tag, f1, f2 in (('own', 'results_ml_scaling_auto_v1.jsonl', 'results_ml_scaling_auto.jsonl'), ('lib', 'results_lib_scaling_auto_v1.jsonl', 'results_lib_scaling_auto.jsonl')):
    A, B = load(f1, True), load(f2, True)
    print('\n## %s scaling: cycles / oc / WU per m, v1 | v2, and WU exponent' % tag)
    for k in sorted({k for (k, m) in B}, key=lambda k: (k[2], k[1])):
        ms = sorted(m for (kk, m) in B if kk == k and (k, m) in A)
        if not ms: continue
        s = ' '.join('%d:%s/%.2f/%.0f|%s/%.2f/%.0f' % (m, its(A[(k, m)]['tw']), A[(k, m)]['tw']['oc'], Wn(A[(k, m)]['tw']) * its(A[(k, m)]['tw']),
                     its(B[(k, m)]['tw']), B[(k, m)]['tw']['oc'], Wn(B[(k, m)]['tw']) * its(B[(k, m)]['tw'])) for m in ms)
        ex = lambda D: np.polyfit(np.log(np.array(ms, float) ** 2), np.log([Wn(D[(k, m)]['tw']) * its(D[(k, m)]['tw']) for m in ms]), 1)[0] if len(ms) > 1 else np.nan
        exo = lambda D: np.polyfit(np.log(np.array(ms, float) ** 2), np.log([D[(k, m)]['tw']['oc'] for m in ms]), 1)[0] if len(ms) > 1 else np.nan
        print('%-4s %-24s %s | WU exp %.2f -> %.2f, oc exp %.2f -> %.2f' % (k[2], k[1][:24], s, ex(A), ex(B), exo(A), exo(B)))
