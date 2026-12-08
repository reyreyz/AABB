"""Random search over non-trivial twins (twin_nontriv.py): find configurations without injections that converge
like Example 1 (few cycles, low work, h-independent).

Score of a configuration, per problem: WU(m=180) / WU_trivial(m=180) (same work rule), plus the cycle growth 90 -> 180.
A configuration is screened at m=90 on all problems first; it is run at m=180 only if all converge within 3x the
trivial twin's work.  Output: one json line per configuration.
usage: python twin_nontriv_search.py <out.jsonl> <seed> [nsamples] [mode]
       mode 'full': require R non-injection AND (Q != Q0 or M not F-only); 'R': R non-injection only; 'any'
"""
import sys, json, time, numpy as np
import twin_nontriv as T

PROBS = ['stagnation', 'curved', 'jump', 'recirc4', 'recirc3', 'blayer', 'stag3']
MS = (90, 180)


def sample(rng, mode):
    while True:
        c = dict(T.BASE)
        c['theta'] = float(rng.choice([0.25, 0.25, 0.5]))
        c['W0'] = str(rng.choice(['onept', 'onept', 'direct']))
        c['dP'] = int(rng.integers(1, 5)); c['nu'] = int(rng.integers(1, 5))
        Mk = rng.choice(['F', 'F', 'FC', 'J'])
        c['M'] = str(Mk)
        if Mk == 'F': c['om'] = float(rng.choice([1.0, 1.0, 0.9, 0.8]))
        if Mk == 'FC': c['om'] = float(rng.choice([1.0, 0.9])); c['omC'] = float(rng.choice([0.05, 0.1, 0.2, 0.3, 0.5]))
        if Mk == 'J': c['om'] = float(rng.choice([0.3, 0.5, 0.7]))
        c['dA'] = int(rng.choice([0, 1, 2, 3]))
        c['Z'] = str(rng.choice(['0', 'jac', 'l2']))
        if c['Z'] != '0': c['zom'] = float(rng.choice([0.1, 0.25, 0.5, 1.0])); c['zdrop'] = float(rng.choice([0.05, 0.1, 0.2, 0.3, 0.5]))
        c['R0'] = str(rng.choice(['inj', 'onept', 'air', 'air2']))
        if c['R0'] == 'air2': c['R0'] = 'air'; c['airdeg'] = 2
        c['dR'] = int(rng.choice([0, 0, 1, 2, 3]))
        c['drop'] = float(rng.choice([0.0, 0.0, 0.01, 0.02, 0.05, 0.1]))
        c['acdrop'] = float(rng.choice([0.0, 0.0, 0.0, 0.01, 0.02]))
        if mode.startswith('coord'):                              # v2: coordinate cycle, anchored splitting, exact K_Q
            c['coord'] = 1; c['M'] = 'F'; c['om'] = float(rng.choice([1.0, 1.0, 0.9])); c['omC'] = 0.0
            c['dA'] = int(rng.choice([0, 1, 2, 3, 3, 4])); c['drop'] = float(rng.choice([0.0, 0.0, 0.0, 0.01]))
            c['pdrop'] = float(rng.choice([0.0, 1e-3, 1e-2])); c['dP'] = int(rng.choice([0, 1, 2, 3]))
            c['Z'] = str(rng.choice(['jac', 'jac', 'l2'])); c['zom'] = float(rng.choice([0.25, 0.5, 1.0]))
            c['zdrop'] = float(rng.choice([0.1, 0.3, 0.5]))
            if c['R0'] == 'inj' and c['dR'] == 0: c['R0'] = str(rng.choice(['onept', 'air', 'Ppt', 'Pt']))
        nt = T.nontrivial(c)
        if mode in ('full', 'coord') and not (nt['R'] and (nt['Q'] or nt['M'])): continue
        if mode == 'R' and not nt['R']: continue
        return c


def evaluate(c, base):
    out = {}
    for m in MS:
        for p in PROBS:
            r = T.run(p, m, c, maxit=60)
            out[p, m] = r
            if not r['ok'] or r['wu'] > 3 * base[p, m]['wu']: return out, False
    return out, True


if __name__ == '__main__':
    outf, seed = sys.argv[1], int(sys.argv[2])
    ns = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 6
    mode = sys.argv[4] if len(sys.argv) > 4 else 'full'
    rng = np.random.default_rng(seed)
    base = {(p, m): T.run(p, m, T.BASE) for m in MS for p in PROBS}
    print('trivial twin:', {f'{p}/{m}': (r['cyc'], round(r['wu'], 1)) for (p, m), r in base.items()}, flush=True)
    for it in range(ns):
        c = sample(rng, mode); t0 = time.time()
        out, full = evaluate(c, base)
        row = dict(cfg=c, nt=T.nontrivial(c), full=full, t=time.time() - t0,
                   runs={f'{p}/{m}': dict(ok=r['ok'], cyc=r.get('cyc'), wu=r.get('wu'), oc=r.get('oc'), fac=r.get('fac'))
                         for (p, m), r in out.items()})
        if full:
            ratio = [out[p, 180]['wu'] / base[p, 180]['wu'] for p in PROBS]
            row['gm_ratio'] = float(np.exp(np.mean(np.log(ratio))))
            row['max_cyc_growth'] = max(out[p, 180]['cyc'] - out[p, 90]['cyc'] for p in PROBS)
            print('FULL %4d gm WU ratio %.3f  growth %d  %s  cyc180 %s' % (it, row['gm_ratio'], row['max_cyc_growth'],
                  json.dumps(c), [out[p, 180]['cyc'] for p in PROBS]), flush=True)
        with open(outf, 'a') as f: f.write(json.dumps(row) + '\n')
