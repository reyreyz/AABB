"""Is the two-grid floor of jump / wind_neg / oscillating (ex1_terms.py) the coarse filter?  ||E||_2 at m = 48 with each
problem's tau and with tau = 1e-14 (no filtering), (nu, d_P) = (2,2), (4,4), (6,6).  Output: results_ex1terms_filtercheck.txt"""
import ex1_terms as E
E.NUS = (2, 4, 6); E.DPS = (2, 4, 6)
with open('results_ex1terms_filtercheck.txt', 'w') as f:
    for p in ['jump', 'wind_neg', 'oscillating']:
        mk, th, tau = E.PROBS[p]
        for t in (tau, 1e-14):
            o, _, _ = E.twogrid(mk(48), th, t)
            f.write(f'{p} tau={t:g} ' + ' '.join('(%d,%d) %.1e' % (nu, d, o[(nu, d)][1]) for nu, d in [(2, 2), (4, 4), (6, 6)]) + '\n')
