"""Two-level SA recirculation eps=1e-4 (64^2): dense error propagators E (b = 0, one cycle applied to the unit vectors),
spectral radius rho(E) and ||E^p||_2 for p = 1..P.  Cycles as in tg_sarecirc.py: pyamg as shipped, matched 1+1 / 2+2,
ours hybrid (Dec 10), 1+1 (T_b C T'_f), 2+2 (T_b^2 C T'_f^2), with truncated and ideal transfers.
usage: RBCYCLE=tpt python tg_sarecirc_powers.py  -> logs_cmp/tg_sarecirc_powers.json/.png/.pdf"""
import json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import ml_twin as MT, twogrid as TG, ml_twin_run as R, tg_tpt as TT, tpt22_run as T22
m, PMAX = 64, 30; g, kw = R.G['F3 convdiff']['recirc eps1e-04']; A = sp.csr_matrix(g(m, **kw)); n = A.shape[0]; meth = 'SA'; z = np.zeros(n)
def dense(cyc):                                   # E e_j = cycle(e_j, b = 0)
    E = np.empty((n, n)); I = np.eye(n)
    for j in range(n): E[:, j] = cyc(I[:, j].copy(), z)
    return E
C = {}
ml = TG.ml_E(A, meth); C['pyamg as shipped'] = dense(MT.pyamg_cycle(ml))
ml = TG.ml_E(A, meth); ml, _ = MT.ml_matched(A, meth, ml=ml); C['matched 1+1'] = dense(MT.pyamg_cycle(ml))
ml = TG.ml_E(A, meth); f0 = MT.ml_full; MT.ml_full = lambda *a, **k: ml; ml2, _ = T22.matched22(A, meth); MT.ml_full = f0
C['matched 2+2'] = dense(MT.pyamg_cycle(ml2))
CYC = {'Dec 10 hybrid': ([('a', 'f'), ('q', 'b')], [('q', 'f'), ('a', 'b')]), "1+1 T_b C T'_f": ([('q', 'f')], [('a', 'b')]),
       "2+2 T_b² C T'_f²": ([('q', 'f')] * 2, [('a', 'b')] * 2)}
lv = MT.twin_level(A, meth, np.ones(n), local=True); P, Rr = TT.ideal(A, lv)
for tr in ('truncated', 'ideal'):
    l0 = dict(lv)
    if tr == 'ideal': l0['P'], l0['R'] = P, Rr
    T = MT.TwinML(A, meth, max_levels=2, afilt=0.0, lv0=l0)
    for c, (pre, post) in CYC.items():
        for L in T.L: L['pre'], L['post'] = pre, post
        C['%s, %s' % (c, tr)] = dense(T.cycle)
out = {}
for k, E in C.items():
    rho = float(np.abs(np.linalg.eigvals(E)).max()); nr = []; X = np.eye(n)
    for p in range(1, PMAX + 1):
        X = E @ X; nr.append(float(spla.svds(X, k=1, return_singular_vectors=False)[0]) if np.isfinite(X).all() else np.inf)
    out[k] = dict(rho=rho, norms=nr); print('%-36s rho %.4f  ||E|| %.3g  ||E^5|| %.3g  ||E^10|| %.3g  ||E^30|| %.3g' % (k, rho, nr[0], nr[4], nr[9], nr[-1]), flush=True)
json.dump(out, open('logs_cmp/tg_sarecirc_powers.json', 'w'))
STY = {'pyamg as shipped': ('#8a8a8a', '--'), 'matched 1+1': ('#b0b0b0', ':'), 'matched 2+2': ('#5a5a5a', '-'),
       'Dec 10 hybrid': ('#257de0', None), "1+1 T_b C T'_f": ('#f47230', None), "2+2 T_b² C T'_f²": ('#2a9d5c', None)}
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True, constrained_layout=True); p = np.arange(1, PMAX + 1)
for ax, tr in zip(axs, ('truncated', 'ideal')):
    for k in ('pyamg as shipped', 'matched 1+1', 'matched 2+2'):
        c, ls = STY[k]; ax.semilogy(p, out[k]['norms'], color=c, ls=ls, lw=1.5, label='%s  (ρ=%.3f)' % (k, out[k]['rho']))
    for k in ('Dec 10 hybrid', "1+1 T_b C T'_f", "2+2 T_b² C T'_f²"):
        c, _ = STY[k]; d = out['%s, %s' % (k, tr)]
        ax.semilogy(p, d['norms'], color=c, lw=2, label='%s  (ρ=%.3f)' % (k, d['rho']))
        ax.semilogy(p, d['rho'] ** p, color=c, lw=1, ls=(0, (2, 2)), alpha=.7)
    ax.axhline(1, color='#999999', lw=.8); ax.set_xlabel('p'); ax.grid(alpha=.2, lw=.5)
    ax.set_title('ours with %s transfers' % tr, fontsize=10); ax.legend(fontsize=8, frameon=False, loc='lower left')
axs[0].set_ylabel('‖Eᵖ‖₂')
fig.suptitle('Two-level SA, recirculation ε=10⁻⁴, n=64²: ‖Eᵖ‖₂ (solid) and ρᵖ (thin dotted, ours)', fontsize=11)
fig.savefig('logs_cmp/tg_sarecirc_powers.png', dpi=130); fig.savefig('logs_cmp/tg_sarecirc_powers.pdf')
