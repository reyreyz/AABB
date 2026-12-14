"""||E^p||_2 vs p for the unified-propagator schemes (compared in one panel per case)."""
import sys, json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from unified_sweep import problems, smoothers, basis, configs
from unified_propagator_general_check import formula
m = int(sys.argv[1]) if len(sys.argv) > 1 else 15; k = int(sys.argv[2]) if len(sys.argv) > 2 else 2
Rmode = sys.argv[3] if len(sys.argv) > 3 else 'PT'
PMAX = 40
SCH = [('Markov', 'Markov', 0), ('nonMarkov', 'non-Markovian', 0), ('half mem', 'half memory', 0),
       ('half mem+clos', 'half memory + closure', 0), ('ladder N=2k', 'power ladder N=2k', 0),
       ('CR lag (5.13)', 'CR lagged, J=1', 1), ('all lag (defect)', 'all lagged exc. l=0, J=1', 1)]
COL = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2']
probs = ['poisson', 'rot-aniso', 'convdiff', 'recirc']; smo = ['GS', 'Jac1.2']
P_ = problems(m); out = {}
fig, axs = plt.subplots(len(smo), len(probs), figsize=(13, 6.2), sharex=True, constrained_layout=True)
for j, pn in enumerate(probs):
    As = P_[pn]; A = As.toarray(); n = A.shape[0]; P, Q, Pb, Qb = basis(As, k)
    R = P.T if Rmode == 'PT' else Pb; cf = configs(k)
    for i, sn in enumerate(smo):
        M = smoothers(A)[sn]; Mi = np.linalg.inv(M); Ah = Mi @ A; T = np.eye(n) - Ah
        d = dict(n=n, nc=P.shape[1], k=k, A=A, Mi=Mi, Ah=Ah, T=T, P=P, Q=Q, Pb=Pb, Qb=Qb, R=R)
        ax = axs[i, j]; rhoT = max(abs(np.linalg.eigvals(T)))
        for (key, lab, J), c in zip(SCH, COL):
            cI, cC, _ = cf[key]; E = formula(d, cI, cC, J)[0]
            rho = max(abs(np.linalg.eigvals(E))); X = np.eye(n); nr = []
            for p in range(1, PMAX + 1):
                X = X @ E; nr.append(np.linalg.norm(X, 2))
                if nr[-1] > 1e12 or nr[-1] < 1e-14: break
            nr = np.array(nr); ps = np.arange(1, len(nr) + 1)
            ax.semilogy(ps, nr, color=c, lw=2, label=lab)
            out[f'{pn}|{sn}|{key}'] = dict(rho=float(rho), norm1=float(nr[0]), maxratio=float(max(nr / np.maximum(rho ** ps, 1e-300))) if rho > 0 else None,
                                         peak=float(nr.max()), argpeak=int(ps[nr.argmax()]), norms=nr.tolist())
        ax.axhline(1, color='#999999', lw=1, ls='--')
        ax.set_title(f"{pn}, {sn} (ρ(T)={rhoT:.2f})", fontsize=10)
        ax.set_ylim(1e-14, 1e12); ax.grid(alpha=.25, lw=.5)
        if j == 0: ax.set_ylabel(r'$\|E^p\|_2$')
        if i == len(smo) - 1: ax.set_xlabel('p')
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='outside lower center', ncol=4, frameon=False, fontsize=9)
fig.suptitle(f"Norms of powers of the two-grid propagator, {m}×{m} grid, k={k}, R={'Pᵀ' if Rmode=='PT' else 'P̄ (injection)'}", fontsize=11)
fn = f'logs_cmp/unified_powers_m{m}_k{k}_{Rmode}'
fig.savefig(fn + '.png', dpi=130); fig.savefig(fn + '.pdf')
json.dump(out, open(fn + '.json', 'w'))
for kk, v in out.items():
    print(f"{kk:45s} rho={v['rho']:.3g} |E|={v['norm1']:.3g} peak={v['peak']:.3g}@p={v['argpeak']} max|E^p|/rho^p={v['maxratio'] if v['maxratio'] is None else round(v['maxratio'], 2)}")
