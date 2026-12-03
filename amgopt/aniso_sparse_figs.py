"""Figures for grassmann.tex Appendix C: how sparse optimisation improves the convergence measures of E."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.argv, _a = sys.argv[:1], sys.argv
exec(open("aniso_twogrid.py").read().split("results = {}")[0])
sys.argv = _a
import jax, jax.numpy as jnp
from core import Hierarchy, make_E, to_dense

R = json.load(open("results/aniso_sparse_history.json"))
S0 = json.load(open("results/aniso_twogrid_n1000.json"))
ink, ink2, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": axis, "axes.labelcolor": ink2,
                     "xtick.color": ink2, "ytick.color": ink2, "axes.linewidth": 0.6})
def style(ax, title=None):
    if title: ax.set_title(title, color=ink, fontsize=8)
    ax.grid(True, which="major", color=grid, lw=0.5); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)

# ---- C1: history ------------------------------------------------------------------------------
epss = ["1", "0.1", "0.01", "0.001"]
seq = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]            # ordinal blue ramp (steps 250..700)
meas = [("c12", r"$\|E^{12}\|_2^{1/12}$"), ("rho", r"$\rho(E)$"), ("normE", r"$\|E\|_2$")]
fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.0), sharex=True)
for i, bc in enumerate(["dirichlet", "periodic"]):
    for j, (key, lab) in enumerate(meas):
        ax = axs[i, j]
        for e, col in zip(epss, seq):
            for v, ls in [("R=P^T,M", "-"), ("P,R,M", "--")]:
                tag = f"{bc}_eps{e}_{v}"
                if tag not in R: continue
                h = R[tag]
                b = S0[f"{bc}_eps{e}"]["bilinear"]                    # true starting point (bilinear)
                init = {"c12": b[0][11], "rho": b[1], "normE": b[0][0]}[key]
                ax.plot([0] + [t + 1 for t in h["it"]], [init] + h[key], color=col, ls=ls, lw=1.3,
                        label=f"ε={e}" if v == "R=P^T,M" else None)
        if key == "normE": ax.set_yscale("log")
        if key != "normE": ax.axhline(1.0, color=axis, lw=0.7)
        style(ax, f"{bc}: {lab}")
        if i == 1: ax.set_xlabel("Adam iteration")
h1, l1 = axs[0, 0].get_legend_handles_labels()
from matplotlib.lines import Line2D
h1 += [Line2D([], [], color=ink2, ls="-"), Line2D([], [], color=ink2, ls="--")]
l1 += [r"Galerkin $R=P^\top$, $M$ optimised", r"$P,R,M$ optimised"]
fig.legend(h1, l1, loc="lower center", ncol=6, frameon=False, fontsize=6.8, labelcolor=ink2, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig("tex/fig_sparse_history.pdf"); fig.savefig("tex/fig_sparse_history.png", dpi=200)

# ---- C3: spectra, Dirichlet eps = 0.01 -----------------------------------------------------------
H = Hierarchy(31, 2, eps=0.01); A, T = dense_parts(H); n, nc = H.n, H.Ppat[0].shape[1]
P0 = np.asarray(to_dense(H.Ppat[0], H.theta0["P"][0])); U = np.linalg.svd(T)[0][:, :nc]
def sparseE(fname, tie):
    Hs = Hierarchy(31, 2, eps=0.01, tie_R=tie)
    z = np.load(fname)
    th = {key: [jnp.asarray(z[f"{key}0"])] for key in (["P", "Mpre", "Mpost"] + ([] if tie else ["R"]))}
    return np.asarray(jax.jit(make_E(Hs, "V", (1, 0), k=1, remat=False)[0])(th, jnp.eye(n)))
zd = np.load("results/dense_dirichlet_eps0.01_k12_opt.npz")
Es = {"bilinear": E_of(A, T, P0, P0.T),
      "optimal k=1 (dense)": E_of(A, T, U, U.T @ np.linalg.inv(A)),
      "sparse P,R,M": sparseE("results/sparse_dirichlet_eps0.01_PRM.npz", False),
      "sparse Galerkin R=Pᵀ,M": sparseE("results/sparse_dirichlet_eps0.01_RPTM.npz", True),
      "dense k=12": T - zd["P"] @ np.linalg.solve(zd["W"] @ zd["P"], zd["W"] @ T)}
COL = {"bilinear": "#257de0", "dense k=12": "#f47230", "optimal k=1 (dense)": "#00b894",
       "sparse P,R,M": "#f2a600", "sparse Galerkin R=Pᵀ,M": "#ee7fac"}
LS = {"bilinear": "-", "dense k=12": "-", "optimal k=1 (dense)": "-", "sparse P,R,M": "--", "sparse Galerkin R=Pᵀ,M": "-."}
fig = plt.figure(figsize=(7.0, 4.3))
ax0 = fig.add_axes([0.08, 0.60, 0.88, 0.35])
stats = {}
for m, E in Es.items():
    sv = np.linalg.svd(np.linalg.matrix_power(E, 12), compute_uv=False); keep = sv >= 1e-16 * sv[0]
    ax0.semilogy(np.arange(1, keep.sum() + 1), sv[keep], color=COL[m], ls=LS[m], lw=1.3, label=m)
    lam = np.linalg.eigvals(E)
    stats[m] = (float(np.abs(lam).max()), float(np.linalg.norm(E, 2)), float(sv[0] ** (1 / 12)), lam)
ax0.set_xlabel("i"); style(ax0, r"(a) singular values $\sigma_i(E^{12})$, Dirichlet, $\varepsilon=0.01$")
ax0.legend(frameon=False, fontsize=6.5, labelcolor=ink2, ncol=3, loc="lower left")
th_ = np.linspace(0, 2 * np.pi, 300)
for i, m in enumerate(["bilinear", "optimal k=1 (dense)", "sparse P,R,M", "dense k=12"]):
    ax = fig.add_axes([0.08 + i * 0.235, 0.05, 0.19, 0.29])
    rho, nE, c12, lam = stats[m]
    ax.scatter(lam.real, lam.imag, s=3, color=COL[m], lw=0)
    ax.plot(rho * np.cos(th_), rho * np.sin(th_), color=COL[m], lw=0.8, ls="--")
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.set_aspect("equal")
    style(ax, f"{m}\nρ={rho:.3f}, ‖E‖={nE:.2f}")
    ax.title.set_fontsize(6.8)
fig.text(0.08, 0.475, r"(b) eigenvalues of $E$; dashed: $|z|=\rho(E)$", fontsize=8, color=ink)
fig.savefig("tex/fig_sparse_spectra.pdf"); fig.savefig("tex/fig_sparse_spectra.png", dpi=200)
for m, (rho, nE, c12, _) in stats.items():
    print(f"{m:26s} rho={rho:.4f} ||E||={nE:.3f} c12={c12:.4f}")
