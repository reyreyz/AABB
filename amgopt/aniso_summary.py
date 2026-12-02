"""Dense (unconstrained P, R) vs sparse vs classical: table + three figures for method.tex.

  fig_dense_summary : c_12 vs eps, Dirichlet | periodic
  fig_dense_curves  : c_j = ||E^j||_2^{1/j}, j = 1..24, for the eps = 0.01 cases
  fig_dense_spectra : Dirichlet eps = 0.01: sigma_i(E^12) and eigenvalues of E (needs saved P, W)
"""
import json, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results/aniso_twogrid_n1000.json"))
D = json.load(open(sys.argv[2] if len(sys.argv) > 2 else "aniso_dense.json"))
TH = sys.argv[3] if len(sys.argv) > 3 else "results"
K = 12
c = lambda rec: np.asarray(rec[0])
SPARSE = ("ours P,R", "ours P,R,M", "ours R=P^T,M")

rows = []
for cs in S:
    if cs not in D:
        continue
    bc, e = cs.split("_eps")
    best = min(SPARSE, key=lambda m: c(S[cs][m])[K - 1])
    rows.append({"case": f"{bc} ε={e}", "tag": cs, "bc": bc, "eps": float(e),
                 "bilinear": c(S[cs]["bilinear"]), "ideal": c(S[cs]["ideal"]), "opt": c(S[cs]["opt-2"]),
                 "sparse": c(S[cs][best]), "sparse which": best,
                 "dense": c(D[cs]["dense k=12 init=opt"]), "dense_b": c(D[cs]["dense k=12 init=bilinear"]),
                 "rho": {"opt": S[cs]["opt-2"][1], "dense": D[cs]["dense k=12 init=opt"][1],
                         "dense_b": D[cs]["dense k=12 init=bilinear"][1], "sparse": S[cs][best][1]}})

COLS = ["bilinear", "ideal", "opt", "sparse", "dense", "dense_b"]
NAME = {"bilinear": "bilinear", "ideal": "ideal", "opt": "optimal k=1", "sparse": "ours sparse (best)",
        "dense": "ours dense k=12", "dense_b": "ours dense k=12 (from bilinear)"}
print("| case | " + " | ".join(NAME[m] for m in COLS) + " | ρ opt | ρ dense | ‖E‖₂ dense |")
print("|" + "---|" * (len(COLS) + 4))
for r in rows:
    print(f"| {r['case']} | " + " | ".join(f"{r[m][K-1]:.3f}" for m in COLS)
          + f" | {r['rho']['opt']:.3f} | {r['rho']['dense']:.3f} | {r['dense'][0]:.2f} |")
print("\nbest sparse variant:", {r["case"]: r["sparse which"] for r in rows})
print("\nratio c12(opt k=1)/c12(dense):", {r["case"]: round(float(r["opt"][K-1] / r["dense"][K-1]), 2) for r in rows})

# ---- style: validated slots; entity -> colour fixed across this section's figures -------------
COL = {"bilinear": "#257de0", "dense": "#f47230", "opt": "#00b894", "sparse": "#f2a600",
       "ideal": "#ee7fac", "dense_b": "#008a17"}
LS = {"bilinear": "-", "dense": "-", "opt": "-", "sparse": ":", "ideal": "--", "dense_b": "-."}
MK = {"bilinear": "o", "dense": "v", "opt": "D", "sparse": "^", "ideal": "s", "dense_b": "x"}
ink, ink2, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": axis, "axes.labelcolor": ink2,
                     "xtick.color": ink2, "ytick.color": ink2, "axes.linewidth": 0.6})


def style(ax, title=None):
    if title:
        ax.set_title(title, color=ink, fontsize=8.5)
    ax.grid(True, which="major", color=grid, lw=0.5); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def legend(fig, ax, ncol, y=-0.01):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=ncol, frameon=False, fontsize=7, labelcolor=ink2,
               bbox_to_anchor=(0.5, y))


# ---- (A) summary: c_12 vs eps ---------------------------------------------------------------
same_bi = max(abs(r["bilinear"][K - 1] - r["ideal"][K - 1]) for r in rows) < 5e-3
show = (["bilinear"] if same_bi else ["bilinear", "ideal"]) + ["opt", "sparse", "dense"]
fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.75), sharey=True)
for ax, bc in zip(axs, ["dirichlet", "periodic"]):
    rr = sorted([r for r in rows if r["bc"] == bc], key=lambda r: -r["eps"])
    if not rr:
        ax.set_visible(False); continue
    x = [r["eps"] for r in rr]
    for m in show:
        lbl = "bilinear ≈ ideal" if (m == "bilinear" and same_bi) else NAME[m]
        ax.semilogx(x, [r[m][K - 1] for r in rr], color=COL[m], ls=LS[m], marker=MK[m], ms=3.5,
                    lw=1.4, label=lbl)
    ax.invert_xaxis(); ax.set_xticks(x); ax.set_xticklabels([f"{v:g}" for v in x])
    ax.set_xlabel("ε   (stronger anisotropy →)")
    ax.axhline(1.0, color=axis, lw=0.7)
    style(ax, bc)
axs[0].set_ylabel(r"$\|E^{12}\|_2^{1/12}$"); axs[0].set_ylim(0, 1.1)
legend(fig, axs[0], len(show))
fig.tight_layout(rect=(0, 0.09, 1, 1))
fig.savefig("tex/fig_dense_summary.pdf"); fig.savefig("tex/fig_dense_summary.png", dpi=200)

# ---- (B) c_j curves for the eps = 0.01 cases ---------------------------------------------------
show = ["bilinear", "opt", "sparse", "dense", "dense_b"]
pick = [r for r in rows if r["eps"] == 0.01]
if pick:
    fig, axs = plt.subplots(1, len(pick), figsize=(6.8, 2.75), sharey=True, squeeze=False)
    for ax, r in zip(axs[0], pick):
        for m in show:
            jj = np.arange(1, len(r[m]) + 1)
            ax.semilogy(jj, r[m], color=COL[m], ls=LS[m], marker=MK[m], ms=2.8, markevery=3, lw=1.3,
                        label=NAME[m])
        ax.axvline(K, color=axis, lw=0.7)
        ax.text(K + 0.4, 7, "k = 12", color=ink2, fontsize=7, va="top")
        ax.axhline(1.0, color=axis, lw=0.7)
        ax.set_xlabel("j (cycles)")
        style(ax, r["case"])
    axs[0, 0].set_ylabel(r"$\|E^{j}\|_2^{1/j}$"); axs[0, 0].set_ylim(0.04, 10)
    legend(fig, axs[0, 0], 5)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig("tex/fig_dense_curves.pdf"); fig.savefig("tex/fig_dense_curves.png", dpi=200)

# ---- (C) spectra, Dirichlet eps = 0.01 --------------------------------------------------------
f_th = f"{TH}/dense_dirichlet_eps0.01_k12_opt.npz"
if os.path.exists(f_th):
    sys.argv = sys.argv[:1]
    exec(open("aniso_twogrid.py").read().split("results = {}")[0])
    import jax.numpy as jnp
    from core import Hierarchy, to_dense
    H = Hierarchy(31, 2, eps=0.01)
    A, T = dense_parts(H); nc = H.Ppat[0].shape[1]
    z = np.load(f_th)
    U, _, _ = np.linalg.svd(T)
    P0 = np.asarray(to_dense(H.Ppat[0], H.theta0["P"][0]))
    Es = {"bilinear": E_of(A, T, P0, P0.T), "opt": E_of(A, T, U[:, :nc], U[:, :nc].T @ np.linalg.inv(A)),
          "dense": T - z["P"] @ np.linalg.solve(z["W"] @ z["P"], z["W"] @ T)}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw={"width_ratios": [1.35, 1]})
    for m in ["bilinear", "opt", "dense"]:
        sv = np.linalg.svd(np.linalg.matrix_power(Es[m], K), compute_uv=False)
        keep = sv >= 1e-16 * sv[0]
        a1.semilogy(np.arange(1, keep.sum() + 1), sv[keep], color=COL[m], ls=LS[m], lw=1.4, label=NAME[m])
    a1.set_xlabel("i"); style(a1, r"(a) $\sigma_i(E^{12})$")
    th_ = np.linspace(0, 2 * np.pi, 400)
    for m, mk in [("opt", "o"), ("dense", "v")]:
        lam = np.linalg.eigvals(Es[m]); rho = np.abs(lam).max(); nE = np.linalg.norm(Es[m], 2)
        a2.scatter(lam.real, lam.imag, s=7, marker=mk, facecolor="none" if m == "opt" else COL[m],
                   edgecolor=COL[m], lw=0.6, label=f"{NAME[m]}: ρ={rho:.3f}, ‖E‖₂={nE:.2f}")
        a2.plot(rho * np.cos(th_), rho * np.sin(th_), color=COL[m], lw=0.9, ls="--")
    a2.set_aspect("equal"); a2.set_xlim(-0.6, 0.6); a2.set_ylim(-0.6, 0.6)
    ins = a2.inset_axes([0.6, 0.6, 0.38, 0.38])                      # zoom on the dense spectrum
    lamd = np.linalg.eigvals(Es["dense"]); rd = np.abs(lamd).max()
    ins.scatter(lamd.real, lamd.imag, s=3, marker="v", color=COL["dense"], lw=0)
    ins.plot(rd * np.cos(th_), rd * np.sin(th_), color=COL["dense"], lw=0.8, ls="--")
    ins.set_xlim(-1.15 * rd, 1.15 * rd); ins.set_ylim(-1.15 * rd, 1.15 * rd); ins.set_aspect("equal")
    tk = float(f"{0.7 * rd:.2g}")
    ins.set_xticks([-tk, tk]); ins.set_yticks([])
    ins.tick_params(labelsize=5.5, colors=ink2, length=2)
    for sp in ins.spines.values():
        sp.set_color(axis); sp.set_linewidth(0.5)
    ins.set_title(f"zoom ×{0.6 / (1.15 * rd):.0f}", fontsize=6, color=ink2, pad=2)
    a2.set_xlabel("Re λ"); a2.set_ylabel("Im λ"); style(a2, r"(b) eigenvalues of $E$,  $|z|=\rho(E)$ dashed")
    h1, l1 = a1.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a1.legend(h1, l1, frameon=False, fontsize=6.8, labelcolor=ink2, loc="lower left")
    a2.legend(h2, l2, frameon=False, fontsize=6.3, labelcolor=ink2, loc="upper center",
              bbox_to_anchor=(0.5, -0.2), ncol=1)
    fig.tight_layout()
    fig.savefig("tex/fig_dense_spectra.pdf"); fig.savefig("tex/fig_dense_spectra.png", dpi=200)
    for m in Es:
        print(f"spectra {m}: rho={np.abs(np.linalg.eigvals(Es[m])).max():.4f}  ||E||={np.linalg.norm(Es[m], 2):.3f}  "
              f"||E^12||={np.linalg.norm(np.linalg.matrix_power(Es[m], K), 2):.3e}")
