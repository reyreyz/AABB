"""Spectrum figure for method.tex: n=3969, 5-level V(1,1), k=12 (dense, for checking only).
(a) sigma_i(E^12) sorted;  (b) ||E^j||_2, j=1..24 (non-normal transient)."""
import numpy as np
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core import Hierarchy, make_E

N, L, k, J = 63, 5, 12, 24
H = Hierarchy(N, L)
E1 = jax.jit(make_E(H, "V", (1, 1), k=1, remat=False)[0])


def load(tag):
    z = np.load(f"theta_N{N}_L{L}_V_k{k}_{tag}.npz")
    return {key: [jnp.asarray(z[f"{key}{l}"]) for l in range(L - 1)] for key in ("P", "R", "Mpre", "Mpost")}


def norm2(B, it=60, r=4, seed=0):
    """sigma_1(B) by block subspace iteration (dense B)."""
    V = np.linalg.qr(np.random.default_rng(seed).standard_normal((B.shape[1], r)))[0]
    for _ in range(it):
        V = np.linalg.qr(B.T @ (B @ V))[0]
    return np.linalg.svd(B @ V, compute_uv=False)[0]


cases = [("bilinear, RB-GS (initial)", H.theta0), ("optimised: 2-norm", load("2")),
         ("optimised: Frobenius", load("fro")), ("optimised: Schatten-4", load("s4"))]
import os
cache = "tex/spectrum_data.npz"
out = {}
if os.path.exists(cache):
    z = np.load(cache, allow_pickle=True)
    out = {name: (z[f"sv{i}"], z[f"nrm{i}"]) for i, (name, _) in enumerate(cases)}
for name, th in (cases if not out else []):
    E = np.asarray(E1(th, jnp.eye(H.n)))
    Ej, nrm = np.eye(H.n), []
    for j in range(1, J + 1):
        Ej = Ej @ E                                            # E^j
        nrm.append(norm2(Ej))
        if j == k:
            sv = np.linalg.svd(Ej, compute_uv=False)           # sigma_i(E^k)
    out[name] = (sv, np.array(nrm))
    print(f"{name:28s} ||E||={nrm[0]:.4f} ||E^12||={nrm[k-1]:.4e} ||E^24||={nrm[-1]:.4e} "
          f"sigma_100/sigma_1={sv[99]/sv[0]:.2e}", flush=True)

np.savez(cache, **{f"sv{i}": v[0] for i, v in enumerate(out.values())},
         **{f"nrm{i}": v[1] for i, v in enumerate(out.values())})

# --- figure (palette slots 1-4, validated; linestyles = secondary encoding) -----------
ink, ink2, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
cols = ["#257de0", "#f47230", "#00b894", "#f2a600"]
ls = ["-", "--", "-.", ":"]
plt.rcParams.update({"font.size": 8, "axes.edgecolor": axis, "axes.labelcolor": ink2,
                     "xtick.color": ink2, "ytick.color": ink2, "axes.linewidth": 0.6})
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.7))
for c, l, (name, (sv, nrm)) in zip(cols, ls, out.items()):
    keep = sv >= 1e-16 * sv[0]                                 # below eps*sigma_1 = round-off
    ax[0].semilogy(np.arange(1, keep.sum() + 1), sv[keep], color=c, ls=l, lw=1.4, label=name)
    ax[1].semilogy(np.arange(1, J + 1), nrm, color=c, ls=l, lw=1.4, marker="o", ms=2.5, label=name)
ax[0].set_xlabel(r"$i$"); ax[0].set_title(r"(a) $\sigma_i(E^{12})$", color=ink, fontsize=8.5)
ax[1].set_xlabel(r"$j$"); ax[1].set_title(r"(b) $\|E^{j}\|_2$", color=ink, fontsize=8.5)
ax[1].axvline(k, color=axis, lw=0.8)
ax[1].text(k + 0.4, ax[1].get_ylim()[1] ** 0.98, r"$k=12$", color=ink2, fontsize=7, va="top")
for a in ax:
    a.grid(True, which="major", color=grid, lw=0.5); a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
# direct labels at the right end of panel (b), de-collided in log10 space
ends = sorted(((np.log10(nrm[-1]), name) for name, (sv, nrm) in out.items()))
ypos, gap = [], 3.0                                            # min separation in decades
for y, _ in ends:
    ypos.append(max(y, ypos[-1] + gap) if ypos else y)
for (y, name), yl in zip(ends, ypos):
    ax[1].annotate(name.split(": ")[-1].split(" (")[0], (J, 10 ** y), xytext=(J + 1, 10 ** yl),
                   color=ink2, fontsize=6.5, va="center")
ax[1].set_xlim(0.5, J + 8); ax[1].set_xticks([1, 6, 12, 18, 24])
h, lab = ax[0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=7, labelcolor=ink2,
           bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig("tex/fig_spectrum.pdf"); fig.savefig("tex/fig_spectrum.png", dpi=200)
