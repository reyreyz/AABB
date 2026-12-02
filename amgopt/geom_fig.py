"""Fibre maps over the coarse Brillouin torus (periodic, eps = 0.01) for geometry.tex."""
import sys
import numpy as np
import scipy.linalg as sla
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
sys.argv, _a = sys.argv[:1], sys.argv
exec(open("aniso_twogrid.py").read().split("results = {}")[0])
sys.argv = _a
from core import Hierarchy, to_dense

N, eps = 32, 0.01
Nc = N // 2
H = Hierarchy(N, 2, eps=eps, bc="periodic", shift=1e-6)
A, T = dense_parts(H); n, nc = H.n, H.Ppat[0].shape[1]
F1 = np.fft.fft(np.eye(N), norm="ortho"); F = np.kron(F1, F1)         # unitary 2D DFT
fib = [[(q1 + Nc * s1) * N + (q2 + Nc * s2) for s1 in (0, 1) for s2 in (0, 1)]
       for q1 in range(Nc) for q2 in range(Nc)]                         # fibre F_q, q in B_c
Th = F @ T @ F.conj().T
s2 = np.array([np.linalg.svd(Th[np.ix_(f, f)], compute_uv=False)[1] for f in fib]).reshape(Nc, Nc)


def w(B):                                                               # w_q = ||Pr_q orth(B)||_F^2
    Bh = F @ sla.orth(B)
    return np.array([np.sum(np.abs(Bh[f]) ** 2) for f in fib]).reshape(Nc, Nc)


P0 = np.asarray(to_dense(H.Ppat[0], H.theta0["P"][0]))
U = np.linalg.svd(T)[0][:, :nc]
Pd = np.load("results/dense_periodic_eps0.01_k12_opt.npz")["P"]
maps = [(s2, r"(a) $\sigma_2(T_q)$  (stencil bound per fibre)", None),
        (w(P0), r"(b) $d(q)$: bilinear $P$", (0, 2)),
        (w(U), r"(c) $d(q)$: optimal $k{=}1$", (0, 2)),
        (w(Pd), r"(d) $w(q)$: dense $k{=}12$", (0, 2))]
blue = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]   # sequential ramp
cmap = LinearSegmentedColormap.from_list("blue", blue)
ink, ink2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 7.5, "axes.labelcolor": ink2, "xtick.color": ink2, "ytick.color": ink2})
fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.25))
ext = [0, np.pi, 0, np.pi]
for ax, (M, title, lim) in zip(axs, maps):
    im = ax.imshow(M.T, origin="lower", extent=ext, cmap=cmap,
                   vmin=(lim or (M.min(), M.max()))[0], vmax=(lim or (M.min(), M.max()))[1])
    ax.set_title(title, fontsize=7.2, color=ink)
    ax.set_xticks([0, np.pi / 2, np.pi]); ax.set_xticklabels(["0", "π/2", "π"])
    ax.set_yticks([0, np.pi / 2, np.pi]); ax.set_yticklabels(["0", "π/2", "π"])
    ax.set_xlabel(r"$q_x$ (weak, $\varepsilon$)")
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=6, colors=ink2); cb.outline.set_visible(False)
    if lim:
        cb.set_ticks([0, 1, 2])
axs[0].set_ylabel(r"$q_y$ (strong)")
fig.tight_layout()
fig.savefig("tex/fig_fibres.pdf"); fig.savefig("tex/fig_fibres.png", dpi=200)
corr = np.corrcoef(s2.ravel(), w(U).ravel())[0, 1]
print("corr(sigma2(T_q), d_opt(q)) =", round(corr, 3),
      "| mean sigma2 on d=2 fibres:", round(s2[np.round(w(U)) == 2].mean(), 3),
      "| on d=0 fibres:", round(s2[np.round(w(U)) == 0].mean(), 3))
