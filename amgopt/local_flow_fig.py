"""Figure for tex/volflow.tex, Sec. 9 / App. E: local algorithm on 63 x 63 (perturbed G), from results/local_flow_anim_63.json."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
d = json.load(open("results/local_flow_anim_63.json")); N, nc = d["N"], d["nc"]; n = N * N
BLUE, ORANGE, GREEN, PURPLE, RED, INK, INK2, GRID = "#257de0", "#f47230", "#008a17", "#6a4ce2", "#e0245e", "#191919", "#666666", "#c2c2c2"
I_, J_ = np.divmod(np.arange(n), N); isfull = (I_ % 2 == 1) & (J_ % 2 == 1)
s = np.zeros(n, bool); s[d["order"]] = True; lat = [int((s & isfull).sum())]; Fm = [d["F0"]] + [m[3] for m in d["moves"]]
img = np.where(s, np.where(isfull, 1, 2), 0).reshape(N, N)
for kind, rem, add, F in d["moves"]:
    s[rem] = False; s[add] = True; lat.append(int((s & isfull).sum()))
fig = plt.figure(figsize=(7.2, 2.45))
a0 = fig.add_axes([0.0, 0.05, 0.3, 0.78]); a0.imshow(img, cmap=ListedColormap(["#ffffff", BLUE, ORANGE]), interpolation="nearest")
a0.set_xticks([]); a0.set_yticks([]); [x.set_color(GRID) for x in a0.spines.values()]
a0.set_title(f"local QR: {lat[0]}/{nc} on the lattice", fontsize=8, color=INK)
a1 = fig.add_axes([0.37, 0.17, 0.25, 0.66]); a1.plot(lat, color=BLUE, lw=1.4); a1.axhline(nc, color=BLUE, lw=0.6, ls="--")
a1.set_ylim(0, nc * 1.08); a1.set_xlabel("accepted move", fontsize=7.5); a1.set_title("lattice points; $F_{loc}$ (grey, right)", fontsize=8, color=INK)
b1 = a1.twinx(); b1.semilogy(Fm, color=INK2, lw=1.1); b1.axhline(d["F_full"], color=INK2, lw=0.6, ls=":")
a2 = fig.add_axes([0.73, 0.17, 0.25, 0.66])
for key, c, lab in (("flow_gal", GREEN, "Galerkin"), ("flow_pg", PURPLE, "Petrov-Galerkin")):
    t = [x[0] for x in d["flows"][key]]
    a2.plot(t, [x[1] for x in d["flows"][key]], color=c, lw=1.4, label=lab); a2.plot(t, [x[2] for x in d["flows"][key]], color=c, lw=0.9, ls=":")
a2.axhline(d["E_ls"], color=GRID, lw=0.8, ls="--"); a2.set_ylim(0, d["E_ls"] * 1.12); a2.set_xlabel("flow step", fontsize=7.5)
a2.set_title(r"$\|E\|_A$ (solid), $\rho(E)$ (dotted)", fontsize=8, color=INK); a2.legend(fontsize=6.5, frameon=False, loc="upper right")
for a in (a1, b1, a2): a.tick_params(which="both", labelsize=6); [x.set_color(GRID) for x in a.spines.values()]
fig.savefig("tex/fig_localflow.pdf"); fig.savefig("tex/fig_localflow.png", dpi=150)
