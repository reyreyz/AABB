"""Animation: pivoted QR of G = T T* (RB-GS, Poisson 31 x 31) picks the coarse points one by one,
then global LS exchanges repair the defects (grassmann.tex, test 16).  Output: anim/qr_cf.gif"""
import json, sys, os
import numpy as np
import scipy.linalg as sla
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
sys.argv, _a = sys.argv[:1], sys.argv
exec(open("chart_search.py").read().split('\nif __name__')[0])
sys.argv = _a

BLUE, ORANGE, GREEN, INK, INK2, GRID = "#257de0", "#f47230", "#008a17", "#191919", "#666666", "#c2c2c2"
M = Ms["rbgs"]; G = (I - M @ A) @ (I - M.T @ A)
R, piv = sla.qr(G, pivoting=True, mode="r")
rkk = np.abs(np.diag(R))                                     # residual norm of each new pivot column
nc_f, nc_c = len(std), len(red)

# exchange phase (full coarsening): record each exchange
V, r = slow_vectors(M, 56)
st = St(V, piv[:nc_f]); exch = []
while True:
    C = np.flatnonzero(st.isC); F = np.flatnonzero(~st.isC)
    rm = np.array([st.delta(np.array([c]), np.array([], int))[0] for c in C])
    ad = np.array([st.delta(np.array([], int), np.array([f]))[0] for f in F])
    best = None
    for c in C[np.argsort(rm)[:8]]:
        for f in F[np.argsort(ad)[:8]]:
            d, data = st.delta(np.array([c]), np.array([f]))
            if d < -1e-12 and (best is None or d < best[0]): best = (d, data, c, f)
    if best is None: break
    st.commit(best[1]); exch.append((int(best[2]), int(best[3]), st.e()))
e0 = St(V, piv[:nc_f]).e()

# frames: QR phase (3 pivots per frame up to 481), hold, exchange phase (6 frames each), hold
step = 4
qr_frames = [("qr", k) for k in list(range(step, nc_c + 1, step)) + [nc_c]]
frames = qr_frames + [("hold", nc_c)] * 10 + [("ex", j) for j in range(len(exch) + 1) for _ in range(6)] + [("end", len(exch))] * 16

fig = plt.figure(figsize=(9.6, 3.6), dpi=100)
ax1 = fig.add_axes([0.02, 0.08, 0.3, 0.78]); ax2 = fig.add_axes([0.34, 0.08, 0.3, 0.78]); ax3 = fig.add_axes([0.71, 0.2, 0.27, 0.62])
for ax in (ax1, ax2):
    ax.set_xlim(-1, N); ax.set_ylim(-1, N); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color(GRID)
ax1.scatter(ij[red, 0], ij[red, 1], s=9, facecolor="none", edgecolor=GRID, lw=0.6)
ax2.scatter(ij[std, 0], ij[std, 1], s=16, facecolor="none", edgecolor=GRID, lw=0.7)
s1 = ax1.scatter([], [], s=9, color=BLUE); s2 = ax2.scatter([], [], s=16, color=BLUE)
bad2 = ax2.scatter([], [], s=34, facecolor="none", edgecolor=ORANGE, lw=1.4)
hole2 = ax2.scatter([], [], s=34, facecolor="none", edgecolor=GREEN, lw=1.4)
arrows = []
t1 = ax1.set_title("", fontsize=9, color=INK); t2 = ax2.set_title("", fontsize=9, color=INK)
ax3.semilogy(np.arange(1, nc_c + 6), rkk[:nc_c + 5], color=INK2, lw=1)
ax3.axvline(nc_f, color=GRID, lw=0.8, ls="--"); ax3.axvline(nc_c, color=GRID, lw=0.8, ls="--")
ax3.text(nc_f, 1.3, "225", ha="center", fontsize=7, color=INK2); ax3.text(nc_c, 1.3, "481", ha="center", fontsize=7, color=INK2)
cur, = ax3.plot([], [], "o", color=BLUE, ms=4)
ax3.set_xlabel("pivot k", fontsize=8); ax3.set_title("|R_kk|: residual of pivot column", fontsize=8, color=INK)
ax3.tick_params(labelsize=7); [s.set_color(GRID) for s in ax3.spines.values()]
foot = fig.text(0.5, 0.02, "", ha="center", fontsize=8.5, color=INK)


def draw(fr):
    kind, k = fr
    for a in arrows: a.remove()
    arrows.clear()
    kc = min(k, nc_c) if kind in ("qr", "hold") else nc_c
    C1 = piv[:kc]; s1.set_offsets(ij[C1][:, :2] if kc else np.empty((0, 2)))
    t1.set_text(f"checkerboard target: {len(np.intersect1d(C1, red))}/{kc} red")
    if kind in ("qr", "hold"):
        C2 = piv[:min(k, nc_f)]
        cur.set_data([kc], [rkk[kc - 1]])
        foot.set_text("phase 1: column-pivoted QR of G = T T*  (greedy max volume, no eigenvectors)")
    else:
        Cset = set(piv[:nc_f].tolist())
        for c, f, _ in exch[:k]: Cset.discard(c); Cset.add(f)
        C2 = np.array(sorted(Cset))
        if kind == "ex" and k < len(exch):
            c, f, _ = exch[k]
            arrows.append(ax2.annotate("", xy=ij[f], xytext=ij[c], arrowprops=dict(arrowstyle="->", color=INK, lw=1.2)))
        ek = exch[k - 1][2] if k else e0
        foot.set_text(f"phase 2: global exchange {k}/{len(exch)}  (drop C point, add F point; LS error e(C) = {ek:.5f})")
    s2.set_offsets(ij[C2] if len(C2) else np.empty((0, 2)))
    full = len(C2) == nc_f
    extra = np.setdiff1d(C2, std); hole = np.setdiff1d(std, C2) if full else np.empty(0, int)
    bad2.set_offsets(ij[extra] if len(extra) else np.empty((0, 2)))
    hole2.set_offsets(ij[hole] if len(hole) else np.empty((0, 2)))
    t2.set_text(f"full-coarsening target: {len(np.intersect1d(C2, std))}/{len(C2)} on lattice")
    return []


os.makedirs("anim", exist_ok=True)
FuncAnimation(fig, draw, frames=frames, interval=60).save("anim/qr_cf.gif", writer=PillowWriter(fps=16))
draw(frames[len(qr_frames)]); fig.savefig("anim/qr_cf_after_qr.png", dpi=110)
draw(frames[-1]); fig.savefig("anim/qr_cf_final.png", dpi=110)
print("exchanges", [(ij[c].tolist(), ij[f].tolist()) for c, f, _ in exch])
