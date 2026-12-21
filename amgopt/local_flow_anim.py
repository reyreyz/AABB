"""Animation of local_flow.py on the 63 x 63 grid (perturbed G, 1e-6): local QR picks, chart moves, P/R flow.
Stage 1 (once, ~8 min): run the pipeline with TRACE on, cache to results/local_flow_anim_63.json.
Stage 2 (seconds): render anim/local_flow_63.gif from the cache only.   Usage: python local_flow_anim.py [--recompute]"""
import sys, os, json, time
import numpy as np
cache = "results/local_flow_anim_63.json"
if "--recompute" in sys.argv or not os.path.exists(cache) or "order" not in json.load(open(cache)):
    import scipy.sparse as sp
    sys.argv = ["x", "63", "1e-6"]
    exec(open("local_flow.py").read().split('if __name__ == "__main__":')[0])
    TRACE = {}
    C = local_qr(G, nc, pert=pert); C, r, hist, nmov = moves(C)
    P = ls_interp(C); E_ls = normEA(P, P.T.tocsr())[0]
    flows = {}
    for pg in (False, True):
        flow(P, P.T.tocsr(), pg=pg); key = "flow_pg" if pg else "flow_gal"; flows[key] = []
        for t, pd, rd, pr, pc, rr, rc in TRACE[key][::2]:              # every 20 steps
            Pm = sp.csr_matrix((pd, (pr, pc)), shape=P.shape); Rm = sp.csr_matrix((rd, (rr, rc)), shape=P.T.shape)
            flows[key].append((t, *normEA(Pm, Rm if pg else Pm.T.tocsr())))
    isC0 = np.zeros(n, bool); isC0[TRACE["qr_order"]] = True
    isCf = np.zeros(n, bool); isCf[full] = True
    json.dump({"N": N, "nc": nc, "order": [int(c) for c in TRACE["qr_order"]], "moves": TRACE["moves"],
               "F0": float(sum(r_point(i, isC0) for i in range(n))), "F_full": float(sum(r_point(i, isCf) for i in range(n))),
               "E_ls": E_ls, "flows": flows}, open(cache, "w"))

t0 = time.time()
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap
d = json.load(open(cache)); N, nc = d["N"], d["nc"]; n = N * N; order, mv, flows = d["order"], d["moves"], d["flows"]
BLUE, ORANGE, GREEN, PURPLE, RED, INK, INK2, GRID = "#257de0", "#f47230", "#008a17", "#6a4ce2", "#e0245e", "#191919", "#666666", "#c2c2c2"
I_, J_ = np.divmod(np.arange(n), N); isfull = (I_ % 2 == 1) & (J_ % 2 == 1)

def image(isC):                                                    # 0 F, 1 C on lattice, 2 C off lattice, 3 F without C neighbour
    g = isC.reshape(N, N); p = np.pad(g, 1); nb = np.zeros_like(g)
    for a in range(3):
        for b in range(3): nb |= p[a:a + N, b:b + N]
    img = np.where(g, np.where(isfull.reshape(N, N), 1, 2), np.where(nb, 0, 3)); return img

states = [np.zeros(n, bool)]; s_ = np.zeros(n, bool); s_[order] = True; states = [s_.copy()]
for kind, rem, add, F in mv:
    s_[rem] = False; s_[add] = True; states.append(s_.copy())
lat = [int((s & isfull).sum()) for s in states]; Fm = [d["F0"]] + [m[3] for m in mv]
qr_frames = [("qr", k) for k in list(range(0, nc, 40)) + [nc]] + [("qr", nc)] * 6
mv_frames = [("mv", k) for k in list(range(0, len(mv), 6)) + [len(mv)]] + [("mv", len(mv))] * 6
fl_frames = [("fl", k) for k in range(len(flows["flow_gal"]))] + [("fl", len(flows["flow_gal"]) - 1)] * 12
frames = qr_frames + mv_frames + fl_frames

fig = plt.figure(figsize=(9.0, 4.4), dpi=72)
ax = fig.add_axes([0.02, 0.1, 0.44, 0.8]); ax.set_xticks([]); ax.set_yticks([]); [x.set_color(GRID) for x in ax.spines.values()]
im = ax.imshow(image(np.zeros(n, bool)), cmap=ListedColormap(["#ffffff", BLUE, ORANGE, RED]), vmin=0, vmax=3, interpolation="nearest")
ttl = ax.set_title("", fontsize=9, color=INK)
a1 = fig.add_axes([0.56, 0.6, 0.36, 0.3]); a2 = fig.add_axes([0.56, 0.13, 0.36, 0.3])
for a in (a1, a2): a.tick_params(labelsize=7); [x.set_color(GRID) for x in a.spines.values()]
a1.set_title("chart moves: lattice points (blue), $F_{loc}$ (grey, right)", fontsize=8, color=INK)
a1.set_xlim(0, len(mv)); a1.set_ylim(0, nc * 1.08); a1.axhline(nc, color=BLUE, lw=0.7, ls="--"); a1.set_xlabel("accepted move", fontsize=7)
a1b = a1.twinx(); a1b.set_yscale("log"); a1b.set_ylim(d["F_full"] * 0.8, max(Fm) * 1.2); a1b.axhline(d["F_full"], color=INK2, lw=0.7, ls=":")
a1b.tick_params(labelsize=6); [x.set_color(GRID) for x in a1b.spines.values()]
l_lat, = a1.plot([], [], color=BLUE, lw=1.5); l_F, = a1b.plot([], [], color=INK2, lw=1.2)
ts = [c[0] for c in flows["flow_gal"]]
a2.set_title(r"P/R flow: $\|E\|_A$ (solid), $\rho(E)$ (dotted)", fontsize=8, color=INK)
a2.set_xlim(0, ts[-1]); a2.set_ylim(0, d["E_ls"] * 1.15); a2.axhline(d["E_ls"], color=GRID, lw=0.8, ls="--")
a2.text(2, d["E_ls"] * 1.03, "LS interpolation", fontsize=6.5, color=INK2); a2.set_xlabel("flow step", fontsize=7)
lines = {k: (a2.plot([], [], color=c, lw=1.5, label=lab)[0], a2.plot([], [], color=c, lw=1, ls=":")[0])
         for k, c, lab in (("flow_gal", GREEN, "Galerkin"), ("flow_pg", PURPLE, "Petrov-Galerkin"))}
a2.legend(fontsize=6.5, frameon=False, loc="center right")
foot = fig.text(0.5, 0.02, "", ha="center", fontsize=8, color=INK)

def draw(fr):
    ph, k = fr
    if ph == "qr":
        s = np.zeros(n, bool); s[order[:k]] = True
        l_lat.set_data([], []); l_F.set_data([], [])
        for l1, l2 in lines.values(): l1.set_data([], []); l2.set_data([], [])
        ttl.set_text(f"1. local QR of G = TT*: {k}/{nc} points, {int((s & isfull).sum())} on lattice")
        foot.set_text("greedy max residual, local projections; tie-breaking noise 1e-6 -> shifted patches (orange)")
    elif ph == "mv":
        s = states[k]; kinds = {}
        for m in mv[:k]: kinds[m[0]] = kinds.get(m[0], 0) + 1
        l_lat.set_data(range(k + 1), lat[:k + 1]); l_F.set_data(range(k + 1), Fm[:k + 1])
        ttl.set_text(f"2. chart moves: {k}/{len(mv)},  {lat[k]}/{nc} on lattice")
        foot.set_text("  ".join(f"{a} {b}" for a, b in kinds.items()) + f";  F_loc {Fm[k]:.1f} (full {d['F_full']:.1f})")
    else:
        s = states[-1]
        for key, (l1, l2) in lines.items():
            l1.set_data(ts[:k + 1], [c[1] for c in flows[key][:k + 1]]); l2.set_data(ts[:k + 1], [c[2] for c in flows[key][:k + 1]])
        ttl.set_text(f"3. P/R gradient flow, step {ts[k]}  (chart fixed, {lat[-1]}/{nc})")
        foot.set_text(f"||E||_A: LS {d['E_ls']:.3f} -> Galerkin {flows['flow_gal'][k][1]:.3f},  Petrov-Galerkin {flows['flow_pg'][k][1]:.3f}")
    im.set_data(image(s)); return []

os.makedirs("anim", exist_ok=True)
FuncAnimation(fig, draw, frames=frames, interval=110).save("anim/local_flow_63.gif", writer=PillowWriter(fps=9))
draw(qr_frames[-1]); fig.savefig("anim/local_flow_63_qr.png", dpi=110)
draw(frames[-1]); fig.savefig("anim/local_flow_63_final.png", dpi=110)
print(f"render {time.time() - t0:.1f} s, {len(frames)} frames")
