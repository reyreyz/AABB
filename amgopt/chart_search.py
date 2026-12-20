"""Search strategies for the LS-interpolation chart criterion on Poisson (grassmann.tex, test 16).

e(C) = sum_{i in F} min_x |V_i - x V_{N_i(C)}|^2 / |V|^2,  V = r slowest vectors of T T*,  N_i(C) = C within distance 2.
(a) patch moves: shift every C point of a square patch by one lattice vector (moves a domain wall);
    a1 = zero-temperature patch descent from the annealed charts, a2 = annealing with single + patch moves.
(b) zone annealing: cold region grows from a corner behind a front, hot ahead (one nucleus, no walls).
(c) seeded growth: from one random point, add the frontier point (distance <= 3 of C) of largest error decrease.
(d) bootstrap flow: range move Y = G P_LS(C) (G = T T*), Ritz top-r of range(Y) as test vectors,
    chart move = annealed exchanges (d) or exchanges + patch moves (d+a) scored by e(C) of the current test vectors.
Every final chart is judged by overlap with the classical chart, e(C), and ||E||_A with its sparse LS interpolation.
"""
import json, sys, time
import numpy as np
import scipy.linalg as sla
sys.argv, _a = sys.argv[:1], sys.argv
exec(open("chart_criteria.py").read().split("out = {}")[0])
sys.argv = _a

import os
if os.environ.get("NBMODE") == "strong":                        # N_i = distance 1, plus distance 2 with >= 2 paths
    S2 = np.abs(A) @ np.abs(A); off = S2[~Ab & (S2 > 0)]
    D2 = Ab | (S2 > 0.5 * (off.min() + off.max()))
    D4 = np.linalg.matrix_power(D2.astype(int), 2) > 0
NB = [np.flatnonzero(D2[i]) for i in range(n)]
D3 = np.linalg.matrix_power(Ab.astype(int), 3) > 0
SH = np.array([(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)])
w_, Q_ = np.linalg.eigh(A); Ah, Aih = (Q_ * np.sqrt(w_)) @ Q_.T, (Q_ / np.sqrt(w_)) @ Q_.T


def fit(V, i, isC):
    """min_x |V_i - x V_nb|: returns (error, nb, x)."""
    nb = NB[i][isC[NB[i]]]
    if nb.size == 0:
        return V[i] @ V[i], nb, None
    x, *_ = np.linalg.lstsq(V[nb].T, V[i], rcond=1e-10)
    r = V[i] - x @ V[nb]
    return r @ r, nb, x


class St:
    """Chart state with cached row errors e_i."""
    def __init__(s, V, C):
        s.V = V; s.tot = np.sum(V ** 2)
        s.isC = np.zeros(n, bool); s.isC[np.asarray(C, int)] = True
        s.err = np.array([0.0 if s.isC[i] else fit(V, i, s.isC)[0] for i in range(n)])

    def delta(s, rem, add):
        rows = np.flatnonzero(D2[np.concatenate([rem, add]).astype(int)].any(0))
        isC2 = s.isC.copy(); isC2[rem] = False; isC2[add] = True
        new = np.array([0.0 if isC2[i] else fit(s.V, i, isC2)[0] for i in rows])
        return (new.sum() - s.err[rows].sum()) / s.tot, (rows, new, isC2)

    def commit(s, data):
        rows, new, s.isC = data; s.err[rows] = new

    def e(s):
        return s.err.sum() / s.tot


def single(st, rng, c=None):
    c = rng.choice(np.flatnonzero(st.isC)) if c is None else c
    fs = np.flatnonzero(D2[c] & ~st.isC)
    return None if fs.size == 0 else (np.array([c]), np.array([rng.choice(fs)]))


def patch(st, rng, Rmax=8, c=None):
    c = rng.choice(np.flatnonzero(st.isC)) if c is None else c
    R = rng.integers(1, Rmax + 1); sh = SH[rng.integers(8)]
    pts = np.flatnonzero(st.isC & (np.abs(ij - ij[c]).max(1) <= R))
    new = ij[pts] + sh
    if (new < 0).any() or (new >= N).any():
        return None
    newi = new[:, 0] * N + new[:, 1]
    if (st.isC[newi] & ~np.isin(newi, pts)).any():
        return None
    return np.setdiff1d(pts, newi), np.setdiff1d(newi, pts)


def anneal(st, moves, t0, t1, p_patch, rng):
    acc = 0
    for m in range(moves):
        t = t0 * (t1 / t0) ** (m / moves) if t0 > 0 else 0.0
        mv = patch(st, rng) if rng.random() < p_patch else single(st, rng)
        if mv is None:
            continue
        d, data = st.delta(*mv)
        if d <= 0 or (t > 0 and rng.random() < np.exp(-d / t)):
            st.commit(data); acc += 1
    return acc


def zone_anneal(st, moves, t_hot, t_cold, rng, band=6):
    """Front f(m) sweeps i + j from 0 to 2N; temperature t_cold behind the front, t_hot ahead.
    Proposals are drawn among C points within the band |i + j - f| <= band."""
    s_ = ij.sum(1); acc = 0
    for m in range(moves):
        f = 2.2 * N * m / moves - 2
        Cb = np.flatnonzero(st.isC & (np.abs(s_ - f) <= band))
        if Cb.size == 0:
            continue
        c = rng.choice(Cb)
        mv = single(st, rng, c)
        if mv is None:
            continue
        t = t_cold if s_[c] <= f else t_hot
        d, data = st.delta(*mv)
        if d <= 0 or rng.random() < np.exp(-d / t):
            st.commit(data); acc += 1
    return acc


def grow(V, nc, rng):
    """Seeded greedy growth: C = {seed}; repeatedly add the frontier point of largest error decrease."""
    st = St(V, [rng.integers(n)])
    gain = np.full(n, np.nan)
    def upd(qs):
        for q in qs:
            gain[q] = -st.delta(np.array([], int), np.array([q]))[0]
    upd(np.flatnonzero(D3[st.isC].any(0) & ~st.isC))
    while st.isC.sum() < nc:
        front = np.flatnonzero(D3[st.isC].any(0) & ~st.isC)
        g = gain[front]; ok = ~np.isnan(g)
        if not ok.all():
            upd(front[~ok]); g = gain[front]
        top = front[g >= g.max() - 1e-12]
        p = rng.choice(top)
        st.commit(st.delta(np.array([], int), np.array([p]))[1]); gain[p] = np.nan
        upd(np.flatnonzero(D4[p] & ~st.isC & D3[st.isC].any(0)))
    return st


def P_ls(V, C):
    """Sparse interpolation from the chart: P_C = 1, P_i = argmin |V_i - x V_{N_i(C)}| on F."""
    isC = np.zeros(n, bool); isC[C] = True
    col = -np.ones(n, int); col[C] = np.arange(len(C))
    P = np.zeros((n, len(C))); P[C, col[C]] = 1
    for i in np.flatnonzero(~isC):
        _, nb, x = fit(V, i, isC)
        if x is not None:
            P[i, col[nb]] = x
    return P


def normEA(P, M):
    E = (I - P @ np.linalg.solve(P.T @ A @ P, P.T @ A)) @ (I - M @ A)
    return float(np.linalg.norm(Ah @ E @ Aih, 2))


def boot(M, nc, r, steps, K, p_patch, t0, t1, rng):
    """Bootstrap flow: range move with G = T T*, chart move by annealed exchanges on e(C; current test vectors)."""
    G = (I - M @ A) @ (I - M.T @ A)
    C = rng.permutation(n)[:nc]
    Vr = np.linalg.qr(rng.standard_normal((n, r)))[0]
    for t in range(steps):
        Y = G @ P_ls(Vr, C)                                     # range move
        Q = np.linalg.qr(Y)[0]
        w, Z = np.linalg.eigh(Q.T @ G @ Q)
        Vr = Q @ Z[:, -r:]                                      # Ritz: r slowest test vectors
        st = St(Vr, C)
        tt = t0 * (t1 / t0) ** (t / max(1, steps - 1))
        anneal(st, K, tt, tt, p_patch, rng)                     # chart move
        C = np.flatnonzero(st.isC)
    return C


def judge(V, C, ref, M, t_sec):
    C = np.sort(np.asarray(C, int))
    return {"overlap": int(len(np.intersect1d(C, ref))), "nc": len(ref), "ls_err": float(St(V, C).e()),
            "normEA": normEA(P_ls(V, C), M), "sec": round(t_sec, 1), "C": C.tolist()}


if __name__ == "__main__":
    which = sys.argv[1:] or ["a1", "a2", "b", "c", "d", "da"]
    prev = json.load(open("results/anneal_chart.json"))
    fn = f"results/chart_search_{os.environ.get('NBMODE', 'd2')}_{'_'.join(which)}.json"; out = {}
    cases = [("rbgs", "full coarsening", std, 0.25), ("jacobi", "full coarsening", std, 0.25),
             ("rbgs", "checkerboard", red, 0.5)]
    for sm, target, ref, frac in cases:
        M = Ms[sm]; nc = len(ref)
        V, r = slow_vectors(M, int(frac * nc))
        key = f"{sm}, {target}"
        res = out.get(key, {})
        if "reference" not in res:
            res["reference"] = judge(V, ref, ref, M, 0)
            res["plain annealing"] = judge(V, prev[f"{key}, seed 0"]["C"], ref, M, 0)
            if os.environ.get("NBMODE") == "strong":           # plain annealing redone with the sharper N_i
                rng = np.random.default_rng(0); st = St(V, rng.permutation(n)[:nc])
                anneal(st, 40000, 1e-3, 1e-7, 0.0, rng); res["plain annealing"] = judge(V, np.flatnonzero(st.isC), ref, M, 0)
        for meth in which:
            rng = np.random.default_rng(0); t = time.time()
            if meth == "a1":                                    # patch descent from the annealed mosaic
                st = St(V, prev[f"{key}, seed 0"]["C"]); anneal(st, 20000, 0, 0, 0.7, rng)
                C = np.flatnonzero(st.isC)
            elif meth == "a2":                                  # annealing with single + patch moves
                st = St(V, rng.permutation(n)[:nc]); anneal(st, 40000, 1e-3, 1e-7, 0.5, rng)
                C = np.flatnonzero(st.isC)
            elif meth == "b":                                   # zone annealing from a corner
                st = St(V, rng.permutation(n)[:nc]); zone_anneal(st, 40000, 1e-3, 1e-7, rng)
                anneal(st, 5000, 0, 0, 0.0, rng); C = np.flatnonzero(st.isC)
            elif meth == "c":                                   # seeded growth + short descent
                st = grow(V, nc, rng); res["c raw"] = judge(V, np.flatnonzero(st.isC), ref, M, time.time() - t)
                anneal(st, 5000, 0, 0, 0.5, rng); C = np.flatnonzero(st.isC)
            elif meth in ("d", "da"):                           # bootstrap flow
                C = boot(M, nc, r, 60, 600, 0.5 if meth == "da" else 0.0, 1e-4, 1e-7, rng)
            res[meth] = judge(V, C, ref, M, time.time() - t)
            print(key, meth, {k: v for k, v in res[meth].items() if k != "C"}, flush=True)
            out[key] = res
            json.dump(out, open(fn, "w"), indent=1)
        print(key, "ref", {k: v for k, v in res["reference"].items() if k != "C"},
              "plain", {k: v for k, v in res["plain annealing"].items() if k != "C"}, flush=True)
