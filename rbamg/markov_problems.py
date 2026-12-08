"""Markov chain test problems (stationary distribution  A x = 0,  A = I - P^T,  P row-stochastic).
Standard benchmarks from the multilevel aggregation literature (De Sterck, Manteuffel, McCormick, Miller,
Pearson, Ruge, Sanders, 2008-2011): uniform 2D lattice, tandem queueing network, random walk on an
unstructured planar graph, plus a non-reversible lattice with drift."""
import numpy as np, scipy.sparse as sp


def _from_rates(rows, cols, vals, n):
    """row-stochastic P from nonnegative off-diagonal weights; the remaining mass stays on the diagonal"""
    W = sp.csr_matrix((vals, (rows, cols)), shape=(n, n)); W.sum_duplicates()
    s = np.asarray(W.sum(axis=1)).ravel()
    return W, s


def _A_from_P(P):
    n = P.shape[0]
    return sp.csr_matrix(sp.identity(n) - P.T)


def lattice(N):
    """random walk on an N x N lattice: each node moves to a uniformly chosen neighbour"""
    idx = np.arange(N * N).reshape(N, N); r, c = [], []
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        I = idx[max(0, -di):N - max(0, di), max(0, -dj):N - max(0, dj)]
        J = idx[max(0, di):N - max(0, -di) or None, max(0, dj):N - max(0, -dj) or None]
        r.append(I.ravel()); c.append(J.ravel())
    r, c = np.concatenate(r), np.concatenate(c)
    W, s = _from_rates(r, c, np.ones(len(r)), N * N)
    return _A_from_P(sp.diags(1 / s) @ W)


def tandem(N, mu=11 / 31, mu1=10 / 31, mu2=10 / 31):
    """tandem queueing network: arrivals (rate mu) to queue 1, service mu1 from queue 1 to queue 2, service mu2
    out of queue 2; queue lengths 0..N-1 each; probabilities are the rates (they sum to 1)."""
    idx = np.arange(N * N).reshape(N, N); r, c, v = [], [], []
    for i in range(N):
        for j in range(N):
            k = idx[i, j]
            if i < N - 1: r.append(k); c.append(idx[i + 1, j]); v.append(mu)          # arrival
            if i > 0 and j < N - 1: r.append(k); c.append(idx[i - 1, j + 1]); v.append(mu1)  # 1 -> 2
            if j > 0: r.append(k); c.append(idx[i, j - 1]); v.append(mu2)             # departure
    W = sp.csr_matrix((v, (r, c)), shape=(N * N, N * N))
    s = np.asarray(W.sum(axis=1)).ravel()
    P = W + sp.diags(1 - s)                                                        # self-loop keeps rows stochastic
    return _A_from_P(P)


def planar(n, seed=0):
    """random walk on the Delaunay triangulation of n random points in the unit square"""
    from scipy.spatial import Delaunay
    pts = np.random.default_rng(seed).random((n, 2)); tri = Delaunay(pts).simplices
    e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]); e = np.vstack([e, e[:, ::-1]])
    W = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)); W.data[:] = 1
    s = np.asarray(W.sum(axis=1)).ravel()
    return _A_from_P(sp.diags(1 / s) @ W)


def drift(N, d=0.9):
    """non-reversible lattice walk with a rotating drift b = (-(y-1/2), x-1/2): weight 1 + d*(b.e)/|b|max per
    neighbour direction e; the remaining mass is a self-loop (reflecting walls)"""
    idx = np.arange(N * N).reshape(N, N); h = 1.0 / (N - 1); r, c, v = [], [], []
    X, Y = np.meshgrid(np.arange(N) * h, np.arange(N) * h, indexing='ij')
    bx, by = -(Y - 0.5) * 2, (X - 0.5) * 2
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        sl_from = (slice(max(0, -di), N - max(0, di)), slice(max(0, -dj), N - max(0, dj)))
        sl_to = (slice(max(0, di), N - max(0, -di) or None), slice(max(0, dj), N - max(0, -dj) or None))
        w = 1 + d * (bx[sl_from] * di + by[sl_from] * dj)
        r.append(idx[sl_from].ravel()); c.append(idx[sl_to].ravel()); v.append(w.ravel())
    W = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(N * N, N * N))
    s = np.asarray(W.sum(axis=1)).ravel()
    return _A_from_P(W / 4.0 + sp.diags(1 - s / 4))


def tandem3(N, mu=0.24, mus=(0.25, 0.25, 0.26)):
    """three queues in tandem, lengths 0..N-1 each (N^3 states)"""
    idx = np.arange(N ** 3).reshape(N, N, N); r, c, v = [], [], []
    for i in range(N):
        for j in range(N):
            for k in range(N):
                s0 = idx[i, j, k]
                if i < N - 1: r.append(s0); c.append(idx[i + 1, j, k]); v.append(mu)
                if i > 0 and j < N - 1: r.append(s0); c.append(idx[i - 1, j + 1, k]); v.append(mus[0])
                if j > 0 and k < N - 1: r.append(s0); c.append(idx[i, j - 1, k + 1]); v.append(mus[1])
                if k > 0: r.append(s0); c.append(idx[i, j, k - 1]); v.append(mus[2])
    W = sp.csr_matrix((v, (r, c)), shape=(N ** 3, N ** 3)); s = np.asarray(W.sum(axis=1)).ravel()
    return _A_from_P(W + sp.diags(1 - s))


def dplanar(n, seed=0, p_both=0.3):
    """random walk on a directed planar graph: Delaunay edges, each kept in both directions with probability
    p_both, otherwise in one random direction; restricted to the largest strongly connected component"""
    from scipy.spatial import Delaunay
    from scipy.sparse.csgraph import connected_components
    rng = np.random.default_rng(seed); pts = rng.random((n, 2)); tri = Delaunay(pts).simplices
    e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]); e = np.unique(np.sort(e, axis=1), axis=0)
    u = rng.random(len(e)); both = u < p_both; flip = rng.random(len(e)) < 0.5
    e1 = np.where(flip[:, None], e[:, ::-1], e)
    E = np.vstack([e1, e[both][:, ::-1] if True else e1[:0]]); E = np.vstack([E, np.where(flip[both][:, None], e[both], e[both][:, ::-1])]) if False else E
    E = np.vstack([e1, e1[both][:, ::-1]])
    W = sp.csr_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)); W.data[:] = 1
    nc, lab = connected_components(W, directed=True, connection='strong')
    keep = np.flatnonzero(lab == np.bincount(lab).argmax()); W = sp.csr_matrix(W[keep][:, keep])
    s = np.asarray(W.sum(axis=1)).ravel()
    return _A_from_P(sp.diags(1 / s) @ W)


PROBS = {'tandem_heavy': lambda m: tandem(m, 0.32, 0.34, 0.34), 'tandem3': lambda m: tandem3(m),
         'dplanar': lambda m: dplanar(m * m),'lattice': lambda m: lattice(m), 'tandem': lambda m: tandem(m), 'planar': lambda m: planar(m * m),
         'drift': lambda m: drift(m)}


def stationary(A):
    """reference stationary vector: replace one equation by the normalization"""
    import scipy.sparse.linalg as spla
    n = A.shape[0]; B = sp.lil_matrix(A); B[0, :] = 1; b = np.zeros(n); b[0] = 1
    return spla.spsolve(sp.csc_matrix(B), b)
