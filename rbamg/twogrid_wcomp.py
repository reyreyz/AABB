"""Weighted aggregate complements: for aggregate a with points (root r, others j), coarse functional Phi_a = w_a^T,
complement Q = ker Phi spanned by e_j - (w_j / w_r) e_r  (r0: w = e_r -> unit vectors; 'ones': w = 1).
P0[:, a] = w_a / (w_a^T w_a)  so  Phi = diag(1/P0^T P0) P0^T  has  Phi P0 = I, Phi Q = 0  (phi_of builds exactly this)."""
import numpy as np, scipy.sparse as sp
csr = sp.csr_matrix

def complement_w(A, Agg, w):
    """Agg: n x nc aggregation (0/1); w: positive weights (n,). root = point of largest w in each aggregate."""
    Agg = sp.csc_matrix(Agg); n, nc = Agg.shape; qr, qc, qv = [], [], []; pr, pc, pv = [], [], []; col = 0; qa = []
    agg_of = np.full(n, -1)
    for a in range(nc):
        pts = Agg.indices[Agg.indptr[a]:Agg.indptr[a + 1]]
        if len(pts) == 0: continue
        agg_of[pts] = a; wa = w[pts]; r = pts[np.argmax(wa)]; wr = w[r]
        pr += list(pts); pc += [a] * len(pts); pv += list(wa / (wa @ wa))
        for j in pts:
            if j == r: continue
            qr += [j, r]; qc += [col, col]; qv += [1.0, -w[j] / wr]; qa.append(a); col += 1
    un = np.flatnonzero(agg_of < 0)                     # unaggregated points: singleton complement columns
    for j in un: qr.append(j); qc.append(col); qv.append(1.0); qa.append(-1 - j); col += 1
    Q = csr((qv, (qr, qc)), shape=(n, col)); P0 = csr((pv, (pr, pc)), shape=(n, nc))
    keep = np.flatnonzero(np.diff(P0.tocsc().indptr) > 0); P0 = P0[:, keep]
    return Q, P0, csr(P0.T), np.array(qa)
