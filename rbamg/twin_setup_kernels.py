"""Sparse setup kernels for the twins: apply the base smoother's error propagator T = I - M A to the columns of a
sparse n x nc matrix Y (i.e. relax A y = 0 on every column at once), dropping, inside the sweep, every entry of a
row below droptol * (max |entry| of that row).  droptol = 0 reproduces T Y exactly."""
import numpy as np, scipy.sparse as sp
from numba import njit
from numba.typed import List


@njit(cache=True)
def _gs_rows(Aip, Aix, Ad, Yip, Yix, Yd, nc, order, droptol, lump=False):
    n = len(Yip) - 1
    rc = List(); rv = List()
    for i in range(n):
        rc.append(Yix[Yip[i]:Yip[i + 1]].copy()); rv.append(Yd[Yip[i]:Yip[i + 1]].copy())
    acc = np.zeros(nc); mark = np.full(nc, -1, np.int64); lst = np.empty(nc, np.int64)
    for i in order:
        diag = 0.0
        for q in range(Aip[i], Aip[i + 1]):
            if Aix[q] == i: diag += Ad[q]
        cnt = 0
        ci = rc[i]; vi = rv[i]                    # y_i <- y_i - (A y)_i / a_ii   (b = 0, latest values: GS)
        for p in range(len(ci)):
            c = ci[p]
            if mark[c] != i: mark[c] = i; lst[cnt] = c; cnt += 1; acc[c] = 0.0
            acc[c] += vi[p]
        for q in range(Aip[i], Aip[i + 1]):
            j = Aix[q]; coef = -Ad[q] / diag
            cj = rc[j]; vj = rv[j]
            for p in range(len(cj)):
                c = cj[p]
                if mark[c] != i: mark[c] = i; lst[cnt] = c; cnt += 1; acc[c] = 0.0
                acc[c] += coef * vj[p]
        mx = 0.0
        for t in range(cnt):
            a = abs(acc[lst[t]])
            if a > mx: mx = a
        k = 0
        for t in range(cnt):
            a = abs(acc[lst[t]])
            if a > 1e-300 and a >= droptol * mx: k += 1
        nci = np.empty(k, np.int64); nvi = np.empty(k)
        k = 0; lost = 0.0; big = -1; bmx = -1.0
        for t in range(cnt):
            c = lst[t]; a = abs(acc[c])
            if a > 1e-300 and a >= droptol * mx:
                nci[k] = c; nvi[k] = acc[c]
                if a > bmx: bmx = a; big = k
                k += 1
            else: lost += acc[c]
        if lump and big >= 0: nvi[big] += lost        # dropped mass onto the largest kept entry (row sum kept)
        rc[i] = nci; rv[i] = nvi
    nnz = 0
    for i in range(n): nnz += len(rc[i])
    ip = np.zeros(n + 1, np.int64); ix = np.empty(nnz, np.int64); dd = np.empty(nnz)
    for i in range(n):
        ip[i + 1] = ip[i] + len(rc[i]); ix[ip[i]:ip[i + 1]] = rc[i]; dd[ip[i]:ip[i + 1]] = rv[i]
    return ip, ix, dd


def gs_apply(A, Y, sweep='forward', droptol=0.0):
    A = sp.csr_array(A); Y = sp.csr_array(Y); Y.sort_indices(); n = A.shape[0]
    orders = {'forward': [np.arange(n)], 'backward': [np.arange(n)[::-1]],
              'symmetric': [np.arange(n), np.arange(n)[::-1]]}[sweep]
    for o in orders:
        ip, ix, dd = _gs_rows(A.indptr.astype(np.int64), A.indices.astype(np.int64), A.data.astype(float),
                              Y.indptr.astype(np.int64), Y.indices.astype(np.int64), Y.data.astype(float),
                              Y.shape[1], o.astype(np.int64), droptol, LUMP)
        Y = sp.csr_array((dd, ix, ip), shape=Y.shape)
    return Y


LUMP = False      # in-sweep drops: False = discard (original runs), True = add the dropped mass to the row's largest entry


def row_drop(Y, droptol):
    """drop entries below droptol * row max -- the in-sweep filter for matrix-product smoothers (lumped if LUMP)"""
    Y = sp.csr_array(Y)
    if droptol <= 0 or Y.nnz == 0: return Y
    Y.sum_duplicates(); r = np.repeat(np.arange(Y.shape[0]), np.diff(Y.indptr))
    mx = np.zeros(Y.shape[0]); np.maximum.at(mx, r, np.abs(Y.data))
    keep = np.abs(Y.data) >= droptol * mx[r]
    d = Y.data.copy()
    if LUMP:
        lost = np.zeros(Y.shape[0]); np.add.at(lost, r[~keep], d[~keep])
        a = np.where(keep, np.abs(d), -1.0); order = np.lexsort((-a, r))
        first = order[np.r_[True, r[order][1:] != r[order][:-1]]]; ok = keep[first]; d[first[ok]] += lost[r[first[ok]]]
    return sp.csr_array((d[keep], (r[keep], Y.indices[keep])), shape=Y.shape)


def jacobi_rows(A, Y, idx, omega, droptol):
    """Jacobi on the rows idx only (b = 0): y_idx <- y_idx - omega D^{-1} (A y)_idx"""
    A = sp.csr_array(A); D = A.diagonal()
    upd = sp.diags_array(omega / D[idx]) @ (A[idx] @ Y)
    S = sp.csr_array((np.ones(len(idx)), (idx, np.arange(len(idx)))), shape=(A.shape[0], len(idx)))
    return row_drop(sp.csr_array(Y - S @ upd), droptol)


def smoother_apply(spec, A, Y, splitting=None, droptol=0.0):
    """T Y for one call of a PyAMG smoother spec (b = 0)"""
    kind, opt = spec if isinstance(spec, tuple) else (spec, {})
    for _ in range(opt.get('iterations', 1)):
        if kind in ('gauss_seidel', 'block_gauss_seidel'):
            Y = gs_apply(A, Y, opt.get('sweep', 'forward'), droptol)
        elif kind == 'fc_jacobi':
            assert not opt.get('withrho', True)
            F = np.flatnonzero(~splitting); C = np.flatnonzero(splitting); om = opt.get('omega', 1.0)
            for _ in range(opt.get('f_iterations', 1)): Y = jacobi_rows(A, Y, F, om, droptol)
            for _ in range(opt.get('c_iterations', 1)): Y = jacobi_rows(A, Y, C, om, droptol)
        elif kind == 'jacobi':
            assert not opt.get('withrho', True)
            Y = jacobi_rows(A, Y, np.arange(A.shape[0]), opt.get('omega', 1.0), droptol)
        else:
            raise ValueError(kind)
    return Y
