"""Scalar problem families from the AMG literature catalogue (amg_literature_catalog.md), small sizes.
Each generator takes m (grid points per direction, or graph size parameter) and a parameter dict."""
import numpy as np, scipy.sparse as sp, pyamg

csr = sp.csr_matrix


def aniso(m, eps=1e-2, theta=np.pi / 8, disc='FE'):
    """F1 rotated anisotropic diffusion  -div(K grad u), K = Q(theta) diag(1, eps) Q(theta)^T, Dirichlet"""
    st = pyamg.gallery.diffusion_stencil_2d(epsilon=eps, theta=theta, type=disc)
    return csr(pyamg.gallery.stencil_grid(st, (m, m), format='csr'))


def _fv5(m, kappa):
    """cell-centred 5-point FV for -div(kappa grad u) on the unit square, Dirichlet, harmonic face averages"""
    h = 1.0 / m; idx = np.arange(m * m).reshape(m, m); r, c, v = [], [], []; diag = np.zeros(m * m)
    for di, dj in ((1, 0), (0, 1)):
        a, b = idx[:m - di, :m - dj].ravel(), idx[di:, dj:].ravel()
        ka, kb = kappa.ravel()[a], kappa.ravel()[b]; t = 2 * ka * kb / (ka + kb) / h ** 2
        r += [a, b]; c += [b, a]; v += [-t, -t]; np.add.at(diag, a, t); np.add.at(diag, b, t)
    kb_ = kappa.ravel(); bnd = np.zeros(m * m)
    for sl in (idx[0, :], idx[-1, :], idx[:, 0], idx[:, -1]): np.add.at(bnd, sl.ravel(), 2 * kb_[sl.ravel()] / h ** 2)
    A = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(m * m, m * m))
    return csr(A + sp.diags(diag + bnd))


def jump(m, contrast=1e4, layout='checker', seed=0):
    """F2 high-contrast coefficients: checkerboard (8x8 blocks), layered (horizontal layers), or lognormal field"""
    X, Y = np.meshgrid((np.arange(m) + .5) / m, (np.arange(m) + .5) / m, indexing='ij')
    if layout == 'checker': k = np.where((np.floor(8 * X) + np.floor(8 * Y)) % 2 == 0, 1.0, contrast)
    elif layout == 'layers': k = np.where(np.floor(10 * Y) % 2 == 0, 1.0, contrast)
    else: k = lognormal_field(m, contrast, seed)
    return _fv5(m, k)


_LNF = {}
def lognormal_field(m, contrast, seed=0, ref=1024):
    """one fixed field for all m: a standardised Gaussian field g on a ref x ref grid (correlation length 1/16, periodic),
    sampled at the cell centres of the m x m grid; kappa = exp(g ln(contrast) / 4), i.e. contrast over +-2 sigma.
    (Before: a new realisation was drawn on each m x m grid, so the problem -- and its realised contrast -- changed with m.)"""
    if seed not in _LNF:
        from scipy.ndimage import gaussian_filter
        g = gaussian_filter(np.random.default_rng(seed).standard_normal((ref, ref)), sigma=ref / 16, mode='wrap')
        _LNF[seed] = (g - g.mean()) / g.std()
    g = _LNF[seed]; i = np.minimum(((np.arange(m) + .5) / m * ref).astype(int), ref - 1)
    return np.exp(g[np.ix_(i, i)] * np.log(contrast) / 4)


def convdiff(m, eps=1e-2, wind='recirc'):
    """F3 -eps Lap u + b.grad u, first-order upwind FD, Dirichlet; wind 'const' (cos 30, sin 30) or 'recirc'"""
    h = 1.0 / (m + 1); idx = np.arange(m * m).reshape(m, m)
    X, Y = np.meshgrid(np.arange(1, m + 1) * h, np.arange(1, m + 1) * h, indexing='ij')
    if wind == 'const': bx, by = np.full_like(X, np.cos(np.pi / 6)), np.full_like(X, np.sin(np.pi / 6))
    else: bx, by = 4 * X * (X - 1) * (1 - 2 * Y), -4 * Y * (Y - 1) * (1 - 2 * X)
    r, c, v = [], [], []; diag = np.full(m * m, 4 * eps / h ** 2)
    for (di, dj), b in (((1, 0), bx), ((-1, 0), -bx), ((0, 1), by), ((0, -1), -by)):
        sf = (slice(max(0, -di), m - max(0, di)), slice(max(0, -dj), m - max(0, dj)))
        st = (slice(max(0, di), m - max(0, -di) or None), slice(max(0, dj), m - max(0, -dj) or None))
        w = -eps / h ** 2 - np.maximum(-b[sf], 0) / h                 # upwind: inflow neighbour gets -|b|/h
        r.append(idx[sf].ravel()); c.append(idx[st].ravel()); v.append(w.ravel())
    diag += (np.abs(bx) + np.abs(by)).ravel() / h
    A = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(m * m, m * m))
    return csr(A + sp.diags(diag))


def transport(m, kind='curved'):
    """F4 upwind transport, -1e-6 Lap u + b.grad u (twin_nontriv.PROBS): 'curved', 'stagnation', 'jump'"""
    import twin_nontriv as T
    return csr(T.PROBS[kind](m))


def heatflux(m, eps=1e-6):
    """F5 anisotropic heat flux along circular field lines: K = eps I + (1 - eps) b b^T, b = (-y', x')/|.|,
    centred at (0.5, 0.5); per-node rotated 9-point FD stencil (pyamg diffusion_stencil_2d, FD)"""
    h = 1.0 / (m + 1); idx = np.arange(m * m).reshape(m, m)
    X, Y = np.meshgrid(np.arange(1, m + 1) * h - .5, np.arange(1, m + 1) * h - .5, indexing='ij')
    th = np.arctan2(X, -Y)                                             # direction of b = (-y, x)
    r, c, v = [], [], []
    for i in range(m):
        for j in range(m):
            st = pyamg.gallery.diffusion_stencil_2d(epsilon=eps, theta=th[i, j], type='FD')
            for a in range(3):
                for b in range(3):
                    ii, jj = i + a - 1, j + b - 1
                    if 0 <= ii < m and 0 <= jj < m and st[a, b] != 0:
                        r.append(idx[i, j]); c.append(idx[ii, jj]); v.append(st[a, b])
    return csr(sp.csr_matrix((v, (r, c)), shape=(m * m, m * m)))


def spacetime(m, kind='adv', cfl=1.0):
    """F6 all-at-once implicit Euler, nx = nt = m, periodic in space: block lower bidiagonal [B, -I]"""
    e = np.ones(m)
    if kind == 'adv':
        D = sp.diags([e, -e[:-1]], [0, -1], (m, m)).tolil(); D[0, m - 1] = -1; L = cfl * D
    else:
        D = sp.diags([2 * e, -e[:-1], -e[:-1]], [0, -1, 1], (m, m)).tolil(); D[0, m - 1] = D[m - 1, 0] = -1; L = cfl * D
    B = sp.identity(m) + csr(L)
    return csr(sp.kron(sp.identity(m), B) - sp.kron(sp.diags(np.ones(m - 1), -1), sp.identity(m)))


def graphlap(m, kind='rgg', seed=0, shift=1e-2):
    """F7 graph Laplacian + shift*mean degree on the diagonal: random geometric graph or Delaunay graph, n = m^2"""
    n = m * m; rng = np.random.default_rng(seed); pts = rng.random((n, 2))
    if kind == 'rgg':
        from scipy.spatial import cKDTree
        pairs = np.array(list(cKDTree(pts).query_pairs(r=np.sqrt(8 / (np.pi * n)))))
    else:
        from scipy.spatial import Delaunay
        t = Delaunay(pts).simplices; pairs = np.unique(np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [0, 2]]]), axis=1), axis=0)
    W = sp.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)); W = W + W.T
    d = np.asarray(W.sum(axis=1)).ravel()
    return csr(sp.diags(d + shift * d.mean()) - W)


FAMILIES = {   # family -> list of (label, generator, params); sparse parameter ranges
    'F1 aniso': [('eps%.0e th%.2f' % (e, t), aniso, dict(eps=e, theta=t)) for e in (1.0, 1e-2, 1e-4) for t in (0.0, np.pi / 8, np.pi / 4)
                 if not (e == 1.0 and t > 0)],
    'F2 jump': [('%s c%.0e' % (l, c), jump, dict(contrast=c, layout=l)) for l in ('checker', 'layers', 'lognormal') for c in (1e2, 1e6)],
    'F3 convdiff': [('%s eps%.0e' % (w, e), convdiff, dict(eps=e, wind=w)) for w in ('const', 'recirc') for e in (1.0, 1e-2, 1e-4)],
    'F4 transport': [(k, transport, dict(kind=k)) for k in ('curved', 'stagnation', 'jump')],
    'F5 heatflux': [('eps%.0e' % e, heatflux, dict(eps=e)) for e in (1e-3, 1e-6)],
    'F6 spacetime': [('%s cfl%g' % (k, c), spacetime, dict(kind=k, cfl=c)) for k, c in (('adv', 1.0), ('adv', 4.0), ('diff', 1.0))],
    'F7 graph': [(k, graphlap, dict(kind=k)) for k in ('rgg', 'delaunay')],
}


# ---------------------------------------------------------------- 3D families (m^3 unknowns), 7-point FV/FD
def _fv7(m, kx, ky, kz):
    """cell-centred 7-point FV for -div(K grad u) with diagonal K = diag(kx, ky, kz) (cellwise arrays), Dirichlet,
       harmonic face averages"""
    h = 1.0 / m; n = m ** 3; idx = np.arange(n).reshape(m, m, m); r, c, v = [], [], []; diag = np.zeros(n)
    for ax, k in ((0, kx), (1, ky), (2, kz)):
        sl_a = [slice(None)] * 3; sl_b = [slice(None)] * 3; sl_a[ax] = slice(0, m - 1); sl_b[ax] = slice(1, m)
        a, b = idx[tuple(sl_a)].ravel(), idx[tuple(sl_b)].ravel(); ka, kb = k.ravel()[a], k.ravel()[b]
        t = 2 * ka * kb / (ka + kb) / h ** 2
        r += [a, b]; c += [b, a]; v += [-t, -t]; np.add.at(diag, a, t); np.add.at(diag, b, t)
        for s in (0, m - 1):                                  # Dirichlet faces
            sl = [slice(None)] * 3; sl[ax] = s; f = idx[tuple(sl)].ravel(); np.add.at(diag, f, 2 * k.ravel()[f] / h ** 2)
    A = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(n, n))
    return csr(A + sp.diags(diag))


def aniso3d(m, eps=1e-2, axis='z'):
    """F8 3D anisotropic diffusion, grid-aligned: weak coupling eps along one axis ('z') or two axes ('yz')"""
    one = np.ones((m, m, m)); kx, ky, kz = one, one * (eps if 'y' in axis else 1), one * (eps if 'z' in axis else 1)
    return _fv7(m, kx, ky, kz)


def jump3d(m, contrast=1e4, seed=0):
    """F8 3D lognormal / checker coefficients (isotropic)"""
    X, Y, Z = np.meshgrid(*(((np.arange(m) + .5) / m,) * 3), indexing='ij')
    k = np.where((np.floor(4 * X) + np.floor(4 * Y) + np.floor(4 * Z)) % 2 == 0, 1.0, contrast)
    return _fv7(m, k, k, k)


def heatflux3d(m, eps=1e-6):
    """F8 3D helical anisotropy (NOT true field-aligned diffusion): diagonal of K = b b^T + eps (I - b b^T) in the grid
       frame, b = helical field around the z-axis; mixed terms dropped so the 7-point stencil stays an M-matrix"""
    X, Y, Z = np.meshgrid(*(((np.arange(m) + .5) / m,) * 3), indexing='ij')
    th = np.arctan2(Y - .5, X - .5); bx, by, bz = -np.sin(th) * 0.8, np.cos(th) * 0.8, 0.6 * np.ones_like(th)
    kx, ky, kz = bx ** 2 + eps * (1 - bx ** 2), by ** 2 + eps * (1 - by ** 2), bz ** 2 + eps * (1 - bz ** 2)
    return _fv7(m, kx, ky, kz)


FAMILIES['F8 3D'] = [('aniso3d z 1e-2', aniso3d, dict(eps=1e-2, axis='z')), ('aniso3d z 1e-4', aniso3d, dict(eps=1e-4, axis='z')),
                     ('aniso3d yz 1e-3', aniso3d, dict(eps=1e-3, axis='yz')), ('jump3d 1e4', jump3d, dict(contrast=1e4)),
                     ('helical3d 1e-6', heatflux3d, dict(eps=1e-6)), ('poisson3d', aniso3d, dict(eps=1.0))]


def _fe1d(m):
    """1D linear FE on (0,1), m interior nodes, h = 1/(m+1): mass M, stiffness S, first-derivative C_ij = int phi_j' phi_i"""
    h = 1.0 / (m + 1); e = np.ones(m)
    M = sp.diags([e[:-1] * h / 6, e * 2 * h / 3, e[:-1] * h / 6], [-1, 0, 1])
    S = sp.diags([-e[:-1] / h, e * 2 / h, -e[:-1] / h], [-1, 0, 1])
    C = sp.diags([-e[:-1] / 2, e[:-1] / 2], [-1, 1])
    return M, S, C


def aniso3d_rot(m, eps=1e-3, phi=np.pi / 8, psi=np.pi / 6):
    """F8 3D rotated anisotropy, trilinear Q1 FE (27-point), K = R diag(1, eps, eps) R^T with R = Rz(phi) Ry(psi):
       strong direction tilted off all grid axes (1D-like strong coupling along a skew line)"""
    cz, sz, cy, sy = np.cos(phi), np.sin(phi), np.cos(psi), np.sin(psi)
    R = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    K = R @ np.diag([1, eps, eps]) @ R.T
    M, S, C = _fe1d(m); kr = lambda a, b, c: sp.kron(sp.kron(a, b), c)
    A = 0
    for i in range(3):
        for j in range(3):
            fac = []
            for k in range(3):                                       # int K_ij d_i u d_j v: derivative factor on axes i, j
                if k == i == j: fac.append(S)
                elif k == i: fac.append(C.T)
                elif k == j: fac.append(C)
                else: fac.append(M)
            A = A + K[i, j] * kr(*fac)
    return csr(sp.csr_matrix(A) * (m + 1))                           # scale ~ h^-2 per h^3 element -> h^-1; rescale O(1)


def convdiff3d(m, eps=1e-4, wind='helical'):
    """F8 3D -eps Lap u + b.grad u, first-order upwind FD, Dirichlet; 'helical' = recirculation in (x,y) + uniform lift"""
    h = 1.0 / (m + 1); n = m ** 3; idx = np.arange(n).reshape(m, m, m)
    X, Y, Z = np.meshgrid(*((np.arange(1, m + 1) * h,) * 3), indexing='ij')
    bx, by, bz = 4 * X * (X - 1) * (1 - 2 * Y), -4 * Y * (Y - 1) * (1 - 2 * X), 0.3 * np.ones_like(X)
    if wind == 'recirc': bz = 0 * bz
    r, c, v = [], [], []; diag = np.full(n, 6 * eps / h ** 2) + (np.abs(bx) + np.abs(by) + np.abs(bz)).ravel() / h
    for ax, b in ((0, bx), (1, by), (2, bz)):
        for d in (1, -1):
            sf = [slice(None)] * 3; st = [slice(None)] * 3
            sf[ax] = slice(0, m - 1) if d == 1 else slice(1, m); st[ax] = slice(1, m) if d == 1 else slice(0, m - 1)
            bb = d * b[tuple(sf)]; w = -eps / h ** 2 - np.maximum(-bb, 0) / h
            r.append(idx[tuple(sf)].ravel()); c.append(idx[tuple(st)].ravel()); v.append(w.ravel())
    A = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(n, n))
    return csr(A + sp.diags(diag))


FAMILIES['F9 3D hard'] = [('aniso3d rot 1e-3', aniso3d_rot, dict(eps=1e-3)), ('aniso3d rot 1e-5', aniso3d_rot, dict(eps=1e-5)),
                          ('convdiff3d helical 1e-4', convdiff3d, dict(eps=1e-4)),
                          ('convdiff3d recirc 1e-4', convdiff3d, dict(eps=1e-4, wind='recirc'))]


def _q1_ref():
    """reference trilinear Q1 matrices G[i][j] (8x8) = int_{[0,1]^3} d_j phi_b d_i phi_a (2-point Gauss per axis)"""
    g = np.array([.5 - .5 / np.sqrt(3), .5 + .5 / np.sqrt(3)]); corners = np.array([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)])
    G = np.zeros((3, 3, 8, 8))
    for x in g:
        for y in g:
            for z in g:
                p = np.array([x, y, z]); grads = np.zeros((8, 3))
                for a, cn in enumerate(corners):
                    f = np.where(cn == 1, p, 1 - p); s = np.where(cn == 1, 1.0, -1.0)
                    grads[a] = [s[0] * f[1] * f[2], f[0] * s[1] * f[2], f[0] * f[1] * s[2]]
                G += np.einsum('ai,bj->ijab', grads, grads) / 8
    return corners, G


def heatflux3d_fe(m, eps=1e-6, pitch=0.6):
    """F9 3D field-aligned anisotropic diffusion, trilinear Q1 FE, per-element K = b b^T + eps (I - b b^T) (full tensor),
       helical b = (-sin th * c, cos th * c, pitch)/|.| around the z-axis; Dirichlet on the cube, m interior nodes per axis"""
    corners, G = _q1_ref(); ne = m + 1; h = 1.0 / ne
    ex, ey, ez = np.meshgrid(*((np.arange(ne) + .5) * h,) * 3, indexing='ij'); ex, ey, ez = ex.ravel(), ey.ravel(), ez.ravel()
    th = np.arctan2(ey - .5, ex - .5); b = np.stack([-np.sin(th), np.cos(th), pitch * np.ones_like(th)], 1)
    b /= np.linalg.norm(b, axis=1)[:, None]
    K = eps * np.eye(3)[None] + (1 - eps) * np.einsum('ei,ej->eij', b, b)
    Ke = np.einsum('eij,ijab->eab', K, G) * h              # h^3 volume * h^-2 gradients
    I, J, Kk = np.meshgrid(np.arange(ne), np.arange(ne), np.arange(ne), indexing='ij'); I, J, Kk = I.ravel(), J.ravel(), Kk.ravel()
    nodes = np.stack([(I + c[0]) * (ne + 1) ** 2 + (J + c[1]) * (ne + 1) + (Kk + c[2]) for c in corners], 1)  # (ne+1)^3 grid
    r = np.repeat(nodes, 8, 1).ravel(); c = np.tile(nodes, 8).ravel()
    A = sp.csr_matrix((Ke.ravel(), (r, c)), shape=((ne + 1) ** 3,) * 2)
    g = np.arange(ne + 1); X, Y, Z = np.meshgrid(g, g, g, indexing='ij')
    inner = np.flatnonzero(((X > 0) & (X < ne) & (Y > 0) & (Y < ne) & (Z > 0) & (Z < ne)).ravel())
    return csr(A[inner][:, inner] / h)                        # O(1) scaling as aniso3d_rot


FAMILIES['F9 3D hard'] += [('heatflux3d fe 1e-6', heatflux3d_fe, dict(eps=1e-6))]
