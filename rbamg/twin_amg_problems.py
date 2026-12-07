"""Test matrices for the twin-vs-PyAMG study (standard AMG benchmark set + the notes' Example 1)."""
import numpy as np, scipy.sparse as sp, pyamg


def csr32(A):
    A = sp.csr_array(A); A.sum_duplicates(); A.eliminate_zeros(); A.sort_indices()
    A.indices = A.indices.astype(np.int32); A.indptr = A.indptr.astype(np.int32)
    return A


def upwind_2d(m, wind, eps):
    """-eps Lap u + v.grad u on (-1,1)^2, 5-point Laplacian + first-order upwind, times h^2 (as in the notes)"""
    h = 2.0 / (m + 1); t = np.arange(1, m + 1) * h - 1.0
    I, J = np.divmod(np.arange(m * m), m)                     # I: y-index, J: x-index
    u, v = wind(t[J], t[I]); u = np.broadcast_to(u, I.shape).astype(float); v = np.broadcast_to(v, I.shape).astype(float)
    rows = [np.arange(m * m)]; cols = [np.arange(m * m)]; vals = [4 * eps + h * (np.abs(u) + np.abs(v))]
    for di, dj, val in ((0, -1, -eps - h * np.maximum(u, 0)), (0, 1, -eps + h * np.minimum(u, 0)),
                        (-1, 0, -eps - h * np.maximum(v, 0)), (1, 0, -eps + h * np.minimum(v, 0))):
        ok = (I + di >= 0) & (I + di < m) & (J + dj >= 0) & (J + dj < m) & (val != 0)
        rows.append(np.flatnonzero(ok)); cols.append(((I + di) * m + J + dj)[ok]); vals.append(val[ok])
    return csr32(sp.csr_array((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m * m, m * m)))


def centered_2d(m, wind, peh):
    """-eps Lap u + v.grad u on (-1,1)^2, 5-point Laplacian + CENTRED convection, times h^2; eps = h max|v| / (2 peh), so the
    cell Peclet number peh is fixed under refinement (peh <= 1: M-matrix; peh > 1: positive off-diagonals, non-M)"""
    h = 2.0 / (m + 1); t = np.arange(1, m + 1) * h - 1.0
    I, J = np.divmod(np.arange(m * m), m)
    u, v = wind(t[J], t[I]); u = np.broadcast_to(u, I.shape).astype(float); v = np.broadcast_to(v, I.shape).astype(float)
    eps = h * max(np.abs(u).max(), np.abs(v).max()) / (2 * peh)
    rows = [np.arange(m * m)]; cols = [np.arange(m * m)]; vals = [4 * eps + 0 * u]
    for di, dj, val in ((0, -1, -eps - h * u / 2), (0, 1, -eps + h * u / 2), (-1, 0, -eps - h * v / 2), (1, 0, -eps + h * v / 2)):
        ok = (I + di >= 0) & (I + di < m) & (J + dj >= 0) & (J + dj < m) & (val != 0)
        rows.append(np.flatnonzero(ok)); cols.append(((I + di) * m + J + dj)[ok]); vals.append(val[ok])
    return csr32(sp.csr_array((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m * m, m * m)))


def diffusion_coef(m, kappa):
    """cell-face 5-point diffusion -div(kappa grad u) on (0,1)^2, harmonic-free (face midpoint) coefficients"""
    h = 1.0 / (m + 1); xs = (np.arange(m) + 1) * h
    n = m * m; I, J = np.divmod(np.arange(n), m); diag = np.zeros(n); rows, cols, vals = [], [], []
    for di, dj in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        kf = kappa(xs[J] + dj * h / 2, xs[I] + di * h / 2); diag += kf
        ok = (I + di >= 0) & (I + di < m) & (J + dj >= 0) & (J + dj < m)
        rows.append(np.flatnonzero(ok)); cols.append(((I + di) * m + J + dj)[ok]); vals.append(-kf[ok])
    rows.append(np.arange(n)); cols.append(np.arange(n)); vals.append(diag)
    return csr32(sp.csr_array((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)))


def checker(x, y):
    return np.where(((np.floor(4 * x) + np.floor(4 * y)) % 2) == 0, 1.0, 1e-3)


def rotated_aniso(m, eps=1e-3, theta=np.pi / 8):
    st = pyamg.gallery.diffusion_stencil_2d(epsilon=eps, theta=theta, type='FE')
    return csr32(pyamg.gallery.stencil_grid(st, (m, m), format='csr'))


PROBLEMS = {
    # SPD
    'Poisson 2D':            lambda m: csr32(pyamg.gallery.poisson((m, m), format='csr')),
    'Poisson 3D':            lambda m: csr32(pyamg.gallery.poisson((m, m, m), format='csr')),
    'aniso rotated':         rotated_aniso,
    'aniso rotated eps1e-2': lambda m: rotated_aniso(m, 1e-2, np.pi / 6),
    'aniso aligned eps1e-3': lambda m: rotated_aniso(m, 1e-3, 0.0),
    'jumping coef':          lambda m: diffusion_coef(m, checker),
    # nonsymmetric (first-order upwind)
    'stagnation':            lambda m: upwind_2d(m, lambda x, y: (x, -y), 0.0),
    'curved':                lambda m: upwind_2d(m, lambda x, y: (1.0 + 0.5 * y, 0.5 * np.sin(np.pi * x)), 0.0),
    'recirc eps1e-4':        lambda m: upwind_2d(m, lambda x, y: (2 * y * (1 - x * x), -2 * x * (1 - y * y)), 1e-4),
    'conv-diff eps1e-2':     lambda m: upwind_2d(m, lambda x, y: (np.cos(0.4) + 0 * x, np.sin(0.4) + 0 * y), 1e-2),
}
SPD = ('Poisson 2D', 'Poisson 3D', 'aniso rotated', 'aniso rotated eps1e-2', 'aniso aligned eps1e-3', 'jumping coef')


# ---- additional operators for the robust-twin study (all mesh-independent coefficient fields)
def _lognormal_field(sigma=2.0, seed=3, res=32):
    """kappa = exp(sigma g), g a smooth Gaussian random field on a res x res lattice, bilinear in between"""
    from scipy.ndimage import gaussian_filter
    from scipy.interpolate import RegularGridInterpolator
    g = gaussian_filter(np.random.default_rng(seed).standard_normal((res, res)), 1.5, mode='wrap'); g = (g - g.mean()) / g.std()
    t = np.linspace(0, 1, res); f = RegularGridInterpolator((t, t), sigma * g)
    return lambda x, y: np.exp(f(np.stack([np.clip(y, 0, 1), np.clip(x, 0, 1)], -1)))


def diffusion_3d_coef(m, kappa):
    h = 1.0 / (m + 1); xs = (np.arange(m) + 1) * h; n = m ** 3
    K, IJ = np.divmod(np.arange(n), m * m); I, J = np.divmod(IJ, m)
    diag = np.zeros(n); rows, cols, vals = [], [], []
    for dk, di, dj in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        kf = kappa(xs[J] + dj * h / 2, xs[I] + di * h / 2, xs[K] + dk * h / 2); diag += kf
        ok = (K + dk >= 0) & (K + dk < m) & (I + di >= 0) & (I + di < m) & (J + dj >= 0) & (J + dj < m)
        rows.append(np.flatnonzero(ok)); cols.append(((K + dk) * m * m + (I + di) * m + J + dj)[ok]); vals.append(-kf[ok])
    rows.append(np.arange(n)); cols.append(np.arange(n)); vals.append(diag)
    return csr32(sp.csr_array((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)))


_LN = _lognormal_field()
ROBUST = {
    # M-matrices (the theorem applies)
    'Poisson 2D':        lambda m: csr32(pyamg.gallery.poisson((m, m), format='csr')),
    'Poisson 3D':        lambda m: csr32(pyamg.gallery.poisson((m, m, m), format='csr')),
    'jump 1e-6':         lambda m: diffusion_coef(m, lambda x, y: np.where(((np.floor(4 * x) + np.floor(4 * y)) % 2) == 0, 1.0, 1e-6)),
    'lognormal s=2':     lambda m: diffusion_coef(m, _LN),
    'jump 3D 1e-4':      lambda m: diffusion_3d_coef(m, lambda x, y, z: np.where(((np.floor(2 * x) + np.floor(2 * y) + np.floor(2 * z)) % 2) == 0, 1.0, 1e-4)),
    'aniso 5pt 1e-3':    lambda m: csr32(pyamg.gallery.stencil_grid(np.array([[0, -1e-3, 0], [-1, 2 + 2e-3, -1], [0, -1e-3, 0]]), (m, m), format='csr')),
    'stagnation':        lambda m: upwind_2d(m, lambda x, y: (x, -y), 0.0),
    'curved':            lambda m: upwind_2d(m, lambda x, y: (1.0 + 0.5 * y, 0.5 * np.sin(np.pi * x)), 0.0),
    'counterflow':       lambda m: upwind_2d(m, lambda x, y: (np.where(y > 0, 1.0, -1.0), 0.3 + 0 * x), 1e-6),
    'recirculating':     lambda m: upwind_2d(m, lambda x, y: (2 * y * (1 - x * x), -2 * x * (1 - y * y)), 1e-3),
    'boundary layer':    lambda m: upwind_2d(m, lambda x, y: (np.cos(0.4) + 0 * x, np.sin(0.4) + 0 * y), 1e-2),
    'centred recirc Pe0.9': lambda m: centered_2d(m, lambda x, y: (2 * y * (1 - x * x), -2 * x * (1 - y * y)), 0.9),
    'centred const Pe4':  lambda m: centered_2d(m, lambda x, y: (np.cos(0.4) + 0 * x, np.sin(0.4) + 0 * y), 4.0),
    # not M-matrices (outside the theorem)
    'rotated aniso FE':  rotated_aniso,
    'Poisson FE 9pt':    lambda m: csr32(pyamg.gallery.poisson((m, m), type='FE', format='csr')),
}
