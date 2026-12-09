"""pyamg-library versions of the problems that were assembled by own code (emap_problems.py):
  jump coefficients    -> pyamg.gallery.fem.gradgradform (P1 FE on regular_triangle_mesh, kappa elementwise at the centroid),
                          Dirichlet nodes removed (pyamg.gallery.fem.applybc); same kappa fields as emap_problems.jump
  conv.-diff. const    -> pyamg.gallery.stencil_grid of the 5-point upwind stencil  -eps Lap + b.grad,  b = (cos 30, sin 30)
  transport            -> pyamg.gallery.advection_2d (upwind FD, constant direction theta; inflow left/bottom)
Recirculating convection-diffusion has no pyamg generator (the bundled 'recirc_flow' example has n = 225), and the heat-flux
operator already uses pyamg's diffusion_stencil_2d node by node; both stay as they are.
Each generator returns an m x m-unknown matrix (n = m^2)."""
import numpy as np, scipy.sparse as sp, pyamg.gallery as g, pyamg.gallery.fem as fem
csr = sp.csr_matrix


def _kfield(m, contrast, layout, seed=0):
    if layout == 'checker': return lambda x, y: 1.0 if (np.floor(8 * x) + np.floor(8 * y)) % 2 == 0 else float(contrast)
    if layout == 'layers': return lambda x, y: 1.0 if np.floor(10 * y) % 2 == 0 else float(contrast)
    rng = np.random.default_rng(seed); gg = rng.standard_normal((m, m))           # same field as emap_problems.jump
    from scipy.ndimage import gaussian_filter
    gg = gaussian_filter(gg, sigma=max(m / 16, 1), mode='wrap'); gg = (gg - gg.mean()) / gg.std(); k = np.exp(gg * np.log(contrast) / 4)
    return lambda x, y: float(k[min(int(x * m), m - 1), min(int(y * m), m - 1)])


def jump_fe(m, contrast=1e2, layout='checker', seed=0):
    V, E = g.regular_triangle_mesh(m + 2, m + 2); mesh = fem.Mesh(V, E)
    A, b = fem.gradgradform(mesh, kappa=_kfield(m, contrast, layout, seed))
    X, Y = V[:, 0], V[:, 1]; t = 1e-12
    bd = np.flatnonzero((abs(X) < t) | (abs(X - 1) < t) | (abs(Y) < t) | (abs(Y - 1) < t))
    A, b = fem.applybc(A, b, mesh, [{'id': bd, 'g': lambda x, y: 0 * x}], remove_dirichlet=True)
    return csr(A)


def convdiff_stencil(m, eps=1.0, ang=np.pi / 6):
    h = 1.0 / (m + 1); bx, by = np.cos(ang), np.sin(ang)
    st = np.zeros((3, 3)); st[1, 1] = 4 * eps / h ** 2 + (abs(bx) + abs(by)) / h
    st[0, 1] = st[2, 1] = st[1, 0] = st[1, 2] = -eps / h ** 2
    st[0, 1] -= max(bx, 0) / h; st[2, 1] -= max(-bx, 0) / h; st[1, 0] -= max(by, 0) / h; st[1, 2] -= max(-by, 0) / h   # upwind
    return csr(g.stencil_grid(st, (m, m), format='csr'))


def transport_adv(m, theta=np.arctan2(0.3, 1.0)):
    A, _ = g.advection_2d((m + 1, m + 1), theta=theta); return csr(A)     # returns (grid-1)^2 unknowns


# own problem (fam, prob) -> (library generator, kwargs)
MAP = {('F2 jump', 'checker c1e+02'): (jump_fe, dict(contrast=1e2, layout='checker')),
       ('F2 jump', 'checker c1e+06'): (jump_fe, dict(contrast=1e6, layout='checker')),
       ('F2 jump', 'layers c1e+02'): (jump_fe, dict(contrast=1e2, layout='layers')),
       ('F2 jump', 'lognormal c1e+02'): (jump_fe, dict(contrast=1e2, layout='lognormal')),
       ('F3 convdiff', 'const eps1e+00'): (convdiff_stencil, dict(eps=1.0)),
       ('F4 transport', 'jump'): (transport_adv, {})}
