"""Publication figure of the model problems.
Flows: equal-flux streamlines = equally spaced level sets of the stream function psi (v = (psi_y, -psi_x)), coloured by
|v|/max|v|, with direction arrows at staggered arc-length intervals.  Rotated diffusion: contours of the discrete Green's
function (response to a unit source at the centre).  Output: vector PDF and 300-dpi PNG."""
import sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, cm
from matplotlib.collections import LineCollection
from matplotlib.markers import MarkerStyle
from matplotlib.transforms import Affine2D
import contourpy, pyamg

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm', 'axes.unicode_minus': False,
    'axes.formatter.use_mathtext': True, 'pdf.fonttype': 42, 'font.size': 8,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.5,
    'ytick.major.size': 2.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7})
CMAP = colors.LinearSegmentedColormap.from_list('vir88', matplotlib.colormaps['viridis'](np.linspace(0, 0.86, 256))); NORM = colors.Normalize(0, 1); RED = '#b2182b'
c4, s4 = np.cos(0.4), np.sin(0.4)
# name, title line 2, velocity, stream function, levels
FLOWS = [
    (r'stagnation,  $\varepsilon=0$', r'$\vec v=(x,\,-y)$', lambda x, y: (x, -y), lambda x, y: x * y,
     np.concatenate([-np.linspace(0.05, 0.95, 10)[::-1], np.linspace(0.05, 0.95, 10)])),
    (r'curved,  $\varepsilon=0$', r'$\vec v=(1+\frac{y}{2},\,\frac{1}{2}\sin\pi x)$', lambda x, y: (1 + 0.5 * y, 0.5 * np.sin(np.pi * x)),
     lambda x, y: y + y**2 / 4 + np.cos(np.pi * x) / (2 * np.pi), np.arange(-0.85, 1.41, 0.1)),
    (r'jump,  $\varepsilon=10^{-6}$', r'$\vec v=(\mathrm{sign}\,y,\;0.3)$', lambda x, y: (np.sign(y) + (y == 0), 0.3 + 0 * x),
     lambda x, y: np.abs(y) - 0.3 * x, np.arange(-0.25, 1.3, 0.1)),
    (r'wind$\_$neg,  $\varepsilon=10^{-6}$', r'$\vec v=(-y,\,-x)$', lambda x, y: (-y, -x), lambda x, y: (x**2 - y**2) / 2,
     np.concatenate([-np.arange(0.025, 0.5, 0.05)[::-1], np.arange(0.025, 0.5, 0.05)])),
    (r'oscillating,  $\varepsilon=10^{-6}$', r'$\vec v=(\cos(y/0.05),\;0.1)$', lambda x, y: (np.cos(y / 0.05), 0.1 + 0 * x),
     lambda x, y: 0.05 * np.sin(y / 0.05) - 0.1 * x, np.arange(-0.135, 0.136, 0.045)),
    (r'rotated diffusion,  $\theta=\pi/6$', r'$-\nabla\!\cdot\!(QAQ^{T}\nabla u)$,  $A=\mathrm{diag}(1,10^{-3})$', None, None, None),
    (r'shear,  $\mathrm{Pe}_h=20$', r'$\vec v=(-y,\;0.3)$', lambda x, y: (-y, 0.3 + 0 * x), lambda x, y: -y**2 / 2 - 0.3 * x,
     np.arange(-0.775, 0.3, 0.05)),
    (r'constant,  $\mathrm{Pe}_h=20$ and $6$', r'$\vec v=(\cos 0.4,\,\sin 0.4)$', lambda x, y: (c4 + 0 * x, s4 + 0 * y),
     lambda x, y: c4 * y - s4 * x, np.arange(-1.2, 1.25, 0.12)),
    (r'recirculating,  $\mathrm{Pe}_h=20$', r'$\vec v=(2y(1-x^2),\,-2x(1-y^2))$', lambda x, y: (2 * y * (1 - x**2), -2 * x * (1 - y**2)),
     lambda x, y: -(1 - x**2) * (1 - y**2), -np.linspace(0.04, 0.94, 12)),
]
g = np.linspace(-1, 1, 801); X, Y = np.meshgrid(g, g)

def draw_flow(ax, v, psi, levels, k_panel):
    U, V = v(X, Y); vmax = np.hypot(U, V).max()
    gen = contourpy.contour_generator(g, g, psi(X, Y), line_type=contourpy.LineType.Separate)
    spacing = 0.62
    for li, lev in enumerate(levels):
        for P in gen.lines(lev):
            if len(P) < 3: continue
            s0 = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
            if s0[-1] < 1e-9: continue
            sn = np.unique(np.concatenate([np.arange(0, s0[-1], 0.012), [s0[-1]]]))          # resample: ~170 pts per unit length
            P = np.column_stack([np.interp(sn, s0, P[:, 0]), np.interp(sn, s0, P[:, 1])])
            u, w = v(P[:, 0], P[:, 1]); sp_ = np.hypot(u, w) / vmax
            segs = np.stack([P[:-1], P[1:]], axis=1)
            lc = LineCollection(segs, cmap=CMAP, norm=NORM, linewidths=0.8, capstyle='round', joinstyle='round', zorder=2)
            lc.set_array(0.5 * (sp_[:-1] + sp_[1:])); ax.add_collection(lc)
            s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
            if s[-1] < 0.18: continue
            start = (0.17 + 0.29 * li + 0.11 * k_panel) % spacing
            for sa in np.arange(start, s[-1] - 0.06, spacing):
                q = np.array([np.interp(sa, s, P[:, 0]), np.interp(sa, s, P[:, 1])])
                uu, ww = v(q[0], q[1]); uu, ww = float(uu), float(ww)
                if np.hypot(uu, ww) < 1e-3 * vmax: continue
                ang = np.degrees(np.arctan2(ww, uu))
                mk = MarkerStyle([(-1, -0.6), (1, 0), (-1, 0.6), (-1, -0.6)], transform=Affine2D().rotate_deg(ang))
                rgb = np.array(CMAP(NORM(np.hypot(uu, ww) / vmax))[:3]) * 0.55
                ax.plot(q[0], q[1], marker=mk, ms=3.9, color=rgb, mew=0, zorder=3)

def rotated_green(m=151):
    st = pyamg.gallery.diffusion.diffusion_stencil_2d(epsilon=1e-3, theta=np.pi / 6, type='FE')
    A = sp.csc_matrix(pyamg.gallery.stencil_grid(st, (m, m), format='csr'))
    e = np.zeros(m * m); e[(m // 2) * m + m // 2] = 1.0
    u = spla.spsolve(A, e).reshape(m, m).T          # pyamg: first stencil index = x  ->  transpose so rows = y
    t = -1 + 2 * np.arange(1, m + 1) / (m + 1)
    return t, u / u.max()

fig, axs = plt.subplots(3, 3, figsize=(6.5, 6.95))
for k, (ax, (name, sub, v, psi, levels)) in enumerate(zip(axs.flat, FLOWS)):
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_aspect('equal')
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
    if k % 3: ax.set_yticklabels([])
    else: ax.set_ylabel('$y$', labelpad=0)
    if k < 6: ax.set_xticklabels([])
    else: ax.set_xlabel('$x$', labelpad=1)
    ax.set_title('(%s) %s\n%s' % ('abcdefghi'[k], name, sub), fontsize=7.4, pad=3, linespacing=1.25)
    sep = dict(color=RED, lw=0.75, ls=(0, (3, 2)), zorder=4)
    dot = dict(marker='o', ms=3.0, color=RED, mec='white', mew=0.4, zorder=5)
    if v is None:
        t, u = rotated_green(); T1, T2 = np.meshgrid(t, t)
        lev = np.geomspace(2e-3, 0.8, 9)
        ax.contourf(T1, T2, u, levels=np.concatenate([lev, [1.01]]), cmap='Greys', alpha=0.6, zorder=1)
        ax.contour(T1, T2, u, levels=lev, colors='k', linewidths=0.45, zorder=2)
        d = np.array([np.cos(np.pi / 6), np.sin(np.pi / 6)])
        ax.annotate('', xy=0.92 * d, xytext=-0.92 * d, arrowprops=dict(arrowstyle='<->', lw=0.7, color=RED, shrinkA=0, shrinkB=0), zorder=4)
        ax.text(0.40, 0.02, r'$\theta$', color=RED, fontsize=7.6)
        ax.plot(0, 0, **dot)
        continue
    draw_flow(ax, v, psi, levels, k)
    if name.startswith('stagnation'):
        ax.plot([-1, 1], [0, 0], **sep); ax.plot([0, 0], [-1, 1], **sep); ax.plot(0, 0, **dot)
    elif name.startswith('wind'):
        ax.plot([-1, 1], [-1, 1], **sep); ax.plot([-1, 1], [1, -1], **sep); ax.plot(0, 0, **dot)
    elif name.startswith('jump'):
        ax.plot([-1, 1], [0, 0], **sep)
    elif name.startswith('shear'):
        ax.plot([-1, 1], [0, 0], color=RED, lw=0.6, ls=':', zorder=4)
    elif name.startswith('recirculating'):
        ax.plot(0, 0, **dot)
fig.subplots_adjust(left=0.065, right=0.99, top=0.945, bottom=0.115, wspace=0.07, hspace=0.30)
cax = fig.add_axes([0.28, 0.042, 0.44, 0.012])
cb = fig.colorbar(cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, orientation='horizontal')
cb.set_label(r'normalized speed $|\vec v|\,/\,\|\vec v\|_\infty$', fontsize=7.4, labelpad=2)
cb.ax.tick_params(labelsize=6.5, width=0.5, length=2); cb.outline.set_linewidth(0.5)
for out in sys.argv[1:]:
    fig.savefig(out, dpi=300 if out.endswith('.png') else None); print('saved', out)
