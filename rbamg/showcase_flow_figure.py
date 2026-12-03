"""One decorative divergence-free velocity field in the style of the model-problems figure.
Usage: python showcase_flow.py <catseye|street> out.pdf out.png"""
import sys, numpy as np, sympy as s
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, cm
from matplotlib.collections import LineCollection
from matplotlib.markers import MarkerStyle
from matplotlib.transforms import Affine2D
import contourpy

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm', 'axes.unicode_minus': False,
                     'axes.formatter.use_mathtext': True, 'pdf.fonttype': 42, 'font.size': 8, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7})
CMAP = colors.LinearSegmentedColormap.from_list('vir86', matplotlib.colormaps['viridis'](np.linspace(0, 0.86, 256)))
NORM = colors.Normalize(0, 1); RED = '#b2182b'
x, y = s.symbols('x y')
kind = sys.argv[1]
if kind == 'catseye':
    psi = s.log(s.cosh(s.pi * y) - s.Rational(6, 10) * s.cos(2 * s.pi * x)); nlev = 22
    label = r'$\psi=\ln\!\left(\cosh\pi y-0.6\cos 2\pi x\right)$'
    saddles = [(-1, 0), (0, 0), (1, 0)]; centres = [(-0.5, 0), (0.5, 0)]
elif kind.startswith('random'):
    rng = np.random.default_rng(int(kind[6:]))
    terms = []
    for _ in range(9):                                    # random Gaussian vortices of random strength and size
        a_, b_ = rng.uniform(-1.1, 1.1, 2); g_ = rng.normal(0, 1); sg = rng.uniform(0.18, 0.45)
        terms.append(s.Float(g_) * s.exp(-((x - s.Float(a_))**2 + (y - s.Float(b_))**2) / (2 * s.Float(sg)**2)))
    for _ in range(6):                                    # random large-scale Fourier modes, decaying spectrum
        kx, ky = rng.uniform(0.5, 2.2, 2); ph1, ph2 = rng.uniform(0, 2 * np.pi, 2); amp = rng.normal(0, 0.35) / (kx * kx + ky * ky)
        terms.append(s.Float(amp) * s.sin(s.Float(kx) * s.pi * x + s.Float(ph1)) * s.sin(s.Float(ky) * s.pi * y + s.Float(ph2)))
    th = rng.uniform(0, 2 * np.pi)
    psi = s.Float(0.25) * (s.Float(np.cos(th)) * y - s.Float(np.sin(th)) * x) + sum(terms); nlev = 26
    label = 'random'; saddles = []; centres = []
else:
    vort = [(-0.55, 0.30, 1.0), (0.0, -0.28, -1.0), (0.55, 0.30, 1.0)]; sig = 0.24
    psi = s.Rational(35, 100) * y + sum(g * s.exp(-((x - a)**2 + (y - b)**2) / (2 * sig**2)) for a, b, g in vort) * s.Rational(45, 100)
    nlev = 26; label = 'vortex street'; saddles = []; centres = [(a, b) for a, b, _ in vort]
fpsi = s.lambdify((x, y), psi, 'numpy')
fu, fv = s.lambdify((x, y), s.diff(psi, y), 'numpy'), s.lambdify((x, y), -s.diff(psi, x), 'numpy')
print('divergence:', s.simplify(s.diff(s.diff(psi, y), x) + s.diff(-s.diff(psi, x), y)))
v = lambda X, Y: (np.broadcast_to(fu(X, Y), np.shape(X)).astype(float), np.broadcast_to(fv(X, Y), np.shape(X)).astype(float))

g = np.linspace(-1, 1, 801); X, Y = np.meshgrid(g, g); P = fpsi(X, Y)
U, V = v(X, Y); vmax = np.hypot(U, V).max()
lo, hi = np.percentile(P, 0.3), np.percentile(P, 99.7)
levels = np.linspace(lo, hi, nlev + 2)[1:-1]
fig, ax = plt.subplots(figsize=(3.3, 2.9))
gen = contourpy.contour_generator(g, g, P, line_type=contourpy.LineType.Separate)
placed = []
for li, lev in enumerate(levels):
    for L in gen.lines(lev):
        if len(L) < 3: continue
        s0 = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(L, axis=0).T))])
        sn = np.unique(np.concatenate([np.arange(0, s0[-1], 0.012), [s0[-1]]]))
        L = np.column_stack([np.interp(sn, s0, L[:, 0]), np.interp(sn, s0, L[:, 1])])
        u, w = v(L[:, 0], L[:, 1]); sp_ = np.hypot(u, w) / vmax
        lc = LineCollection(np.stack([L[:-1], L[1:]], axis=1), cmap=CMAP, norm=NORM, linewidths=0.85, capstyle='round', zorder=2)
        lc.set_array(0.5 * (sp_[:-1] + sp_[1:])); ax.add_collection(lc)
        if sn[-1] < 0.2: continue
        for sa in np.arange((0.13 + 0.29 * li) % 0.5, sn[-1] - 0.06, 0.5):
            q = (np.interp(sa, sn, L[:, 0]), np.interp(sa, sn, L[:, 1])); uu, ww = (float(t) for t in v(*q))
            if np.hypot(uu, ww) < 1e-3 * vmax: continue
            if any(np.hypot(q[0] - a, q[1] - b) < 0.17 for a, b in placed): continue
            placed.append(q)
            mk = MarkerStyle([(-1, -0.6), (1, 0), (-1, 0.6), (-1, -0.6)], transform=Affine2D().rotate_deg(np.degrees(np.arctan2(ww, uu))))
            ax.plot(*q, marker=mk, ms=3.9, color=np.array(CMAP(NORM(np.hypot(uu, ww) / vmax))[:3]) * 0.55, mew=0, zorder=3)
from scipy.optimize import fsolve
S = np.hypot(U, V); cand = []
for i in range(5, 796, 10):
    for j in range(5, 796, 10):
        blk = S[i-5:i+5, j-5:j+5]; k = np.unravel_index(blk.argmin(), blk.shape)
        if blk[k] < 0.08 * vmax: cand.append((g[j-5+k[1]], g[i-5+k[0]]))
stag = []
for c0 in cand:
    r, info, ok, _ = fsolve(lambda q: [float(fu(*q)), float(fv(*q))], c0, full_output=True)
    if ok == 1 and np.all(np.abs(r) <= 1 + 1e-9) and all(np.hypot(*(r - t)) > 0.03 for t in stag): stag.append(r)
print('stagnation points:', [tuple(np.round(t, 3)) for t in stag])
for p in stag: ax.plot(*p, marker='o', ms=3.0, color=RED, mec='white', mew=0.4, zorder=5, clip_on=False)
ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_aspect('equal')
ax.set_xticks([]); ax.set_yticks([]); ax.axis("off")
fig.set_size_inches(3.0, 3.0); fig.subplots_adjust(0, 0, 1, 1)
for out in sys.argv[2:]:
    fig.savefig(out, dpi=300 if out.endswith('.png') else None, bbox_inches='tight', pad_inches=0.02); print('saved', out)
