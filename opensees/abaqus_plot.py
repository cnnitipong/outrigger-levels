"""Abaqus/Viewer-style contour rendering of the 3D OpenSees model (banded rainbow spectrum,
deformed shape, legend block, triad), drawn with a depth-sorted orthographic projection."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import ListedColormap, BoundaryNorm
import openseespy.opensees as ops
import b72_3d as B

NB = 12
_c = np.array([[0, 0, 255], [0, 93, 255], [0, 185, 255], [0, 255, 232], [0, 255, 139], [0, 255, 46],
               [46, 255, 0], [139, 255, 0], [232, 255, 0], [255, 185, 0], [255, 93, 0], [255, 0, 0]])/255.0
SPECTRUM = ListedColormap(_c)                 # former rainbow, kept for reference only
# colour-vision-friendly banded maps (Engineering Structures asks for accessible colour):
# sequential fields (displacement) use viridis, signed fields (stress) use a blue-white-red diverging map
import matplotlib as _mpl
SEQ = _mpl.colormaps['viridis'].resampled(NB)(np.arange(NB))[:, :3]
DIV = _mpl.colormaps['RdBu_r'].resampled(NB)(np.arange(NB))[:, :3]
def _cmap(field):
    return ListedColormap(DIV if field in ('S33',) else SEQ)
MESH_GREEN = (0.50, 0.72, 0.62)


def snapshot(m, mod=None):
    """Collect geometry, displacements and stresses from the model just solved.
    mod: the model module (b72_3d by default, or tower3d) supplying TW, NST and ACOL."""
    mod = mod or B
    d = lambda t: np.array(ops.nodeDisp(int(t))[:3]); x = lambda t: np.array(ops.nodeCoord(int(t)))
    s = {'quads': [], 'lines': []}
    for et, l, p in m.shell:
        q = (p+1) % m.cn.shape[1]
        nd = [m.cn[l, p], m.cn[l, q], m.cn[l+1, q], m.cn[l+1, p]]
        xyz = np.array([x(t) for t in nd])
        tw = mod.TW if getattr(mod, 'TW', None) else mod.t_wall(xyz[:, 2].mean())
        st = np.array(ops.eleResponse(et, 'stresses')).reshape(4, 8).mean(0)/tw
        mises = np.sqrt(st[0]**2 - st[0]*st[1] + st[1]**2 + 3*st[2]**2)
        s['quads'].append((np.array([x(t) for t in nd]), np.array([d(t) for t in nd]), {'S33': st[1], 'Mises': mises}))
    for f in range(mod.NST):
        for c in range(m.col.shape[1]):
            a, b = m.col[f, c], m.col[f+1, c]
            sig = ops.eleResponse(int(m.colele[f, c]), 'localForce')[6]/(m.colA[f] if hasattr(m, 'colA') else mod.ACOL)
            s['lines'].append((np.array([x(a), x(b)]), np.array([d(a), d(b)]), {'S33': sig, 'Mises': abs(sig)}, 1.3))
    Aof = dict(zip(m.out, m.A))
    for et, a, b, kind, st_ in m.truss:
        sig = ops.eleResponse(et, 'axialForce')[0]/Aof[st_]
        s['lines'].append((np.array([x(a), x(b)]), np.array([d(a), d(b)]), {'S33': sig, 'Mises': abs(sig)}, 0.7))
    return s


def sym_range(snap, field='S33', zlim=None):
    """largest |value| of a field over shells and concrete members (trusses excluded), for a symmetric scale"""
    ok = lambda X: zlim is None or (X[:, 2].min() >= zlim[0]-1e-6 and X[:, 2].max() <= zlim[1]+1e-6)
    v = [abs(q[2][field]) for q in snap['quads'] if ok(q[0])] + [abs(L[2][field]) for L in snap['lines'] if L[3] >= 1.0 and ok(L[0])]
    return max(v)


def _basis(azim, elev):
    a, e = np.radians(azim), np.radians(elev)
    view = np.array([np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)])      # towards the viewer
    right = np.array([-np.sin(a), np.cos(a), 0.0]); up = np.cross(view, right)
    return right, up, view


def render(ax, snap, field='U1', scale=50.0, vmin=None, vmax=None, azim=-58, elev=18, zlim=None, edges=True,
           contour=True, lw=0.15, xoff=0.0, truss_grey=False, truss_range=None):
    """field: 'U1', 'Umag', 'S33', 'Mises' or None (mesh view).
    truss_grey: draw truss members grey.  truss_range=(lo, hi): colour truss members by their own axial stress on a
    separate scale (for a second legend), so that steel and concrete stresses are both readable."""
    right, up, view = _basis(azim, elev)
    polys, vals, depth, grey, tr = [], [], [], [], []
    def val(dsp, st):
        if field == 'U1': return dsp[:, 0].mean()
        if field == 'Umag': return np.linalg.norm(dsp, axis=1).mean()
        return st.get(field, 0.0) if field else 0.0
    for X, U, st in snap['quads']:
        if zlim and (X[:, 2].min() < zlim[0]-1e-6 or X[:, 2].max() > zlim[1]+1e-6): continue
        P = X + scale*U
        polys.append(np.c_[P@right + xoff, P@up]); vals.append(val(U, st)); depth.append((P@view).mean()); grey.append(False); tr.append(False)
    for X, U, st, w in snap['lines']:
        if zlim and (X[:, 2].min() < zlim[0]-1e-6 or X[:, 2].max() > zlim[1]+1e-6): continue
        P = X + scale*U; a = np.array([P[0]@right, P[0]@up]); b = np.array([P[1]@right, P[1]@up])
        t = b - a; n = np.array([-t[1], t[0]]); n = n/(np.linalg.norm(n) + 1e-12)*w/2
        polys.append(np.array([a-n, b-n, b+n, a+n]) + [xoff, 0]); vals.append(val(U, st)); depth.append((P@view).mean() + 0.01); grey.append(truss_grey and w < 1.0 and truss_range is None); tr.append(w < 1.0 and truss_range is not None)
    order = np.argsort(depth); polys = [polys[i] for i in order]; vals = np.array(vals)[order]; grey = np.array(grey)[order]; tr = np.array(tr, bool)[order]
    if field and contour:
        own = ~grey & ~tr
        vmin = vals[own].min() if vmin is None else vmin; vmax = vals[own].max() if vmax is None else vmax
        norm = BoundaryNorm(np.linspace(vmin, vmax, NB+1), NB, clip=True)
        CM = _cmap(field); fc = CM(norm(vals)); fc[grey] = (0.35, 0.35, 0.35, 1.0)
        if tr.any():
            fc[tr] = ListedColormap(DIV)(BoundaryNorm(np.linspace(*truss_range, NB+1), NB, clip=True)(vals[tr]))
        pc = PolyCollection(polys, facecolors=fc, edgecolors=(0, 0, 0, 0.55) if edges else 'face', linewidths=lw)
    else:
        pc = PolyCollection(polys, facecolors=[MESH_GREEN], edgecolors='k', linewidths=lw*1.6)
    ax.add_collection(pc); ax.set_aspect('equal'); ax.autoscale_view(); ax.axis('off')
    return vmin, vmax


def legend(fig, title, vmin, vmax, x=0.02, y=0.97, unit_scale=1.0, fs=6.5, bh=0.016, bw=0.02, cmap=None):
    """Abaqus-style legend block in figure coordinates."""
    lv = np.linspace(vmin, vmax, NB+1)*unit_scale; lv[abs(lv) < 1e-9*max(abs(lv).max(), 1e-30)] = 0.0
    fig.text(x, y, title, fontsize=fs+0.5, family='monospace', va='top', ha='left')
    cols = (DIV if (cmap == 'div' or (cmap is None and 'S' in title.split(',')[0])) else SEQ)
    y0 = y - 1.9*bh
    for i in range(NB):
        fig.patches.append(plt.Rectangle((x, y0-(i+1)*bh), bw, bh, transform=fig.transFigure, fc=cols[NB-1-i], ec='k', lw=0.3))
    for i in range(NB+1):
        fig.text(x+bw+0.006, y0-i*bh, f'{lv[NB-i]:+.3e}', fontsize=fs, family='monospace', va='center', ha='left')


def triad(fig, azim=-58, elev=18, x=0.05, y=0.06, L=0.07, fs=6.5):
    right, up, view = _basis(azim, elev); w, h = fig.get_size_inches()
    ax = fig.add_axes([0, 0, 1, 1], facecolor='none'); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    for name, v in (('X', [1, 0, 0]), ('Y', [0, 1, 0]), ('Z', [0, 0, 1])):
        v = np.array(v, float); dx, dy = v@right*L, v@up*L*w/h
        ax.annotate('', xy=(x+dx, y+dy), xytext=(x, y), arrowprops=dict(arrowstyle='-|>', lw=0.7, color='k', mutation_scale=5))
        ax.text(x+dx*1.4, y+dy*1.4, name, fontsize=fs, ha='center', va='center')


def stateblock(fig, lines, x=0.10, y=0.012, fs=5.8):
    fig.text(x, y, '\n'.join(lines), fontsize=fs, family='monospace', va='bottom', ha='left', linespacing=1.25)
