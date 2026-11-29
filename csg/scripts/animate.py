"""Animations and snapshot figures of a finished run: cells or centroids coloured by the out-of-slice ("meridional")
velocity v, the in-slice ("zonal") velocity u or the potential-temperature perturbation, the seeds (all one colour,
in geostrophic space), and the source density sigma = rho theta of compressible runs.

    python scripts/animate.py runs/main_N10368                                  # cells coloured by v, MP4 (or GIF)
    python scripts/animate.py runs/main_N10368 --what centroids --field u
    python scripts/animate.py runs/main_N10368 --what seeds                     # seeds in blue (--field is ignored)
    python scripts/animate.py runs/inc_main_N10368 --what cells --field theta
    python scripts/animate.py runs/main_N10368 --field sigma_anom               # source density, departure from its mean
    python scripts/animate.py runs/main_N10368 --snapshots 2 4 7 11             # one PNG + PDF, a panel per day (YC Figs 1-2)
    python scripts/animate.py runs/main_N10368 --days 0 12.5 --every_hours 6    # a shorter, lighter animation

Works for both kinds of run directory:
  * compressible csg runs (main.npz + main.json, a state every 2 h). The cells are rebuilt from the saved seeds and
    weights with the solver's own construction: tied periodic copies of every seed at +-Lx, a power diagram in the
    chart, mapped back to the physical slice by (x1, x3) = (X, Y - X^2/2) (times L0, H1), long chart edges subdivided
    so the parabolic arcs stay smooth. The piece of a cell that lies across the seam belongs to a copy and is coloured
    by its real seed, so periodic cells are wrapped exactly.
  * incompressible runs of 2DIncompressibleSG (scripts/run_old_incompressible.py: main.npz, a state every step after the
    clock reset). The cells are rebuilt with pysdot from the saved seeds and weights, with replications at +-Lx on a
    3-period domain as in the solver, and every cell is drawn three times (shifted by -Lx, 0, +Lx) inside the plotted
    period, so cells across the seam show on both sides.

Fields, per particle i and saved time:
  v      f (z1_i - C1_i) in m/s (minimum image in x): the out-of-slice, along-front ("meridional") velocity.
  u      dC1_i/dt in m/s, centred difference of the saved centroids (minimum image): the in-slice, cross-front
         ("zonal") velocity of the parcel. It includes the Eady basic-state shear Lambda (z - H/2), +-5 m/s at the
         top and bottom, which balances the imposed y temperature gradient.
  u_pert u - Lambda (z_i - H/2) at the centroid height: the in-slice velocity without the basic shear, i.e. the
         cross-front circulation of the front.
  theta  theta_i - thetabar(height of C_i) in K: the parcel's potential temperature (from z2) minus the background
         profile (compressible: exponential, incompressible: linear), as in YC Fig. 2.
Fields on a pixel grid (compressible runs only: the incompressible source density is uniform; --what is ignored):
  sigma      the source density sigma = rho theta in kg K m^-3, from the optimality condition of the dual problem,
             w - c~ = f~'(sigma~) = c_p Pi / lambda (see csg/params.py), with the global c-transform:
                 sigma(x) = (M / (L0 H1)) [max_i (w_i - c~(x, z_i)) / (kappa~ gamma)]^(1/(gamma-1)),
             the max over all seeds and their periodic copies. Pi and sigma are continuous across the cells. The power
             diagram is only used to find which seeds can attain the max at a pixel (those with a cell piece whose
             bounding box contains the pixel, which always includes the maximiser), so the value is the global max
             without a loop over all N seeds per pixel.
  sigma_anom sigma minus its mean over x at the same height, in % of that mean: what the dynamics changes, since
             sigma itself is dominated by its hydrostatic decrease with height.
Cells are filled with outlines in their own colour (so neighbours meet without hairline gaps); --edges adds black
cell boundaries, which only suits small N. Every field uses viridis (colour-blind friendly) unless --cmap is given. Animations are 3200 x 1344 pixel MP4s (x264, CRF 18) by default.
Colour limits are fixed for the whole animation unless --clim is given: symmetric, the 99.9th percentile of |field|
over the frames (sigma: its 0.1 and 99.9th percentiles), the larger one over the runs given with --match.
Output: MP4 if ffmpeg is installed, otherwise an animated GIF. scripts/animate_all.sh makes every animation of the two
main runs in one go.
"""
import argparse, json, os, sys, tempfile, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from csg.params import Physical, Scales, derive

LABELS = {"v": "meridional velocity $v$ (m/s)",
          "u": "zonal velocity $u$ (m/s)",
          "u_pert": r"zonal velocity minus the basic shear, $u - \Lambda(z - H/2)$ (m/s)",
          "theta": r"potential temperature perturbation $\theta'$ (K)",
          "sigma": r"source density $\sigma = \rho\theta$ (kg K m$^{-3}$)",
          "sigma_anom": r"$\sigma$ minus its mean at that height (% of the mean)"}
RASTER = ("sigma", "sigma_anom")


# ---------------------------------------------------------------------------------------------------- run data
class RunData:
    def __init__(self, path):
        self.path = path
        d = np.load(os.path.join(path, "main.npz"))
        self.t, self.Z, self.C, self.w = d["t"], d["Z"], d["C"], d["w"]
        self.N = self.Z.shape[1]
        if os.path.isfile(os.path.join(path, "main.json")):               # csg (compressible) run
            self.kind = "comp"
            meta = json.load(open(os.path.join(path, "main.json")))
            cfg = meta["config"]
            self.ph = Physical(**cfg.get("physics", {}))
            self.sc = Scales(**cfg.get("scales", {}))
            self.der = derive(self.ph, self.sc, meta["M"], meta["Pi0"])       # der.M: total sigma-mass, kg K m^-1
            self.strips = int(meta.get("numerics", {}).get("strips", 64))
            self.Lx = self.der.box[2] - self.der.box[0]
            self.lx, self.lz, self.z0 = self.sc.L0, self.sc.H1, 0.0      # metres per unit; height offset
        else:                                                              # 2DIncompressibleSG run
            self.kind = "inc"
            self.ph = Physical()
            self.ls = float(d["ls"])
            self.Lx = 2 * self.ph.L / self.ls
            self.lx, self.lz, self.z0 = self.ls, self.ls, self.ph.H / 2   # the old code's box is centred in x2

    def wrap(self, a):
        return (a + self.Lx / 2) % self.Lx - self.Lx / 2

    def field(self, name):
        ph = self.ph
        if name == "v":
            return ph.f * self.lx * self.wrap(self.Z[:, :, 0] - self.C[:, :, 0])
        if name == "u":
            C1, t = self.C[:, :, 0], self.t
            u = np.empty_like(C1)
            u[1:-1] = self.wrap(C1[2:] - C1[:-2]) / (t[2:] - t[:-2])[:, None]
            u[0] = self.wrap(C1[1] - C1[0]) / (t[1] - t[0])
            u[-1] = self.wrap(C1[-1] - C1[-2]) / (t[-1] - t[-2])
            return u * self.lx
        if name == "u_pert":
            x3 = self.C[:, :, 1] * self.lz + self.z0
            return self.field("u") - ph.Lambda * (x3 - ph.H / 2)
        if name == "theta":
            x3 = self.C[:, :, 1] * self.lz + self.z0                        # physical height of the centroid, m
            if self.kind == "comp":
                theta = self.Z[:, :, 1] * self.sc.H2 / ph.lam               # z3 = lambda theta
                return theta - ph.theta0 * np.exp(ph.N2 * (x3 - ph.H / 2) / ph.g)
            dtheta = self.Z[:, :, 1] * self.ls * ph.theta0 * ph.f ** 2 / ph.g    # z2 = g (theta - theta0) / (theta0 f^2)
            return dtheta - ph.theta0 * ph.N2 * (x3 - ph.H / 2) / ph.g
        raise ValueError(f"unknown field {name}")

    def seed_theta(self):
        """potential temperature of every seed (its z2), K"""
        ph = self.ph
        if self.kind == "comp":
            return self.Z[:, :, 1] * self.sc.H2 / ph.lam
        return ph.theta0 + self.Z[:, :, 1] * self.ls * ph.theta0 * ph.f ** 2 / ph.g


# ---------------------------------------------------------------------------------------------------- cells
class Pieces:
    """the polygons of pysdot's display_vtk output (a cell can come in several pieces, one per domain simplex):
    V = all their vertices, polygon after polygon, size = vertices per polygon, num = seed (or copy) of each"""
    def __init__(self, fname):
        tok = open(fname).read().split()
        i = tok.index("POINTS")
        n = int(tok[i + 1])
        P = np.array(tok[i + 3:i + 3 + 3 * n], float).reshape(n, 3)[:, :2]
        j = tok.index("CELLS", i + 3 + 3 * n)
        nc, size = int(tok[j + 1]), int(tok[j + 2])
        conn = np.array(tok[j + 3:j + 3 + size], np.int64)
        k = tok.index("num", j + 3 + size)
        self.num = np.rint(np.array(tok[k + 4:k + 4 + nc], float)).astype(np.int64)
        head = np.empty(nc, np.int64)                  # position in conn of each polygon's vertex count
        p = 0
        for c in range(nc):
            head[c] = p
            p += 1 + conn[p]
        self.size = conn[head]
        self.first = np.cumsum(self.size) - self.size  # index in V of each polygon's first vertex
        loc = np.arange(self.size.sum()) - np.repeat(self.first, self.size)
        self.V = P[conn[np.repeat(head + 1, self.size) + loc]]

    def polygons(self):
        return np.split(self.V, self.first[1:])

    def edges(self):
        """every polygon edge, as start and end vertices"""
        nxt = np.arange(len(self.V)) + 1
        nxt[self.first + self.size - 1] = self.first
        return self.V, self.V[nxt]


def true_cell_edges(pieces, box, n_strips):
    """compressible: the piece edges that are real cell boundaries. The chart domain is cut into n_strips vertical
    strips of two triangles each (csg.ot_pysdot.make_domain) and pysdot returns one piece per cell and triangle, so
    the edges on the strip sides, the triangle diagonals and the lower and upper boundary chords are dropped.
    display_vtk writes 6 significant digits, hence the tolerance: 5e-7 in chart units, i.e. 5 m in x."""
    A, B = pieces.edges()
    x0, y0, x1, y1 = box
    h = (x1 - x0) / n_strips
    tol = 5e-6 * (y1 - y0)
    k = np.clip(np.floor(((A[:, 0] + B[:, 0]) / 2 - x0) / h).astype(np.int64), 0, n_strips - 1)
    ja, jb = np.rint((A[:, 0] - x0) / h), np.rint((B[:, 0] - x0) / h)
    vertical = (ja == jb) & (np.abs(A[:, 0] - x0 - ja * h) < tol) & (np.abs(B[:, 0] - x0 - jb * h) < tol)
    a, b = x0 + k * h, x0 + (k + 1) * h

    def on_line(P0, P1):                                   # both edge ends within tol of the segment P0 P1
        d = P1 - P0
        n = np.sqrt((d ** 2).sum(axis=1))
        dist = lambda P: np.abs((P[:, 0] - P0[:, 0]) * d[:, 1] - (P[:, 1] - P0[:, 1]) * d[:, 0]) / n
        return (dist(A) < tol) & (dist(B) < tol)
    q = lambda xx, yy: np.column_stack([xx, yy + xx ** 2 / 2])           # chart image of a physical corner
    cut = (vertical | on_line(q(a, y0), q(b, y1))                         # strip side, triangle diagonal
           | on_line(q(a, y0), q(b, y0)) | on_line(q(a, y1), q(b, y1)))   # bottom and top chords
    return A[~cut], B[~cut]


def densify(P, h):
    """subdivide the polygon edges longer than h in x (chart edges become parabolic arcs in the physical slice)"""
    Q = np.roll(P, -1, axis=0)
    n = np.maximum(1, np.ceil(np.abs(Q[:, 0] - P[:, 0]) / h).astype(int))
    if n.max() == 1:
        return P
    return np.vstack([P[i] + (Q[i] - P[i]) * (np.arange(n[i])[:, None] / n[i]) for i in range(len(P))])


class Cells:
    def __init__(self, R, tmpdir):
        self.R, self.f = R, os.path.join(tmpdir, "cells.vtk")
        if R.kind == "comp":
            from csg.ot_pysdot import CompressibleOT
            self.ot = CompressibleOT(R.der, n_strips=R.strips, margin=None)   # copies of every seed: safe for display
        else:
            from pysdot.domain_types import ConvexPolyhedraAssembly
            Lm, H = R.Lx * R.ls, R.ph.H
            self.dom = ConvexPolyhedraAssembly()
            self.dom.add_box([-1.5 * Lm, -H / 2], [1.5 * Lm, H / 2])

    def chart(self, k):
        """compressible: the power diagram of the seeds and their tied copies in the chart (Pieces), the copies
        Zc and the real seed of each copy. Cached for the last frame asked for."""
        if getattr(self, "_k", None) != k:
            R = self.R
            Zc, shifts, owner = self.ot._copies(R.Z[k])
            self.ot._pd(Zc, R.w[k], owner).display_vtk(self.f)
            self._k, self._chart = k, (Pieces(self.f), Zc, owner)
        return self._chart

    def __call__(self, k):
        """polygons in km (x in [-L, L], height in [0, H]) and the real seed of each"""
        R = self.R
        if R.kind == "comp":
            pieces, Zc, owner = self.chart(k)
            out = []
            for P in pieces.polygons():
                P = densify(P, 2e-3)
                out.append(np.column_stack([P[:, 0] * R.lx / 1e3, (P[:, 1] - P[:, 0] ** 2 / 2) * R.lz / 1e3]))
            return out, owner[pieces.num]
        from pysdot import PowerDiagram
        Lm = R.Lx * R.ls
        pd = PowerDiagram(positions=R.Z[k] * R.ls, weights=R.w[k], domain=self.dom)
        for s in (-Lm, Lm):
            pd.add_replication([s, 0.0])
        pd.display_vtk(self.f)
        pieces = Pieces(self.f)
        out, own = [], []
        for P, i in zip(pieces.polygons(), pieces.num):
            for s in (-Lm, 0.0, Lm):
                x = P[:, 0] + s
                if x.max() <= -Lm / 2 or x.min() >= Lm / 2:
                    continue
                out.append(np.column_stack([x / 1e3, (P[:, 1] + R.z0) / 1e3]))
                own.append(i)
        return out, np.array(own, dtype=np.int64)


# ---------------------------------------------------------------------------------------------------- source density
class SourceDensity:
    """sigma = rho theta on an nx x nz pixel grid of the physical slice (pixel centres), from the global formula
    sigma(x) = (M / (L0 H1)) [max_i (w_i - c~(x, z_i)) / (kappa~ gamma)]^(1/(gamma-1)) (see the module docstring)"""
    def __init__(self, R, cells, nx, nz, max_pairs=4_000_000):
        if R.kind != "comp":
            raise SystemExit("the incompressible source density is uniform: sigma is for compressible runs only")
        self.R, self.cells, self.nx, self.nz, self.max_pairs = R, cells, nx, nz, max_pairs
        self.x0, self.y0, x1, y1 = R.der.box
        self.dx, self.dy = (x1 - self.x0) / nx, (y1 - self.y0) / nz
        self.X = self.x0 + (np.arange(nx) + 0.5) * self.dx            # nondimensional x~1 of the pixel centres
        self.Y = self.y0 + (np.arange(nz) + 0.5) * self.dy            # nondimensional x~2 (height)
        self.scale = R.der.M / (R.sc.L0 * R.sc.H1)
        self.cache = {}

    def _bboxes(self, pieces):
        """x~1 and height ranges of every piece; a straight chart edge is a parabolic arc x~2 = X2 - X1^2/2 in the
        slice, whose top can lie inside the edge"""
        A = pieces.V
        nxt = np.arange(len(A)) + 1
        last = pieces.first + pieces.size - 1
        nxt[last] = pieces.first
        B = A[nxt]
        ha, hb = A[:, 1] - A[:, 0] ** 2 / 2, B[:, 1] - B[:, 0] ** 2 / 2
        d = B[:, 0] - A[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            sl = np.where(d != 0, (B[:, 1] - A[:, 1]) / d, np.nan)    # the arc's top is at X1 = slope
        top = np.where((sl > np.minimum(A[:, 0], B[:, 0])) & (sl < np.maximum(A[:, 0], B[:, 0])),
                       A[:, 1] + sl ** 2 / 2 - sl * A[:, 0], -np.inf)
        f = pieces.first
        return (np.minimum.reduceat(A[:, 0], f), np.maximum.reduceat(A[:, 0], f),
                np.minimum.reduceat(np.minimum(ha, hb), f), np.maximum.reduceat(np.maximum(np.maximum(ha, hb), top), f))

    def potential(self, k):
        """max_i (w_i - c~(x, z_i)) = c_p Pi / lambda at the pixel centres, shape (nz, nx)"""
        R = self.R
        pieces, Zc, owner = self.cells.chart(k)
        wc = R.w[k][owner]
        xlo, xhi, hlo, hhi = self._bboxes(pieces)
        rng = lambda lo, hi, o, h, n: (np.clip(np.ceil((lo - o) / h - 0.5).astype(np.int64) - 1, 0, n - 1),
                                       np.clip(np.floor((hi - o) / h - 0.5).astype(np.int64) + 1, 0, n - 1))
        i0, i1 = rng(xlo, xhi, self.x0, self.dx, self.nx)
        j0, j1 = rng(hlo, hhi, self.y0, self.dy, self.nz)
        ni, nj = np.maximum(i1 - i0 + 1, 0), np.maximum(j1 - j0 + 1, 0)
        cnt = ni * nj
        pot = np.full(self.nz * self.nx, -np.inf)
        ends = np.searchsorted(np.cumsum(cnt), np.arange(self.max_pairs, cnt.sum() + self.max_pairs, self.max_pairs))
        a = 0
        for b in np.unique(np.append(ends, len(cnt))):                 # chunks of pieces, at most ~max_pairs pairs
            if b <= a:
                continue
            q = np.arange(a, b)
            c = cnt[q]
            pc = np.repeat(q, c)
            loc = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
            col, row = i0[pc] + loc // nj[pc], j0[pc] + loc % nj[pc]
            s_ = pieces.num[pc]
            val = wc[s_] - ((self.X[col] - Zc[s_, 0]) ** 2 / 2 + self.Y[row]) / Zc[s_, 1]
            np.maximum.at(pot, row * self.nx + col, val)
            a = b
        miss = np.nonzero(~np.isfinite(pot))[0]
        if len(miss):                                                  # not expected: brute force over all seeds
            col, row = miss % self.nx, miss // self.nx
            pot[miss] = np.max(wc[None, :] - ((self.X[col, None] - Zc[None, :, 0]) ** 2 / 2 + self.Y[row, None])
                               / Zc[None, :, 1], axis=1)
        return pot.reshape(self.nz, self.nx)

    def brute_force(self, k, n=2000, seed=0):
        """max over ALL seeds and copies at n random pixels, to check potential()"""
        R = self.R
        pieces, Zc, owner = self.cells.chart(k)
        wc = R.w[k][owner]
        rs = np.random.default_rng(seed)
        col, row = rs.integers(0, self.nx, n), rs.integers(0, self.nz, n)
        v = np.max(wc[None, :] - ((self.X[col, None] - Zc[None, :, 0]) ** 2 / 2 + self.Y[row, None]) / Zc[None, :, 1],
                   axis=1)
        return row, col, v

    def __call__(self, k, field):
        if (k, field) not in self.cache:
            d = self.R.der
            sig = self.scale * (np.maximum(self.potential(k), 0) / (d.kappa_t * d.gamma)) ** (1 / (d.gamma - 1))
            if field == "sigma_anom":
                mean = sig.mean(axis=1, keepdims=True)
                sig = 100 * (sig / mean - 1)
            self.cache = {(k, field): sig}
        return self.cache[(k, field)]


# ---------------------------------------------------------------------------------------------------- drawing
def make_drawer(R, what, field, F, norm, cmap, cells, dens, point_size, edges, seed_colour):
    from matplotlib.collections import PolyCollection, LineCollection
    L_km, H_km = R.ph.L / 1e3, R.ph.H / 1e3
    th = R.seed_theta() if what == "seeds" else None

    def draw_edges(ax, k):
        if R.kind == "comp":
            A, B = true_cell_edges(cells.chart(k)[0], R.der.box, R.strips)
            P = A[:, None, :] + np.linspace(0, 1, 5)[None, :, None] * (B - A)[:, None, :]   # arcs in the slice
            segs = np.stack([P[..., 0] * R.lx / 1e3, (P[..., 1] - P[..., 0] ** 2 / 2) * R.lz / 1e3], axis=-1)
            ax.add_collection(LineCollection(segs, colors="k", linewidths=0.15, alpha=0.5))
        else:
            ax.add_collection(PolyCollection(cells(k)[0], facecolors="none", edgecolors="k", linewidths=0.15,
                                             alpha=0.5))

    def draw(ax, k):
        ax.cla()
        if field in RASTER:
            ax.imshow(dens(k, field), extent=[-L_km, L_km, 0, H_km], origin="lower", aspect="auto", cmap=cmap,
                      norm=norm, interpolation="nearest")
            if edges:
                draw_edges(ax, k)
            ax.set_xlim(-L_km, L_km); ax.set_ylim(0, H_km); ax.set_ylabel("height (km)")
        elif what == "cells":
            polys, own = cells(k)
            ax.add_collection(PolyCollection(polys, array=F[k][own], cmap=cmap, norm=norm, edgecolors="face",
                                             linewidths=0.4))    # face-coloured outlines hide the seams between pieces
            if edges:
                draw_edges(ax, k)
            ax.set_xlim(-L_km, L_km); ax.set_ylim(0, H_km); ax.set_ylabel("height (km)")
        elif what == "centroids":
            x = R.wrap(R.C[k, :, 0]) * R.lx / 1e3
            z = (R.C[k, :, 1] * R.lz + R.z0) / 1e3
            ax.scatter(x, z, c=F[k], cmap=cmap, norm=norm, s=point_size, linewidths=0)
            ax.set_xlim(-L_km, L_km); ax.set_ylim(0, H_km); ax.set_ylabel("height (km)")
        else:
            x = R.wrap(R.Z[k, :, 0]) * R.lx / 1e3
            ax.scatter(x, th[k], color=seed_colour, s=point_size, linewidths=0)
            ax.set_xlim(-L_km, L_km); ax.set_ylim(th.min(), th.max()); ax.set_ylabel("seed z2 as theta (K)")
        ax.set_xlabel("x (km)" if what != "seeds" else "seed z1 = x + v/f (km)")
        ax.text(0.01, 0.97, f"day {R.t[k] / 86400:.2f}", transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(boxstyle="round", fc="white", alpha=0.7, lw=0))
    return draw


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", help="run directory with main.npz (csg or run_old_incompressible.py)")
    ap.add_argument("--what", choices=["cells", "centroids", "seeds"], default="cells")
    ap.add_argument("--field", choices=["v", "u", "u_pert", "theta", "sigma", "sigma_anom"], default="v")
    ap.add_argument("--days", type=float, nargs=2, default=None, help="time window, days (default: whole run)")
    ap.add_argument("--every_hours", type=float, default=2.0, help="time between frames (default 2 h)")
    ap.add_argument("--snapshots", type=float, nargs="+", default=None, help="days: one figure with a panel per day")
    ap.add_argument("--clim", type=float, nargs="+", default=None,
                    help="colour range: one value c for [-c, c], or two values lo hi")
    ap.add_argument("--cmap", default="viridis", help="colour map for every field (default viridis)")
    ap.add_argument("--edges", action="store_true", help="draw the cell boundaries (cells and sigma)")
    ap.add_argument("--match", nargs="+", default=None, metavar="RUN",
                    help="other runs (e.g. the other model) whose same field sets the colour range too")
    ap.add_argument("--pixels", type=int, nargs=2, default=None,
                    help="pixel grid for sigma (default: the resolution of the plot)")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--dpi", type=int, default=None,
                    help="default 320 for animations (3200 x 1344 pixels) and 300 for snapshots")
    ap.add_argument("--crf", type=int, default=18, help="MP4 quality, lower is better (x264 CRF, default 18)")
    ap.add_argument("--point_size", type=float, default=None)
    ap.add_argument("--seed_colour", default="tab:blue", help="colour of the seeds (default tab:blue)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation

    def select_frames(R):
        if a.snapshots:
            return [int(np.argmin(np.abs(R.t - d * 86400))) for d in a.snapshots]
        lo, hi = (a.days if a.days else (R.t[0] / 86400, R.t[-1] / 86400))
        stride = max(1, int(round(a.every_hours * 3600 / (R.t[1] - R.t[0]))))
        return [k for k in range(0, len(R.t), stride) if lo * 86400 - 1 <= R.t[k] <= hi * 86400 + 1]

    FIG = (10, 4.2)                                                    # animation frame, inches
    dpi = a.dpi or (300 if a.snapshots else 320)
    R = RunData(a.run)
    raster = a.field in RASTER
    plain = a.what == "seeds" and not raster                           # seeds: one colour, no colour bar
    F = None if (raster or plain) else R.field(a.field)
    name = os.path.basename(os.path.normpath(a.run))
    frames = select_frames(R)
    tmpdir = tempfile.mkdtemp(prefix="sg_anim_")
    cells = Cells(R, tmpdir) if (a.what == "cells" or raster) else None
    pixels = a.pixels or (int(0.75 * FIG[0] * dpi), int(0.8 * FIG[1] * dpi))   # about the plot's own resolution
    dens = SourceDensity(R, cells, *pixels) if raster else None
    if plain:
        lo, hi = 0.0, 1.0
    elif a.clim:
        lo, hi = (-a.clim[0], a.clim[0]) if len(a.clim) == 1 else a.clim[:2]
    elif raster:                                                       # from up to 6 frames spread over the window
        sample = np.concatenate([dens(k, a.field).ravel() for k in
                                 np.unique(np.array(frames)[np.linspace(0, len(frames) - 1, 6).round().astype(int)])])
        lo, hi = ((np.percentile(sample, 0.1), np.percentile(sample, 99.9)) if a.field == "sigma" else
                  (-np.percentile(np.abs(sample), 99.9), np.percentile(np.abs(sample), 99.9)))
    else:                                                              # the larger of the runs' 99.9th percentiles
        c = float(np.percentile(np.abs(F[frames]), 99.9))
        for other in a.match or []:
            R2 = RunData(other)
            c = max(c, float(np.percentile(np.abs(R2.field(a.field)[select_frames(R2)]), 99.9)))
        lo, hi = -c, c
    norm = plt.Normalize(lo, hi)
    cmap = plt.get_cmap(a.cmap)
    ps = a.point_size if a.point_size else max(0.5, 3e4 / R.N)
    model = "compressible" if R.kind == "comp" else "incompressible"
    what = "source density" if raster else a.what
    tag = "density_" + a.field if raster else ("seeds" if plain else f"{a.what}_{a.field}")   # output file names
    draw = make_drawer(R, a.what, a.field, F, norm, cmap, cells, dens, ps, a.edges, a.seed_colour)
    t0 = time.perf_counter()

    if a.snapshots:
        n = len(frames)
        fig, axes = plt.subplots(n, 1, figsize=(10, 2.6 * n + 0.6), sharex=True, squeeze=False)
        for ax, k in zip(axes[:, 0], frames):
            draw(ax, k)
        for ax in axes[:-1, 0]:
            ax.set_xlabel("")
        if not plain:
            fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes[:, 0], label=LABELS[a.field],
                         shrink=0.9)
        fig.suptitle(f"{model}, N = {R.N}: {what}")
        out = a.out or os.path.join(a.run, f"snap_{tag}.png")
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        fig.savefig(os.path.splitext(out)[0] + ".pdf", bbox_inches="tight")
        print(f"wrote {out} and .pdf ({time.perf_counter() - t0:.0f} s)")
        return

    fig, ax = plt.subplots(figsize=FIG)
    if not plain:
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label=LABELS[a.field])
    fig.suptitle(f"{model}, N = {R.N}: {what}", fontsize=10)
    out = a.out or os.path.join(a.run, f"anim_{tag}.mp4")
    if out.endswith(".mp4") and not animation.writers.is_available("ffmpeg"):
        print("ffmpeg not found (sudo apt install ffmpeg for MP4): writing a GIF instead")
        out = os.path.splitext(out)[0] + ".gif"
    writer = (animation.FFMpegWriter(fps=a.fps, bitrate=-1, extra_args=[
                  "-pix_fmt", "yuv420p", "-crf", str(a.crf), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"])
              if out.endswith(".mp4") else animation.PillowWriter(fps=a.fps))
    colouring = (f"in {a.seed_colour}" if plain else
                 f"coloured by {a.field} (colour range {lo:.4g} to {hi:.4g})")
    print(f"{name}: {model}, N = {R.N}, {len(frames)} frames, {what} {colouring}, "
          f"{int(FIG[0] * dpi)} x {int(FIG[1] * dpi)} pixels -> {out}", flush=True)
    with writer.saving(fig, out, dpi=dpi):
        for n, k in enumerate(frames):
            draw(ax, k)
            writer.grab_frame()
            if n % 10 == 0 or n == len(frames) - 1:
                el = time.perf_counter() - t0
                print(f"  frame {n + 1}/{len(frames)} (day {R.t[k] / 86400:.2f}), {el:.0f} s, "
                      f"about {el / (n + 1) * (len(frames) - n - 1) / 60:.0f} min left", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
