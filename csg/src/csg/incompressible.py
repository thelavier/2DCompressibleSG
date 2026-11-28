"""Incompressible (Boussinesq) SG slice with the Yamazaki-Cotter initial condition, for the comparison runs.

Same box as the compressible runs, [-L, L] x [0, H] with L = 1000 km and H = 10 km, periodic in x1 (written here
centred in height, x2 in [-H/2, H/2], as in thelavier/2DIncompressibleSG). Quadratic cost, same pinned pysdot.

  theta  = theta0 (1 + N^2 (z - H/2) / g) + YC perturbation (17)-(20)   (linear background: N constant)
  Phi    = int_0^z g (theta - theta0) / theta0 dz'                      (hydrostatic, Phi = 0 at the ground)
  v      = Phi_x / f                                                    (so v = 0 at the ground, as Pi = 1 there
                                                                         in the compressible IC)
  Z      = grad P,  P = x1^2 / 2 + Phi / f^2,  i.e.  Z = (x1 + v/f, g (theta - theta0) / (theta0 f^2))
  dZ1/dt = -k (C2 - 0),  dZ2/dt = k (C1 - Z1),  k = g s / (f theta0) = -Lambda     (the Boussinesq limit of the
                                                                                     compressible ODE)
Lengths are divided by `ls` (default L0 = 1e7 m) so that the C++ works with numbers of order one.
The particles are the Nx x Nz cells of equal area (uniform density), each seeded at the area-mean of Z over it.
"""
import numpy as np
from dataclasses import dataclass
from scipy.integrate import cumulative_trapezoid
from pysdot import PowerDiagram
from pysdot.domain_types import ConvexPolyhedraAssembly

from .params import Physical, Derived
from .initial_conditions import theta_field
from .ot_pysdot import CompressibleOT


def theta_boussinesq(ph: Physical, x, z):
    exp_bg = ph.theta0 * np.exp(ph.N2 * (z - ph.H / 2) / ph.g)
    lin_bg = ph.theta0 * (1 + ph.N2 * (z - ph.H / 2) / ph.g)
    return theta_field(ph, x, z) - exp_bg + lin_bg


@dataclass
class BqParticles:
    Z: np.ndarray       # [N, 2] seeds, scaled by ls, z1 wrapped into the box
    m: np.ndarray       # [N] areas (scaled), equal
    X: np.ndarray       # [N, 2] cell barycentres, scaled
    w0: np.ndarray      # [N] weights of the continuous IC, |z|^2 - 2 (x.z - P(x)), scaled
    der: Derived
    ls: float


def make_particles_bq(ph: Physical, Nx: int, Nz: int, ls=1e7, refx=8, refz=8, nz_nodes=4001):
    L, H, f = ph.L, ph.H, ph.f
    nxf, nzf = Nx * refx, Nz * refz
    dx, dzc = 2 * L / nxf, H / nzf
    x = -L + (np.arange(nxf) + 0.5) * dx
    zn = np.linspace(0, H, nz_nodes)
    th = theta_boussinesq(ph, x[None, :], zn[:, None])
    Phi_n = cumulative_trapezoid(ph.g * (th - ph.theta0) / ph.theta0, zn, axis=0, initial=0.0)
    zc = (np.arange(nzf) + 0.5) * dzc
    Phi = np.array([np.interp(zc, zn, Phi_n[:, j]) for j in range(nxf)]).T          # [nzf, nxf]
    thc = theta_boussinesq(ph, x[None, :], zc[:, None])
    Phix = (8 * (np.roll(Phi, -1, 1) - np.roll(Phi, 1, 1)) - (np.roll(Phi, -2, 1) - np.roll(Phi, 2, 1))) / (12 * dx)
    v = Phix / f
    X1 = np.broadcast_to(x, Phi.shape)
    X2 = np.broadcast_to(zc[:, None] - H / 2, Phi.shape)
    T1 = X1 + v / f
    T2 = ph.g * (thc - ph.theta0) / (ph.theta0 * f ** 2)
    P = X1 ** 2 / 2 + Phi / f ** 2
    blk = lambda q: q.reshape(Nz, refz, Nx, refx).mean(axis=(1, 3)).T.ravel()       # column-major like make_particles
    x1, x2, z1, z2, Pm = map(blk, (X1, X2, T1, T2, P))
    w = z1 ** 2 + z2 ** 2 - 2 * (x1 * z1 + x2 * z2 - Pm)                            # unwrapped frame, see below
    Lt = 2 * L / ls
    Z = np.column_stack([z1, z2]) / ls
    # wrapping z1 together with its pre-image leaves w unchanged (checked algebraically), so wrap z1 only
    Z[:, 0] = (Z[:, 0] + Lt / 2) % Lt - Lt / 2
    k = ph.g * ph.s / (f * ph.theta0)
    der = Derived(box=(-L / ls, -H / 2 / ls, L / ls, H / 2 / ls), lam=np.nan, kappa_t=np.nan, cp_t=np.nan,
                  gamma=np.nan, Pi0=np.nan, M=np.nan, dz1dt_coeff=k, dz2dt_coeff=k)    # both k; used by rhs_incompressible
    m = np.full(len(Z), (2 * L / ls) * (H / ls) / len(Z))
    return BqParticles(Z=Z, m=m, X=np.column_stack([x1, x2]) / ls, w0=w / ls ** 2, der=der, ls=ls)


class IncompressibleOT(CompressibleOT):
    """quadratic cost, same exact periodicity (tied weights) and the same Newton as CompressibleOT"""

    def __init__(self, der, margin=0.06, verbosity=0):
        self.der = der
        self.box = der.box
        self.Lx = der.box[2] - der.box[0]
        self.domain = ConvexPolyhedraAssembly()
        self.domain.add_box([der.box[0], der.box[1]], [der.box[2], der.box[3]])
        self.periodic = True
        self.margin = margin
        self.verbosity = verbosity
        self.timings = {}

    def _regularise(self, H):
        """with a fixed total mass the Hessian has the constant vector in its kernel; adding a to H[0, 0] makes it
        nonsingular and, since the residuals sum to zero, gives the solution with d_0 = 0 (w_0 pinned)"""
        H = H.tolil(copy=True)
        H[0, 0] += abs(H[0, 0])
        return H.tocsc()

    def predict_weights(self, Z_old, C_old, Z_new, w):
        """w_i = |z_i|^2 - 2 P*(z_i) and grad P*(z_i) = C_i, so w_new = w + |z_new|^2 - |z_old|^2 - 2 C.(z_new - z_old),
        computed with the unwrapped z_new (w is unchanged when a seed and its cell are shifted by a period)."""
        dz = Z_new - Z_old
        dz[:, 0] = (dz[:, 0] + self.Lx / 2) % self.Lx - self.Lx / 2
        Zu = Z_old + dz
        return w + (Zu ** 2).sum(1) - (Z_old ** 2).sum(1) - 2 * (C_old * dz).sum(1)

    def initial_guess(self, Z, m):
        """None: the quadratic cost has no cheap cold start consistent with tied copies (copies are exact
        translates, so no rescaled Voronoi guess fits them; an untied three-period solve took 140 s at N = 2592 and
        still left empty cells). At a front the solver falls back to the seed-path continuation (solve_continuation)."""
        return None

    def _pd(self, Zc, w, owner):
        return PowerDiagram(positions=Zc, weights=w[owner], domain=self.domain)

    def _ie(self, pd, out, N):
        """no internal energy in the incompressible model; recorded as zeros"""
        return np.zeros(N)


def rhs_incompressible(der, Z, res, Lx):
    """incompressible SG ODE, as in thelavier/2DIncompressibleSG mainAB2: dZ/dt = k J (C - (Z1, 0)),
    J = [[0, -1], [1, 0]], i.e. dZ1/dt = -k C2 (x2 centred), dZ2/dt = k (C1 - Z1), k = g s / (f theta0)"""
    k = der.dz1dt_coeff
    dC1 = (res.centroids[:, 0] - Z[:, 0] + Lx / 2) % Lx - Lx / 2     # periodic minimum image
    return np.column_stack([-k * res.centroids[:, 1], k * dC1])

