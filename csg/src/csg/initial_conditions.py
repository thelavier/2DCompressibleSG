"""Initial condition of the Yamazaki-Cotter (arXiv:2501.09752) frontogenesis slice, for the SG particle scheme.

Steps (YC Section 2.2.2, with the SG balance of the revised paper):
  1. theta_S(x, z) = thetabar(z) + perturbation  (YC (17)-(20));
  2. Pi from hydrostatic balance cp theta dPi/dz = -g (YC (21)), with Pi = Pi_surface at z = 0;
  3. sigma = rho theta = (p0/Rd) Pi^(cv/Rd)  (YC (6), (22));
  4. v = cp theta dPi/dx / f  (geostrophic balance, YC (23)), dPi/dx periodic;
  5. T0(x) = (x1 + v/f, lambda theta);
  6. the slice is cut into Nx columns of equal width, each column into Nz pieces of equal sigma-mass;
     particle i gets the sigma-mass of its piece and sits at the sigma-barycentre of T0 over it.

Everything is computed on a fine tensor grid (cell-centred and periodic in x, nodal in z).
"""
import numpy as np
from dataclasses import dataclass
from scipy.integrate import cumulative_trapezoid
from .params import Physical, Scales


def coth(x):
    return 1.0 / np.tanh(x)


def theta_field(ph: Physical, x, z):
    """in-slice potential temperature theta_S, YC (17)-(20)"""
    N = np.sqrt(ph.N2)
    Bu, L, H = ph.Bu, ph.L, ph.H
    Z = Bu * (z / H - 0.5)
    n = (1 / Bu) * np.sqrt((Bu / 2 - np.tanh(Bu / 2)) * (coth(Bu / 2) - Bu / 2))
    pert = (ph.theta0 * ph.a * N / ph.g) * (
        -(1 - (Bu / 2) * coth(Bu / 2)) * np.sinh(Z) * np.cos(np.pi * x / L)
        - n * Bu * np.cosh(Z) * np.sin(np.pi * x / L))
    thetabar = ph.theta0 * np.exp(ph.N2 * (z - H / 2) / ph.g)
    return thetabar + pert


@dataclass
class Fields:
    x: np.ndarray        # [nx] cell centres, periodic
    z: np.ndarray        # [nz] nodes, 0..H
    theta: np.ndarray    # [nz, nx]
    Pi: np.ndarray
    sigma: np.ndarray    # physical rho*theta
    v: np.ndarray
    T1: np.ndarray       # geostrophic x1, m (not wrapped)
    T3: np.ndarray       # geostrophic x3 = lambda theta, m
    M: float             # int sigma dx dz
    Pi0_sigma: float     # sigma-weighted average of Pi  (paper_revised (2.9))
    Pi0_dx: float        # plain spatial average of Pi    (original (2.9))


def fine_fields(ph: Physical, nx=2048, nz=2001) -> Fields:
    L, H = ph.L, ph.H
    dx = 2 * L / nx
    x = -L + (np.arange(nx) + 0.5) * dx
    z = np.linspace(0.0, H, nz)
    X, Zg = np.meshgrid(x, z)
    theta = theta_field(ph, X, Zg)
    dPidz = -ph.g / (ph.cp * theta)
    Pi = ph.Pi_surface + cumulative_trapezoid(dPidz, z, axis=0, initial=0.0)
    sigma = (ph.p0 / ph.Rd) * Pi ** (ph.cv / ph.Rd)
    # periodic 4th-order central difference in x
    dPidx = (8 * (np.roll(Pi, -1, 1) - np.roll(Pi, 1, 1)) - (np.roll(Pi, -2, 1) - np.roll(Pi, 2, 1))) / (12 * dx)
    v = ph.cp * theta * dPidx / ph.f
    T1 = X + v / ph.f
    T3 = ph.lam * theta
    wz = np.full(nz, z[1] - z[0]); wz[[0, -1]] *= 0.5          # trapezoid in z
    W = wz[:, None] * dx
    M = float((sigma * W).sum())
    return Fields(x, z, theta, Pi, sigma, v, T1, T3, M,
                  Pi0_sigma=float((Pi * sigma * W).sum() / M),
                  Pi0_dx=float((Pi * W).sum() / (2 * L * H)))


@dataclass
class Particles:
    Z: np.ndarray        # [N, 2] nondimensional seeds (z~1 in [-L/L0, L/L0), z~2 = z3/H2)
    m: np.ndarray        # [N] masses, sum = 1
    X: np.ndarray        # [N, 2] nondimensional sigma-barycentre of each piece in the PHYSICAL slice
    Pi_at_X: np.ndarray  # [N] mean Pi over each piece, sigma-weighted
    fields: Fields


def make_particles(ph: Physical, sc: Scales, Nx: int, Nz: int, refine=8, nz_fine=2001) -> Particles:
    nxf = Nx * refine
    F = fine_fields(ph, nx=nxf, nz=nz_fine)
    z = F.z
    dx = 2 * ph.L / nxf
    # cumulative z-integrals per fine column (trapezoid), of sigma, sigma*T1, sigma*T3, sigma*x, sigma*z, sigma*Pi
    def cum(q):
        return cumulative_trapezoid(q, z, axis=0, initial=0.0)
    Xg = np.broadcast_to(F.x, F.sigma.shape)
    Zg = np.broadcast_to(z[:, None], F.sigma.shape)
    C = {k: cum(F.sigma * q) for k, q in
         dict(m=1.0, T1=F.T1, T3=F.T3, x=Xg, z=Zg, Pi=F.Pi).items()}
    out = {k: np.zeros((Nx, Nz)) for k in C}
    for j in range(Nx):
        cols = slice(j * refine, (j + 1) * refine)
        colmass = C['m'][:, cols].sum(axis=1) * dx           # cumulative mass of the column vs z
        targets = colmass[-1] * np.arange(Nz + 1) / Nz
        zb = np.interp(targets, colmass, z)                    # piece boundaries (equal sigma-mass)
        zb[0], zb[-1] = 0.0, ph.H
        for k, Ck in C.items():
            vals = np.array([np.interp(zb, z, Ck[:, c]) for c in range(cols.start, cols.stop)])  # [refine, Nz+1]
            out[k][j] = np.diff(vals, axis=1).sum(axis=0) * dx
    m = out['m'].ravel()
    Z = np.column_stack([out['T1'].ravel() / m / sc.L0, out['T3'].ravel() / m / sc.H2])
    X = np.column_stack([out['x'].ravel() / m / sc.L0, out['z'].ravel() / m / sc.H1])
    Pi_at = out['Pi'].ravel() / m
    # wrap z~1 into the periodic box
    Lt = 2 * ph.L / sc.L0
    Z[:, 0] = (Z[:, 0] + Lt / 2) % Lt - Lt / 2
    return Particles(Z=Z, m=m / m.sum(), X=X, Pi_at_X=Pi_at, fields=F)
