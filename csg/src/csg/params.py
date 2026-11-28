"""Physical constants, reference scales and derived nondimensional parameters.

Conventions (see paper_revised.tex, Sections 2.2.3 and 3.3):
  * physical slice X = [-L, L] x [0, H], periodic in x1;
  * geostrophic coordinates z = (x1 + v/f, lambda * theta), lambda = g / (theta0 f^2);
  * nondimensional variables x~1 = x1/L0, x~2 = x3/H1, z~1 = z1/L0, z~2 = z3/H2, with F = G = 1;
  * cost c~(x~, z~) = ((x~1 - z~1)^2 / 2 + x~2) / z~2 (requires F = G = 1, checked below);
  * internal energy f(s) = (kappa/lambda) s^gamma for the PHYSICAL sigma = rho theta.
    With the normalised density sigma~ on the nondimensional domain (int sigma~ dx~ = 1)
    this becomes f~(s) = kappa~ s^gamma, kappa~ = kappa (M / (L0 H1))^(gamma-1) / lambda,
    where M = int_X sigma dx is the total physical sigma-mass.
  * dual relation on the support: w - c~ = (f~)'(sigma~) = c_p Pi / lambda.
"""
from dataclasses import dataclass, field, asdict
import math


@dataclass
class Physical:
    g: float = 10.0            # m s^-2
    f: float = 1e-4            # s^-1
    p0: float = 1e5            # Pa
    theta0: float = 300.0      # K
    Lambda: float = 1e-3       # s^-1, vertical shear (YC (12))
    N2: float = 2.5e-5         # s^-2, Brunt-Vaisala frequency squared
    Bu: float = 0.5
    a: float = -7.5
    L: float = 1e6             # half-width, m
    H: float = 1e4             # height, m
    cp: float = 1003.5         # J kg^-1 K^-1  (not given in YC; our choice)
    Rd: float = 287.052874     # J kg^-1 K^-1  (not given in YC; our choice)
    Pi_surface: float = 1.0    # Exner pressure at x3 = 0 (boundary condition of the hydrostatic integration)

    @property
    def cv(self):
        return self.cp - self.Rd

    @property
    def gamma(self):
        # gamma = cp / cv, so that cv * gamma = cp and Pi = kappa gamma sigma^(gamma-1) / cp exactly
        return self.cp / self.cv

    @property
    def kappa(self):
        return self.cv * (self.Rd / self.p0) ** (self.gamma - 1)

    @property
    def s(self):
        return -self.theta0 * self.f * self.Lambda / self.g

    @property
    def lam(self):
        return self.g / (self.theta0 * self.f ** 2)


@dataclass
class Scales:
    L0: float = 1e7
    H1: float = 1e5
    H2: float = 1e6

    def F(self, ph: Physical):
        return math.sqrt(ph.f ** 2 * self.L0 ** 2 / self.H2)

    def G(self, ph: Physical):
        return ph.g * self.H1 / self.H2


@dataclass
class Derived:
    """Everything the OT backend and the ODE need, in nondimensional units (time stays in seconds)."""
    box: tuple            # (x1min, x2min, x1max, x2max), nondimensional
    lam: float
    kappa_t: float        # kappa~
    cp_t: float           # cp / lambda (the "c_p" handed to the C++ so that it returns Pi)
    gamma: float
    Pi0: float
    M: float              # total physical sigma-mass, kg K m^-1 per unit transverse length... (int over the slice)
    dz1dt_coeff: float    # dz~1/dt = dz1dt_coeff * <Pi - Pi0>_i          [s^-1]
    dz2dt_coeff: float    # dz~2/dt = dz2dt_coeff * (C~1 - z~1)            [s^-1]


def derive(ph: Physical, sc: Scales, M: float, Pi0: float) -> Derived:
    F, G = sc.F(ph), sc.G(ph)
    if abs(F - 1) > 1e-12 or abs(G - 1) > 1e-12:
        raise ValueError(f"the C++ cost assumes F = G = 1, got F = {F}, G = {G}")
    lam = ph.lam
    kappa_t = ph.kappa * (M / (sc.L0 * sc.H1)) ** (ph.gamma - 1) / lam
    return Derived(
        box=(-ph.L / sc.L0, 0.0, ph.L / sc.L0, ph.H / sc.H1),
        lam=lam, kappa_t=kappa_t, cp_t=ph.cp / lam, gamma=ph.gamma, Pi0=Pi0, M=M,
        dz1dt_coeff=ph.s * ph.cp / (ph.f * sc.L0),
        dz2dt_coeff=(ph.s * ph.g / (ph.f * ph.theta0)) * (sc.L0 / sc.H2),
    )
