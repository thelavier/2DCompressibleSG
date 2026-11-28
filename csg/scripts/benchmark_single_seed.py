"""Single-seed benchmark (paper_revised Section 4.2) on the same code path as the frontogenesis runs.

    python scripts/benchmark_single_seed.py [--out runs/single_seed]

Parameters (4.13): N_BV = cp = theta0 = s = Rd = p0 = Pi0 = f = g = 1, gamma = 2, kappa = 1/2, box (-1, 1] x [0, 1],
periodic in x1. Then lambda = 1, (f*)'(r) = r_+, sigma = (w + cp Pi0 - c~)_+ and E_I = int sigma - sigma^2.

Three references for each z2:
  * the closed forms (4.15) and (4.17) of the paper (regime 4 by solving 1 = p(w, z2));
  * an independent scipy quadrature of the mass equation and of E_I (no C++), which checks the closed forms;
  * the trajectory z(t) = (z1(0) - E_I t, z2(0)), against the full AB2 run (run_ab2, the same as the real runs).
"""
import argparse, json, os, sys
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from csg.params import Derived
from csg.ot_pysdot import CompressibleOT
from csg.dynamics import run_ab2

S2 = np.sqrt(2.0)


def p_fun(w, z2):
    r = np.sqrt(w * z2 + z2 - 1)
    return (3 - 32 * S2 * r - 4 * (w + 1) * z2 * (-16 * S2 * r + (w + 1) * z2 * (8 * S2 * r - 15) + 5)) / (60 * z2)


def q_fun(w, z2):
    r = np.sqrt(w * z2 + z2 - 1)
    a = (w + 1) * z2
    return 1 - (128 * S2 * r - 2 * a * (3 * (64 * S2 * r - 7) + 2 * a * (-96 * S2 * r + 2 * a * (16 * S2 * r - 35) + 35)) - 5) / (420 * z2 ** 2)


def w_star(z2):
    if z2 >= 5 / 3:
        return (4 - 3 * z2) / (6 * z2)
    if 2 / 15 <= z2 <= 43 / 60:
        return (1 - 6 * z2 + 6 * np.sqrt(z2 - 1 / 45)) / (6 * z2)
    if z2 <= 2 / 15:
        return (15 * z2 / (8 * S2)) ** 0.4 / z2 - 1
    lo, hi = 1 / z2 - 1, 1.5 / z2 - 1        # support reaches the top (w+1) z2 >= 1, but not all of X: (w+1) z2 <= 3/2
    return brentq(lambda w: p_fun(w, z2) - 1, lo, hi, xtol=1e-15)


def EI_star(z2):
    if z2 >= 5 / 3:
        return 0.5 - 19 / (90 * z2 ** 2)
    if 2 / 15 <= z2 <= 43 / 60:
        r = np.sqrt(225 * z2 - 5)
        return 1 - (630 * z2 * r + 28 * r - 20) / (14175 * z2 ** 2)
    if z2 <= 2 / 15:
        return 1 - 4 / (7 * z2) * (15 * z2 / (8 * S2)) ** 0.4
    return q_fun(w_star(z2), z2)


def quad_ref(z2):
    """independent: sigma = (w + 1 - (u^2/2 + x2)/z2)_+ on u in [-1, 1], x2 in [0, 1]; integrate in x2 exactly"""
    def col(u, w, k):          # int_0^1 sigma^k dx2, sigma linear in x2 with slope -1/z2
        a = w + 1 - u * u / 2 / z2
        top = min(1.0, max(0.0, a * z2))
        return (a ** (k + 1) - (a - top / z2) ** (k + 1)) * z2 / (k + 1) if top > 0 else 0.0
    mass = lambda w: quad(col, -1, 1, args=(w, 1), epsabs=1e-14, epsrel=1e-14, limit=200)[0]
    w = brentq(lambda w: mass(w) - 1, -1.0, 50.0, xtol=1e-15)
    s2 = quad(col, -1, 1, args=(w, 2), epsabs=1e-14, epsrel=1e-14, limit=200)[0]
    return w, 1 - s2


def bench_der():
    # dz1/dt = dz1dt_coeff * (-IE/m) = -E_I ; dz2/dt = dz2dt_coeff (C1 - z1) (= 0)
    return Derived(box=(-1.0, 0.0, 1.0, 1.0), lam=1.0, kappa_t=0.5, cp_t=1.0, gamma=2.0, Pi0=1.0, M=1.0,
                   dz1dt_coeff=1.0, dz2dt_coeff=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/single_seed")
    ap.add_argument("--T", type=float, default=2.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--strips", type=int, default=1024)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    der = bench_der()
    z2s = [0.05, 0.1, 2 / 15, 0.3, 0.5, 43 / 60, 0.8, 1.0, 1.3, 5 / 3, 2.0, 3.0]
    rows = []
    for z2 in z2s:
        ws, Es = w_star(z2), EI_star(z2)
        wq, Eq = quad_ref(z2)
        ot = CompressibleOT(der, n_strips=a.strips, margin=None)      # one seed: copies at +-2 always
        Z0 = np.array([[0.3, z2]])
        m0 = np.array([1.0])
        w0 = np.array([ws + 0.3])                                  # deliberately off, so Newton has work to do
        res = ot.solve(Z0, m0, w0, rtol=1e-12)
        w_num = float(res.w[0]) - der.cp_t * der.Pi0      # the C++ weight omits the constant -cp Pi0 of the paper's cost
        n = int(round(a.T / a.dt))
        out = os.path.join(a.out, f"z2_{z2:.4f}")
        _, Zf, _, _ = run_ab2(ot, der, Z0, m0, res.w, a.dt, n, out, save_every=1, rtol=1e-12, log=None,
                              checkpoint_every=0)
        d = np.load(out + ".npz")
        z1_ex = 0.3 - Es * d["t"]
        dz1 = (d["Z"][:, 0, 0] - z1_ex + 1) % 2 - 1                # periodic difference
        rows.append(dict(z2=z2, regime=1 if z2 >= 5 / 3 else 4 if z2 > 43 / 60 else 2 if z2 >= 2 / 15 else 3,
                         w_star=ws, w_quad=wq, w_num=w_num, EI_star=Es, EI_quad=Eq, EI_num=float(res.IE[0]),
                         C1_minus_z1=float(res.centroids[0, 0] - 0.3), newton=res.newton_iters,
                         err_w=abs(w_num - ws), err_EI=abs(res.IE[0] - Es), err_formula_vs_quad=max(abs(ws - wq), abs(Es - Eq)),
                         traj_err_z1=float(np.abs(dz1).max()), traj_err_z2=float(np.abs(d["Z"][:, 0, 1] - z2).max())))
        r = rows[-1]
        print(f"z2={z2:.4f} (regime {r['regime']}): w*={ws:+.10f} |w-w*|={r['err_w']:.1e}  E_I*={Es:+.10f} |E-E*|={r['err_EI']:.1e}"
              f"  formula-vs-quad {r['err_formula_vs_quad']:.1e}  C1-z1={r['C1_minus_z1']:.1e}"
              f"  traj z1 {r['traj_err_z1']:.1e} z2 {r['traj_err_z2']:.1e}  newton {r['newton']}")
    # the chart image of the box has parabolic top and bottom edges; the strips replace them by chords, so the
    # domain (hence w) carries an O(h^2) error, h = strip width. Show the order at one z2 per regime.
    conv = []
    for z2 in (0.1, 0.5, 1.0, 2.0):
        for ns in (16, 64, 256, 1024):
            ot = CompressibleOT(der, n_strips=ns, margin=None)
            r = ot.solve(np.array([[0.3, z2]]), np.array([1.0]), np.array([w_star(z2) + 1.3]), rtol=1e-13)
            conv.append(dict(z2=z2, strips=ns, err_w=abs(r.w[0] - 1 - w_star(z2)), err_EI=abs(r.IE[0] - EI_star(z2))))
            print(f"strips {ns:5d}, z2 = {z2}: |w - w*| = {conv[-1]['err_w']:.2e}, |E_I - E_I*| = {conv[-1]['err_EI']:.2e}")
    json.dump(dict(T=a.T, dt=a.dt, strips=a.strips, rows=rows, strip_convergence=conv), open(os.path.join(a.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
