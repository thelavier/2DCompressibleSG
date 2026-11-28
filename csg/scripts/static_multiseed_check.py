"""Static OT check with 2 and 3 seeds: the code's cell masses, centroids, internal energies and Hessian against an
independent semi-analytic reference computed in physical coordinates.

    python scripts/static_multiseed_check.py [--strips 256 1024 4096]

Why: the single-seed benchmark cannot see the interactions between cells. Here the seeds are placed so that every
kind of boundary is used:
  * a vertical interface between two cells (equal z2: the interface c_i - w_i = c_j - w_j is a line x1 = const),
  * a curved interface (different z2: a parabola in the physical plane),
  * the vertical side walls x1 = +-1 (non-periodic case) and the periodic seam (periodic case, a cell across it),
  * the bottom x2 = 0 and the top x2 = H, which are the curved edges y = x1^2/2 and y = H + x1^2/2 of the chart domain,
  * free (vacuum) boundaries where w_i - c(x, z_i) changes sign inside the box.
No seed sits at z1 = 0 exactly: the C++ centroid (ConvexPolyhedron2.tcc, add_centroid_contrib for CompressibleFunc)
has a prefactor 1 / z1 in the C2 term, so C2 is NaN at z1 = 0 and loses accuracy for |z1| < ~1e-10 (C1, masses,
IE and the Hessian are unaffected; C2 is not used by the compressible ODE). See README.
gamma = 1.4, so the density sigma = ((w - c)_+ / (gamma kappa))^(1/(gamma-1)) is not a polynomial.

Reference (no pysdot, no chart): for each x1 the functions r_i(x2) = w_i - c(x, z_i - k Lx e1) (all seeds and their
periodic images k = -1, 0, 1) are linear in x2, so the owner of each point of the column is found exactly from their
pairwise crossings and the zeros of r_i; on each piece the integrands are smooth and are integrated with 40-point
Gauss-Legendre in x2. The x1 integral is adaptive (scipy quad, with break points). The Hessian of the reference
masses is taken by central differences in the weights.
"""
import argparse, json, os, sys
import numpy as np
from scipy.integrate import quad

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from csg.params import Derived
from csg.ot_pysdot import CompressibleOT

GAMMA, KAPPA, CP, PI0 = 1.4, 0.5, 1.0, 1.0
BOX = (-1.0, 0.0, 1.0, 1.0)
XG, WG = np.polynomial.legendre.leggauss(40)


def der():
    return Derived(box=BOX, lam=1.0, kappa_t=KAPPA, cp_t=CP, gamma=GAMMA, Pi0=PI0, M=1.0, dz1dt_coeff=1.0, dz2dt_coeff=1.0)


def column(x1, Z, w, periodic):
    """int over x2 in [0, H] of (sigma, x1 sigma, x2 sigma, (Pi0 - Pi) sigma) for each seed, at this x1"""
    H = BOX[3]
    Lx = BOX[2] - BOX[0]
    ks = (-1, 0, 1) if periodic else (0,)
    lines = []                                   # r = a - b x2, owner i
    for i, (z1, z2) in enumerate(Z):
        for k in ks:
            d1 = x1 - z1 - k * Lx
            lines.append((w[i] - d1 * d1 / 2 / z2, 1 / z2, i, k))
    cuts = {0.0, H}
    for p, (a, b, _, _) in enumerate(lines):
        if 0 < a / b < H:
            cuts.add(a / b)                      # r = 0
        for a2, b2, _, _ in lines[p + 1:]:
            if b != b2:
                t = (a - a2) / (b - b2)
                if 0 < t < H:
                    cuts.add(t)
    cuts = sorted(cuts)
    out = np.zeros((len(Z), 4))
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        if hi - lo < 1e-15:
            continue
        mid = (lo + hi) / 2
        vals = [a - b * mid for a, b, _, _ in lines]
        j = int(np.argmax(vals))
        a, b, i, k = lines[j]
        if vals[j] <= 0:
            continue                             # vacuum
        x2 = (hi - lo) / 2 * XG + mid
        r = np.maximum(a - b * x2, 0.0)
        sig = (r / (GAMMA * KAPPA)) ** (1 / (GAMMA - 1))
        Pi = r / CP
        wq = WG * (hi - lo) / 2
        out[i] += [np.dot(wq, sig), (x1 - k * Lx) * np.dot(wq, sig),   # x1 in the frame of the real seed
                   np.dot(wq, x2 * sig), np.dot(wq, (PI0 - Pi) * sig)]
    return out


def reference(Z, w, periodic):
    n = len(Z)
    res = np.zeros((n, 4))
    pts = np.linspace(BOX[0], BOX[2], 41)[1:-1]
    for i in range(n):
        for q in range(4):
            res[i, q] = quad(lambda x: column(x, Z, w, periodic)[i, q], BOX[0], BOX[2], points=pts,
                             epsabs=1e-13, epsrel=1e-12, limit=400)[0]
    m = res[:, 0]
    C = res[:, 1:3] / m[:, None]
    return m, C, res[:, 3]


def ref_hessian(Z, w, periodic, h=1e-6):
    n = len(Z)
    H = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n); e[j] = h
        H[:, j] = (reference(Z, w + e, periodic)[0] - reference(Z, w - e, periodic)[0]) / (2 * h)
    return H


CASES = {
    "2 seeds, same z2 (vertical interface), side walls, vacuum near the top": dict(
        Z=[[-0.4, 0.5], [0.5, 0.5]], w=[1.6, 1.4], periodic=False),
    "2 seeds, different z2 (curved interface), periodic, one cell across the seam": dict(
        Z=[[0.85, 0.35], [0.02, 1.2]], w=[2.2, 1.5], periodic=True),
    "3 seeds, two side by side over one, periodic, vacuum at the top": dict(
        Z=[[-0.5, 0.6], [0.45, 0.6], [0.1, 1.5]], w=[1.25, 1.3, 1.2], periodic=True),
    "3 seeds, non-periodic, cells touching both walls, top and bottom": dict(
        Z=[[-0.9, 0.8], [0.03, 0.3], [0.9, 2.0]], w=[1.9, 3.2, 1.1], periodic=False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strips", type=int, nargs="+", default=[256, 1024, 4096])
    ap.add_argument("--out", default="runs/static_multiseed")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    report = {}
    for name, cs in CASES.items():
        Z, w = np.array(cs["Z"]), np.array(cs["w"])
        m_r, C_r, IE_r = reference(Z, w, cs["periodic"])
        H_r = ref_hessian(Z, w, cs["periodic"])
        print(f"\n{name}\n  reference masses {np.array2string(m_r, precision=10)}")
        rows = []
        for S in a.strips:
            ot = CompressibleOT(der(), n_strips=S, periodic=cs["periodic"], margin=None)
            ev = ot.evaluate(Z, w, ("hessian", "centroids"))
            Lx = BOX[2] - BOX[0]
            dC = ev["centroids"] - C_r
            if cs["periodic"]:
                dC[:, 0] = (dC[:, 0] + Lx / 2) % Lx - Lx / 2
            Hc = ev["H"].toarray()
            # the code's H is d(mass)/d(w) with the sign of its Newton step; compare up to that sign
            sgn = np.sign(np.sum(Hc * H_r)) or 1.0
            row = dict(strips=S, mass=float(np.max(np.abs(ev["masses"] - m_r) / m_r)),
                       centroid=float(np.abs(dC).max()), IE=float(np.max(np.abs(ev["IE"] - IE_r) / np.abs(m_r))),
                       hessian=float(np.abs(sgn * Hc - H_r).max() / np.abs(H_r).max()), hessian_sign=float(sgn))
            rows.append(row)
            print(f"  strips {S:5d}: rel mass err {row['mass']:.1e}, centroid err {row['centroid']:.1e}, "
                  f"IE err {row['IE']:.1e}, rel Hessian err {row['hessian']:.1e} (sign {sgn:+.0f})")
        report[name] = dict(case=cs, ref=dict(m=m_r.tolist(), C=C_r.tolist(), IE=IE_r.tolist(), H=H_r.tolist()), rows=rows)
    json.dump(report, open(os.path.join(a.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
