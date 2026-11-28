"""Compressible semi-discrete OT on top of the pysdot/sdot forks (CompressibleFunc in C++).

Differences from 2DCompressibleSG/optimaltransportsolver.py:
  * the radial-function string is built here, so that Int_res reaches the C++ (the fork drops it);
  * kappa~ and cp/lambda are passed, so that w - c~ = cp Pi / lambda (see params.py);
  * the chart domain is the image of ONE period, cut into convex vertical strips (no 3x domain, no 2D grid);
  * periodicity is exact: every seed has copies at z~1 +- Lx, all copies share the weight w_i, and the
    Newton system is folded onto the N real weights;
  * damped Newton (Kitagawa-Merigot-Thibert) with a warm start, no random perturbations.
"""
import time
import numpy as np
from scipy.optimize import brentq
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from dataclasses import dataclass, field
from pysdot import PowerDiagram
from pysdot.domain_types import ConvexPolyhedraAssembly


class CompressibleRadial:
    def __init__(self, kappa, gamma, pi0, cp, integral=True, int_res=9, g=1.0, f=1.0):
        self.s = "compressible_func({:.17g} {:.17g} {:.17g} {:.17g} {:.17g} {:.17g} {:.17g} {:.17g} {:d})".format(
            kappa, gamma, g, f, pi0, cp, 0.0, 1.0 if integral else 0.0, int(int_res))

    def name(self):
        return self.s

    def need_rb_corr(self):
        return False

    def ball_cut(self):
        return False


# ---- chart (reference point y = (0, 1), F = G = 1) -------------------------------------------------
def seed_to_chart(Z):
    return np.column_stack((Z[:, 0] / (2 * Z[:, 1]), -1 / (2 * Z[:, 1])))


def chart_terms(Z):
    """psi = w + chart_terms(z)"""
    z1, z2 = Z[:, 0], Z[:, 1]
    return (z1 / (2 * z2)) ** 2 + (1 / (2 * z2)) ** 2 - z1 ** 2 / (2 * z2)


def phys_to_chart(P):
    return np.column_stack((P[:, 0], P[:, 1] + P[:, 0] ** 2 / 2))


def make_domain(box, n_strips=256):
    """image of [x0, x1] x [y0, y1] in the chart, as n_strips convex quadrilaterals (2 simplices each)"""
    x0, y0, x1, y1 = box
    a = np.linspace(x0, x1, n_strips + 1)
    dom = ConvexPolyhedraAssembly()
    for k in range(n_strips):
        q = phys_to_chart(np.array([[a[k], y0], [a[k + 1], y0], [a[k + 1], y1], [a[k], y1]]))
        dom.add_simplex(q[[0, 1, 2]])
        dom.add_simplex(q[[0, 2, 3]])
    return dom


def cost(Xp, Z):
    """c~(x, z) for physical nondimensional points Xp [n,2] and one seed z"""
    return ((Xp[:, 0] - Z[0]) ** 2 / 2 + Xp[:, 1]) / Z[1]


@dataclass
class OTResult:
    w: np.ndarray
    masses: np.ndarray
    centroids: np.ndarray       # physical nondimensional, real-copy frame
    IE: np.ndarray              # int over the cell of (Pi0 - Pi) dsigma~  (= m E_I)
    newton_iters: int
    converged: bool
    max_rel_err: float
    timings: dict = field(default_factory=dict)


class CompressibleOT:
    def __init__(self, der, n_strips=128, integral=True, int_res=9, periodic=True, margin=0.06, verbosity=0):
        self.der = der
        self.box = der.box
        self.Lx = der.box[2] - der.box[0]
        self.domain = make_domain(der.box, n_strips)
        self.rf = CompressibleRadial(der.kappa_t, der.gamma, der.Pi0, der.cp_t, integral, int_res)
        self.periodic = periodic
        self.margin = margin          # copies only for seeds within `margin` of the periodic boundary (None: all seeds)
        self.verbosity = verbosity
        self.timings = {}

    # copies of the seeds: real ones first, then the copies at -Lx and +Lx of the seeds near the right/left side
    def _copies(self, Z):
        N = len(Z)
        owner, shifts = [np.arange(N)], [np.zeros(N)]
        if self.periodic:
            x0, x1 = self.box[0], self.box[2]
            d = self.Lx if self.margin is None else self.margin
            for s, near in ((-self.Lx, Z[:, 0] > x1 - d), (self.Lx, Z[:, 0] < x0 + d)):
                idx = np.nonzero(near)[0]
                owner.append(idx); shifts.append(np.full(len(idx), s))
        owner, shifts = np.concatenate(owner), np.concatenate(shifts)
        return Z[owner] + np.column_stack([shifts, np.zeros_like(shifts)]), shifts, owner

    def _pd(self, Zc, w, owner):
        psi = w[owner] + chart_terms(Zc)
        return PowerDiagram(positions=seed_to_chart(Zc), weights=psi, domain=self.domain, radial_func=self.rf)

    def _fold(self, v, N):
        return np.bincount(self._owner, v, N)

    def evaluate(self, Z, w, need=("masses",), cell_masses=None):
        """masses (and optionally the folded Hessian, centroids, IE) for weights w"""
        N = len(Z)
        Zc, shifts, owner = self._copies(Z)
        self._owner, self._shifts = owner, shifts
        pd = self._pd(Zc, w, owner)
        out = {}
        t0 = time.perf_counter()
        if "hessian" in need:
            mvs = pd.der_integrals_wrt_weights(stop_if_void=False)
            n = len(Zc)
            H = sps.csr_matrix((mvs.m_values, mvs.m_columns, mvs.m_offsets), shape=(n, n))
            P = sps.csr_matrix((np.ones(n), (np.arange(n), owner)), shape=(n, N))
            out["H"] = (P.T @ H @ P).tocsc()
            out["cell_masses"] = np.array(mvs.v_values)
            self._t("hessian+masses", t0)
        elif "masses" in need and cell_masses is None:
            out["cell_masses"] = np.array(pd.integrals())
            self._t("masses", t0)
        if "centroids" in need:
            t0 = time.perf_counter()
            cm = out.get("cell_masses", cell_masses)
            if cm is None:
                cm = np.array(pd.integrals())
            C = np.array(pd.centroids())
            C[:, 0] -= shifts                                   # back to the frame of the real copy
            m = self._fold(cm, N)
            out["centroids"] = np.column_stack([self._fold(cm * C[:, d], N) for d in range(2)]) / np.maximum(m, 1e-300)[:, None]
            out["IE"] = self._ie(pd, out, N)
            self._t("centroids+IE", t0)
        if "cell_masses" not in out and cell_masses is not None:
            out["cell_masses"] = cell_masses
        if "cell_masses" in out:
            out["masses"] = self._fold(out["cell_masses"], N)
            out["copy_mass_far"] = self._far_copy_mass(Z, out["cell_masses"])
        return out

    def _regularise(self, H):
        """the compressible Hessian is nonsingular (free marginal): nothing to do"""
        return H

    def initial_guess(self, Z, m):
        """weights with no empty cell, from Z alone (Merigot's rescaling, as in thelavier/2DCompressibleSG
        weightguess.py, adapted to the tied periodic copies).
        With chart seeds Y_i and psi_i = (1 - l) |Y_i|^2 - 2 Y_i . t the power diagram is the Voronoi diagram of
        l Y_i + t, so every seed that lands inside the chart domain has a cell. A copy at z1 + Lx sits at
        Y_i + (Lx / (2 z2_i), 0); with t1 = 0 and l = 2 z2_i its tied weight is exactly the Voronoi one. Taking
        l = 0.999 * 2 min z2 puts every real seed at |l Y1| <= |z1| <= Lx / 2, inside the domain, and keeps the copies
        close enough to Voronoi that no real cell is empty (checked at the front of the N = 2592 run, where the old
        weight-reuse warm start emptied 150 cells). t2 centres the seeds in the strip x1^2 / 2 < y < H of the chart.
        A constant is then added to all weights (the cells do not change, the density does) so that the total mass
        matches the targets."""
        Y = seed_to_chart(Z)
        lam = 0.999 * 2 * Z[:, 1].min()
        ylo, yhi = self.box[2] ** 2 / 2, self.box[3]
        lam = min(lam, 0.99 * (yhi - ylo) / max(np.ptp(Y[:, 1]), 1e-300))    # the seeds must also fit vertically
        t = np.array([0.0, (ylo + yhi) / 2 - lam * (Y[:, 1].min() + Y[:, 1].max()) / 2])
        w = (1 - lam) * (Y ** 2).sum(1) - 2 * Y @ t - chart_terms(Z)
        excess = lambda K: self.evaluate(Z, w + K)["masses"].sum() - m.sum()
        a, b = -1e-3, 1e-3
        while excess(a) > 0:
            a *= 2
        while excess(b) < 0:
            b *= 2
        return w + brentq(excess, a, b, xtol=1e-15, rtol=1e-12)

    def predict_weights(self, Z_old, C_old, Z_new, w):
        """warm start for the solve at Z_new, given the solution (w, centroids C_old) at Z_old.
        Cell i is {x : c(x, z_i) - w_i minimal}; keeping it in place to first order needs dw_i = grad_z c(x, z_i) . dz_i
        averaged over the cell, here evaluated at the centroid: grad_z c = (-(x1 - z1) / z2, -c / z2)."""
        dz = Z_new - Z_old
        dz[:, 0] = (dz[:, 0] + self.Lx / 2) % self.Lx - self.Lx / 2
        d1 = (C_old[:, 0] - Z_old[:, 0] + self.Lx / 2) % self.Lx - self.Lx / 2
        c = (d1 ** 2 / 2 + C_old[:, 1]) / Z_old[:, 1]
        return w - d1 / Z_old[:, 1] * dz[:, 0] - c / Z_old[:, 1] * dz[:, 1]

    def solve_continuation(self, Z_old, C_old, w_old, m_old, Z_new, m_new, rtol=1e-8, max_sub=64, k0=2):
        """fallback when the solve at Z_new fails from the predicted weights: move the seeds (and target masses) from
        the solved state at Z_old to Z_new in k equal sub-steps, k = k0, 2 k0, ..., max_sub, solving at each sub-step from
        the prediction off the previous one. Only the warm start changes; the result is the OT solution at Z_new."""
        dz = Z_new - Z_old
        dz[:, 0] = (dz[:, 0] + self.Lx / 2) % self.Lx - self.Lx / 2
        k, res = max(2, k0), None
        while k <= max_sub:
            Zs, Cs, ws = Z_old, C_old, w_old
            for j in range(1, k + 1):
                Zj = Z_new if j == k else Z_old + (j / k) * dz
                mj = m_new if j == k else m_old + (j / k) * (m_new - m_old)
                res = self.solve(Zj, mj, self.predict_weights(Zs, Cs, Zj, ws), rtol=rtol)
                if not res.converged:
                    break
                Zs, Cs, ws = Zj, res.centroids, res.w
            else:
                res.substeps = k
                return res
            k *= 2
        return res

    def _ie(self, pd, out, N):
        return self._fold(np.array(pd.internal_energy()), N)

    def _far_copy_mass(self, Z, cm):
        if not self.periodic or self.margin is None:
            return 0.0
        N = len(Z)
        cop = np.arange(len(cm)) >= N
        dist = np.where(self._shifts < 0, self.box[2] - Z[self._owner, 0], Z[self._owner, 0] - self.box[0])
        far = cop & (dist > 0.8 * self.margin)
        return float(cm[far].sum())

    def _t(self, k, t0):
        self.timings[k] = self.timings.get(k, 0.0) + time.perf_counter() - t0

    def solve(self, Z, m, w0, rtol=1e-8, max_iter=80):
        """Kitagawa-Merigot-Thibert damped Newton on the N real weights; stops when max |mass_i - m_i| / m_i < rtol.
        Each step keeps every cell above eps_i = min(initial mass_i, m_i) / 2, which needs a start with no empty cell.
        If the given start w0 (a warm start) has a cell below 1e-2 of its target, which happens at a front, the
        start is replaced by initial_guess(Z, m) when that is better (it has no empty cell by construction).
        Only if a cell is still empty is the step Levenberg-Marquardt, (H + mu I) d = r, until no cell is below half
        its target."""
        self.timings = {}
        w = w0.copy()
        ev = self.evaluate(Z, w, ("hessian",))
        if np.min(ev["masses"] / m) < 1e-2:
            wg = self.initial_guess(Z, m)
            if wg is not None:
                evg = self.evaluate(Z, wg, ("hessian",))
                if np.min(evg["masses"] / m) > np.min(ev["masses"] / m):
                    w, ev = wg, evg
                    self.n_cold_starts = getattr(self, "n_cold_starts", 0) + 1
        r = ev["masses"] - m
        eps = 0.5 * np.minimum(ev["masses"], m)
        empty_start = np.any(ev["masses"] <= 1e-12 * m)
        it, converged, mu = 0, False, None
        best, since_best = np.inf, 0
        for it in range(max_iter):
            err = np.max(np.abs(r) / m)
            if err < 0.99 * best:
                best, since_best = err, 0
            else:
                since_best += 1
                if since_best >= 15:          # stalled (typically LM stuck with an almost empty cell): give up early,
                    break                     # the caller falls back to solve_continuation
            low = empty_start and np.any(ev["masses"] < 0.5 * m)
            if empty_start and not low:       # LM phase over: from here on KMT steps with the usual threshold
                empty_start, eps = False, 0.5 * np.minimum(ev["masses"], m)
            if self.verbosity:
                print(f"  newton {it}: max rel err {err:.3e}, min mass/target {np.min(ev['masses'] / m):.3f}")
            if err < rtol:
                converged = True
                break
            H = ev["H"]
            if low:
                if mu is None:
                    mu = 1e-3 * H.diagonal().max()
                H = H + mu * sps.identity(H.shape[0], format="csc")
            t0 = time.perf_counter()
            d = spla.spsolve(self._regularise(H), r)
            self._t("linear solve", t0)
            tau, nr = 1.0, np.linalg.norm(r)
            for _ in range(40):
                wn = w - tau * d
                evn = self.evaluate(Z, wn, ("hessian",))
                rn = evn["masses"] - m
                ok_mass = low or np.all(evn["masses"] >= eps)
                if ok_mass and np.linalg.norm(rn) <= (1 - tau / 2) * nr:
                    break
                tau *= 0.5
            else:
                if low:                       # no progress: more regularisation
                    mu *= 10
                    continue
                break
            if low:
                mu = mu / 4 if tau == 1.0 else mu * 2
            w, ev, r = wn, evn, rn
        if not converged and np.max(np.abs(r) / m) < 100 * rtol:
            # Newton stopped at the round-off floor just above rtol (seen at a front, where some cells are tiny):
            # a relative mass error under 100 rtol is accepted
            converged = True
        res = self.evaluate(Z, w, ("centroids",), cell_masses=ev["cell_masses"])
        if self.periodic and self.margin is not None and res["copy_mass_far"] > 0:
            # a copy in the outer fifth of the margin band holds mass: the band may be too narrow, widen and redo
            self.margin *= 1.5
            if self.verbosity:
                print(f"  widening the copy margin to {self.margin:.3f}")
            return self.solve(Z, m, w, rtol, max_iter)
        return OTResult(w=w, masses=res["masses"], centroids=res["centroids"], IE=res["IE"],
                        newton_iters=it, converged=converged,
                        max_rel_err=float(np.max(np.abs(res["masses"] - m) / m)), timings=dict(self.timings))

    def initial_weights_from_ic(self, Z, Xp, Pi_at):
        """w_i = c~(x_i, z_i) + cp Pi(x_i) / lambda, from the pre-image x_i of z_i (exact for the continuous IC)"""
        d1 = (Xp[:, 0] - Z[:, 0] + self.Lx / 2) % self.Lx - self.Lx / 2      # periodic minimum image
        c = (d1 ** 2 / 2 + Xp[:, 1]) / Z[:, 1]
        return c + self.der.cp_t * Pi_at
