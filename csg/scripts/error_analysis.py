"""Error analysis for the revision runs (resolution sweep, timestep sweep, energy, RMS velocity), both models.

    python scripts/error_analysis.py                      # reads runs/, writes runs/error_analysis/
    python scripts/error_analysis.py --days 0 2 4 6 8 10 12 --runs runs --out runs/error_analysis
    python scripts/error_analysis.py --summary runs/error_analysis/errors.json   # reprint the summary only

What it reads (whatever exists; missing runs are skipped):
  runs/conv_N/N<N>/main.npz      compressible, resolution sweep   (reference: largest N found)
  runs/inc_N/N<N>/main.npz       incompressible (old code), resolution sweep (reference: largest N found)
  runs/conv_dt/dt<dt>/main.npz   compressible, timestep sweep     (reference: smallest dt found)
  runs/main_N*/main.npz, runs/inc_main_N*/main.npz, runs/pi0_*/main.npz   energy and RMS velocity only

Error measures (all on the dual / seed measures mu = sum_i m_i delta_{z_i}, masses normalised to total 1):
  * resolution sweep: exact W2(mu_N(t), mu_ref(t)) (POT, network simplex, no entropic bias). The cost is periodic in
    z1 (minimum image over the box width), so seeds on either side of the seam are close, as they physically are.
  * timestep sweep: the particles are the same in every run, so the error is the mass-weighted periodic Euclidean
    distance sqrt(sum_i m_i |z_i - z_i^ref|^2) with the reference's masses: the error of the particle trajectories.
    W2 is printed too, but it is not bounded by that error: the compressible sigma-masses follow theta
    (m_i = m0_i z2_i / z2_i(0)), so runs with different dt also differ in their masses, and moving that difference
    between neighbouring seeds costs about err h^2. So W2^2 = err^2 + c err (c fixed in time across the dt runs,
    seen in the final runs) and W2 looks first order while the error is small. Use the particle error for the order.
    Its order is fitted with the reference's own error included, both ways, and the better fit is reported:
    e = C (dt^p - dt_ref^p) (every run's error points the same way, as in a smooth flow) and
    e = C sqrt(dt^2p + dt_ref^2p) (independent directions, as after the front). The successive differences
    |z(dt) - z(dt/2)| need no reference: their slope is p either way (dt halving at each step).
  * coordinates are made comparable before measuring: z1 is divided by the box width Lx and z2 by the spread
    (max - min) of the reference run's initial z2. Without this the compressible z~2 (range ~ 25) would swamp z~1
    (range ~ 0.2). The same scaling is applied to every run of a sweep, so rates are unaffected by the choice.
  * energy: compressible E from csg.dynamics.energy (the total energy, internal energy included, per unit sigma-mass);
    incompressible E from the formula in 2DIncompressibleSG auxfunctions.get_properties, whose constants make the
    steady state's energy zero, as in Egan et al. (JCP 2022, Section 2.4): E is the energy of the perturbation.
    The two are not comparable as relative errors (the incompressible E is the small difference of kinetic and
    potential terms that each reach ~1000 E(0) at the front, and its discrete E(0) also contains the O(1/N)
    discretisation error of the background state), so the common measure is
        |E(t) - E(0)| / max_t K(t),   K = kinetic energy of v (comp: sum_i m_i v_i^2 / (2 theta_i) per unit
                                      sigma-mass; inc: (1/2) sum_i m_i v_i^2 with m_i the cell areas),
    i.e. the energy error as a fraction of the peak kinetic energy. Also reported: compressible |E/E(0) - 1|
    (relative to the total energy) and Egan et al.'s eps(t) = (Ebar - E(t)) / Ebar with Ebar the time mean (their
    eq. 59), which is the natural relative error for the incompressible runs.
  * RMS meridional velocity sqrt(mean_i v_i^2), v = f (z1 - C1) in m/s, as a time series (YC Fig. 3). Also over
    the parcels whose centroid lies in the lower half of the depth and in the upper half, with the days of their
    peaks: in the incompressible (Boussinesq) model the two halves mirror each other, so if the compressible RMS v
    is damped because the lower and upper fronts cycle at different rates, the two halves peak at different times.
Rates: least-squares slope of log(error) against log(h) with h = N^(-1/2) (resolution) or h = dt.
Resolution rates are best read from the doubling pairs W2(mu_N(t), mu_4N(t)) (N = 288-1152, 648-2592, 1152-4608,
2592-10368; each pair halves h), which need no reference solution. Against one reference the steps are uneven: a
grid nested in the reference grid (n_ref / n an integer, n = Nz, Nx = 2n) is closer to it than a non-nested grid of
similar size. At day 0, W2 is exactly the sampling error of the initial condition (the day-0 values are reproduced
to 4 digits from the initial particles alone) and follows c sqrt(h^2 - h_ref^2) for nested grids but about
c sqrt(h^2 + h_ref^2) for non-nested ones. With N_ref = 4608, N = 288 and 1152 are nested and 648 and 2592 are not;
with N_ref = 10368 every grid but 4608 is nested, so 4608 then looks no better than 2592 at early times (day 0:
W2 = 7.88e-3 for 2592 and 7.45e-3 for 4608). All the pairs are nested the same way (2:1), so their rate has neither
bias. rate_ref_corrected (the fit of c sqrt(h^(2p) + h_ref^(2p))) stays in errors.json only: it assumes non-nested
grids.

Also, for the paper's reviewer questions:
  * solver and timings per run (errors.json "solver"): steps (main and breeding), wall time, seconds per step, CPU,
    Newton iterations per step (mean by 2.5-day window, the final step joining the last window, and per step), and
    the steps whose OT took more than one solve, from each step's wall time over the time of its final solve (the
    runs do not log cold starts or sub-steps). Such a step is either continuation (its final sub-step needed Newton
    iterations) or the solver's margin check redoing a converged solve with a wider band of periodic copies (the
    redo starts converged, so the step logs 0 Newton iterations); the two are counted separately.
    Incompressible runs: from their summary.json (the old code logs no Newton counts).
  * the Pi0 pair (errors.json "pi0_shift"): the measured shift z1(pi0_tuned) - z1(pi0_sigma) (mean over particles,
    compared one to one) against -(s cp / f) dPi0 (t + t_breeding), the rigidity (largest departure of a particle from
    the mean shift) and the largest relative z2 difference.
  * conservation per run (errors.json "energy_rmsv"): total mass minus 1 (comp; inc: relative change of the total
    cell area) as a time series, and for compressible runs the minimum z2 and theta (K) over the particles.

Outputs in --out: errors.json (every number), errors_N_comp.csv, errors_N_inc.csv (W2 to the reference),
errors_pairs_comp.csv, errors_pairs_inc.csv (W2 of the doubling pairs, by the pair's smaller N), errors_dt.csv, and
figures conv_N_comp.png, conv_N_inc.png (W2 to the reference, and the doubling pairs), conv_dt.png, energy.png
(common measure), energy_rel.png (each model's own relative error), rmsv.png, rmsv_halves.png (the main runs' RMS v
over the whole depth and each half, dotted lines at the halves' peaks) (if matplotlib is installed).
"""
import argparse, glob, json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from csg.params import Physical, Scales, derive
from csg.dynamics import energy as energy_compressible

DAY = 86400.0


# ---------------------------------------------------------------------------------------------------------- loading
class Run:
    def __init__(self, path, kind):
        self.path, self.kind = path, kind               # kind: "comp" or "inc"
        d = np.load(os.path.join(path, "main.npz"))
        self.t = d["t"]
        self.Z, self.C, self.w = d["Z"], d["C"], d["w"]
        self.m = d["m"]
        self.N = self.Z.shape[1]
        ph = Physical()
        if kind == "comp":
            meta = json.load(open(os.path.join(path, "main.json")))
            cfg = meta["config"]
            ph = Physical(**cfg.get("physics", {}))
            sc = Scales(**cfg.get("scales", {}))
            self.der = derive(ph, sc, meta["M"], meta["Pi0"])
            self.Lx = self.der.box[2] - self.der.box[0]
            self.L0 = sc.L0                              # metres per unit of z~1 and x~1
            self.vscale = ph.f * sc.L0                   # v = f (z1 - C1) L0, m/s
            self.dt = float(meta["dt_s"])
            self.IE = d["IE"]
            self.H2, self.lam = sc.H2, self.der.lam                # theta = z~2 H2 / lambda
            bp = os.path.join(path, "breed.json")
            self.breed = json.load(open(bp)) if os.path.isfile(bp) else None
        else:
            meta = json.load(open(os.path.join(path, "summary.json")))
            self.ls = float(d["ls"])
            self.TC = d["TC"]
            self.Lx = 2 * ph.L / self.ls
            self.H = ph.H
            self.vscale = ph.f * self.ls
            self.dt = float(meta["dt_s"])
        self.ph, self.meta = ph, meta

    def at(self, day):
        """index of the saved state at this time (None if not saved)"""
        k = np.flatnonzero(np.abs(self.t - day * DAY) < 0.5 * self.dt)
        return int(k[0]) if len(k) else None

    def energy(self):
        if self.kind == "comp":
            return energy_compressible(self.der, self.w, self.m, self.IE)
        # 2DIncompressibleSG auxfunctions.get_properties, in metres, box (-L, -H/2, L, H/2)
        f, N2, L, H = self.ph.f, self.ph.N2, self.ph.L, self.H
        Z2 = self.Z[:, :, 1] * self.ls
        return ((f ** 2 / 2) * self.TC.sum(1) - f ** 2 * L * H ** 3 / 12 + N2 * L * H ** 3 / 6
                - (f ** 2 / 2) * np.sum(self.m * Z2 ** 2, axis=1))

    def kinetic(self):
        """kinetic energy of v in the units of energy(): comp per unit sigma-mass, sum_i m_i v_i^2 / (2 theta_i)
        (J kg^-1 K^-1, m_i normalised sigma-masses, air mass = m_i / theta_i); inc (1/2) sum_i m_i v_i^2 (m_i areas)"""
        d1 = (self.Z[:, :, 0] - self.C[:, :, 0] + self.Lx / 2) % self.Lx - self.Lx / 2
        v = self.vscale * d1
        if self.kind == "comp":
            return np.sum(self.m * v ** 2 / (2 * self.Z[:, :, 1] * self.H2 / self.lam), axis=1)
        return 0.5 * np.sum(self.m * v ** 2, axis=1)

    def rmsv(self):
        d1 = (self.Z[:, :, 0] - self.C[:, :, 0] + self.Lx / 2) % self.Lx - self.Lx / 2
        return np.sqrt(np.mean((self.vscale * d1) ** 2, axis=1))

    def rmsv_halves(self):
        """RMS v over the parcels whose centroid lies in the lower half of the depth, and in the upper half, at each
        saved time (same per-parcel mean as rmsv). Mid-depth: comp box (x1min, 0, x1max, H/H1), so H/(2 H1);
        inc box (-L, -H/2, L, H/2) / ls, so 0."""
        d1 = (self.Z[:, :, 0] - self.C[:, :, 0] + self.Lx / 2) % self.Lx - self.Lx / 2
        v2 = (self.vscale * d1) ** 2
        mid = 0.5 * (self.der.box[1] + self.der.box[3]) if self.kind == "comp" else 0.0
        low = self.C[:, :, 1] < mid
        lower = np.sqrt(np.sum(np.where(low, v2, 0.0), axis=1) / np.maximum(low.sum(axis=1), 1))
        upper = np.sqrt(np.sum(np.where(low, 0.0, v2), axis=1) / np.maximum((~low).sum(axis=1), 1))
        return lower, upper


def find(pattern, kind, key):
    runs = {}
    for p in sorted(glob.glob(pattern)):
        if not os.path.isfile(os.path.join(p, "main.npz")):
            continue
        if kind == "inc" and not os.path.isfile(os.path.join(p, "summary.json")):
            continue
        mt = re.search(key, os.path.basename(p.rstrip("/")))
        try:
            runs[float(mt.group(1)) if mt else p] = Run(p, kind)
        except Exception as e:                           # unfinished or unreadable run
            print(f"skipping {p}: {e}")
    return runs


# ---------------------------------------------------------------------------------------------------------- metrics
def scaled(Z, Lx, s2, z2_0):
    X = np.empty_like(Z, dtype=float)
    X[:, 0] = Z[:, 0] / Lx
    X[:, 1] = (Z[:, 1] - z2_0) / s2
    return X


def periodic_cost(X, Y):
    """squared distance, periodic with period 1 in the first (already divided by Lx) coordinate"""
    d1 = X[:, None, 0] - Y[None, :, 0]
    d1 -= np.round(d1)
    d2 = X[:, None, 1] - Y[None, :, 1]
    return d1 * d1 + d2 * d2


def w2_exact(X, a, Y, b):
    import ot
    a = a / a.sum(); b = b / b.sum()
    M = periodic_cost(X, Y)
    return float(np.sqrt(max(ot.emd2(a, b, M, numItermax=int(1e9)), 0.0)))


def weighted_euclid(X, Y, m):
    d = X - Y
    d[:, 0] -= np.round(d[:, 0])
    m = m / m.sum()
    return float(np.sqrt(np.sum(m * np.sum(d * d, axis=1))))


def rate_ref_corrected(h, e, h_ref):
    """p minimising the log misfit of e = c sqrt(h^(2p) + h_ref^(2p)) (c fitted for each p), p in [0.05, 3]"""
    h, e = np.asarray(h, float), np.asarray(e, float)
    ok = (e > 0) & np.isfinite(e)
    if ok.sum() < 2:
        return None
    best = None
    for p in np.arange(0.05, 3.0, 0.001):
        g = 0.5 * np.log(h[ok] ** (2 * p) + h_ref ** (2 * p))
        res = np.log(e[ok]) - g
        mis = np.sum((res - res.mean()) ** 2)
        if best is None or mis < best[0]:
            best = (mis, p)
    return float(best[1])


def peaks(t_days, y, prominence=2.0):
    """(day, value) of the local maxima of y that stand out by at least `prominence` (m/s) from the neighbouring
    troughs, so small wiggles are not counted"""
    y = np.asarray(y, float)
    try:
        from scipy.signal import find_peaks
        k, _ = find_peaks(y, prominence=prominence)
    except ImportError:
        k = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])) + 1
        k = [i for i in k if y[i] - max(y[:i].min(), y[i:].min()) >= prominence]
    return [(round(float(t_days[i]), 2), round(float(y[i]), 2)) for i in k]


def slope(h, e):
    h, e = np.asarray(h, float), np.asarray(e, float)
    ok = (e > 0) & np.isfinite(e)
    if ok.sum() < 2:
        return None
    return float(np.polyfit(np.log(h[ok]), np.log(e[ok]), 1)[0])


def fit_order_ref(dts, e, dt_ref):
    """order p of the error against a reference run that has its own error: the best p (and its rms log misfit) for
    e = C (dt^p - dt_ref^p) ('along': the errors point the same way) and for e = C sqrt(dt^2p + dt_ref^2p)
    ('independent'), C fitted for each p, and which fits better. Needs 3 runs besides the reference."""
    dts, e = np.asarray(dts, float), np.asarray(e, float)
    ok = (e > 0) & np.isfinite(e) & (dts > dt_ref)
    if ok.sum() < 3:
        return None
    dts, e = dts[ok], e[ok]
    out = {}
    for lab, g in (("along", lambda p: dts ** p - dt_ref ** p),
                   ("independent", lambda p: np.sqrt(dts ** (2 * p) + dt_ref ** (2 * p)))):
        best = None
        for p in np.arange(0.2, 3.5, 0.001):
            G = g(p)
            c = np.exp(np.mean(np.log(e / G)))
            mis = float(np.sqrt(np.mean(np.log(e / (c * G)) ** 2)))
            if best is None or mis < best[1]:
                best = (round(float(p), 3), mis)
        out[lab] = dict(p=best[0], rms_log_misfit=best[1])
    out["best"] = min(("along", "independent"), key=lambda k: out[k]["rms_log_misfit"])
    return out


def step_summary(t, newton, wall, solves, bin_days=2.5):
    """from a compressible run's per-step series (t in days, breeding at t < 0): mean Newton iterations and wall time
    by window (breeding, then bin_days windows from day 0; the final step joins the last window) and the steps whose
    OT took more than one solve, split into continuation (Newton > 0) and margin widening (Newton == 0)"""
    t, newton, wall, solves = (np.asarray(x, float) for x in (t, newton, wall, solves))
    multi = solves > 1.5
    cont, widen = multi & (newton > 0), multi & (newton == 0)
    bins = []

    def add(label, k):
        bins.append(dict(window=label, steps=int(k.sum()), mean_newton=float(newton[k].mean()),
                         mean_wall_s=float(wall[k].mean()), frac_continuation=float(cont[k].mean()),
                         frac_multi_solve=float(multi[k].mean())))
    if (t < 0).any():
        add("breeding", t < 0)
    tmax = float(t.max())
    if tmax >= 0:
        starts = np.arange(0.0, tmax + 1e-9, bin_days)
        if len(starts) > 1 and starts[-1] > tmax - 1e-9:        # a window holding only the final step joins the last
            starts = starts[:-1]
        for j, a in enumerate(starts):
            last = j == len(starts) - 1
            k = (t >= a) & ((t <= tmax) if last else (t < a + bin_days))
            if k.any():
                add(f"{a:g}-{(tmax if last else a + bin_days):g}", k)
    i = int(np.argmax(newton))
    return dict(bins=bins, mean_newton=float(newton.mean()), max_newton=int(newton[i]), t_max_newton=float(t[i]),
                steps_multi_solve=int(multi.sum()), steps_continuation=int(cont.sum()),
                steps_margin_widening=int(widen.sum()), t_continuation=t[cont].tolist(),
                t_margin_widening=t[widen].tolist())


def recompute(res):
    """the numbers derived from errors.json alone (solver windows and counts, dt orders), so that --summary brings an
    errors.json written by an older version up to date without the runs"""
    for d in (res.get("solver") or {}).values():
        if d.get("kind") == "comp" and "step_t_days" in d:
            d.update(step_summary(d["step_t_days"], d["step_newton"], d["step_wall_s"], d["step_solves_est"]))
    s = res.get("conv_dt")
    if s:
        s["order_ref"] = {}
        for k, day in enumerate(s["days"]):
            ds = [d for d in s["dt"] if s["err"][str(d)][k] is not None]
            s["order_ref"][str(day)] = fit_order_ref(ds, [s["err"][str(d)][k] for d in ds], s["dt_ref"])
    return res


# ---------------------------------------------------------------------------------------------------------- analyses
def resolution_sweep(runs, days, label):
    if len(runs) < 2:
        return None
    Nref = max(runs)
    ref = runs[Nref]
    z2_0 = ref.Z[0, :, 1].min(); s2 = np.ptp(ref.Z[0, :, 1])
    out = dict(model=label, N_ref=int(Nref), ref=ref.path, days=[], N=[], W2={})
    for N in sorted(runs):
        if N == Nref:
            continue
        r = runs[N]
        row = []
        for day in days:
            i, j = r.at(day), ref.at(day)
            if i is None or j is None:
                row.append(None); continue
            X = scaled(r.Z[i], r.Lx, s2, z2_0); Y = scaled(ref.Z[j], ref.Lx, s2, z2_0)
            row.append(w2_exact(X, r.m[i], Y, ref.m[j]))
            print(f"  {label} N={int(N):6d} day {day:5.2f}: W2 = {row[-1]:.3e}", flush=True)
        out["W2"][str(int(N))] = row
        out["N"].append(int(N))
    out["days"] = list(days)
    # doubling pairs (N, 4N): each pair halves h and every pair is nested the same way (2:1), so no reference needed
    out["pair_N"], out["pairs"] = [], {}
    for N in sorted(runs):
        if 4 * N not in runs:
            continue
        r, q = runs[N], runs[4 * N]
        row = []
        for day in days:
            i, j = r.at(day), q.at(day)
            if i is None or j is None:
                row.append(None); continue
            X = scaled(r.Z[i], r.Lx, s2, z2_0); Y = scaled(q.Z[j], q.Lx, s2, z2_0)
            row.append(w2_exact(X, r.m[i], Y, q.m[j]))
            print(f"  {label} pair N={int(N):6d}, 4N={int(4 * N):6d} day {day:5.2f}: W2 = {row[-1]:.3e}", flush=True)
        out["pairs"][str(int(N))] = row
        out["pair_N"].append(int(N))
    out["rate_vs_h"], out["rate_ref_corrected"], out["rate_pairs"] = {}, {}, {}
    for k, day in enumerate(days):
        Ns = [N for N in out["N"] if out["W2"][str(N)][k] is not None]
        h, e = [N ** -0.5 for N in Ns], [out["W2"][str(N)][k] for N in Ns]
        out["rate_vs_h"][str(day)] = slope(h, e)
        out["rate_ref_corrected"][str(day)] = rate_ref_corrected(h, e, Nref ** -0.5)
        Ns = [N for N in out["pair_N"] if out["pairs"][str(N)][k] is not None]
        out["rate_pairs"][str(day)] = slope([N ** -0.5 for N in Ns], [out["pairs"][str(N)][k] for N in Ns])
    return out


def timestep_sweep(runs, days):
    if len(runs) < 2:
        return None
    dref = min(runs)
    ref = runs[dref]
    z2_0 = ref.Z[0, :, 1].min(); s2 = np.ptp(ref.Z[0, :, 1])
    out = dict(model="compressible", dt_ref=dref, ref=ref.path, days=list(days), dt=[], err={}, W2={})
    for dt in sorted(runs):
        if dt == dref:
            continue
        r = runs[dt]
        e_row, w_row = [], []
        for day in days:
            i, j = r.at(day), ref.at(day)
            if i is None or j is None or r.N != ref.N:
                e_row.append(None); w_row.append(None); continue
            X = scaled(r.Z[i], r.Lx, s2, z2_0); Y = scaled(ref.Z[j], ref.Lx, s2, z2_0)
            e_row.append(weighted_euclid(X, Y, ref.m[j]))
            w_row.append(w2_exact(X, r.m[i], Y, ref.m[j]))
            print(f"  dt={dt:6.0f} s day {day:5.2f}: particle err = {e_row[-1]:.3e}, W2 = {w_row[-1]:.3e}", flush=True)
        out["err"][str(int(dt))] = e_row; out["W2"][str(int(dt))] = w_row
        out["dt"].append(int(dt))
    out["rate_vs_dt"] = {}
    for k, day in enumerate(days):
        ds = [d for d in out["dt"] if out["err"][str(d)][k] is not None]
        out["rate_vs_dt"][str(day)] = slope(ds, [out["err"][str(d)][k] for d in ds])
    # successive differences |z(dt) - z(dt')|, dt' the next smaller dt (the sweep halves dt): no reference needed
    out["successive"], out["rate_successive"] = {}, {}
    alldt = sorted(runs)
    for big, small in zip(alldt[1:], alldt[:-1]):
        r, q = runs[big], runs[small]
        row = []
        for day in days:
            i, j = r.at(day), q.at(day)
            if i is None or j is None or r.N != q.N:
                row.append(None); continue
            row.append(weighted_euclid(scaled(r.Z[i], r.Lx, s2, z2_0), scaled(q.Z[j], q.Lx, s2, z2_0), q.m[j]))
        out["successive"][str(int(big))] = row
    for k, day in enumerate(days):
        ds = [d for d in out["successive"] if out["successive"][d][k] is not None]
        out["rate_successive"][str(day)] = slope([float(d) for d in ds], [out["successive"][d][k] for d in ds])
    return out


def energy_rmsv(runs):
    out = {}
    for name, r in runs.items():
        try:
            E, K = r.energy(), r.kinetic()
            rel = np.abs(E / E[0] - 1)
            dK = np.abs(E - E[0]) / K.max()
            eps = np.abs((E.mean() - E) / E.mean())
            lower, upper = r.rmsv_halves()
            td = r.t / DAY
            msum = r.m.sum(axis=1)                   # comp: sigma-masses normalised to 1 at the IC; inc: cell areas
            dm = msum - 1 if r.kind == "comp" else msum / msum[0] - 1
            cons = dict(total_mass_change=dm.tolist(), max_abs_total_mass_change=float(np.abs(dm).max()))
            if r.kind == "comp":                     # positivity of z2 (theta), which the cost needs
                z2min = r.Z[:, :, 1].min(axis=1)
                cons.update(min_z2=z2min.tolist(), min_theta_K=(z2min * r.H2 / r.lam).tolist(),
                            min_theta_K_overall=float(z2min.min() * r.H2 / r.lam))
            out[name] = dict(kind=r.kind, N=r.N, dt=r.dt, t_days=td.tolist(), **cons,
                             energy_error_over_peak_KE=dK.tolist(), max_energy_error_over_peak_KE=float(dK.max()),
                             peak_KE=float(K.max()), E0=float(E[0]),
                             rel_energy_change=rel.tolist(), max_rel_energy_change=float(rel.max()),
                             eps_time_mean=eps.tolist(), max_eps_time_mean=float(eps.max()),
                             rmsv=r.rmsv().tolist(), rmsv_lower=lower.tolist(), rmsv_upper=upper.tolist(),
                             peaks_rmsv=peaks(td, r.rmsv()), peaks_lower=peaks(td, lower),
                             peaks_upper=peaks(td, upper))
        except Exception as e:
            print(f"energy/rmsv skipped for {name}: {e}")
    return out


def solver_stats(runs, bin_days=2.5):
    """wall time, steps and Newton iterations of each run, from main.json (+ breed.json) or the incompressible
    summary.json. Per OT solve (one per time step, step 0 included): 'newton' is the Newton iteration count of the
    solve that produced the step's weights (for a step solved by continuation, the last sub-step's), 'wall' the
    whole time spent on the step's OT, and 'solves_est' = wall / (time of that final solve): about 1 for a direct
    solve, about the number of solves when the step fell back to continuation (k sub-steps, plus any failed direct
    attempt). Cold starts and continuation sub-steps are not logged by the run itself, so this is the estimate."""
    out = {}
    for name, r in runs.items():
        try:
            if r.kind == "inc":
                s = r.meta
                out[name] = dict(kind="inc", N=r.N, dt=r.dt, integrator=s.get("integrator"),
                                 per_tol=s.get("per_tol"), total_days=s.get("total_days"),
                                 breeding_hours=s.get("breeding_hours"),
                                 steps_total=int(round(float(s["total_days"]) * DAY / r.dt)),
                                 wall_total_s=float(s["wall_s"]), mean_s_per_step=float(s["wall_per_step_s"]))
                continue
            phases = [("main", r.meta, 0.0)]
            if r.breed:
                phases.insert(0, ("breeding", r.breed, -float(r.breed["n_steps"]) * r.dt / DAY))
            t, newton, wall, solves, phase = [], [], [], [], []
            for lab, m, t0 in phases:
                for s in m.get("steps", []):
                    final = sum(v for k, v in s.items() if k not in ("step", "newton", "wall")
                                and isinstance(v, (int, float)))
                    t.append(t0 + s["step"] * r.dt / DAY); newton.append(s["newton"]); wall.append(s["wall"])
                    solves.append(s["wall"] / final if final > 0 else 1.0); phase.append(lab)
            mach = r.meta.get("machine", {})
            wall_main = float(r.meta["wall_total_s"])
            wall_breed = float(r.breed["wall_total_s"]) if r.breed else 0.0
            steps_main = int(r.meta["n_steps"])
            steps_breed = int(r.breed["n_steps"]) if r.breed else 0
            out[name] = dict(kind="comp", N=r.N, dt=r.dt, cpu=mach.get("cpu"), nproc=mach.get("nproc"),
                             python=mach.get("python"), git=r.meta.get("git"),
                             breeding_hours=r.meta.get("breeding_hours"),
                             steps_main=steps_main, steps_breeding=steps_breed, steps_total=steps_main + steps_breed,
                             wall_main_s=wall_main, wall_breeding_s=wall_breed, wall_total_s=wall_main + wall_breed,
                             mean_s_per_step=(wall_main + wall_breed) / max(1, len(t)),
                             step_t_days=t, step_newton=newton, step_wall_s=wall, step_solves_est=solves,
                             **step_summary(t, newton, wall, solves, bin_days))
        except Exception as e:
            print(f"solver stats skipped for {name}: {e}")
    return out


def pi0_shift(runs, days):
    """the Pi0 pair: Pi0 only enters dz~1/dt = (s cp / (f L0)) <Pi - Pi0>_i, and the OT problem is invariant under a
    shift of every z1 (periodic in x1), so the two runs should differ by a rigid shift of z1 (and of the cells):
        z1(pi0_tuned) - z1(pi0_sigma) = -(s cp / f) (Pi0_tuned - Pi0_sigma) (t + t_breeding)      [m],
    the breeding phase included, since the drift runs during it too. Particles are compared one to one (same IC)."""
    a = next((r for n, r in sorted(runs.items()) if n.startswith("pi0_sigma")), None)
    b = next((r for n, r in sorted(runs.items()) if n.startswith("pi0_tuned")), None)
    if a is None or b is None or a.N != b.N or a.kind != "comp" or b.kind != "comp":
        return None
    n = min(len(a.t), len(b.t))
    ph = a.ph
    dPi0 = float(b.meta["Pi0"]) - float(a.meta["Pi0"])
    tb_a, tb_b = (float(r.meta.get("breeding_hours") or 0.0) for r in (a, b))
    speed = -ph.s * ph.cp / ph.f * dPi0                                    # m/s
    d1 = ((b.Z[:n, :, 0] - a.Z[:n, :, 0] + a.Lx / 2) % a.Lx - a.Lx / 2) * a.L0
    shift = d1.mean(axis=1)
    dev = np.abs(d1 - shift[:, None]).max(axis=1)
    dz2 = np.abs(b.Z[:n, :, 1] - a.Z[:n, :, 1]).max(axis=1) / np.abs(a.Z[:n, :, 1]).max(axis=1)
    t = a.t[:n]
    pred = speed * (t + 3600.0 * tb_a)
    fit = np.polyfit(t, shift, 1) if n > 1 else [np.nan, np.nan]
    at = {}
    for day in days:
        i = a.at(day)
        if i is not None and i < n:
            at[str(day)] = dict(shift_m=float(shift[i]), predicted_m=float(pred[i]), max_parcel_dev_m=float(dev[i]),
                                max_rel_dz2=float(dz2[i]))
    return dict(run_sigma=a.path, run_tuned=b.path, Pi0_sigma=float(a.meta["Pi0"]), Pi0_tuned=float(b.meta["Pi0"]),
                breeding_hours_sigma=tb_a, breeding_hours_tuned=tb_b, predicted_speed_m_s=float(speed),
                measured_speed_m_s=float(fit[0]), measured_offset_at_t0_m=float(fit[1]),
                predicted_offset_at_t0_m=float(speed * 3600.0 * tb_a), at_days=at, t_days=(t / DAY).tolist(),
                shift_m=shift.tolist(), predicted_shift_m=pred.tolist(), max_parcel_dev_m=dev.tolist(),
                max_rel_dz2=dz2.tolist())


# ---------------------------------------------------------------------------------------------------------- output
def write_csv(path, sweep, key, xname):
    if not sweep:
        return
    with open(path, "w") as f:
        f.write(f"{xname}," + ",".join(f"day_{d}" for d in sweep["days"]) + "\n")
        for x in sweep[xname]:
            f.write(f"{x}," + ",".join("" if v is None else f"{v:.6e}" for v in sweep[key][str(x)]) + "\n")


def figures(out, res):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    from matplotlib.ticker import NullFormatter
    for name in ("conv_N_comp", "conv_N_inc"):
        s = res.get(name)
        if not s:
            continue
        pairs = s.get("pair_N") or []
        panels = [("N", "W2", f"W2 to N = {s['N_ref']}", s["model"])]
        if pairs:
            panels.append(("pair_N", "pairs", "W2(N, 4N)", f"{s['model']}: doubling pairs"))
        fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4), squeeze=False)
        for ax, (xk, yk, ylab, title) in zip(axes[0], panels):
            for k, day in enumerate(s["days"]):
                Ns = [N for N in s[xk] if s[yk][str(N)][k] is not None]
                if Ns:
                    ax.loglog(Ns, [s[yk][str(N)][k] for N in Ns], "o-", label=f"day {day}")
            if yk == "pairs" and s[yk][str(pairs[0])][0] is not None:
                Nn = np.array(pairs, float)
                ax.loglog(Nn, 0.6 * s[yk][str(pairs[0])][0] * (Nn / Nn[0]) ** -0.5, "k--", lw=0.8,
                          label="first order (N^-1/2)")
            ax.set_xticks(s[xk]); ax.set_xticklabels([str(N) for N in s[xk]])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel("N" if xk == "N" else "N (pair N, 4N)"); ax.set_ylabel(ylab); ax.set_title(title)
            ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(out, f"{name}.png"), dpi=150); plt.close(fig)
    s = res.get("conv_dt")
    if s:
        fig, ax = plt.subplots(figsize=(5, 4))
        for k, day in enumerate(s["days"]):
            ds = [d for d in s["dt"] if s["err"][str(d)][k] is not None]
            if ds:
                ax.loglog(ds, [s["err"][str(d)][k] for d in ds], "o-", label=f"day {day}")
        if s["dt"]:
            d = np.array(s["dt"], float)
            ax.loglog(d, (d / d[0]) ** 2 * 1e-3, "k--", lw=0.8, label="slope 2")
        ax.set_xlabel("dt (s)"); ax.set_ylabel(f"particle error to dt = {s['dt_ref']:.0f} s"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(out, "conv_dt.png"), dpi=150); plt.close(fig)
    er = res.get("energy_rmsv", {})
    if er:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, kind, key, ylab in ((axes[0], "comp", "rel_energy_change", "compressible: |E/E(0) - 1| (total energy)"),
                                    (axes[1], "inc", "eps_time_mean",
                                     "incompressible: |E - Ebar| / Ebar (Egan et al. eq. 59)")):
            for name, d in er.items():
                if d["kind"] == kind:                         # from the first step on (the error is 0 at t = 0)
                    ax.plot(d["t_days"][1:], np.maximum(np.array(d[key][1:]), 1e-17), label=f"{name} (N={d['N']})",
                            lw=1)
            ax.set_yscale("log"); ax.set_xlabel("days"); ax.set_ylabel(ylab); ax.legend(fontsize=6)
        fig.tight_layout(); fig.savefig(os.path.join(out, "energy_rel.png"), dpi=150); plt.close(fig)
        for key, fname, ylab, logy in (("energy_error_over_peak_KE", "energy.png",
                                        "|E(t) - E(0)| / max kinetic energy", True),
                                       ("rmsv", "rmsv.png", "RMS v (m/s)", False)):
            fig, ax = plt.subplots(figsize=(6, 4))
            for name, d in er.items():
                s0 = 1 if logy else 0                         # log plots start at the first step (0 at t = 0)
                y = np.maximum(np.array(d[key][s0:]), 1e-17) if logy else d[key]
                ax.plot(d["t_days"][s0:], y, label=f"{name} ({d['kind']}, N={d['N']})", lw=1)
            if logy:
                ax.set_yscale("log")
            ax.set_xlabel("days"); ax.set_ylabel(ylab); ax.legend(fontsize=6)
            fig.tight_layout(); fig.savefig(os.path.join(out, fname), dpi=150); plt.close(fig)
        mains = [n for n in er if is_main(n)]
        if mains:                                             # RMS v by half of the depth, main runs
            fig, axes = plt.subplots(1, len(mains), figsize=(6 * len(mains), 4), squeeze=False, sharey=True)
            for ax, name in zip(axes[0], mains):
                d = er[name]
                ax.plot(d["t_days"], d["rmsv"], color="k", lw=1.2, label="whole depth")
                ax.plot(d["t_days"], d["rmsv_lower"], color="tab:blue", lw=1, label="lower half")
                ax.plot(d["t_days"], d["rmsv_upper"], color="tab:orange", lw=1, label="upper half")
                for key, c in (("peaks_lower", "tab:blue"), ("peaks_upper", "tab:orange")):
                    for day, _ in d[key]:
                        ax.axvline(day, color=c, lw=0.6, ls=":")
                ax.set_title(f"{name} ({'compressible' if d['kind'] == 'comp' else 'incompressible'}, N={d['N']})")
                ax.set_xlabel("days"); ax.legend(fontsize=7)
            axes[0, 0].set_ylabel("RMS v (m/s), parcels by centroid height")
            fig.tight_layout(); fig.savefig(os.path.join(out, "rmsv_halves.png"), dpi=150); plt.close(fig)


def is_main(name):
    return name.startswith("main_N") or name.startswith("inc_main_N")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default=None)
    ap.add_argument("--days", type=float, nargs="+", default=[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
    ap.add_argument("--summary", metavar="ERRORS_JSON", default=None,
                    help="only reprint the summary of an existing errors.json, after recomputing what needs no run "
                         "(solver windows and counts, dt orders); the file is updated in place")
    a = ap.parse_args()
    if a.summary:
        res = recompute(json.load(open(a.summary)))
        json.dump(res, open(a.summary, "w"), indent=1)
        print_summary(res, os.path.dirname(a.summary) or ".")
        return
    out = a.out or os.path.join(a.runs, "error_analysis")
    os.makedirs(out, exist_ok=True)
    R = a.runs
    res = {}

    print("resolution sweep, compressible")
    res["conv_N_comp"] = resolution_sweep(find(f"{R}/conv_N/N*", "comp", r"N(\d+)"), a.days, "compressible")
    print("resolution sweep, incompressible")
    res["conv_N_inc"] = resolution_sweep(find(f"{R}/inc_N/N*", "inc", r"N(\d+)"), a.days, "incompressible")
    print("timestep sweep, compressible")
    res["conv_dt"] = timestep_sweep(find(f"{R}/conv_dt/dt*", "comp", r"dt(\d+)"), a.days)

    single = {}
    for pat, kind in ((f"{R}/main_N*", "comp"), (f"{R}/pi0_*", "comp"), (f"{R}/inc_main_N*", "inc")):
        for k, r in find(pat, kind, r"^$").items():
            single[os.path.basename(k.rstrip("/"))] = r
    for sweep, kind in (("conv_N", "comp"), ("inc_N", "inc"), ("conv_dt", "comp")):
        for k, r in find(f"{R}/{sweep}/*", kind, r"^$").items():
            single[f"{sweep}/{os.path.basename(k.rstrip('/'))}"] = r
    res["energy_rmsv"] = energy_rmsv(single)
    res["solver"] = solver_stats(single)
    res["pi0_shift"] = pi0_shift(single, a.days)
    recompute(res)

    json.dump(res, open(os.path.join(out, "errors.json"), "w"), indent=1)
    write_csv(os.path.join(out, "errors_N_comp.csv"), res["conv_N_comp"], "W2", "N")
    write_csv(os.path.join(out, "errors_N_inc.csv"), res["conv_N_inc"], "W2", "N")
    write_csv(os.path.join(out, "errors_pairs_comp.csv"), res["conv_N_comp"], "pairs", "pair_N")
    write_csv(os.path.join(out, "errors_pairs_inc.csv"), res["conv_N_inc"], "pairs", "pair_N")
    write_csv(os.path.join(out, "errors_dt.csv"), res["conv_dt"], "err", "dt")
    figures(out, res)
    print_summary(res, out)


def print_summary(res, out):
    print("\nsummary")
    for name in ("conv_N_comp", "conv_N_inc"):
        s = res[name]
        if s and s["pair_N"]:
            print(f"  {s['model']}: W2 rate vs h = N^-1/2 from the doubling pairs (N, 4N), "
                  f"N = {', '.join(map(str, s['pair_N']))}, by day: " +
                  ", ".join(f"{d}: {r:.2f}" for d, r in s["rate_pairs"].items() if r is not None))
    for name in ("conv_N_comp", "conv_N_inc"):
        s = res[name]
        if s:
            print(f"  {s['model']}: W2 rate vs h = N^-1/2 against N_ref = {s['N_ref']} (uneven: nested grids sit "
                  f"lower) by day: " +
                  ", ".join(f"{d}: {r:.2f}" for d, r in s["rate_vs_h"].items() if r is not None))
    s = res.get("conv_dt")
    if s:
        print(f"  dt sweep: particle-error rate vs dt by day (plain slope of the error to the dt = {s['dt_ref']:.0f} s "
              "run): " + ", ".join(f"{d}: {r:.2f}" for d, r in s["rate_vs_dt"].items() if r is not None))
        if s.get("order_ref"):
            print(f"  dt sweep: order with the dt = {s['dt_ref']:.0f} s run's own error included, better fit of "
                  "C (dt^p - dt_ref^p) (along) and C sqrt(dt^2p + dt_ref^2p) (independent), rms log misfit, by day: " +
                  ", ".join(f"{d}: {o[o['best']]['p']:.2f} ({o['best']}, {o[o['best']]['rms_log_misfit']:.0e})"
                            for d, o in s["order_ref"].items() if o))
        if s.get("rate_successive") and any(r is not None for r in s["rate_successive"].values()):
            print("  dt sweep: order from the successive differences |z(dt) - z(dt/2)| (no reference) by day: " +
                  ", ".join(f"{d}: {r:.2f}" for d, r in s["rate_successive"].items() if r is not None))
    print("  energy error as a fraction of the peak kinetic energy, max_t |E(t) - E(0)| / max_t K(t):")
    for name, d in res["energy_rmsv"].items():
        own = (f"relative to the total energy {d['max_rel_energy_change']:.2e}" if d["kind"] == "comp" else
               f"Egan et al. eps {d['max_eps_time_mean']:.2e}")
        print(f"    {name}: {d['max_energy_error_over_peak_KE']:.2e} ({own}), final RMS v = {d['rmsv'][-1]:.2f} m/s")
    print("  RMS v peaks, day (m/s), over the whole depth and over the parcels in the lower and upper half:")
    for name, d in res["energy_rmsv"].items():
        if not is_main(name):
            continue
        for key, lab in (("peaks_rmsv", "whole"), ("peaks_lower", "lower"), ("peaks_upper", "upper")):
            p = d[key]
            per = f"; mean period {np.diff([x for x, _ in p]).mean():.2f} days" if len(p) > 1 else ""
            print(f"    {name} {lab:5s}: " + (", ".join(f"{x:.2f} ({y:.1f})" for x, y in p) or "no peak yet") + per)
    print("  conservation: max |total mass - 1| (inc: relative change of the total cell area), minimum theta (K):")
    for name, d in res["energy_rmsv"].items():
        th = f", min theta {d['min_theta_K_overall']:.1f} K" if "min_theta_K_overall" in d else ""
        print(f"    {name}: {d['max_abs_total_mass_change']:.1e}{th}")
    sv = res["solver"]
    if sv:
        cpus = sorted({f"{d['cpu']}, {d['nproc']} threads" for d in sv.values() if d.get("cpu")})
        print("  solver and timings (" + "; ".join(cpus) + "; Newton iterations per step by window of days; steps "
              "that needed continuation, and steps where the margin check redid a converged solve with a wider band "
              "of periodic copies):")
        for name, d in sv.items():
            if d["kind"] == "inc":
                print(f"    {name}: {d['steps_total']} steps (breeding included), {d['wall_total_s'] / 3600:.2f} h, "
                      f"{d['mean_s_per_step']:.2f} s per step")
                continue
            br = f" + {d['steps_breeding']} breeding" if d["steps_breeding"] else ""
            bins = ", ".join(f"{b['window']}: {b['mean_newton']:.1f}" for b in d["bins"])
            wid = (f" (day {', '.join(f'{x:.2f}' for x in d['t_margin_widening'])})"
                   if d.get("steps_margin_widening") else "")
            print(f"    {name}: {d['steps_main']}{br} steps, {d['wall_total_s'] / 3600:.2f} h, "
                  f"{d['mean_s_per_step']:.2f} s per step; continuation {d.get('steps_continuation', '?')} steps, "
                  f"margin widening {d.get('steps_margin_widening', '?')}{wid}; Newton {bins}; "
                  f"max {d['max_newton']} (day {d['t_max_newton']:.2f})")
    p = res["pi0_shift"]
    if p:
        print(f"  Pi0 pair, z1(pi0_tuned) - z1(pi0_sigma), Pi0 = {p['Pi0_tuned']:.6f} vs {p['Pi0_sigma']:.6f}, "
              f"breeding {p['breeding_hours_tuned']:.1f} h vs {p['breeding_hours_sigma']:.1f} h:")
        print(f"    drift speed: predicted -(s cp/f) dPi0 = {p['predicted_speed_m_s']:.5f} m/s, measured "
              f"{p['measured_speed_m_s']:.5f} m/s; shift at the clock reset: predicted "
              f"{p['predicted_offset_at_t0_m'] / 1e3:.2f} km, measured {p['measured_offset_at_t0_m'] / 1e3:.2f} km")
        for day, q in p["at_days"].items():
            print(f"    day {float(day):5.2f}: shift {q['shift_m'] / 1e3:8.3f} km (predicted {q['predicted_m'] / 1e3:8.3f}"
                  f"), every parcel within {q['max_parcel_dev_m']:.2e} m of it, max |dz2|/z2 {q['max_rel_dz2']:.1e}")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
