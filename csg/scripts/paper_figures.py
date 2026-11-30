"""Figures 6-9 of the revised paper, drawn from the error analysis output (scripts/error_analysis.py).

    python scripts/paper_figures.py runs/error_analysis/errors.json --out runs/paper_figures

Reads only errors.json, so the figures can be redrawn after every rerun of the error analysis (or of its --summary).
Panels whose data are not in the file (the timestep sweep) are skipped with a message. Each figure is written as a
vector PDF for the paper and as a PNG at --dpi (300 by default).

Figures:
  fig_rmsv          RMS v of the two main runs (N = 10368, bred to max|v| = 3 m/s, clock reset as in YC), and RMS v
                    over the parcels in the lower and upper half of the depth for each model
  fig_energy        |E(t) - E(0)| / max_t K(t) for every run of the resolution sweeps and the main runs, and, once the
                    timestep sweep is in, its maximum against dt
  fig_convergence_N W2 between the doubling pairs (N, 4N) against N for each model, and the fitted rate p in
                    delta = N^(-1/2) against time
  fig_convergence_dt trajectory error (paper eq. 4.24) against the time step h (reference h = smallest), and the
                    fitted order p, once the timestep sweep is in

Axis labels follow the paper: h is the time step, delta = N^(-1/2) the particle spacing, e_E the energy error.

Colours: viridis only (Théo's choice for the whole paper). Compressible = dark purple, solid; incompressible = teal,
dashed, so the two models differ in line style as well as colour. Series ordered in time or N use a viridis ramp.
"""
import argparse, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter

COMP, INC = "#440154", "#21918c"          # viridis(0.0), viridis(0.5)
LOWER, UPPER = "#31688e", "#6ece58"       # viridis(0.35), viridis(0.8)
VIR = plt.get_cmap("viridis")

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.linewidth": 1.3,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})


def ramp(n, lo=0.0, hi=0.85):
    return [VIR(lo + (hi - lo) * k / max(n - 1, 1)) for k in range(n)]


PNG_DPI = 300                             # set by --dpi


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".pdf"))
    fig.savefig(os.path.join(out, name + ".png"), dpi=PNG_DPI)
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".pdf"), "and .png")


def main_runs(er):
    comp = next((k for k in er if k.startswith("main_N")), None)
    inc = next((k for k in er if k.startswith("inc_main_N")), None)
    return comp, inc


def mark_peaks(ax, peaks, color):
    for day, val in peaks:
        ax.plot(day, val, "o", ms=3.5, color=color, zorder=5)


def fig_rmsv(er, out):
    comp, inc = main_runs(er)
    if not comp or not inc:
        print("fig_rmsv skipped: main runs missing"); return
    c, i = er[comp], er[inc]
    fig, axs = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True, constrained_layout=True)
    ax = axs[0]
    ax.plot(c["t_days"], c["rmsv"], color=COMP, label=f"compressible")
    ax.plot(i["t_days"], i["rmsv"], color=INC, ls="--", label=f"incompressible")
    mark_peaks(ax, c["peaks_rmsv"], COMP)
    mark_peaks(ax, i["peaks_rmsv"], INC)
    ax.set_title(f"(a) whole depth, N = {c['N']}")
    ax.legend(frameon=False, loc="lower right")
    for ax, d, name in ((axs[1], c, "compressible"), (axs[2], i, "incompressible")):
        ax.plot(d["t_days"], d["rmsv"], color="0.55", lw=1.0, label="whole depth")
        ax.plot(d["t_days"], d["rmsv_lower"], color=LOWER, label="lower half")
        ax.plot(d["t_days"], d["rmsv_upper"], color=UPPER, ls="-.", label="upper half")
        mark_peaks(ax, d["peaks_lower"], LOWER)
        mark_peaks(ax, d["peaks_upper"], UPPER)
        ax.set_title(f"({'b' if name == 'compressible' else 'c'}) {name}, lower and upper half")
        ax.legend(frameon=False, loc="lower right")
    for ax in axs:
        ax.set_xlabel("time (days)")
        ax.set_xlim(0, max(c["t_days"][-1], i["t_days"][-1]))
    axs[0].set_ylabel(r"RMS $v$ (m s$^{-1}$)")
    axs[0].set_ylim(0, None)
    save(fig, out, "fig_rmsv")


def fig_energy(er, out):
    sweeps = {"comp": sorted([k for k in er if k.startswith("conv_N/")], key=lambda k: er[k]["N"]),
              "inc": sorted([k for k in er if k.startswith("inc_N/")], key=lambda k: er[k]["N"])}
    dts = sorted([k for k in er if k.startswith("conv_dt/")], key=lambda k: er[k]["dt"])
    comp, inc = main_runs(er)
    ncol = 3 if len(dts) >= 2 else 2
    fig, axs = plt.subplots(1, ncol, figsize=(3.4 * ncol, 2.8), constrained_layout=True,
                            sharey=False)
    for ax, kind, main, title, color in ((axs[0], "comp", comp, "(a) compressible", COMP),
                                         (axs[1], "inc", inc, "(b) incompressible", INC)):
        cols = ramp(len(sweeps[kind]), 0.15, 0.85)
        for k, col in zip(sweeps[kind], cols):
            d = er[k]
            ax.semilogy(d["t_days"], np.maximum(d["energy_error_over_peak_KE"], 1e-12), color=col, lw=0.9,
                        label=f"N = {d['N']}")
        if main:
            d = er[main]
            ax.semilogy(d["t_days"], np.maximum(d["energy_error_over_peak_KE"], 1e-12), color=color, lw=1.4,
                        ls="-" if kind == "comp" else "--",
                        label=f"main run ({'compressible' if kind == 'comp' else 'incompressible'}, 25 days)")
        ax.set_title(title)
        ax.set_xlabel("time (days)")
        ax.set_ylim(1e-8, 2e-3)
    # one legend under the panels: the sweep colours are the same in (a) and (b)
    h0, l0 = axs[0].get_legend_handles_labels()
    h1, l1 = axs[1].get_legend_handles_labels()
    fig.legend(h0 + h1[-1:], l0 + l1[-1:], loc="outside lower center", ncol=4, frameon=False, fontsize=7.5)
    axs[0].set_ylabel(r"energy error $e_E(t)$")
    if ncol == 3:
        ax = axs[2]
        dt = np.array([er[k]["dt"] for k in dts], float)
        e = np.array([er[k]["max_energy_error_over_peak_KE"] for k in dts])
        ax.loglog(dt, e, "o-", color=COMP, label="compressible, N = %d" % er[dts[0]]["N"])
        p = np.polyfit(np.log(dt), np.log(e), 1)[0]
        ref = e[-1] * (dt / dt[-1]) ** 2
        ax.loglog(dt, ref, "k--", lw=0.8, label=r"slope 2")
        ax.set_title(f"(c) maximum over 12.5 days, fitted slope {p:.2f}")
        ax.set_xlabel(r"time step $h$ (s)")
        ax.xaxis.set_major_locator(FixedLocator(dt)); ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FixedFormatter([f"{int(x)}" for x in dt]))
        ax.legend(frameon=False)
    else:
        print("fig_energy: timestep sweep not in errors.json yet, panel (c) skipped")
    save(fig, out, "fig_energy")


def fig_convergence_N(res, out):
    sc, si = res.get("conv_N_comp"), res.get("conv_N_inc")
    if not sc or not si:
        print("fig_convergence_N skipped"); return
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), constrained_layout=True)
    for ax, s, title in ((axs[0], sc, "(a) compressible"), (axs[1], si, "(b) incompressible")):
        days = s["days"]
        Ns = np.array(s["pair_N"], float)
        cols = ramp(len(days))
        for k, (day, col) in enumerate(zip(days, cols)):
            e = np.array([s["pairs"][str(n)][k] for n in s["pair_N"]], float)
            ax.loglog(Ns, e, "o-", color=col, ms=3, lw=1.0, label=f"day {day:g}")
        e0 = np.array([s["pairs"][str(n)][0] for n in s["pair_N"]], float)
        ax.loglog(Ns, 0.45 * e0[0] * (Ns / Ns[0]) ** -0.5, "k--", lw=0.8, label=r"slope $N^{-1/2}$")
        ax.xaxis.set_major_locator(FixedLocator(Ns)); ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FixedFormatter([f"{int(n)}" for n in Ns]))
        ax.set_xlabel(r"$N$ (pair $N$, $4N$)")
        ax.set_title(title)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=len(l), frameon=False, fontsize=7.5)
    axs[0].set_ylabel(r"$W_2(\mu_N(t),\,\mu_{4N}(t))$")
    ax = axs[2]
    for s, col, ls, lab in ((sc, COMP, "-", "compressible"), (si, INC, "--", "incompressible")):
        d = [float(k) for k in s["rate_pairs"]]
        r = [s["rate_pairs"][k] for k in s["rate_pairs"]]
        ax.plot(d, r, "o", ls=ls, color=col, ms=4, label=lab)
    ax.axhline(1.0, color="0.5", lw=0.8, ls=":")
    ax.set_ylim(0, 1.5)
    ax.set_xlabel("time (days)")
    ax.set_ylabel(r"rate $p$ in $\delta=N^{-1/2}$")
    ax.set_title("(c) fitted rate of the doubling pairs")
    ax.legend(frameon=False, loc="lower left")
    save(fig, out, "fig_convergence_N")


def fig_convergence_dt(res, out):
    """Particle error (mass-weighted periodic distance of the seeds) of each dt against the dt_ref run, and the order
    fitted WITH the reference's own error (conv_dt.order_ref): 'along' = e = C (dt^p - dt_ref^p), errors aligned with
    the reference's (before the front); 'independent' = e^2 = C^2 (dt^2p + dt_ref^2p) (after it). The plain slope
    (rate_vs_dt) is biased by the reference's error, and W2 is not used for the order in dt: the sigma-masses follow
    theta, so W2^2 = err^2 + c err at fixed N (final error analysis, 29 Nov)."""
    s = res.get("conv_dt")
    if not s:
        print("fig_convergence_dt skipped: timestep sweep not in errors.json yet"); return
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.9), constrained_layout=True)
    ax = axs[0]
    dts = np.array(s["dt"], float)
    days = [d for d in s["days"] if d > 0]
    cols = ramp(len(days))
    for day, col in zip(days, cols):
        k = s["days"].index(day)
        e = np.array([s["err"][str(int(d))][k] for d in s["dt"]], dtype=float)
        if np.all(np.isfinite(e)) and np.all(e > 0):
            ax.loglog(dts, e, "o-", color=col, ms=3, lw=1.0, label=f"day {day:g}")
    k2 = s["days"].index(days[0])
    e2 = s["err"][str(int(dts[-1]))][k2]
    ax.loglog(dts, 0.5 * e2 * (dts / dts[-1]) ** 2, "k--", lw=0.8, label=r"slope 2")
    ax.set_xlabel(r"time step $h$ (s)")
    ax.set_ylabel(f"trajectory error against $h_{{\\mathrm{{ref}}}}$ = {s['dt_ref']:g} s")
    ax.xaxis.set_major_locator(FixedLocator(dts)); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FixedFormatter([f"{int(x)}" for x in dts]))
    ax.legend(frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("(a) error against the time step")
    ax = axs[1]
    ordref = s.get("order_ref") or {}
    pts = {"along": ([], []), "independent": ([], [])}
    for key, v in ordref.items():
        if v:
            best = v["best"]
            pts[best][0].append(float(key)); pts[best][1].append(v[best]["p"])
    ax.plot(*pts["along"], "o", color=COMP, ms=5, label="errors aligned with the reference's")
    ax.plot(*pts["independent"], "o", mfc="white", mec=COMP, ms=5, label="independent errors")
    for y in (1.0, 2.0):
        ax.axhline(y, color="0.5", lw=0.8, ls=":")
    ax.set_ylim(0, 2.6)
    ax.set_xlim(0, max(days) + 1)
    ax.set_xlabel("time (days)"); ax.set_ylabel(r"order $p$ in $h$")
    ax.set_title("(b) fitted order")
    ax.legend(frameon=False, fontsize=6.5, loc="lower left")
    save(fig, out, "fig_convergence_dt")


def main():
    global PNG_DPI
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("errors", help="errors.json from scripts/error_analysis.py")
    ap.add_argument("--out", default="runs/paper_figures")
    ap.add_argument("--dpi", type=int, default=300, help="PNG resolution (the PDFs are vector)")
    a = ap.parse_args()
    PNG_DPI = a.dpi
    os.makedirs(a.out, exist_ok=True)
    res = json.load(open(a.errors))
    er = res["energy_rmsv"]
    fig_rmsv(er, a.out)
    fig_energy(er, a.out)
    fig_convergence_N(res, a.out)
    fig_convergence_dt(res, a.out)


if __name__ == "__main__":
    main()
