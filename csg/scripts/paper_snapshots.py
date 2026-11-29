"""Paper figure: snapshots of one run, a row per day after the clock reset and a column per quantity:
  (a) the seeds in geostrophic space, (z1, theta), all in one blue;
  (b) the cells coloured by the out-of-slice ("meridional") velocity v;
  (c) the cells coloured by the potential-temperature perturbation theta';
  (d) compressible runs only: the source density sigma = rho theta as its departure from the mean at each height
      (in % of that mean; --sigma draws sigma itself).

    python scripts/paper_snapshots.py runs/main_N10368 --match runs/inc_main_N10368 --out Figures/snapshots_comp.pdf
    python scripts/paper_snapshots.py runs/inc_main_N10368 --match runs/main_N10368 --out Figures/snapshots_inc.pdf

Colour: viridis, one scale per column for all the days, with a horizontal colour bar under the column. Each limit is
the 99.9th percentile of |field| over the days shown (symmetric about 0; plain sigma: its 0.1 and 99.9th
percentiles). With --match OTHER the limits of v and theta' are the larger of the two runs' and the seeds' theta axis
covers both runs, so the two figures compare directly: give each figure the other run. --clim_v, --clim_theta and
--clim_sigma fix a limit by hand; the limits used are printed, so they can be reused.
--norm asinh compresses the large values (linear near 0, logarithmic far from it), so the early days, whose
perturbations are tens of times weaker, still show structure under the shared scale.
Cells, seeds and sigma are rasterised at --dpi (300); text and axes stay vector. Each pixel of a cell panel takes the
value of the cell that contains its centre, so neighbouring cells meet without seams and no boundaries are drawn
(drawn as antialiased polygons, every shared edge is slightly transparent, and at large N that lattice of faint lines
shows as a moire pattern). 7 x 8.5 in by default (--size).
A PNG of the whole figure at the same --dpi is written next to the PDF (--dpi 600 raises both), and the minimum and
maximum of every panel (v and theta' over the cells, sigma over the pixels), day by day, are printed and saved in
<out>_extremes.txt.
The cells, the fields and sigma are computed exactly as in animate.py (imported from it): see its docstring.
"""
import argparse, os, sys, tempfile, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import animate as A                                                  # RunData, Cells, SourceDensity

DAY = 86400.0


def frames_at(R, days):
    ks = []
    for d in days:
        k = int(np.argmin(np.abs(R.t - d * DAY)))
        if abs(R.t[k] - d * DAY) > 3600:
            raise SystemExit(f"{R.path}: no saved state within 1 h of day {d:g} "
                             f"(saved from day {R.t[0] / DAY:.2f} to {R.t[-1] / DAY:.2f})")
        ks.append(k)
    return ks


def sym_limit(arrays, q=99.9):
    return max(float(np.percentile(np.abs(np.asarray(a)), q)) for a in arrays)


def cell_image(polys, own, L, Hk, nx, ny):
    """The cell that contains each pixel centre of an nx x ny grid over [-L, L] x [0, Hk] km (row 0 at the bottom)."""
    from matplotlib.path import Path
    idx = np.full((ny, nx), -1, dtype=np.int64)
    dx, dy = 2 * L / nx, Hk / ny
    for P, o in zip(polys, own):
        i0 = max(int(np.ceil((P[:, 0].min() + L) / dx - 0.5)), 0)
        i1 = min(int(np.floor((P[:, 0].max() + L) / dx - 0.5)), nx - 1)
        j0 = max(int(np.ceil(P[:, 1].min() / dy - 0.5)), 0)
        j1 = min(int(np.floor(P[:, 1].max() / dy - 0.5)), ny - 1)
        if i1 < i0 or j1 < j0:
            continue
        jj, ii = np.mgrid[j0:j1 + 1, i0:i1 + 1]
        jj, ii = jj.ravel(), ii.ravel()
        inside = Path(P).contains_points(np.column_stack([-L + (ii + 0.5) * dx, (jj + 0.5) * dy]))
        idx[jj[inside], ii[inside]] = o
    miss = idx < 0                       # a centre exactly on an edge, or in a rounding gap: nearest painted pixel
    if miss.any():
        from scipy import ndimage
        _, (rj, ri) = ndimage.distance_transform_edt(miss, return_indices=True)
        idx = idx[rj, ri]
    return idx


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", help="run directory (csg compressible, or run_old_incompressible.py)")
    ap.add_argument("--match", default=None, metavar="OTHER",
                    help="the other model's run: v, theta' and the seeds' theta axis share its range")
    ap.add_argument("--days", type=float, nargs="+", default=[2.0, 4.0, 7.0, 11.0],
                    help="days after the clock reset, one row each (default 2 4 7 11)")
    ap.add_argument("--sigma", action="store_true", help="draw sigma itself instead of its anomaly")
    ap.add_argument("--norm", choices=["linear", "asinh"], default="linear")
    ap.add_argument("--clim_v", type=float, default=None, help="v colour range [-c, c], m/s")
    ap.add_argument("--clim_theta", type=float, default=None, help="theta' colour range [-c, c], K")
    ap.add_argument("--clim_sigma", type=float, nargs="+", default=None,
                    help="sigma anomaly range [-c, c] in %%, or two values lo hi (with --sigma, kg K m^-3)")
    ap.add_argument("--size", type=float, nargs=2, default=[7.0, 8.5], help="inches (default 7 8.5)")
    ap.add_argument("--dpi", type=int, default=300, help="cells, seeds and sigma in the PDF, and the PNG (default 300)")
    ap.add_argument("--point_size", type=float, default=None, help="seed marker area, pt^2 (default by N)")
    ap.add_argument("--seed_colour", default="tab:blue")
    ap.add_argument("--out", default=None, help="PDF (default <run>/paper_snapshots.pdf)")
    a = ap.parse_args()

    import matplotlib, matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5})
    t0 = time.perf_counter()
    R = A.RunData(a.run)
    comp = R.kind == "comp"
    ks = frames_at(R, a.days)
    O = A.RunData(a.match) if a.match else None
    ko = frames_at(O, a.days) if O else None
    tmp = tempfile.mkdtemp(prefix="sg_snap_")
    cells = A.Cells(R, tmp)

    # ------------------------------------------------------------------ data and limits
    V, TH, SEED = R.field("v"), R.field("theta"), R.seed_theta()
    cv = a.clim_v or sym_limit([V[ks]] + ([O.field("v")[ko]] if O else []))
    ct = a.clim_theta or sym_limit([TH[ks]] + ([O.field("theta")[ko]] if O else []))
    th_all = np.concatenate([SEED[ks].ravel()] + ([O.seed_theta()[ko].ravel()] if O else []))
    pad = 0.03 * np.ptp(th_all)
    th_lim = (th_all.min() - pad, th_all.max() + pad)

    cols = ["seeds", "v", "theta"] + (["sigma"] if comp else [])
    nr, nc = len(ks), len(cols)
    fig = plt.figure(figsize=a.size)
    W, H = a.size
    # column (a) has its own theta axis; (b)-(d) share the height axis, labelled on (b) only. Sizes in inches:
    # margins left 0.55 and right 0.2 (day labels), 0.5 between (a) and (b) for (b)'s height axis, 0.06 between the
    # other columns; 0.28 above (titles), 1.05 below (x labels and colour bars)
    ml, mr, gab, gap = 0.55, 0.2, 0.5, 0.06
    p = (W - ml - mr - gab - (nc - 2) * gap) / nc                      # panel width
    top, bottom = 1 - 0.28 / H, 1.05 / H
    gl = fig.add_gridspec(nr, 1, left=ml / W, right=(ml + p) / W, top=top, bottom=bottom, hspace=0.09)
    gr = fig.add_gridspec(nr, nc - 1, left=(ml + p + gab) / W, right=1 - mr / W, top=top, bottom=bottom,
                          hspace=0.09, wspace=gap / p)
    ax = np.empty((nr, nc), dtype=object)
    for i in range(nr):
        ax[i, 0] = fig.add_subplot(gl[i, 0], sharex=ax[0, 0] if i else None, sharey=ax[0, 0] if i else None)
        for j in range(1, nc):
            ax[i, j] = fig.add_subplot(gr[i, j - 1], sharex=ax[0, 1] if (i or j > 1) else None,
                                       sharey=ax[0, 1] if (i or j > 1) else None)
    bb = ax[0, 1].get_position()
    px = (int(bb.width * W * a.dpi), int(bb.height * H * a.dpi))         # sigma pixels: the panel at --dpi
    dens = A.SourceDensity(R, cells, *px) if comp else None
    sfield = "sigma" if a.sigma else "sigma_anom"
    S = [dens(k, sfield).copy() for k in ks] if comp else None
    if comp:
        if a.clim_sigma:
            slo, shi = (-a.clim_sigma[0], a.clim_sigma[0]) if len(a.clim_sigma) == 1 else a.clim_sigma[:2]
        elif a.sigma:
            allS = np.concatenate([s.ravel() for s in S])
            slo, shi = np.percentile(allS, 0.1), np.percentile(allS, 99.9)
        else:
            c = sym_limit(S)
            if O is not None and O.kind == "comp":                      # two compressible runs: share sigma too
                Oc = A.Cells(O, tempfile.mkdtemp(prefix="sg_snap_"))
                Od = A.SourceDensity(O, Oc, *px)
                c = max(c, sym_limit([Od(k, sfield) for k in ko]))
            slo, shi = -c, c

    def norm(lo, hi):
        if a.norm == "asinh" and lo < 0 < hi:
            return colors.AsinhNorm(linear_width=0.05 * hi, vmin=lo, vmax=hi)
        return colors.Normalize(lo, hi)
    cmap = plt.get_cmap("viridis")
    norms = {"v": norm(-cv, cv), "theta": norm(-ct, ct)}
    if comp:
        norms["sigma"] = norm(slo, shi)

    # ------------------------------------------------------------------ panels
    L, Hk = R.ph.L / 1e3, R.ph.H / 1e3
    ps = a.point_size or min(4.0, 2600.0 / R.N)
    ext = []                                                            # minimum and maximum of every panel
    for i, k in enumerate(ks):
        x = R.wrap(R.Z[k, :, 0]) * R.lx / 1e3
        ax[i, 0].scatter(x, SEED[k], s=ps, color=a.seed_colour, linewidths=0, rasterized=True)
        idx = cell_image(*cells(k), L, Hk, *px)                         # same pixel grid as sigma
        for j, name, F in ((1, "v", V), (2, "theta", TH)):
            ax[i, j].imshow(F[k][idx], extent=[-L, L, 0, Hk], origin="lower", aspect="auto", cmap=cmap,
                            norm=norms[name], interpolation="nearest", rasterized=True)
        if comp:
            ax[i, 3].imshow(S[i], extent=[-L, L, 0, Hk], origin="lower", aspect="auto", cmap=cmap,
                            norm=norms["sigma"], interpolation="nearest", rasterized=True)
        row = (f"day {R.t[k] / DAY:g}: v {V[k].min():.3g} to {V[k].max():.3g} m/s, "
               f"theta' {TH[k].min():.3g} to {TH[k].max():.3g} K")
        if comp:
            row += (f", sigma {S[i].min():.4g} to {S[i].max():.4g} kg K m^-3" if a.sigma else
                    f", sigma anomaly {S[i].min():.3g} to {S[i].max():.3g} %")
        ext.append(row)
        fig.text(1 - 0.08 / W, 0.5 * (ax[i, 0].get_position().y0 + ax[i, 0].get_position().y1),
                 f"day {R.t[k] / DAY:g}", rotation=270, va="center", ha="center", fontsize=7.5)
        print(f"  day {R.t[k] / DAY:g} done ({time.perf_counter() - t0:.0f} s)", flush=True)

    ax[0, 0].set_xlim(-L, L); ax[0, 0].set_ylim(*th_lim)
    ax[0, 1].set_xlim(-L, L); ax[0, 1].set_ylim(0, Hk)
    for i in range(nr):
        for j in range(nc):
            ax[i, j].set_xticks([-500, 0, 500] if L >= 1000 else [-L / 2, 0, L / 2])
            if i < nr - 1:
                ax[i, j].tick_params(labelbottom=False)
            if j > 1:
                ax[i, j].tick_params(labelleft=False)
        ax[i, 0].set_ylabel(r"$\theta$ (K)", labelpad=1)
        ax[i, 1].set_ylabel("height (km)", labelpad=1)
    ax[-1, 0].set_xlabel(r"$z_1 = x + v/f$ (km)")
    for j in range(1, nc):
        ax[-1, j].set_xlabel("x (km)")
    titles = {"seeds": "(a) seeds", "v": r"(b) $v$", "theta": r"(c) $\theta'$",
              "sigma": r"(d) $\sigma = \rho\theta$" if a.sigma else r"(d) $\sigma$ anomaly"}
    for j, c in enumerate(cols):
        ax[0, j].set_title(titles[c], pad=3)
    labels = {"v": r"$v$ (m s$^{-1}$)", "theta": r"$\theta'$ (K)",
              "sigma": r"$\sigma$ (kg K m$^{-3}$)" if a.sigma else r"$\sigma$ minus its mean at that height (%)"}
    for j, c in enumerate(cols):
        if c == "seeds":
            continue
        p = ax[-1, j].get_position()
        cax = fig.add_axes([p.x0 + 0.06 * p.width, p.y0 - 0.58 / H, 0.88 * p.width, 0.09 / H])   # gaps: end labels
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norms[c], cmap=cmap), cax=cax, orientation="horizontal")
        if isinstance(norms[c], colors.AsinhNorm):                    # round ticks: 0 and two per side
            hi = norms[c].vmax
            nice = [m * 10.0 ** e for e in range(-3, 4) for m in (1, 2, 5)]
            cand = [x for x in nice if 2 * norms[c].linear_width <= x <= hi]
            pick = sorted({cand[-1], min(cand, key=lambda x: abs(np.log(x / (cand[-1] / 10))))}) if cand else []
            cb.set_ticks([-x for x in pick[::-1]] + [0.0] + pick)
            cb.ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
            cb.ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        cb.set_label(labels[c], labelpad=1)
        cb.outline.set_linewidth(0.5)
        cb.ax.tick_params(width=0.5, length=2)

    out = a.out or os.path.join(a.run, "paper_snapshots.pdf")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=a.dpi)
    png = os.path.splitext(out)[0] + ".png"
    fig.savefig(png, dpi=a.dpi)
    model = "compressible" if comp else "incompressible"
    lim = f"v +-{cv:.4g} m/s, theta' +-{ct:.4g} K" + (f", sigma {slo:.4g} to {shi:.4g}" if comp else "")
    print(f"{model}, N = {R.N}, days {' '.join(f'{R.t[k] / DAY:g}' for k in ks)}: {lim}"
          f"{' (shared with ' + a.match + ')' if a.match else ''}; seeds theta axis {th_lim[0]:.1f} to "
          f"{th_lim[1]:.1f} K")
    txt = os.path.splitext(out)[0] + "_extremes.txt"
    with open(txt, "w") as fh:
        fh.write(f"{model} run {a.run}, N = {R.N}: minimum and maximum of each panel\n" + "\n".join(ext) + "\n")
    print("minimum and maximum of each panel:\n" + "\n".join("  " + e for e in ext))
    print(f"wrote {out}, {png} and {txt} ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
