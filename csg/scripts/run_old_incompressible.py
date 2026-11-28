"""Incompressible comparison run with Théo's own code (thelavier/2DIncompressibleSG), on the Yamazaki-Cotter IC.

    python scripts/run_old_incompressible.py --repo ~/Codes/2DIncompressibleSG --Nx 144 --Nz 72 --days 27 --out runs/inc_main_N10368

Only the initial condition comes from csg (src/csg/incompressible.py: the YC perturbation on a linear background,
fixed YC box, equal-area cells, the same particle count as the compressible runs). Everything else is the repo's
own solver, unchanged: solvers/mainAB2.py (or mainRK4.py with --integrator RK4), its rescaled weight guess, its
three-period pysdot replication, its OT tolerance (--per_tol, percent of the mean cell area).

Breeding: the repo's solver has no breeding phase, and breeding is just the same dynamics followed by a clock reset.
So the run is integrated for breeding + main time in one go (--days total; breeding takes about 2 days), and the
clock is reset afterwards: <out>/main.npz has t = 0 at the first saved step where max|v| >= --max_v (3 m/s, as in
YC and in the compressible runs) and keeps only the steps from there on. summary.json records the breeding time.

The repo writes ./data/AB2_SG_data.msgpack (or RK4_...) relative to the working directory, so the run works inside
<out>. The repo has no checkpoints: an interrupted run starts again from the beginning.
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from csg.params import Physical
from csg.incompressible import make_particles_bq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.expanduser("~/Codes/2DIncompressibleSG"))
    ap.add_argument("--Nx", type=int, default=72)
    ap.add_argument("--Nz", type=int, default=36)
    ap.add_argument("--days", type=float, default=13.5, help="total simulated days, breeding included")
    ap.add_argument("--dt", type=float, default=1800.0)
    ap.add_argument("--integrator", choices=["AB2", "RK4"], default="AB2")
    ap.add_argument("--per_tol", type=float, default=1e-3, help="repo's OT tolerance, percent of the mean cell area")
    ap.add_argument("--max_v", type=float, default=3.0, help="clock reset at the first step with max|v| >= max_v")
    ap.add_argument("--linear_solver", default="Scipy", help="'Scipy' (no PETSc needed) or 'Petsc'")
    ap.add_argument("--out", default="runs/inc_main")
    a = ap.parse_args()

    repo = os.path.abspath(os.path.expanduser(a.repo))
    out = os.path.abspath(a.out)
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    sys.path.insert(0, repo)
    import auxfunctions as aux
    if a.integrator == "AB2":
        from solvers import mainAB2 as solver
    else:
        from solvers import mainRK4 as solver

    ph = Physical()
    B = make_particles_bq(ph, a.Nx, a.Nz)
    ls = B.ls
    Z0 = B.Z * ls                                         # metres: (x1 + v/f, g (theta - theta0) / (theta0 f^2))
    box = [b * ls for b in B.der.box]                     # (-L, -H/2, L, H/2), x2 centred as in the repo
    timescale = ph.g * ph.s / ph.f / ph.theta0            # the repo's dZ/dt = timescale * J (C - (Z1, 0))
    tf = a.days * 86400.0
    Ndt = int(np.ceil(tf / a.dt))
    print(f"N = {len(Z0)}, dt = {a.dt:.0f} s, {Ndt} steps, {a.integrator}, repo = {repo}, out = {out}", flush=True)

    cwd = os.getcwd()
    os.chdir(out)
    t0 = time.perf_counter()
    try:
        solver.SG_solver(box, Z0, a.per_tol, tf, Ndt, True, False, timescale, solver=a.linear_solver, debug=False)
    finally:
        os.chdir(cwd)
    wall = time.perf_counter() - t0

    Z, C, W, M, TC = aux.load_data(os.path.join(out, "data", f"{a.integrator}_SG_data.msgpack"))
    # load_data drops the header row; Z[k] is step k (k = 0 .. Ndt-1)
    t = np.arange(len(Z)) * a.dt
    Lx = box[2] - box[0]
    v = ph.f * ((Z[:, :, 0] - C[:, :, 0] + Lx / 2) % Lx - Lx / 2)
    vmax = np.abs(v).max(axis=1)
    k0 = int(np.argmax(vmax >= a.max_v)) if np.any(vmax >= a.max_v) else 0
    np.savez_compressed(os.path.join(out, "main.npz"), t=t[k0:] - t[k0], Z=Z[k0:] / ls, C=C[k0:] / ls, w=W[k0:],
                        m=M[k0:], TC=TC[k0:], ls=ls)
    summary = dict(N=len(Z0), integrator=a.integrator, dt_s=a.dt, total_days=a.days, per_tol=a.per_tol,
                   breeding_hours=float(t[k0] / 3600), main_days=float((t[-1] - t[k0]) / 86400), wall_s=wall,
                   wall_per_step_s=wall / max(1, Ndt), repo=repo, note="Z, C stored divided by ls, as in csg runs")
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
