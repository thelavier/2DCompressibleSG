"""Incompressible (Boussinesq) SG comparison run: YC initial condition, same fixed box and breeding as the compressible run.

    python scripts/run_incompressible.py [--Nx 72 --Nz 36 --days 11 --dt 1800 --out runs/incompressible]

Uses the same pinned pysdot (quadratic cost), the same exact periodicity, Newton, AB2 and checkpoint/resume as
scripts/run.py (see src/csg/incompressible.py for the equations). Writes <out>/breed.*, <out>/main.* and summary.json,
with the energy E = f^2 sum_i int_cell ((x1 - z1_i)^2 / 2 - z2_i x2) dx (x2 centred), per unit transverse length,
computed as f^2 [sum_i (int_cell |x - z_i|^2 / 2 - m_i z2_i^2 / 2) - int_X x2^2 / 2].

Same scheme as thelavier/2DIncompressibleSG (checked: same centroids to 8e-6 m on the YC IC); here periodicity uses one
period with tied-weight copies instead of a 3-period domain with pysdot replications, and the YC IC is built here.
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from csg.params import Physical
from csg.incompressible import make_particles_bq, IncompressibleOT, rhs_incompressible
from csg.dynamics import run_ab2


def energy_bq(ot, ph, ls, Z, w):
    """per saved step; rho0 = 1, in m^4 s^-2 per unit transverse length"""
    N = len(Z)
    Zc, shifts, owner = ot._copies(Z)
    ot._owner, ot._shifts = owner, shifts
    pd = ot._pd(Zc, w, owner)
    som = ot._fold(np.array(pd.second_order_moments()), N)
    m = ot._fold(np.array(pd.integrals()), N)
    b = ot.box
    int_x2sq = (b[2] - b[0]) * (b[3] - b[1]) ** 3 / 12
    return ph.f ** 2 * ls ** 4 * (0.5 * som.sum() - 0.5 * (m * Z[:, 1] ** 2).sum() - 0.5 * int_x2sq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Nx", type=int, default=72)
    ap.add_argument("--Nz", type=int, default=36)
    ap.add_argument("--days", type=float, default=11)
    ap.add_argument("--dt", type=float, default=1800.0)
    ap.add_argument("--max_v", type=float, default=3.0, help="breeding stops at this max|v| (m/s); 0: no breeding")
    ap.add_argument("--max_hours", type=float, default=120)
    ap.add_argument("--save_every", type=int, default=4)
    ap.add_argument("--checkpoint_every", type=int, default=24)
    ap.add_argument("--out", default="runs/incompressible")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ph = Physical()
    B = make_particles_bq(ph, a.Nx, a.Nz)
    ot = IncompressibleOT(B.der)
    Lt = B.der.box[2] - B.der.box[0]
    vel = lambda Zs, res: ph.f * B.ls * ((Zs[:, 0] - res.centroids[:, 0] + Lt / 2) % Lt - Lt / 2)
    meta = dict(model="incompressible Boussinesq SG, YC IC", args=vars(a), ls=B.ls, box=B.der.box)
    print(f"N = {len(B.m)}, dt = {a.dt:.0f} s, out = {a.out}")
    Z, w = B.Z, B.w0
    if a.max_v > 0:
        stop = lambda Zs, res: np.abs(vel(Zs, res)).max() >= a.max_v
        _, Z, w, n = run_ab2(ot, B.der, B.Z, B.m, B.w0, a.dt, int(a.max_hours * 3600 / a.dt), os.path.join(a.out, "breed"),
                             save_every=a.save_every, meta=meta, stop=stop, checkpoint_every=a.checkpoint_every,
                             fixed_masses=True, rhs_fn=rhs_incompressible)
        print(f"breeding: max|v| reached {a.max_v} m/s after {n * a.dt / 3600:.1f} h; clock reset to 0")
        meta["breeding_hours"] = n * a.dt / 3600
    n_steps = int(round(a.days * 86400 / a.dt))
    path, *_ = run_ab2(ot, B.der, Z, B.m, w, a.dt, n_steps, os.path.join(a.out, "main"), save_every=a.save_every,
                       meta=meta, Z_ref=B.Z, checkpoint_every=a.checkpoint_every, fixed_masses=True, rhs_fn=rhs_incompressible)
    d = np.load(path + ".npz")
    E = np.array([energy_bq(ot, ph, B.ls, Zs, ws) for Zs, ws in zip(d["Z"], d["w"])])
    np.save(os.path.join(a.out, "energy.npy"), E)
    info = json.load(open(path + ".json"))
    summary = dict(N=len(B.m), wall_s=info["wall_total_s"], wall_per_step_s=info["wall_total_s"] / max(1, info["n_steps"]),
                   breeding_hours=meta.get("breeding_hours"), max_rel_energy_change=float(np.abs(E / E[0] - 1).max()),
                   max_v_final=float(np.abs(ph.f * B.ls * ((d["Z"][-1, :, 0] - d["C"][-1, :, 0] + Lt / 2) % Lt - Lt / 2)).max()))
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
