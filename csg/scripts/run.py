"""Run one compressible SG experiment from a TOML file.

    python scripts/run.py experiments/frontogenesis_pi0_sigma.toml [--out runs/NAME] [--Nx 72 --Nz 36 --days 11]

Writes <out>/main.npz + main.json (trajectory, per-step wall time, Newton iterations, machine), and
<out>/breed.npz/.json when a breeding phase is requested. Needs the pinned pysdot fork (see README).
"""
import argparse, json, os, sys, time, tomllib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from csg.params import Physical, Scales, derive
from csg.initial_conditions import make_particles
from csg.ot_pysdot import CompressibleOT
from csg.dynamics import run_ab2, energy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out")
    ap.add_argument("--Nx", type=int)
    ap.add_argument("--Nz", type=int)
    ap.add_argument("--days", type=float)
    ap.add_argument("--dt", type=float, help="seconds")
    a = ap.parse_args()
    cfg = tomllib.load(open(a.config, "rb"))
    num = cfg.get("numerics", {})
    for k in ("Nx", "Nz", "days", "dt"):
        if getattr(a, k) is not None:
            num[k] = getattr(a, k)
    out = a.out or os.path.join("runs", os.path.splitext(os.path.basename(a.config))[0])
    os.makedirs(out, exist_ok=True)

    ph = Physical(**cfg.get("physics", {}))
    sc = Scales(**cfg.get("scales", {}))
    P = make_particles(ph, sc, num.get("Nx", 72), num.get("Nz", 36))
    pi0_cfg = cfg.get("pi0", {"mode": "sigma"})
    Pi0 = {"sigma": P.fields.Pi0_sigma, "dx": P.fields.Pi0_dx}.get(pi0_cfg["mode"], pi0_cfg.get("value"))
    if Pi0 is None:
        raise ValueError("pi0.mode must be 'sigma', 'dx' or 'value' (with pi0.value)")
    der = derive(ph, sc, P.fields.M, Pi0)
    ot = CompressibleOT(der, n_strips=num.get("strips", 64), int_res=num.get("int_res", 9),
                        margin=num.get("margin", 0.06))
    dt = float(num.get("dt", 1800.0))
    meta = dict(config=cfg, numerics=num, Pi0=Pi0, Pi0_sigma=P.fields.Pi0_sigma, Pi0_dx=P.fields.Pi0_dx,
                M=P.fields.M, lam=der.lam, kappa_t=der.kappa_t, gamma=der.gamma)
    print(f"N = {len(P.m)}, Pi0 = {Pi0:.6f} ({pi0_cfg['mode']}), dt = {dt:.0f} s, out = {out}")

    w = ot.initial_weights_from_ic(P.Z, P.X, P.Pi_at_X)
    Z = P.Z
    breed = cfg.get("breeding", {})
    if breed.get("max_v"):
        vmax = float(breed["max_v"])
        stop = lambda Zs, res: np.abs(ph.f * (Zs[:, 0] - res.centroids[:, 0]) * sc.L0).max() >= vmax
        _, Z, w, n = run_ab2(ot, der, P.Z, P.m, w, dt, int(breed.get("max_hours", 120) * 3600 / dt),
                             os.path.join(out, "breed"), save_every=num.get("save_every", 4), meta=meta, stop=stop,
                             checkpoint_every=num.get("checkpoint_every", 24))
        print(f"breeding: max|v| reached {vmax} m/s after {n * dt / 3600:.1f} h; clock reset to 0")
        meta["breeding_hours"] = n * dt / 3600

    n_steps = int(round(num.get("days", 11) * 86400 / dt))
    path, *_ = run_ab2(ot, der, Z, P.m, w, dt, n_steps, os.path.join(out, "main"),
                       save_every=num.get("save_every", 4), meta=meta, Z_ref=P.Z,
                       checkpoint_every=num.get("checkpoint_every", 24))
    d = np.load(path + ".npz")
    E = energy(der, d["w"], d["m"], d["IE"])
    summary = dict(N=len(P.m), Pi0=Pi0, wall_s=json.load(open(path + ".json"))["wall_total_s"],
                   max_rel_energy_change=float(np.abs(E / E[0] - 1).max()),
                   max_abs_total_mass_change=float(np.abs(d["m"].sum(1) - 1).max()),
                   min_z2=float(d["Z"][:, :, 1].min()))
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
