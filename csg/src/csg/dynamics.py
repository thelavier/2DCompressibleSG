"""Particle ODE (paper_revised (3.10) in dimensional time) and the AB2 stepper.

  dz~1/dt = (s cp / (f L0)) * <Pi - Pi0>_i ,  <Pi - Pi0>_i = -IE_i / m_i   (IE_i = int_cell (Pi0 - Pi) dsigma~)
  dz~2/dt = (s g / (f theta0)) (L0 / H2) * (C~1_i - z~1_i)
  m_i(t)  = m_i(0) z~2_i(t) / z~2_i(0)                                     (exact, (3.12))

NOTE: 2DCompressibleSG used dz~1 = alpha/m * IE with a NEGATIVE nondimensional time step, i.e. the opposite sign of
the z~1 equation. Here the sign follows the paper (single-seed check: dz1/dt = -E_I with unit parameters).
"""
import json, os, platform, subprocess, time
import numpy as np


def rhs(der, Z, res, Lx):
    m = res.masses
    dZ = np.empty_like(Z)
    dZ[:, 0] = der.dz1dt_coeff * (-res.IE / m)
    dC1 = (res.centroids[:, 0] - Z[:, 0] + Lx / 2) % Lx - Lx / 2     # periodic minimum image
    dZ[:, 1] = der.dz2dt_coeff * dC1
    return dZ


def wrap(Z, box):
    Lx = box[2] - box[0]
    Z = Z.copy()
    Z[:, 0] = (Z[:, 0] - box[0]) % Lx + box[0]
    return Z


def run_ab2(ot, der, Z0, m0, w0, dt, n_steps, out_path, save_every=1, rtol=1e-8, meta=None, log=print,
            Z_ref=None, stop=None, checkpoint_every=24, fixed_masses=False, rhs_fn=None):
    """AB2 (Euler first step). dt in seconds. Writes an .npz with the trajectory and a .json with metadata/timings.
    Masses follow m_i = m0_i z2_i / Z_ref2_i (Z_ref = Z0 unless given, e.g. the original IC after a breeding phase).
    `stop(Z, res) -> bool` ends the run early (breeding). fixed_masses=True keeps m = m0 and rhs_fn replaces the compressible ODE (incompressible runs). Returns (out_path, Z, w, steps_done).
    Every `checkpoint_every` steps the full state goes to <out_path>_ckpt.npz; a rerun with the same arguments resumes
    from it. A finished run (its .npz and .json exist) is not redone."""
    if os.path.exists(out_path + ".npz") and os.path.exists(out_path + ".json"):
        d = np.load(out_path + ".npz")
        n_done = json.load(open(out_path + ".json"))["n_steps"]
        if log:
            log(f"{out_path}: already finished, skipping")
        return out_path, d["Z_final"], d["w_final"], n_done
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    ckpt = out_path + "_ckpt.npz"
    box, Lx = der.box, der.box[2] - der.box[0]
    Z, w = Z0.copy(), w0.copy()
    Z_ref = Z0 if Z_ref is None else Z_ref
    mass_law = (lambda Z: m0.copy()) if fixed_masses else (lambda Z: m0 * Z[:, 1] / Z_ref[:, 1])
    m = mass_law(Z)
    rec = {k: [] for k in ("t", "Z", "C", "w", "m", "IE")}
    stats = []
    f_prev, prev = None, None
    k_sub, k_age = 1, 0
    n_start, wall_before = 0, 0.0
    if os.path.exists(ckpt):
        c = np.load(ckpt, allow_pickle=True)
        n_start, Z, w, m = int(c["n"]), c["Z"], c["w"], c["m"]
        f_prev = c["f_prev"] if c["has_f_prev"] else None
        rec = {k: list(c["rec_" + k]) for k in rec}
        if "has_prev" in c and c["has_prev"]:              # solved state of step n - 1, for solve_continuation
            prev = tuple(c["prev_" + k] for k in ("Z", "C", "w", "m"))
            k_sub, k_age = int(c["k_sub"]), int(c["k_age"])
        elif len(rec["Z"]):                                # older checkpoint: the last saved (solved) state will do
            prev = (rec["Z"][-1], rec["C"][-1], rec["w"][-1], rec["m"][-1])
        stats = list(c["stats"])
        wall_before = float(c["wall"])
        if log:
            log(f"{out_path}: resuming at step {n_start}")
    t_wall0 = time.perf_counter() - wall_before
    for n in range(n_start, n_steps + 1):
        if checkpoint_every and n > n_start and n % checkpoint_every == 0:
            tmp = ckpt + ".tmp.npz"
            np.savez(tmp, n=n, Z=Z, w=w, m=m, f_prev=f_prev if f_prev is not None else 0, has_f_prev=f_prev is not None,
                     has_prev=prev is not None, k_sub=k_sub, k_age=k_age,
                     **({"prev_" + k: v for k, v in zip(("Z", "C", "w", "m"), prev)} if prev is not None else {}),
                     stats=np.array(stats, dtype=object), wall=time.perf_counter() - t_wall0,
                     **{"rec_" + k: np.array(v) for k, v in rec.items()})
            os.replace(tmp, ckpt)                       # atomic: an interrupted write never corrupts the checkpoint
        t0 = time.perf_counter()
        # k_sub: sub-steps the last steps needed (1: a direct solve works). While the front is sharp most steps need
        # the continuation; going straight to it saves the failed direct attempt. Every 4 steps try half as many.
        res = None
        if k_sub == 1 or prev is None:
            res = ot.solve(Z, m, w, rtol=rtol)
            if res.converged:
                k_sub, k_age = 1, 0
        if (res is None or not res.converged) and prev is not None:
            k0 = max(1, k_sub // 2) if k_age >= 4 else k_sub
            res = ot.solve(Z, m, w, rtol=rtol) if k0 == 1 and k_sub > 1 else res
            if res is None or not res.converged:
                res = ot.solve_continuation(*prev, Z, m, rtol=rtol, k0=max(2, k0))
                if res.converged:
                    k_age = 0 if (res.substeps != k_sub or k0 < k_sub) else k_age + 1
                    k_sub = res.substeps
            else:
                k_sub, k_age = 1, 0
        if not res.converged:
            np.savez(out_path + "_failure.npz", Z=Z, w_in=w, m=m, w_out=res.w, masses=res.masses)
            raise RuntimeError(f"OT did not converge at step {n} (max rel err {res.max_rel_err:.2e})")
        w = res.w                                          # warm start for the next solve
        prev = (Z, res.centroids, res.w, m)                # solved state, for solve_continuation at the next step
        stats.append(dict(step=n, newton=res.newton_iters, wall=time.perf_counter() - t0, **res.timings))
        if n % save_every == 0 or n == n_steps:
            for k, v in (("t", n * dt), ("Z", Z), ("C", res.centroids), ("w", w), ("m", m), ("IE", res.IE)):
                rec[k].append(np.copy(v))
        if n == n_steps or (stop is not None and stop(Z, res)):
            break
        f = (rhs_fn or rhs)(der, Z, res, Lx)
        Znew = Z + dt * f if f_prev is None else Z + dt * (1.5 * f - 0.5 * f_prev)
        f_prev = f
        Znew = wrap(Znew, box)
        w = ot.predict_weights(Z, res.centroids, Znew, w)  # warm start for the new seeds (identity for compressible)
        Z = Znew
        m = mass_law(Z)
        if log and n % max(1, n_steps // 20) == 0:
            log(f"step {n}/{n_steps}: newton {res.newton_iters}, sub-steps {k_sub}, {stats[-1]['wall']:.2f} s, total mass change {m.sum() / m0.sum() - 1:.2e}")
    wall = time.perf_counter() - t_wall0
    np.savez_compressed(out_path + ".npz", **{k: np.array(v) for k, v in rec.items()}, m0=m0, Z0=Z0, Z_ref=Z_ref,
                        Z_final=Z, w_final=w)
    info = dict(meta or {}, wall_total_s=wall, n_steps=n, dt_s=dt, N=len(Z0), steps=stats,
                machine=dict(cpu=_cpu(), python=platform.python_version(), nproc=os.cpu_count()),
                git=_git())
    with open(out_path + ".json", "w") as fh:
        json.dump(info, fh, indent=1, default=float)
    if os.path.exists(ckpt):
        os.remove(ckpt)
    return out_path, Z, w, n


def _cpu():
    try:
        for l in open("/proc/cpuinfo"):
            if l.startswith("model name"):
                return l.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _git():
    try:
        here = os.path.dirname(__file__)
        return subprocess.check_output(["git", "-C", here, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def energy(der, w, m, IE):
    """geostrophic energy per unit of total sigma-mass, up to the constant -cp Pi0:
    E / lambda = int c~ dsigma~ + int f~(sigma~) = sum_i w_i m_i - ((gamma-1)/gamma) (cp/lambda) int Pi dsigma~,
    using w - c~ = (f~)'(sigma~) on the support and Pi = lambda (f~)'(sigma~) / cp. Works on [T, N] arrays."""
    intPi = der.Pi0 * m - IE
    return der.lam * ((w * m).sum(-1) - (der.gamma - 1) / der.gamma * der.cp_t * intPi.sum(-1))
