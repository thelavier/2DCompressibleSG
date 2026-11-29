# csg: compressible SG slice, corrected and faster

A rewrite of the Python side of `thelavier/2DCompressibleSG`, written for the revision (now aimed at SISC). It uses the **unchanged** C++ of the pysdot/sdot forks. Nothing here has been pushed to any repository.

## Setup (pinned)

| Component | Commit |
| --- | --- |
| `thelavier/pysdot` | `24e87ebbc7fd8a32cb4a6844f6d8c83e759112aa` |
| `thelavier/sdot` (cloned into `ext/sdot` by pysdot's `setup.py`) | `9e54bc9baca514479b6ec488038dc8c897de2465` |
| Eigen (`ext/eigen3`) | `36b95962756c1fce8e29b1f8bc45967f30773c00` |
| pybind11 (`ext/pybind11`) | `a3954715fe849519754abded4d572bf7edab67e3` |
| Boost | 1.87.0 headers |

```bash
git clone https://github.com/thelavier/pysdot && cd pysdot && git checkout 24e87eb
git clone https://github.com/thelavier/sdot ext/sdot && git -C ext/sdot checkout 9e54bc9
git clone https://github.com/eigenteam/eigen-git-mirror ext/eigen3 && git -C ext/eigen3 checkout 36b9596
git clone https://github.com/pybind/pybind11 ext/pybind11 && git -C ext/pybind11 checkout a395471
# Boost: archives.boost.io may be unreachable; GitHub works
curl -L -o b.tgz https://github.com/boostorg/boost/releases/download/boost-1.87.0/boost-1.87.0-b2-nodocs.tar.gz
tar xzf b.tgz && mv boost-1.87.0 boost_1_87_0 && (cd boost_1_87_0 && ./bootstrap.sh && ./b2 headers)
pip install numpy scipy setuptools wheel && pip install --no-build-isolation .   # about 3.5 min
```

Tested with Python 3.13 on Linux (4 cores). Also `pip install pytest` for the tests. On macOS the same steps should work with a recent clang; `tomllib` needs Python 3.11 or later.

## Running it locally

```bash
cd csg
python -m pytest tests/                                   # 6 checks, a few seconds
python scripts/benchmark_single_seed.py                   # Section 4.2 benchmark, about 1 minute
python scripts/run.py experiments/frontogenesis_pi0_sigma_nobreed.toml --Nx 24 --Nz 12 --days 2 --out runs/quick   # < 1 min
python scripts/run.py experiments/frontogenesis_pi0_sigma.toml           # the main run, N = 2592
bash scripts/all_runs.sh                                  # every compressible run, a few hours
bash scripts/incompressible_runs.sh                       # incompressible comparison runs
bash scripts/workstation_runs.sh                          # the revision's experiment list, in priority order (see the script)
```

Every run writes `<out>/main.npz` (trajectory: t, Z, C, w, m, IE) and `<out>/main.json` (per-step wall time and Newton iterations, machine, parameters), plus `breed.*` when there is a breeding phase and a `summary.json`.

**Stopping and resuming.** Every run saves its full state every 24 steps (12 simulated hours at dt = 30 min) to `<out>/main_ckpt.npz`. Running the same command again resumes from there, and a finished run is skipped. A resumed run gives exactly the same trajectory as an uninterrupted one (tested by killing a run halfway). `all_runs.sh` and `incompressible_runs.sh` can be restarted at any time; a failing run is listed in `runs/FAILED` and the script moves on.

**Comparing with the cloud runs.** With the pinned stack, the trajectories should agree with the ones in `revision/runs/` to round-off (thread scheduling in the C++ can change the last digits). Suggested checks: the benchmark, the quick run, and the main run.

## Layout

```text
src/csg/params.py              constants, scales, and the corrected nondimensionalisation (lambda, kappa~, cp/lambda)
src/csg/initial_conditions.py  Yamazaki-Cotter IC, hydrostatic Pi with Pi = 1 at the ground, particles of measured mass
src/csg/ot_pysdot.py           OT backend: exact periodicity with tied weights, strip domain, damped Newton, warm start
src/csg/dynamics.py            ODE (paper sign), exact mass update, AB2, energy diagnostic, output with timings
scripts/run.py                 one experiment from a TOML file
scripts/all_runs.sh            every run the revision needs
scripts/benchmark_single_seed.py  single-seed benchmark of Section 4.2 (closed forms, independent quadrature, AB2 trajectory)
scripts/incompressible_runs.sh incompressible comparison runs
scripts/workstation_runs.sh    the experiment list for the revision (checks, main pair at N = 10368 for 25 days, Pi0 pair, N and dt sweeps)
scripts/run_old_incompressible.py  incompressible runs with thelavier/2DIncompressibleSG (unchanged) on the YC IC from csg
scripts/static_multiseed_check.py  static 2- and 3-seed check against a semi-analytic reference
scripts/run_incompressible.py  one incompressible (Boussinesq) run, YC IC, fixed YC box
scripts/error_analysis.py      error analysis of the finished runs: W2 rates (doubling pairs), dt orders, energy, RMS v,
                               conservation, solver counts and timings, Pi0 shift; --summary reprints from errors.json
scripts/animate.py             animations and single-field snapshots of a run: cells, centroids or seeds coloured by v,
                               u or theta', and the source density sigma (viridis)
scripts/animate_all.sh         every animation of the two main runs
scripts/paper_snapshots.py     the paper's snapshot figure: a row per day, columns seeds, v, theta', sigma anomaly,
                               colour scales shared over the days and with the other model's run (--match)
scripts/paper_figures.py       the paper's Figs 6-9 from errors.json: RMS v, energy error, W2 rates in N, order in dt
src/csg/incompressible.py      Boussinesq YC IC and quadratic-cost OT (same periodicity, Newton, AB2, checkpoints)
experiments/*.toml             main run and Pi0 variants
tests/test_consistency.py      independent checks (pytest)
```

## What changed, and why

| # | Old code | Here | Effect |
| --- | --- | --- | --- |
| 1 | Cost nondimensional (F = G = 1) but kappa dimensional; no lambda; sigma normalised but Pi used as if physical | kappa~ = kappa (M/(L0 H1))^(gamma-1)/lambda, and cp/lambda handed to the C++ | sigma was flat (Pi = 0.4504 in every cell); now Pi spans 0.67 to 1 and reproduces the IC |
| 2 | dz1 equation with the opposite sign (alpha/m · IE with a negative time step) | paper's sign, time in seconds | Old sign: no baroclinic growth. New: max\|v\| goes from 1.6 to 3 m/s in 52 h (YC: 50 h) |
| 3 | gamma = 1.41 | gamma = cp/cv = 1.4007 | Pi = kappa gamma sigma^(gamma-1)/cp now holds exactly |
| 4 | Pi0 an input (0.864); Pi = Pi0 at the ground | Pi = 1 at the ground; Pi0 = sigma-weighted average (0.8602), or 'dx' (0.8332), or a value | Matches the revised (2.9) |
| 5 | IC: columns at both x = -L and x = +L (duplicates on the torus); only square grids work; Pi on new heights computed with the old theta grid; all masses 1/N | cell-centred columns, Nx and Nz free, pieces of equal sigma-mass, seed = sigma-barycentre of T0 over the piece, measured masses | — |
| 6 | dm/dt integrated, then renormalised | m_i = m_i(0) z2_i / z2_i(0) (3.12) | total mass drifts by about 1e-11 |
| 7 | `Int_res` dropped by the format string | passed | No accuracy effect: the integrands are smooth, so one 15-point pass is already exact |
| 8 | Periodicity: copies at +-Lx as 2N extra seeds with their own weights, on a domain 3 periods wide (needed: in the chart a shift in z1 is not a translation, so pysdot's add_replication cannot be used) | still explicit copies, but on a one-period domain, only for seeds within `margin` of the boundary, with weights tied to the real seeds and the Newton system folded to N unknowns | exact periodic OT. At the N = 2592 IC, the untied 3-period version shifts every middle-period centroid by about 2.1 km in x (0.2 m/s in v); the tied version reproduces the IC pre-images (mean 0, max 0.23 km). Same seeds and solver for both. About 2.5x less work |
| 9 | Domain: 25x25 mapped Delaunay grid (1152 triangles, 3x wide) | 64 vertical strips of one period | error in C below 1e-6 (L0 units), faster |
| 10 | Every solve from the rescaling guess, random perturbations on failure | warm start from the previous step; at t = 0, w_i = c~(x_i, z_i) + cp Pi(x_i)/lambda | 1 to 3 Newton iterations per step, deterministic |
| 11 | (new failure mode of the warm start) | Levenberg-Marquardt steps while a cell holds under half its target mass, then the damped Newton of Kitagawa-Merigot-Thibert | at the front two seeds nearly coincide and a warm start can empty a cell (singular Hessian); the main run failed on day 3 without this |
| 13 | warm start from the previous weights empties ~150 cells once the front forms (N = 2592, day 4-6) and Newton stalls | `CompressibleOT.initial_guess`: the rescaling guess of `weightguess.py` (Voronoi of rescaled chart seeds), adapted to the tied periodic copies (no x translation, scale 2 min z2) plus a constant fitted to the total mass; used whenever the warm start has a cell under 1e-2 of its target. Newton keeps every cell above half its initial mass (KMT). A seed-path continuation (`solve_continuation`) remains as a last resort | every saved failing step now solves in 3-4 s (11 Newton steps); the main run goes through the front at ~5.6 s/step on 4 cores, where it used to fail or take ~2 min/step |
| 12 | runs restart from scratch | checkpoint every 24 steps, resume, skip finished runs | an interrupted run continues bit-for-bit |

## Incompressible comparison

`src/csg/incompressible.py` is the Boussinesq limit of the same model, on the same fixed YC box [-L, L] x [0, H] (L = 1000 km, H = 10 km, periodic in x), with the YC initial condition: theta = theta0 (1 + N^2 (z - H/2)/g) plus the YC perturbation (17)-(20), hydrostatic Phi with Phi = 0 at the ground (so v = 0 there, as Pi = 1 at the ground in the compressible IC), v = Phi_x / f. Seeds Z = (x1 + v/f, g (theta - theta0)/(theta0 f^2)), quadratic cost, dZ1/dt = -k C2, dZ2/dt = k (C1 - Z1), k = g s/(f theta0), as in 2DIncompressibleSG (its own ODE function, `rhs_incompressible`, and fixed masses; not the compressible ODE). It shares the periodic copies, Newton, AB2 and checkpoints with the compressible code, with two additions: the Hessian is made nonsingular by pinning one weight (fixed total mass), and the warm start is moved with the seeds (w + |z_new|^2 - |z_old|^2 - 2 C.(z_new - z_old)), without which the next solve fails.

It is the same scheme as `thelavier/2DIncompressibleSG` (semi-discrete OT, quadratic cost, AB2); "Boussinesq" only names the continuous model. The difference is how periodicity is done. 2DIncompressibleSG builds a domain three periods wide and adds pysdot replications at +-Lx (needed by pysdot's replication mechanism, not a bug); this code uses one period with explicit copies whose weights are tied to the real seeds. Both give the same periodic OT: on the YC IC at N = 288, the centroids agree to 8e-6 m and the weights differ by a constant (spread 3e-14), with 2DIncompressibleSG's own `ot_solve`. The IC differs: 'unstable' resets H to the most unstable aspect ratio, so the YC IC is built here instead.

## Verification

* The hydrostatic base state matches its closed form to 1e-9.
* Pi0: sigma-weighted 0.8602, spatial 0.8332, both with Pi = 1 at the ground.
* At t = 0, the OT solution reproduces the IC: Pi in the cells is within 7e-5 of the IC Pi, and the centroids are within about 1 km of the pre-images.
* A brute-force grid integration (no C++) converges to the C++ masses, centroids and IE as the grid is refined (centroid differences 8e-5, 1.6e-5, 3e-6 at 800, 1600, 3200 points).
* Breeding reaches max|v| = 3 m/s after 52 h (YC: 50 h). With the old sign of dz1 there is no growth.
* Energy over 2 days at N = 512: relative change 2e-9. Total mass: 1e-11.
* Static 2- and 3-seed check (`scripts/static_multiseed_check.py`, also in the tests): masses, centroids, IE and the Hessian against an independent semi-analytic reference in physical coordinates (exact cell ownership per column, Gauss in x2, adaptive in x1, Hessian by central differences). Four configurations exercise a vertical interface, a curved interface, the side walls, the periodic seam with a cell across it, the top and bottom (the curved edges of the chart domain) and free vacuum boundaries, with gamma = 1.4. All quantities agree, with errors decreasing exactly as h^2 in the strip width (relative mass error 2e-5, 1.5e-6, 1e-7 at 256, 1024, 4096 strips).
* Single-seed benchmark (`scripts/benchmark_single_seed.py`), 12 heights covering the four regimes: the closed forms (4.15), (4.17) agree with an independent quadrature to 1e-14; the code's E_I agrees with them to 1e-12, C1 - z1 is below 1e-10, and the AB2 trajectory matches z1(t) = z1(0) - E_I t to 1e-12 (this confirms the minus sign in (4.22)). The code's weight is the paper's w* + cp Pi0 (the C++ cost has no -cp Pi0); the remaining difference is O(h^2) in the strip width h, from the chords that replace the curved top and bottom edges of the chart domain (1e-3 at 16 strips, 3e-7 at 1024). In the frontogenesis box at 64 strips this edge error is about 0.1 m.
* Incompressible IC: at t = 0 the OT reproduces the cells (masses within 5e-5 before any Newton step, centroids within 0.15 km of the cell barycentres), and max|v| = 1.62 m/s as in the compressible IC. Breeding to 3 m/s takes 47.5 h at N = 288.

## Timings (this sandbox, 4 cores; one time step = one OT solve with warm start, plus centroids and IE)

| N | old code, one OT solve (repo config) | new, one time step |
| --- | --- | --- |
| 144 | 54 s, did not reach its tolerance | — |
| 512 | — | 0.10 s |
| 2048 | — | 0.42 s |
| 2592 | — | 0.60 s |
| 8192 | — | 2.7 s |

At N = 2592 and dt = 30 min, an 11-day run takes about 5 to 6 minutes, plus about 1 minute of breeding. Time grows like N^1.2. It is almost all C++ geometry: about 60 % in the 2 Hessian passes of Newton, about 40 % in the centroid and IE passes. Python and the sparse linear solve take under 3 %.

## Not done

* Vertex-evaluated integrals: not done. The `Int=True` path already uses the divergence theorem (each cell integral is a sum of edge line integrals, each by 15-point Gauss-Kronrod), and the static check below shows these are accurate to the O(h^2) strip error. Replacing the edge quadrature by closed forms would speed up only part of the C++ geometry pass (at most about 1.5x overall), and the closed forms need limit branches for near-degenerate edges (the `Int=False` branch has them and gives wrong centroids), which is exactly the short-edge, near-coincident-seed situation at the front. Some of the integrals have no closed form at all. Not worth the risk for this revision.
* Incompressible solver at the front: the quadratic cost has no cold start consistent with tied copies (copies are exact translates), so at a front `IncompressibleOT` uses the seed-path continuation, about 15-25 s/step at N = 2592 on 4 cores (compressible: 5.6 s/step with its cold start). For incompressible runs much above N = 2592, thelavier/2DIncompressibleSG (untied three-period copies) is the faster route.
* Known C++ issue: the C2 centroid term in `add_centroid_contrib` for `CompressibleFunc` (thelavier/sdot, ConvexPolyhedron2.tcc) has a prefactor 1/z1, so C2 is NaN for a seed at z1 = 0 exactly and loses accuracy for |z1| < ~1e-10 (scaled). C1, masses, IE and the Hessian are not affected, and the compressible ODE does not use C2 (it only enters diagnostics and plots). In the frontogenesis runs z1 is never that small in practice.
* Further speed, if needed: one C++ pass returning masses, centroids and IE together (about 1.5x), and running the Pi0 and convergence runs in parallel.
