# Launch steps: compressible + incompressible runs on the workstation

Work through this top to bottom in a terminal (Ubuntu). Each block can be pasted as a whole. Before starting,
download `revision/code/csg.tar.gz` from the project Library into `~/Downloads` (if it lands elsewhere, change the
path in step 5).

Final layout:

```text
~/Codes/
  sg-venv/                 Python environment shared by both codes
  pysdot/                  your pysdot fork at the pinned commit (C++ unchanged)
  2DCompressibleSG/csg/    the corrected compressible code (branch "revision")
  2DIncompressibleSG/      your incompressible code, unchanged
```

What runs (all AB2, dt = 30 min unless stated, YC initial condition, same particle counts in both models):

| # | Runs | Length |
| --- | --- | --- |
| 0 | tests, single-seed benchmark, static 2-3 seed check | minutes |
| 1 | main pair, compressible + incompressible, N = 10368 (144 x 72), breeding to 3 m/s | 25 days |
| 2 | Pi0 pair (sigma-mean vs 0.864), compressible, N = 2592 | 12.5 days |
| 3 | N sweep 288 ... 10368, both models, no breeding | 12.5 days |
| 4 | dt sweep 450, 900, 1800, 3600 s, compressible, N = 2592, no breeding | 12.5 days |

## 1. System packages

```bash
sudo apt update && sudo apt install -y build-essential git curl tmux python3-venv python3-dev
python3 --version
```

Python must be 3.11 or later. On Ubuntu 22.04 (3.10), also run
`sudo apt install -y python3.11 python3.11-venv python3.11-dev` and write `python3.11` instead of `python3` in step 3.

## 2. Clone both repositories into ~/Codes

```bash
mkdir -p ~/Codes && cd ~/Codes
[ -d 2DCompressibleSG ]   || git clone https://github.com/thelavier/2DCompressibleSG
[ -d 2DIncompressibleSG ] || git clone https://github.com/thelavier/2DIncompressibleSG
git -C 2DCompressibleSG pull && git -C 2DIncompressibleSG pull
```

## 3. Python environment (shared by both codes)

```bash
cd ~/Codes
python3 -m venv sg-venv
source ~/Codes/sg-venv/bin/activate
pip install -U pip numpy scipy setuptools wheel pytest msgpack matplotlib
```

Every new terminal needs `source ~/Codes/sg-venv/bin/activate` again.

## 4. Build the pinned pysdot (about 4 minutes)

```bash
source ~/Codes/sg-venv/bin/activate
cd ~/Codes
git clone https://github.com/thelavier/pysdot && cd pysdot && git checkout 24e87eb
git clone https://github.com/thelavier/sdot ext/sdot && git -C ext/sdot checkout 9e54bc9
git clone https://github.com/eigenteam/eigen-git-mirror ext/eigen3 && git -C ext/eigen3 checkout 36b9596
git clone https://github.com/pybind/pybind11 ext/pybind11 && git -C ext/pybind11 checkout a395471
curl -L -o b.tgz https://github.com/boostorg/boost/releases/download/boost-1.87.0/boost-1.87.0-b2-nodocs.tar.gz
tar xzf b.tgz && mv boost-1.87.0 boost_1_87_0 && (cd boost_1_87_0 && ./bootstrap.sh && ./b2 headers)
pip install --no-build-isolation .
python -c "import pysdot; print('pysdot ok')"
```

If `~/Codes/pysdot` already exists from before, skip the first `git clone` line and run
`cd ~/Codes/pysdot && git fetch && git checkout 24e87eb` instead; the rest is the same.

## 5. Put the corrections into 2DCompressibleSG on a new branch, commit, push

The corrected code goes into a new `csg/` folder, so your old files and `main` are untouched.

```bash
cd ~/Codes/2DCompressibleSG
git checkout -b revision
tar xzf ~/Downloads/csg.tar.gz            # creates csg/
printf 'csg/runs/\n__pycache__/\n' >> .gitignore
git add csg .gitignore
git commit -m "Corrected compressible solver (csg) for the SISC revision"
git push -u origin revision
```

## 6. Smoke test (about 5 minutes)

```bash
source ~/Codes/sg-venv/bin/activate
cd ~/Codes/2DCompressibleSG/csg
python -m pytest -q tests                                  # expect: 7 passed
python scripts/benchmark_single_seed.py                    # |E - E*| ~ 1e-14, traj z1 ~ 1e-12
python scripts/static_multiseed_check.py                   # errors fall 16x per 4x strips
python scripts/run.py experiments/frontogenesis_pi0_sigma_nobreed.toml --Nx 24 --Nz 12 --days 2 --out runs/quick
python scripts/run_old_incompressible.py --Nx 24 --Nz 12 --days 2.5 --out runs/quick_inc
cat runs/quick_inc/summary.json                            # expect: "breeding_hours": 47.5
```

## 7. Launch everything inside tmux

```bash
tmux new -s sg
```

Then, inside tmux:

```bash
source ~/Codes/sg-venv/bin/activate
cd ~/Codes/2DCompressibleSG/csg
bash scripts/workstation_runs.sh 2>&1 | tee -a runs/workstation.out
```

Detach with `Ctrl-b` then `d` (the runs keep going). Reattach later with `tmux attach -t sg`.
Options, put in front of `bash`: `MAIN_DAYS=12.5` (shorter main pair), `DAYS=11` (other runs),
`NMAX_NX=192 NMAX_NZ=96` (higher top resolution), `INC_REPO=/path` (if 2DIncompressibleSG is not in ~/Codes).

## 8. Monitor

```bash
cd ~/Codes/2DCompressibleSG/csg
cat runs/workstation.out                 # which run is going, which are done
tail -f runs/main_N10368.log             # compressible main run: step, Newton iterations, seconds per step (Ctrl-C to stop watching)
ls -lh runs/inc_main_N10368/data/        # incompressible main run: the msgpack grows while it runs
cat runs/FAILED                          # failed runs, if any
```

Expected first numbers for the compressible main run: a few seconds per step before the front (day 0 to 4),
several times more at the front. Tell me the seconds per step at day 1 and day 6 and I can refine the time estimates.

## 9. Stop and resume

`Ctrl-C` inside tmux stops the script. Run the same command as in step 7 again to resume: finished runs are skipped,
compressible runs continue from their last checkpoint (every 12 simulated hours), an unfinished incompressible run
starts over (the old code has no checkpoints).

## 10. Outputs

- Compressible run: `runs/<name>/main.npz` (t, Z, C, w, m, IE every 2 hours, scaled units: lengths / 1e7 m),
  `main.json` (per-step wall time, Newton iterations, machine), `breed.*` when there was breeding.
- Incompressible run: `runs/<name>/data/AB2_SG_data.msgpack` (your usual format, every step, metres) plus
  `main.npz` (clock reset after breeding, same scaled units as csg) and `summary.json` (breeding hours, wall time).
- Everything loads with `numpy.load` (or your `aux.load_data` for the msgpack) for figures in a notebook.
