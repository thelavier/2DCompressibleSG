#!/usr/bin/env bash
# The experiment list for the revision, in priority order (most important first), for a local workstation.
# Compressible runs: this package (csg). Incompressible runs: Théo's thelavier/2DIncompressibleSG, unchanged, on the
# YC initial condition (scripts/run_old_incompressible.py). Both use AB2, dt = 30 min, the same particle counts.
#
#   bash scripts/workstation_runs.sh 2>&1 | tee -a runs/workstation.out
#   INC_REPO=/path/to/2DIncompressibleSG bash scripts/workstation_runs.sh     # default ~/Codes/2DIncompressibleSG
#   NMAX_NX=192 NMAX_NZ=96 bash scripts/workstation_runs.sh                   # top resolution (default 144 x 72)
#   MAIN_DAYS=12.5 bash scripts/workstation_runs.sh                           # main pair length (default 25 days)
#   DAYS=12.5                                                                 # every other run (default 12.5 days)
#
# Safe to stop (Ctrl-C) and restart: finished runs are skipped. Compressible runs resume from their last checkpoint
# (every 12 simulated hours). Incompressible runs (old code, no checkpoints) restart from the beginning unless
# finished (summary.json present). A failing run is listed in runs/FAILED and the script moves on.
# Each run uses every hardware thread (the C++ thread pool takes std::thread::hardware_concurrency()).
set -uo pipefail
export PYTHONUNBUFFERED=1   # logs appear live (Python buffers output written to a file)
cd "$(dirname "$0")/.."
R=${PYTHON:-python3}; S=scripts/run.py; SO=scripts/run_old_incompressible.py
INC_REPO=${INC_REPO:-$HOME/Codes/2DIncompressibleSG}
NX=${NMAX_NX:-144}; NZ=${NMAX_NZ:-72}; NMAX=$((NX*NZ))
MAIN_DAYS=${MAIN_DAYS:-25}
DAYS=${DAYS:-12.5}
INC_DAYS=$(python3 -c "print($MAIN_DAYS + 2.5)")   # the old code integrates breeding (about 2 days) + main in one go
mkdir -p runs

run() {   # run <name> <command...>
  local name=$1; shift
  echo "=== $(date +%F\ %T) $name"
  if "$@" > "runs/$name.log" 2>&1; then echo "    done"; else echo "$name" >> runs/FAILED; echo "    FAILED (runs/$name.log)"; fi
}
inc() {   # inc <name> <out> <args...>: skip if finished
  local name=$1 out=$2; shift 2
  if [ -f "$out/summary.json" ]; then echo "=== $name: already finished, skipping"; return; fi
  run $name $R $SO --repo "$INC_REPO" --out "$out" "$@"
}

# 0. Checks (a few minutes): unit tests, single-seed benchmark (Section 4.2), static 2-3 seed check
run tests $R -m pytest -q tests
run single_seed $R scripts/benchmark_single_seed.py --out runs/single_seed
run static_multiseed $R scripts/static_multiseed_check.py --out runs/static_multiseed

# 1. Main pair (new Fig. 3, RMS v vs YC Fig. 3, energy, cell areas for Q5, compressible vs incompressible):
#    YC IC, breeding to 3 m/s, then MAIN_DAYS days, N = NMAX, AB2, dt = 30 min
run main_N$NMAX $R $S experiments/frontogenesis_pi0_sigma.toml --Nx $NX --Nz $NZ --days $MAIN_DAYS --out runs/main_N$NMAX
inc inc_main_N$NMAX runs/inc_main_N$NMAX --Nx $NX --Nz $NZ --days $INC_DAYS

# 2. Pi0 translation (M2): Pi0 = 0.864 (YC) vs Pi0 = sigma-mean, both at N = 2592, DAYS days; the two should differ by
#    a uniform horizontal translation at speed (s cp / f) dPi0
run pi0_sigma_N2592 $R $S experiments/frontogenesis_pi0_sigma.toml --days $DAYS --out runs/pi0_sigma_N2592
run pi0_tuned_N2592 $R $S experiments/frontogenesis_pi0_tuned.toml --days $DAYS --out runs/pi0_tuned_N2592

# 3. Resolution convergence (Q4/#37) with N_ref = NMAX, and timings vs N (#4), both models; no breeding, DAYS days
for n in 12 18 24 36 48 $NZ; do
  run conv_N_$((2*n*n)) $R $S experiments/frontogenesis_pi0_sigma_nobreed.toml --Nx $((2*n)) --Nz $n --days $DAYS --out runs/conv_N/N$((2*n*n))
  inc inc_N_$((2*n*n)) runs/inc_N/N$((2*n*n)) --Nx $((2*n)) --Nz $n --days $DAYS --max_v 0
done

# 4. Timestep convergence (Fig. 5): N = 2592, reference dt = 7.5 min, no breeding, DAYS days
for dt in 450 900 1800 3600; do
  run conv_dt_$dt $R $S experiments/frontogenesis_pi0_sigma_nobreed.toml --dt $dt --days $DAYS --out runs/conv_dt/dt$dt
done

echo "=== $(date +%F\ %T) all done"; [ -f runs/FAILED ] && { echo "failed runs:"; cat runs/FAILED; }
