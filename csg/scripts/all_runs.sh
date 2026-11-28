#!/usr/bin/env bash
# Every run the revision needs (compressible, then incompressible), one after the other. Safe to restart at any time: finished runs are skipped and
# unfinished ones resume from their last checkpoint (every 12 simulated hours).
#   bash scripts/all_runs.sh                       # results in runs/
#   SYNC_DIR=/some/backup bash scripts/all_runs.sh  # also copies runs/ there after every run
# A failing run is logged in runs/FAILED and the script moves on to the next one.
set -uo pipefail
cd "$(dirname "$0")/.."
R=${PYTHON:-python3}; S=scripts/run.py
mkdir -p runs

run() {   # run <name> <command...>
  local name=$1; shift
  echo "=== $(date -u +%FT%TZ) $name"
  if "$@" > "runs/$name.log" 2>&1; then echo "    done"; else echo "$name" >> runs/FAILED; echo "    FAILED (runs/$name.log)"; fi
  [ -n "${SYNC_DIR:-}" ] && mkdir -p "$SYNC_DIR" && cp -r runs/. "$SYNC_DIR"/
}

# 0. Single-seed benchmark (Section 4.2): closed forms, independent quadrature, and the AB2 trajectory
run single_seed $R scripts/benchmark_single_seed.py --out runs/single_seed

# 1. Main run and the Pi0 variants (M2): N = 2592, dt = 30 min, 11 days after breeding
for c in frontogenesis_pi0_sigma frontogenesis_pi0_sigma_nobreed frontogenesis_pi0_tuned frontogenesis_pi0_zero frontogenesis_pi0_dx; do
  run $c $R $S experiments/$c.toml
done

# 2. Timestep convergence (Fig. 5): N = 2592, reference dt = 7.5 min; no breeding, so all runs share t = 0
for dt in 450 900 1800 3600 7200; do
  run conv_dt_$dt $R $S experiments/frontogenesis_pi0_sigma_nobreed.toml --dt $dt --out runs/conv_dt/dt$dt
done

# 3. Resolution convergence (Fig. 6) and timings vs N (#4): Nx = 2 Nz
for n in 8 12 18 24 36 48 64; do
  run conv_N_$((2*n*n)) $R $S experiments/frontogenesis_pi0_sigma_nobreed.toml --Nx $((2*n)) --Nz $n --out runs/conv_N/N$((2*n*n))
done
# 4. Incompressible comparison runs (same box, YC IC, breeding and resolutions)
bash scripts/incompressible_runs.sh
echo "=== $(date -u +%FT%TZ) all done"
