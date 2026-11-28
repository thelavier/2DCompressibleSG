#!/usr/bin/env bash
# Incompressible comparison runs (same box, IC, breeding and resolutions as the compressible ones). Restartable.
#   bash scripts/incompressible_runs.sh   (SYNC_DIR as in all_runs.sh)
set -uo pipefail
cd "$(dirname "$0")/.."
R=${PYTHON:-python3}; S=scripts/run_incompressible.py
mkdir -p runs
run() {
  local name=$1; shift
  echo "=== $(date -u +%FT%TZ) $name"
  if "$@" > "runs/$name.log" 2>&1; then echo "    done"; else echo "$name" >> runs/FAILED; echo "    FAILED (runs/$name.log)"; fi
  [ -n "${SYNC_DIR:-}" ] && mkdir -p "$SYNC_DIR" && cp -r runs/. "$SYNC_DIR"/
}
# main comparison run: N = 2592, dt = 30 min, breeding to 3 m/s, then 11 days
run incompressible $R $S --out runs/incompressible
# timings and resolution convergence vs N, no breeding (as conv_N for the compressible model)
for n in 8 12 18 24 36 48 64; do
  run inc_N_$((2*n*n)) $R $S --Nx $((2*n)) --Nz $n --max_v 0 --out runs/inc_N/N$((2*n*n))
done
echo "=== $(date -u +%FT%TZ) all done"
