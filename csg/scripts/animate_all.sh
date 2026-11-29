#!/usr/bin/env bash
# Every animation of the two main runs, as high-resolution MP4s in the run directories:
#   cells and centroids coloured by v (meridional), u (zonal) and theta' (temperature perturbation), and the seeds (one
#   colour), for both models, plus the source-density anomaly sigma_anom of the compressible run (15 animations).
# The two models share colour ranges (--match), so their animations compare directly; everything therefore starts once
# both runs have finished (summary.json is written last), and it can be launched before that. JOBS animations run at
# a time under nice, so the simulations keep priority. Logs: runs/animation_logs/.
#
#   cd ~/Codes/2DCompressibleSG/csg && bash scripts/animate_all.sh
#   JOBS=8 bash scripts/animate_all.sh                      # more at a time (default 4)
#   COMP=runs/main_N10368 INC=runs/inc_main_N10368 EXTRA="--days 0 12.5" bash scripts/animate_all.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
JOBS=${JOBS:-4}
export COMP=${COMP:-runs/main_N10368} INC=${INC:-runs/inc_main_N10368} EXTRA=${EXTRA:-}
export LOGS=runs/animation_logs
mkdir -p "$LOGS"
for r in "$COMP" "$INC"; do
    [ -f "$r/summary.json" ] || echo "$(date '+%H:%M') waiting for $r to finish (its summary.json)"
done

one() {   # run what field ("-" for the seeds, which are drawn in one colour)
    local run=$1 what=$2 field=$3 other args=()
    [ "$run" = "$COMP" ] && other=$INC || other=$COMP
    until [ -f "$COMP/summary.json" ] && [ -f "$INC/summary.json" ]; do sleep 60; done
    [ "$field" != - ] && args=(--field "$field")
    [ "$field" != - ] && [ "$field" != sigma_anom ] && args+=(--match "$other")
    local log=$LOGS/$(basename "$run")_${what}$([ "$field" != - ] && echo "_$field").log
    if nice -n 10 python scripts/animate.py "$run" --what "$what" "${args[@]}" $EXTRA > "$log" 2>&1; then
        echo "$(date '+%H:%M') done    $(tail -n 1 "$log" | sed 's/^wrote //')"
    else
        echo "$(date '+%H:%M') FAILED  $run $what $field (see $log)"
    fi
}
export -f one

{
    for run in "$COMP" "$INC"; do
        for what in cells centroids; do
            for field in v u theta; do echo "$run $what $field"; done
        done
        echo "$run seeds -"
        [ "$run" = "$COMP" ] && echo "$run cells sigma_anom"
    done
} | xargs -P "$JOBS" -L 1 bash -c 'one "$0" "$1" "$2"'
echo "$(date '+%H:%M') all animations finished; logs in $LOGS"
