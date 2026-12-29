#!/usr/bin/env bash
# run.sh SET...: every system with these sets of errors, on 3,000 maps for each walking policy. Finished recordings are kept.
source "$(dirname "$(realpath "$0")")/../common.sh"
declare -A SETS=(
  [none]=$(errors 0 0 0 0 0.5 0 0 0)
  [all]=$(errors 0.033 0.0034 0.18 0 0.5 3 1.34 0.25)
  [still]=$(errors 0.033 0.0034 0.18 0 0.5 3 0 0)
  [drift]=$(errors 0.033 0.0034 0 0 0.5 0 0 0)
  [rays]=$(errors 0 0 0.18 0 0.5 3 0 0)
  [moving]=$CLEAR
  [missed]=$(errors 0 0 0 0.3 0.5 0 0 0)
  [rays_fast]=$(errors 0 0 0.18 0 0 3 0 0)
  [all_high]=$(errors 0.114 0.0063 0.36 0.3 0.5 6 1.72 0.4)
  [drift_high]=$(errors 0.114 0.0063 0 0 0.5 0 0 0)
  [rays_high]=$(errors 0 0 0.36 0.3 0.5 6 0 0)
  [moving_high]=$(errors 0 0 0 0 0.5 0 1.72 0.4)
)
for set in "$@"; do
  for s in 3 4 5; do
    for SYSTEM in original random memory close whole; do
      drive "$set-$SYSTEM" "$HERE/with_errors.py" "${SETS[$set]}"
    done
  done
done
python "$HERE/table.py"
say "error test done"
