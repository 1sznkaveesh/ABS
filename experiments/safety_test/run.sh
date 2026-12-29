#!/usr/bin/env bash
# run.sh train|judge|drive|equal|still: train the safety networks, see how early they warn (limits.json), and let them
# drive at the threshold of ABS (moving.json), at equal alarms, and where nothing moves. What is finished is kept.
source "$(dirname "$(realpath "$0")")/../common.sh"
MOST_IMPORTANT=("truth whole Adam" "past whole Adam" "now whole Adam")
for s in 3 4 5; do
  export OUT=$HERE/networks_seed$s NETWORKS=$HERE/networks_seed$s.pt
  case $1 in
    train)
      rm -f "${OUT}_official_best.pt"      # from a run that was stopped; a finished one has it in $OUT.pt too
      EVAL_SEED=$s STEPS=135000 simulate "$OUT.pt" "$HERE/learn.py" train --trainRA
      ;;
    judge)
      ORIGINAL=$(echo "$WALKING"/exported/RA/*_agile10k_seed"$s"model_10000_ra.pt) EVAL_SEED=71 STEPS=3000 \
        simulate "${OUT}_judged.npz" "$HERE/learn.py" judge --trainRA
      ;;
    drive)
      names=$(python -c "import torch; print(*torch.load('$OUT.pt', map_location='cpu'), sep='\n')")
      mapfile -t names <<< "$names"
      for NETWORK in "${names[@]}"; do
        export NETWORK LIMIT=-0.05
        drive "moving-$(file_name "$NETWORK")" "$HERE/drive.py" "$CLEAR"
      done
      ;;
    equal)
      for NETWORK in "${MOST_IMPORTANT[@]}" "now step SGD" "now original"; do
        LIMIT=$(limit "$HERE" $s "$NETWORK")
        export NETWORK LIMIT
        drive "equal-$(file_name "$NETWORK")" "$HERE/drive.py" "$CLEAR"
      done
      ;;
    still)
      for NETWORK in "${MOST_IMPORTANT[@]}"; do
        export NETWORK LIMIT=-0.05
        drive "still-$(file_name "$NETWORK")" "$HERE/drive.py" "$STILL"
      done
      ;;
    *) echo "unknown step $1"; exit 1 ;;
  esac
done
case $1 in
  judge) python "$HERE/judged.py" ;;
  drive) python "$HERE/driven.py" moving ;;
  equal | still) python "$HERE/driven.py" "$1" ;;
esac
say "$1 done"
