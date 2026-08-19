#!/bin/bash
# Seed-1 second-instance replication runner (PREDECLARED:
# docs/SECOND_INSTANCE_REPLICATION_SPEC.md). Mirrors the validated seed-0 O/O
# pipeline EXACTLY; the only changes are instance-dependent paths/names.
# Usage:
#   ./d1_repl_run.sh all     # run every phase in order (the 9-11h run)
#   ./d1_repl_run.sh <N>     # run a single phase N (see PHASES below)
set -euo pipefail
source /home/kaveesh/miniconda3/etc/profile.d/conda.sh
conda activate abs
export LD_LIBRARY_PATH=/home/kaveesh/miniconda3/envs/abs/lib

# ---------------- instance / path constants (explicit per spec) ----------------
INSTANCE="seed1"
RUN_NAME="08_13_12-55-59_baseline_agile_seed1"
CHECKPOINT="2000"
AGILE_SHA_PREFIX="039e88a3"
DATA_ROOT="/home/kaveesh/New/experiments/ABS/data_s1_diag"
EVAL_ROOT="${DATA_ROOT}/eval"
LOGS_DIR="/home/kaveesh/New/experiments/ABS/logs_smoke"
SCRIPTS="/home/kaveesh/New/experiments/ABS/scripts_smoke"
LEGGED="/home/kaveesh/New/experiments/ABS/repo/training/legged_gym"
OO_TAG="d1_off_l1e-3_s21_s1"
OO_FIT_OUT="d2_fit_oo_s1"
SANITY_TAG="d1_off_sanity_s1"
RA_FILE="${LEGGED}/logs/go1_pos_rough/exported/RA/${RUN_NAME}model_${CHECKPOINT}_ra.pt"
PROV="${LOGS_DIR}/repl_s1_provenance.txt"

mkdir -p "${DATA_ROOT}" "${EVAL_ROOT}" "${LOGS_DIR}"

PY="python"
export INSTANCE DATA_ROOT
unset RA_SHA  # recomputed below after RA training

record() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${PROV}"; }

require_ra() {
  if [[ ! -f "${RA_FILE}" ]]; then
    echo "ERROR: seed-1 RA not found at ${RA_FILE} (run phase 1 first)" >&2
    exit 1
  fi
  export RA_SHA="$(sha256sum "${RA_FILE}" | cut -d' ' -f1)"
}

phase1_ra_training() {
  record "PHASE 1 RA training (official loop, seed-1 C2000)"
  cd "${LEGGED}"
  ${PY} legged_gym/scripts/testbed.py --task=go1_pos_rough --num_envs=1000 \
    --headless --load_run=${RUN_NAME} --checkpoint=${CHECKPOINT} \
    --trainRA --seed=1 > "${LOGS_DIR}/ra_train_seed1_c2000.log" 2>&1
  require_ra
  record "  seed-1 RA SHA ${RA_SHA}"
}

# Memory-safe SIGTERM cutoff for diag collection (user-approved 2026-08-18:
# seed-0 pools were SIGTERM-saved mid-run; full 135k-iteration loop OOMs on the
# 16 GB box). Targets = verified seed-0 depths:
#   diag_iid_s21_off 71,044 / diag_iid_s22_off 103,013
#   diag_s5_s21 6,716 / diag_s5_s22 6,753 / diag_iid_s21 6,421
# The collector's SIGTERM handler saves the accumulated pool and exits 0.
collect_with_cutoff() {
  local seed=$1 target=$2 out=$3 log=$4 shift=$5
  local py_pid blocks=0 rc=0
  if [[ -f "${out}" ]]; then
    record "  ${log##*/}: SKIP (pool exists; not re-collected)"
  else
    env RECOVERY_OFF=1 SHIFT=${shift} EVAL_SEED=${seed} OUT=${out} \
      ${PY} "${SCRIPTS}/s5_diag_run.py" --task=go1_pos_rough \
      --num_envs=1000 --headless --load_run=${RUN_NAME} --checkpoint=${CHECKPOINT} \
      --testRA --seed=${seed} > "${log}" 2>&1 &
    py_pid=$!
    while kill -0 ${py_pid} 2>/dev/null; do
      blocks=$(grep -c "========= Episode " "${log}" 2>/dev/null || true)
      if [[ ${blocks} -ge ${target} ]]; then
        kill -TERM ${py_pid}
        break
      fi
      sleep 5
    done
    wait ${py_pid} || rc=$?
    [[ ${rc} -ne 0 ]] && { echo "ERROR: s${seed} ${shift} collector exited rc=${rc}" >&2; return ${rc}; }
    record "  ${log##*/}: SIGTERM cutoff at block ${blocks} (target ${target}); SHA $(sha256sum "${out}" | cut -d' ' -f1)"
  fi
  python3 - "${out}" "${target}" "${seed}" "${shift}" <<'PYEOF'
import sys, torch
d = torch.load(sys.argv[1], map_location="cpu")
n = int(d["n_steps"])
print("  %s_s%s: n_steps = %d  rows = %s" % (sys.argv[4], sys.argv[3], n, tuple(d["v_pred"].shape)))
assert n >= int(sys.argv[2]), "saved depth %d < target %s" % (n, sys.argv[2])
PYEOF
}

phase2_off_iid_diags() {
  record "PHASE 2 recovery-OFF IID diags (replay sources, seeds 21/22)"
  collect_with_cutoff 21 71044 \
    "${DATA_ROOT}/diag_iid_s21_off.pt" "${LOGS_DIR}/diag_iid_s21_off_s1.log" iid
  collect_with_cutoff 22 103013 \
    "${DATA_ROOT}/diag_iid_s22_off.pt" "${LOGS_DIR}/diag_iid_s22_off_s1.log" iid
}

phase3_calibration_diags() {
  record "PHASE 3 calibration/probe diags (S5 + IID ACTIVE, seeds 21/22)"
  collect_with_cutoff 21 6716 \
    "${DATA_ROOT}/diag_s5_s21.pt" "${LOGS_DIR}/diag_s5_s21_s1.log" s5_goal_distance
  collect_with_cutoff 22 6753 \
    "${DATA_ROOT}/diag_s5_s22.pt" "${LOGS_DIR}/diag_s5_s22_s1.log" s5_goal_distance
  collect_with_cutoff 21 6421 \
    "${DATA_ROOT}/diag_iid_s21.pt" "${LOGS_DIR}/diag_iid_s21_s1.log" iid
}

phase4_replay_build() {
  record "PHASE 4 OFF replay build (2M tuples, seeds 21/22 only)"
  RECOVERY_OFF=1 ${PY} "${SCRIPTS}/d1_replay_build.py" \
    > "${LOGS_DIR}/replay_build_s1.log" 2>&1
  record "  replay_iid_2m_off.pt SHA $(sha256sum "${DATA_ROOT}/replay_iid_2m_off.pt" | cut -d' ' -f1)"
}

phase5_sanity_adapt() {
  require_ra
  record "PHASE 5 sanity adaptation (2,000 steps, SANITY=1)"
  ADAPT_SEED=21 ROUND=1 LAMBDA=1e-3 ROUND_STEPS=2000 NUM_ENVS=1000 \
    RUN_TAG=${SANITY_TAG} SANITY=1 RECOVERY_OFF=1 REPLAY_PATH="${DATA_ROOT}/replay_iid_2m_off.pt" \
    PROBE_IID="${DATA_ROOT}/diag_iid_s21.pt" PROBE_S5="${DATA_ROOT}/diag_s5_s21.pt" \
    ${PY} "${SCRIPTS}/d1_adapt_run.py" --task=go1_pos_rough --num_envs=1000 \
    --headless --load_run=${RUN_NAME} --checkpoint=${CHECKPOINT} \
    --trainRA --testRA --seed=21 > "${LOGS_DIR}/d1_off_sanity_s1.log" 2>&1
  record "  sanity manifest ${LOGS_DIR}/d1_off_sanity_s1.log"
}

phase6_adaptation() {
  require_ra
  record "PHASE 6 O/O adaptation (3 x 45,000 steps, seed 21, lambda 1e-3)"
  for r in 1 2 3; do
    ADAPT_SEED=21 ROUND=${r} LAMBDA=1e-3 ROUND_STEPS=45000 NUM_ENVS=1000 \
      RUN_TAG=${OO_TAG} SANITY=0 RECOVERY_OFF=1 \
      REPLAY_PATH="${DATA_ROOT}/replay_iid_2m_off.pt" \
      PROBE_IID="${DATA_ROOT}/diag_iid_s21.pt" PROBE_S5="${DATA_ROOT}/diag_s5_s21.pt" \
      ${PY} "${SCRIPTS}/d1_adapt_run.py" --task=go1_pos_rough --num_envs=1000 \
      --headless --load_run=${RUN_NAME} --checkpoint=${CHECKPOINT} \
      --trainRA --testRA --seed=21 > "${LOGS_DIR}/d1_off_l1e-3_s21_s1_round${r}.log" 2>&1
    record "  round ${r} complete"
  done
  OO_ROUND3="${LEGGED}/logs/go1_pos_rough/exported/RA_adapt/${OO_TAG}/${OO_TAG}_round3_full.pt"
  record "  O/O round-3 SHA $(sha256sum "${OO_ROUND3}" | cut -d' ' -f1)"
}

phase7_fit() {
  require_ra
  record "PHASE 7 D2a threshold fit (calibration seeds 21/22 only)"
  OO_TAG=${OO_TAG} OO_FIT_OUT=${OO_FIT_OUT} \
    ${PY} "${SCRIPTS}/d1_decision_fit.py" > "${LOGS_DIR}/d1_fit_oo_s1.log" 2>&1
  TAU="$(python3 -c "import json;print(json.load(open('${LEGGED}/logs/go1_pos_rough/exported/RA_adapt/${OO_FIT_OUT}/d2a_tau_oo.json'))['tau'])")"
  record "  seed-1 fitted tau ${TAU}"
}

phase8_evals() {
  require_ra
  OO_ROUND3="${LEGGED}/logs/go1_pos_rough/exported/RA_adapt/${OO_TAG}/${OO_TAG}_round3_full.pt"
  TAU="$(python3 -c "import json;print(json.load(open('${LEGGED}/logs/go1_pos_rough/exported/RA_adapt/${OO_FIT_OUT}/d2a_tau_oo.json'))['tau'])")"
  record "PHASE 8 held-out evals (18: A x6, Coff x6, Ctau x6; seeds 23/24/25)"

  validate_eval_artifact() {
    local label=$1
    python3 - <<PYEOF
import torch
out = "${EVAL_ROOT}/${label}.pt"
d = torch.load(out, map_location="cpu")
req = {"ra_obs","v_pred","recovery","collision","goal_dist","dones"}
keys_ok = req.issubset(d.keys())
finite = all(torch.isfinite(x.float()).all() for k, x in d.items() if torch.is_tensor(x))
print("CHECK:", out, "keys_ok=", keys_ok, "finite=", finite, "n_steps=", d.get("n_steps"))
assert keys_ok and finite
PYEOF
  }

  run_eval() {
    local label=$1
    shift
    local rc=0
    timeout 420 "$@" > "${LOGS_DIR}/eval_s1_${label}.log" 2>&1 || rc=$?
    if [[ ${rc} -eq 124 ]]; then
      record "  ${label}: rc=124 (expected 420 s SIGTERM-save)"
    elif [[ ${rc} -ne 0 ]]; then
      echo "ERROR: eval ${label} failed rc=${rc}" >&2
      exit ${rc}
    fi
    validate_eval_artifact "${label}"
    record "  ${label}: artifact saved + schema/finite OK"
  }

  for shift in iid s5_goal_distance; do
    for s in 23 24 25; do
      # frozen reference (per-step switch)
      ARM=A SHIFT=${shift} EVAL_SEED=${s} OUT="${EVAL_ROOT}/A_${shift}_s${s}.pt" \
        run_eval "A_${shift}_s${s}" ${PY} "${SCRIPTS}/d1_eval_run.py" --task=go1_pos_rough \
        --num_envs=1000 --headless --load_run=${RUN_NAME} --checkpoint=${CHECKPOINT} \
        --testRA --seed=${s}
      # O/O per-step
      ARM=C RA_OVERRIDE="${OO_ROUND3}" SHIFT=${shift} EVAL_SEED=${s} \
        OUT="${EVAL_ROOT}/Coff_${shift}_s${s}.pt" \
        run_eval "Coff_${shift}_s${s}" ${PY} "${SCRIPTS}/d1_eval_run.py" --task=go1_pos_rough \
        --num_envs=1000 --headless --load_run=${RUN_NAME} --checkpoint=${CHECKPOINT} \
        --testRA --seed=${s}
      # O/O fitted-threshold
      ARM=C RULE=tau D2_TAU=${TAU} RA_OVERRIDE="${OO_ROUND3}" SHIFT=${shift} EVAL_SEED=${s} \
        OUT="${EVAL_ROOT}/Ctau_${shift}_s${s}.pt" \
        run_eval "Ctau_${shift}_s${s}" ${PY} "${SCRIPTS}/d1_decision_eval_run.py" --task=go1_pos_rough \
        --num_envs=1000 --headless --load_run=${RUN_NAME} --checkpoint=${CHECKPOINT} \
        --testRA --seed=${s}
    done
  done
}

phase9_analyze() {
  require_ra
  record "PHASE 9 replication gates (G1/G2/G3)"
  ${PY} "${SCRIPTS}/d1_repl_analyze.py" > "${LOGS_DIR}/d1_repl_analyze_s1.log" 2>&1
  record "  analysis log ${LOGS_DIR}/d1_repl_analyze_s1.log"
}

PHASES=(phase1_ra_training phase2_off_iid_diags phase3_calibration_diags \
        phase4_replay_build phase5_sanity_adapt phase6_adaptation \
        phase7_fit phase8_evals phase9_analyze)

if [[ $# -ne 1 ]]; then
  echo "usage: $0 all | 1..9" >&2
  exit 2
fi
if [[ "$1" == "all" ]]; then
  for p in "${PHASES[@]}"; do ${p}; done
elif [[ "$1" =~ ^[1-9]$ ]]; then
  idx=$((10#$1 - 1))
  ${PHASES[$idx]}
else
  echo "usage: $0 all | 1..9" >&2
  exit 2
fi
record "RUN COMPLETE (phase ${1})"
