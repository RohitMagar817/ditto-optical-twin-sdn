#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
if [[ -z "${NICT_DIR:-}" ]]; then
  if [[ -d "${PROJECT_DIR}/data/NICT_dataset_organized" ]]; then
    NICT_DIR="${PROJECT_DIR}/data/NICT_dataset_organized"
  else
    NICT_DIR="${HOME}/Documents/NICT_dataset_organized"
  fi
fi
ERICSSON_CSV="${ERICSSON_CSV:-${PROJECT_DIR}/data/SoftFailure_dataset.csv}"
TOPO_DIR="${TOPO_DIR:-${PROJECT_DIR}/data/topology_zoo}"

DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/generated_tasks}"
WEIGHTS_DIR="${WEIGHTS_DIR:-${PROJECT_DIR}/weights}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_DIR}/results}"

DITTO_URL="${DITTO_URL:-http://localhost:8080}"
TRAIN_RUNS="${TRAIN_RUNS:-30}"
BASELINE_RUNS="${BASELINE_RUNS:-10}"
EPOCHS="${EPOCHS:-40}"
LOC_WEIGHT="${LOC_WEIGHT:-0.85}"

cd "${PROJECT_DIR}"
if [[ -f "${PROJECT_DIR}/.venv_gnpy/bin/activate" ]]; then
  source "${PROJECT_DIR}/.venv_gnpy/bin/activate"
elif [[ -f "${PROJECT_DIR}/.venv/bin/activate" ]]; then
  source "${PROJECT_DIR}/.venv/bin/activate"
fi

mkdir -p "${WEIGHTS_DIR}" \
         "${RESULTS_DIR}/training" \
         "${RESULTS_DIR}/baselines" \
         "${RESULTS_DIR}/real_world_eval" \
         "${RESULTS_DIR}/gnpy_benchmark_global_norm" \
         "${RESULTS_DIR}/uncertainty_calibration" \
         "${RESULTS_DIR}/sdn_evaluation"

LOG_FILE="${RESULTS_DIR}/pipeline.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

log_stage() {
  echo ""
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

log_stage "Pre-flight invariant check (loc_weight=${LOC_WEIGHT})"
python scripts/check_invariants.py
python3 -c "
import importlib.metadata, torch, gnpy, torch_geometric
from models.gnn_maml import FEATURE_DIM, NUM_DYNAMIC_FEATURES
assert torch.cuda.is_available(), 'CUDA GPU not available!'
print(f'GPU={torch.cuda.get_device_name(0)} | PyTorch={torch.__version__} | GNpy={importlib.metadata.version(\"gnpy\")} | PyG={torch_geometric.__version__} | FEATURE_DIM={FEATURE_DIM} (dyn={NUM_DYNAMIC_FEATURES})')
"

TRAIN_FILE="${DATA_DIR}/train/optical_maml_train.jsonl"
VAL_FILE="${DATA_DIR}/val/optical_maml_val.jsonl"
TEST_FILE="${DATA_DIR}/test/optical_maml_test.jsonl"

if [[ -s "${TRAIN_FILE}" && -s "${VAL_FILE}" && -s "${TEST_FILE}" ]]; then
  log_stage "[1/8] Reusing existing Topology Zoo datasets in ${DATA_DIR}"
else
  log_stage "[1/8] Generating Topology Zoo datasets (train=1000, val=200, test=200) into ${DATA_DIR}"
  mkdir -p "${DATA_DIR}"
  python data_generation/generate_tasks.py \
    --mode train --tasks 1000 --samples 100 --workers 14 \
    --topologies_dir "${TOPO_DIR}" --output_dir "${DATA_DIR}"

  python data_generation/generate_tasks.py \
    --mode val --tasks 200 --samples 100 --workers 14 \
    --topologies_dir "${TOPO_DIR}" --output_dir "${DATA_DIR}"

  python data_generation/generate_tasks.py \
    --mode test --tasks 200 --samples 100 --workers 14 \
    --topologies_dir "${TOPO_DIR}" --output_dir "${DATA_DIR}"
fi

for MODE in receiver_only sparse_opm_3link sparse_opm_2link full; do
  log_stage "[2/8] Training ${TRAIN_RUNS}-run TemporalGNN-MAML [${MODE}] (${EPOCHS} epochs)"
  mkdir -p "${WEIGHTS_DIR}/${MODE}"
  python training/train_maml.py \
    --train_file "${TRAIN_FILE}" \
    --val_file "${VAL_FILE}" \
    --test_file "${TEST_FILE}" \
    --telemetry_mask_mode "${MODE}" \
    --norm_mode global_nominal \
    --split_by_topology \
    --num_runs "${TRAIN_RUNS}" \
    --epochs "${EPOCHS}" \
    --inner_lr 0.015 \
    --inner_steps 2 \
    --inner_steps_eval 5 \
    --loc_weight "${LOC_WEIGHT}" \
    --q_query 5 \
    --max_test_tasks 200 \
    --device cuda \
    --output_dir "${WEIGHTS_DIR}/${MODE}" \
    --history_file "${RESULTS_DIR}/training/${MODE}_30runs_history.json"
done

log_stage "[3/8] Evaluating ${BASELINE_RUNS}-run baselines across observability modes"
python scripts/eval_baselines.py \
  --train_file "${TRAIN_FILE}" \
  --test_file "${TEST_FILE}" \
  --weights_root "${WEIGHTS_DIR}" \
  --modes receiver_only sparse_opm_3link sparse_opm_2link full \
  --num_runs "${BASELINE_RUNS}" \
  --max_train_tasks 1000 \
  --erm_epochs 8 \
  --max_test_tasks 200 \
  --output_dir "${RESULTS_DIR}/baselines"

if [[ -d "${NICT_DIR}" ]]; then
  log_stage "[4/8] Evaluating NICT testbed dataset"
  for MODE in receiver_only sparse_opm_3link sparse_opm_2link; do
    python training/eval_nict.py \
      --nict_dir "${NICT_DIR}" \
      --weights_path "${WEIGHTS_DIR}/${MODE}/best_meta_model.pt" \
      --telemetry_mask_mode "${MODE}" \
      --num_runs 10 --k_shots 0 1 3 5 --device cuda \
      --output_report "${RESULTS_DIR}/real_world_eval/nict_${MODE}_all8_report.json" \
      --output_csv "${RESULTS_DIR}/real_world_eval/nict_${MODE}_all8_summary.csv"
  done

  python training/eval_nict.py \
    --nict_dir "${NICT_DIR}" \
    --weights_path "${WEIGHTS_DIR}/full/best_meta_model.pt" \
    --telemetry_mask_mode full \
    --fuse_888_old_multimonitor \
    --num_runs 10 --k_shots 0 1 3 5 --device cuda \
    --output_report "${RESULTS_DIR}/real_world_eval/nict_full_mon_report.json" \
    --output_csv "${RESULTS_DIR}/real_world_eval/nict_full_mon_summary.csv"
else
  log_stage "[4/8] Skipping NICT evaluation (${NICT_DIR} not found; third-party dataset)"
fi

log_stage "[5/8] Evaluating Ericsson SPO 1400 commercial DWDM dataset"
python training/eval_ericsson.py \
  --csv_path "${ERICSSON_CSV}" \
  --weights_path "${WEIGHTS_DIR}/full/best_meta_model.pt" \
  --num_runs 30 --k_shots 0 1 3 5 --device cuda \
  --output_report "${RESULTS_DIR}/real_world_eval/ericsson_spo1400_full30_report.json"

log_stage "[6/8] Benchmarking analytical twin against GNpy 3.0.1"
python scripts/bench_gnpy.py \
  --require_native_gnpy \
  --gnpy_nf_offset_db 0.0 \
  --pure_native_gnpy_ml \
  --num_gnpy_tasks 40 \
  --num_runs 10 \
  --nict_dir "${NICT_DIR}" \
  --weights_root "${WEIGHTS_DIR}" \
  --output_dir "${RESULTS_DIR}/gnpy_benchmark_global_norm"

log_stage "[7/8] Running MC-dropout uncertainty calibration"
python scripts/eval_uncertainty.py \
  --test_tasks "${TEST_FILE}" \
  --val_tasks "${VAL_FILE}" \
  --weights_root "${WEIGHTS_DIR}" \
  --mc_samples 20 --mc_dropout_p 0.1 --max_tasks 200 --q_query 10 \
  --output_json "${RESULTS_DIR}/uncertainty_calibration/mc_dropout_calibration.json"

log_stage "[8/8] Running live Eclipse Ditto SDN closed-loop evaluation"
DITTO_HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" -H "x-ditto-pre-authenticated: nginx:ditto" "${DITTO_URL}/api/2/things" || echo "000")
if [[ "${DITTO_HTTP_CODE}" == "200" || "${DITTO_HTTP_CODE}" == "400" ]]; then
  SDN_TRANSPORT="http"
  echo "Live Eclipse Ditto HTTP :8080 verified (status=${DITTO_HTTP_CODE})."
else
  echo "ERROR: Live Eclipse Ditto HTTP :8080 is unreachable (status=${DITTO_HTTP_CODE}). Start docker compose first."
  exit 1
fi

for MODE in receiver_only sparse_opm_3link sparse_opm_2link full; do
  echo "Running live SDN [continental_6hop | ${MODE} | transport=${SDN_TRANSPORT}]"
  python scripts/eval_sdn.py \
    --mode montecarlo --num_runs 50 \
    --topology continental_6hop \
    --transport "${SDN_TRANSPORT}" \
    --ditto_url "${DITTO_URL}" \
    --weights_path "${WEIGHTS_DIR}/${MODE}/best_meta_model.pt" \
    --telemetry_mask_mode "${MODE}" \
    --localization_source gnn \
    --mc_dropout_p 0.1 --mc_samples 20 \
    --output_report "${RESULTS_DIR}/sdn_evaluation/sdn_live_ditto_50runs_continental_6hop_${MODE}_gnn.json"
done

log_stage "Post-run result check"
python scripts/check_results.py --results_dir "${RESULTS_DIR}"

log_stage "Pipeline completed. Outputs saved under ${RESULTS_DIR}"
