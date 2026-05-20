#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-/proj-tango-pvc/users/liujun/mengjunjie/kaggle_data}"
MODEL_PATH="${MODEL_PATH:-/proj-tango-pvc/users/liujun/mengjunjie/model/Qwen3-4b}"
OUTPUT_DIR="${OUTPUT_DIR:-${DATA_DIR}/baseline_output_sft_3class}"
LOG_DIR="${LOG_DIR:-${DATA_DIR}/logs}"
RUN_NAME="${RUN_NAME:-sft3_full_$(date +%Y%m%d_%H%M%S)}"
LOG_FILE="${LOG_DIR}/${RUN_NAME}.log"

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

CONDA_PREFIX="${CONDA_PREFIX:-/proj-tango-pvc/users/liujun/mengjunjie/miniconda3/envs/agentevolver}"
PYTHON_BIN="${PYTHON_BIN:-${CONDA_PREFIX}/bin/python}"
ACCELERATE_BIN="${ACCELERATE_BIN:-${CONDA_PREFIX}/bin/accelerate}"
export PATH="${CONDA_PREFIX}/bin:${PATH}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
cd "${DATA_DIR}"

export RUN_NAME
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

{
  echo "run_name=${RUN_NAME}"
  echo "started_at=$(date -Is)"
  echo "model_path=${MODEL_PATH}"
  echo "data_dir=${DATA_DIR}"
  echo "output_dir=${OUTPUT_DIR}"
  echo "log_file=${LOG_FILE}"
  nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

  "${ACCELERATE_BIN}" launch \
    --num_machines 1 \
    --num_processes 8 \
    --mixed_precision bf16 \
    --dynamo_backend no \
    "${DATA_DIR}/baseline_sft.py" \
    --model-path "${MODEL_PATH}" \
    --data-dir "${DATA_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --run-name "${RUN_NAME}" \
    --max-length 1536 \
    --per-device-train-batch-size 4 \
    --per-device-eval-batch-size 8 \
    --gradient-accumulation-steps 1 \
    --epochs 2 \
    --learning-rate 1e-5 \
    --warmup-ratio 0.05 \
    --weight-decay 0.01 \
    --label-smoothing 0.02 \
    --num-workers 4

  echo "finished_at=$(date -Is)"
} 2>&1 | tee "${LOG_FILE}"
