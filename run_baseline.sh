#!/bin/sh
# Run the synthetic course experiment. Real imagery is not an input to this script.
set -eu

cd "$(dirname "$0")"
project=${GROUNDCOVER_ROOT:-/nfs_share/xiongyiran/ground-cover-segmentation}
python=${GROUNDCOVER_PYTHON:-python3}
model=$project/models/dinov3-vitl16-pretrain-sat493m
synthetic=$project/data/synthetic
audit=$project/data/synthetic_audit.json
run=${1:-$project/runs/baseline}
model_report=$project/runs/model_verification.json
mkdir -p "$project/runs"
exec 9>"$project/runs/.baseline-pipeline.lock"
flock -n 9 || { echo 'The baseline pipeline is already running.' >&2; exit 1; }

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
export PYTHONUNBUFFERED=1

if [ ! -f "$audit" ]; then
    "$python" -m groundcover audit --synthetic "$synthetic" --output "$audit"
fi

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    # Select one GPU, preferring unused devices; do not start on saturated GPUs.
    device=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits |
        awk -F ', *' '$2 >= 12000 && $3 <= 60 {print $1, $2, $3}' |
        sort -k3,3n -k2,2nr | awk 'NR == 1 {print $1}')
    if [ -z "$device" ]; then
        echo 'No GPU with at least 12 GB free and at most 60% utilization; no GPU job started.' >&2
        exit 1
    fi
    export CUDA_VISIBLE_DEVICES=$device
fi
echo "Using CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
if [ ! -f "$model_report" ]; then
    "$python" -m groundcover verify-model --model-dir "$model" --output "$model_report"
fi

if [ -f "$run/last.pt" ]; then
    set -- --resume
else
    set --
fi
"$python" -m groundcover train --model-dir "$model" --synthetic "$synthetic" --audit "$audit" \
    --batch-size "${BATCH_SIZE:-8}" --workers "${DATALOADER_WORKERS:-4}" --epochs "${EPOCHS:-1}" \
    --run "$run" "$@"
