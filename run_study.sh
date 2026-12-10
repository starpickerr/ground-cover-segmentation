#!/bin/sh
# Train the selected fixed course runs, then evaluate; never upload predictions.
set -eu

project=${GROUNDCOVER_ROOT:-/nfs_share/xiongyiran/ground-cover-segmentation}
python=${GROUNDCOVER_PYTHON:-python3}
score_python=${GROUNDCOVER_SCORE_PYTHON:-$python}
case "$project" in
    /*) ;;
    *) project="$PWD/$project" ;;
esac
series=boundary-study-v1
presets="unet-baseline unet-pixel unet-boundary-pixel unet-boundary-margin"
if [ "${1:-}" = --main-ablation ]; then
    shift
    series=main-ablation-v1
    presets="unet-multiscale unet-multiscale-geometry"
elif [ "${1:-}" = --geometry-control ]; then
    shift
    series=main-ablation-v1
    presets=unet-geometry
elif [ "${1:-}" = --style-control ]; then
    shift
    series=style-study-v1
    presets=unet-style
fi
study=${1:-$project/runs/scratch/$series}
case "$study" in
    /*) ;;
    *) study="$PWD/$study" ;;
esac
test "$#" -le 1 || { printf 'Usage: sh run_study.sh [--main-ablation|--geometry-control|--style-control] [study-directory]\n' >&2; exit 2; }
: "${CUDA_VISIBLE_DEVICES:?Select one idle GPU with CUDA_VISIBLE_DEVICES first}"
case "$CUDA_VISIBLE_DEVICES" in *,*) printf 'Only one GPU is permitted.\n' >&2; exit 2 ;; esac

cd "$(dirname "$0")"
export GROUNDCOVER_ROOT="$project"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
export PYTHONUNBUFFERED=1
mkdir -p "$study"
exec 9>"$study/.series.lock"
flock -n 9 || { printf 'This study is already running.\n' >&2; exit 1; }

for preset in $presets; do
    printf 'Training %s at %s\n' "$preset" "$(date -Is)"
    sh run_experiment.sh train "$preset" "$study/$preset" >>"$study/$preset.log" 2>&1
done

# Compare the same illumination stress on A without retraining or resubmitting it.
if [ "$series" = main-ablation-v1 ]; then
    baseline="$project/runs/scratch/boundary-study-v1/unet-baseline"
    if [ -f "$baseline/best.pt" ] && [ ! -f "$baseline/illumination_stress.json" ]; then
        "$python" -m groundcover evaluate --checkpoint "$baseline/best.pt" --stress --batch-size 16 --workers 6 \
            --output "$baseline/illumination_stress.json" >>"$study/baseline-eval.log" 2>&1
    fi
fi

# Start any real-image work only after all hyperparameters and checkpoints are fixed.
for preset in $presets; do
    run="$study/$preset"
    printf 'Evaluating %s at %s\n' "$preset" "$(date -Is)"
    if [ ! -f "$run/illumination_stress.json" ]; then
        "$python" -m groundcover evaluate --checkpoint "$run/best.pt" --stress --batch-size 16 --workers 6 \
            --output "$run/illumination_stress.json" >>"$study/$preset.log" 2>&1
    fi
    for split in val test; do
        if [ ! -f "$run/real_$split/inference.json" ]; then
            sh run_experiment.sh "infer-$split" "$preset" "$run" >>"$study/$preset.log" 2>&1
        fi
    done
    "$score_python" -m groundcover.kaggle_submission check --csv "$run/real_test/submission.csv" \
        --config "$run/config.json" --ledger "$study/submission_checks" >>"$study/$preset.log" 2>&1
done
printf 'Training and local validation finished at %s\n' "$(date -Is)"
