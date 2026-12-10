#!/bin/sh
# Reproduce the course configurations; exporting predictions never uploads them.
set -eu

usage() {
    cat <<'USAGE'
Usage: sh run_experiment.sh train <preset> [run-directory]
       sh run_experiment.sh infer-val|infer-test <preset> [run-directory] [checkpoint-name]

Presets:
  unet-baseline         A: weak and strong views, supervised only
  unet-pixel            B: agreement over all valid pixels
  unet-boundary-pixel   C: agreement at the two endpoints of each valid boundary pair
  unet-boundary-margin  D: relative class-margin agreement on the same boundary pairs

  unet-style            A + S: train-only shallow feature style mixing
  unet-geometry         A + G: baseline head with a distance auxiliary task
  unet-multiscale       A + M: two-scale logits
  unet-multiscale-geometry A + M + G: two-scale logits with a distance auxiliary task

  smg-full              S + M + G
  smg-no-style          M + G
  smg-no-multiscale     S + G
  smg-no-geometry       S + M

Set CUDA_VISIBLE_DEVICES to exactly one GPU before starting.
USAGE
}

if [ "${1:-}" = --help ] || [ "${1:-}" = -h ]; then
    usage
    exit 0
fi
if [ "$#" -lt 2 ] || [ "$#" -gt 4 ]; then
    usage >&2
    exit 2
fi

project=${GROUNDCOVER_ROOT:-/nfs_share/xiongyiran/ground-cover-segmentation}
python=${GROUNDCOVER_PYTHON:-python3}
action=$1
preset=$2
case "$project" in
    /*) ;;
    *) project="$PWD/$project" ;;
esac
case "$preset" in unet-style) series=style-study-v1 ;; unet-multiscale*|unet-geometry) series=main-ablation-v1 ;; smg-*) series=smg-v1 ;; *) series=boundary-study-v1 ;; esac
run=${3:-$project/runs/scratch/$series/$preset}
checkpoint=${4:-best.pt}
case "$run" in
    /*) ;;
    *) run="$PWD/$run" ;;
esac
cd "$(dirname "$0")"
export GROUNDCOVER_ROOT="$project"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}

case "$preset" in
    ''|*[!a-z0-9-]*) printf 'Invalid preset name: %s\n' "$preset" >&2; exit 2 ;;
esac
preset_file=experiments/scratch/"$preset"/preset.sh
if [ ! -f "$preset_file" ]; then
    printf 'Unknown scratch preset: %s\n' "$preset" >&2
    exit 2
fi
components=
. "$preset_file"

case "$action" in
    train)
        if [ "$#" -gt 3 ]; then
            usage >&2
            exit 2
        fi
        set -- train --seed 42 --run "$run" --epochs 25 --batch-size 16 --workers 6 \
            --color-jitter 0.15 --lr 0.0003 --lr-schedule cosine \
            --weight-decay 0.0001 --dice-weight 0.25 \
            --save-epoch 5 --save-epoch 15 --save-epoch 25 --dual-views \
            --consistency-mode "$consistency_mode" --consistency-weight "$consistency_weight"
        if [ -n "$components" ]; then set -- "$@" --components "$components"; fi
        if [ -f "$run/last.pt" ]; then
            set -- "$@" --resume
        fi
        ;;
    infer-val|infer-test)
        split=real_${action#infer-}
        output="$run/$split"
        case "$checkpoint" in
            best.pt) ;;
            epoch-[0-9][0-9][0-9].pt)
                epoch=${checkpoint#epoch-}
                output="$run/eval-${epoch%.pt}/$split"
                ;;
            *) printf 'Expected best.pt or an epoch checkpoint name.\n' >&2; exit 2 ;;
        esac
        official="$project/data/kaggle/official"
        set -- infer --split "$split" \
            --images "$official/$split" --checkpoint "$run/$checkpoint" --output "$output"
        if [ "$split" = real_test ]; then
            set -- "$@" --rle-order C --sample-submission "$official/submission_template.csv"
        fi
        ;;
    *) usage >&2; exit 2 ;;
esac

exec "$python" -m groundcover "$@"
