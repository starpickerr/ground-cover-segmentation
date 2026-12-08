#!/bin/sh
# Reproduce the course configurations; exporting predictions never uploads them.
set -eu

usage() {
    cat <<'USAGE'
Usage: sh run_experiment.sh train <preset> [run-directory]
       sh run_experiment.sh infer-val|infer-test <preset> [run-directory] [checkpoint-name]

Presets:
  sat493m-multilayer-1ep  Course main experiment
  baseline               SAT last layer, 1 epoch
  linear-1ep-color       SAT last layer, 1 epoch with color augmentation
  linear-5ep             SAT last layer, 5 epochs
  linear-5ep-color       SAT last layer, 5 epochs with color augmentation
  linear-cosine-dice-10ep SAT last layer, 10-epoch optimization comparison
  sat493m-multilayer-conv-1ep SAT four-layer features with a 3x3 head
  sat493m-multilayer-gated-1ep SAT four-layer features with patch-wise gates
  sat493m-multilayer-additive-1ep Equal-parameter additive control for the gates
  lvd1689m-multilayer-1ep Optional pretrained-backbone comparison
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
run=${3:-$project/runs/$preset}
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
preset_file=
for config in experiments/*/"$preset"/preset.sh; do
    if [ ! -f "$config" ]; then
        printf 'Unknown preset: %s\n' "$preset" >&2
        exit 2
    fi
    if [ "$preset_file" ]; then
        printf 'More than one preset named %s\n' "$preset" >&2
        exit 2
    fi
    preset_file=$config
done

lr=0.001
lr_schedule=constant
weight_decay=0
dice_weight=0
snapshot_epochs=
. "$preset_file"

case "$action" in
    train)
        if [ "$#" -gt 3 ]; then
            usage >&2
            exit 2
        fi
        set -- train --backbone "$backbone" --head "$head" --run "$run" --epochs "$epochs" \
            --color-jitter "$color" --lr "$lr" --lr-schedule "$lr_schedule" \
            --weight-decay "$weight_decay" --dice-weight "$dice_weight"
        for epoch in $snapshot_epochs; do
            set -- "$@" --save-epoch "$epoch"
        done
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
        set -- infer --backbone "$backbone" --head "$head" --split "$split" \
            --images "$official/$split" --checkpoint "$run/$checkpoint" --output "$output"
        if [ "$split" = real_test ]; then
            set -- "$@" --rle-order C --sample-submission "$official/submission_template.csv"
        fi
        ;;
    *) usage >&2; exit 2 ;;
esac

exec "$python" -m groundcover "$@"
