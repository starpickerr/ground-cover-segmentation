#!/bin/sh
# Run the randomly initialized, single-GPU baseline.
set -eu
exec sh "$(dirname "$0")/run_experiment.sh" train unet-baseline "$@"
