#!/bin/sh
set -eu
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    printf 'Usage: %s DATA_ROOT NEW_OUTPUT_ROOT [subset|full]\n' "$0" >&2
    exit 2
fi
PROJECT_DIR=$(CDPATH= cd -P "$(dirname "$0")/.." && pwd)
DATA_ROOT=$1
OUTPUT_ROOT=$2
PROFILE=${3:-subset}
RECSYS_PYTHON=${RECSYS_PYTHON:-python3}
if [ -e "$OUTPUT_ROOT" ]; then
    printf 'Choose a new output root: %s\n' "$OUTPUT_ROOT" >&2
    exit 2
fi
export PYTHONPATH="$(dirname "$PROJECT_DIR")${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/recsys-mpl"
case "$PROFILE" in
    subset) set -- --max-users 240 --max-items 600 ;;
    full) set -- ;;
    *) printf 'Profile must be subset or full\n' >&2; exit 2 ;;
esac
"$RECSYS_PYTHON" -m RecSys.fetch_data --root "$DATA_ROOT"
for DATASET in ml1m yelp2018 lastfm; do
    "$RECSYS_PYTHON" -m RecSys.final_experiments \
        --dataset "$DATASET" --data "$DATA_ROOT/$DATASET" \
        --output "$OUTPUT_ROOT/$DATASET" --baselines EASE SVD_AE MultVAE LightFM "$@"
    "$RECSYS_PYTHON" -m RecSys.plot_kt2 --input "$OUTPUT_ROOT/$DATASET"
done
"$RECSYS_PYTHON" -m RecSys.final_report --input "$OUTPUT_ROOT"
