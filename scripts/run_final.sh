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
"$RECSYS_PYTHON" -m RecSys.data.fetch --root "$DATA_ROOT"
if [ "$PROFILE" = full ]; then
    # Check every catalog before spending time training MovieLens. EASE is
    # explicitly requested below and must never fail by exhausting host RAM.
    "$RECSYS_PYTHON" - "$DATA_ROOT" <<'PY'
import sys
from pathlib import Path
from RecSys.data.benchmark import load_benchmark
from RecSys.experiments.resources import memory_plan, check_ease
for dataset in ['ml1m', 'amazon_beauty', 'lastfm']:
    matrix, _, _ = load_benchmark(Path(sys.argv[1]) / dataset, dataset)
    plan = memory_plan(matrix.shape, matrix.nnz)
    print(dataset, plan, flush=True)
    check_ease(plan)
PY
fi
for DATASET in ml1m amazon_beauty lastfm; do
    SPLIT=temporal
    if [ "$DATASET" = lastfm ]; then SPLIT=random; fi
    "$RECSYS_PYTHON" -m RecSys.main --split "$SPLIT" --sampling popularity \
        --dataset "$DATASET" --data "$DATA_ROOT/$DATASET" \
        --output "$OUTPUT_ROOT/$DATASET" --baselines EASE SVD_AE MultVAE LightFM "$@"
    "$RECSYS_PYTHON" -m RecSys.visualization.kt2 --input "$OUTPUT_ROOT/$DATASET"
done
"$RECSYS_PYTHON" -m RecSys.visualization.report --input "$OUTPUT_ROOT"
