#!/bin/sh
# Reproduce the bounded full-cohort extension; protocols stay in separate runs.
set -eu
if [ "$#" -ne 2 ]; then
    printf 'Usage: %s DATA_ROOT NEW_OUTPUT_ROOT\n' "$0" >&2
    exit 2
fi
PROJECT_DIR=$(CDPATH= cd -P "$(dirname "$0")/.." && pwd)
DATA_ROOT=$1
OUTPUT_ROOT=$2
RECSYS_PYTHON=${RECSYS_PYTHON:-python3}
if [ -e "$OUTPUT_ROOT" ]; then
    printf 'Choose a new output root: %s\n' "$OUTPUT_ROOT" >&2
    exit 2
fi
export PYTHONPATH="$(dirname "$PROJECT_DIR")${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$RECSYS_PYTHON" -m RecSys.data.fetch --root "$DATA_ROOT"
"$RECSYS_PYTHON" -m RecSys.main \
    --split temporal --sampling popularity --dataset ml1m --data "$DATA_ROOT/ml1m" --output "$OUTPUT_ROOT/ml1m_controls" \
    --seeds 42 43 44 45 46 --suites hybrid natural stability crossfit sampling alpha \
    --baselines LightFM --lambdas 1 10 --zero-weights .0001 .005 .05 .2
"$RECSYS_PYTHON" -m RecSys.main \
    --split temporal --sampling popularity --dataset ml1m --data "$DATA_ROOT/ml1m" --output "$OUTPUT_ROOT/ml1m_neural" \
    --seeds 42 43 44 45 46 --suites robustness --baseline-only \
    --baselines MultVAE LightFM --noise-levels 0 .1 .2
"$RECSYS_PYTHON" -m RecSys.main \
    --split random --sampling popularity --dataset lastfm --data "$DATA_ROOT/lastfm" --output "$OUTPUT_ROOT/lastfm_robustness" \
    --seeds 42 43 44 45 46 --suites robustness --baselines SVD_AE MultVAE LightFM \
    --noise-levels 0 .1 .2 --lambdas 1 10 --zero-weights .005 .05
"$RECSYS_PYTHON" -m RecSys.main \
    --split temporal --sampling popularity --dataset amazon_beauty --data "$DATA_ROOT/amazon_beauty" --output "$OUTPUT_ROOT/amazon_beauty_focused" \
    --seeds 42 43 44 45 46 --suites robustness --methods unit gaussian \
    --baselines SVD_AE --noise-levels 0 .1 .2 --lambdas 1 10 --zero-weights .005 .05
"$RECSYS_PYTHON" -m RecSys.main \
    --split random --sampling popularity --dataset lastfm --data "$DATA_ROOT/lastfm" --output "$OUTPUT_ROOT/lastfm_controls" \
    --seeds 42 43 44 45 46 --suites stability crossfit floor sampling alpha \
    --baselines --lambdas 1 10 --zero-weights .0001 .005 .05 .2
"$RECSYS_PYTHON" -m RecSys.visualization.report --input "$OUTPUT_ROOT"
