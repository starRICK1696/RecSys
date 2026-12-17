#!/bin/sh
# Run from any directory. Each completed seed can be reused after interruption.
set -eu
if [ "$#" -ne 3 ]; then
    echo "Usage: $0 DATA_ROOT RUN_DIRECTORY REPORT_DIRECTORY" >&2
    exit 2
fi
project=$(CDPATH= cd -P "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$(dirname "$project")${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python_bin=${RECSYS_PYTHON:-python3}
data=$1
runs=$2
report=$3
"$python_bin" -m RecSys.data.fetch --root "$data" --datasets amazon_beauty

run_profile() {
    profile=$1
    shift
    for seed in 42 43 44 45 46; do
        directory="$runs/$profile/$seed"
        if [ -f "$directory/manifest.json" ]; then
            "$python_bin" -c 'import json,sys
with open(sys.argv[1]) as f:
    if json.load(f)["status"] != "complete":
        sys.exit("Incomplete run. Move it aside before resuming: " + sys.argv[1])' "$directory/manifest.json"
            continue
        fi
        "$python_bin" -m RecSys.main --dataset amazon_beauty --data "$data/amazon_beauty" \
            --split temporal --sampling popularity --output "$directory" --seeds "$seed" "$@"
    done
    "$python_bin" -m RecSys.visualization.report --input "$runs/$profile" \
        --output "$report/$profile" --bootstrap-samples 1000
}

run_profile subset --max-users 240 --max-items 600 --baselines EASE SVD_AE MultVAE LightFM
run_profile focused --suites robustness --methods unit gaussian --baselines SVD_AE \
    --noise-levels 0 .1 .2 --lambdas 1 10 --zero-weights .005 .05
run_profile extra --suites robustness --methods trim student cauchy --baselines LightFM MultVAE \
    --noise-levels 0 .1 .2 --lambdas 1 10 --zero-weights .005 .05 --neural-epochs 3
run_profile controls --suites stability crossfit floor sampling alpha --baselines \
    --lambdas 1 10 --zero-weights .0001 .005 .05 .2
export OPENBLAS_NUM_THREADS=4
run_profile ease --suites robustness --baseline-only --baselines EASE --noise-levels 0 .1 .2 --lambdas 10
"$python_bin" -m RecSys.visualization.beauty --input "$runs" --output "$report"
