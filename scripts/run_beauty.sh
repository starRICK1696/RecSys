#!/bin/sh
set -eu
if [ "$#" -ne 3 ]; then
    echo "Usage: $0 DATA_ROOT RUN_DIRECTORY REPORT_DIRECTORY" >&2
    exit 2
fi
exec sh "$(dirname "$0")/run_final.sh" "$@" --dataset amazon_beauty
