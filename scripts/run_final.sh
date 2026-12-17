#!/bin/sh
# No arguments: train missing runs in results/ and rebuild output/article.pdf.
set -eu
project=$(CDPATH= cd -P "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$(dirname "$project")${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python_bin=${RECSYS_PYTHON:-python3}
if [ -z "${RECSYS_PYTHON:-}" ] && [ -x "$project/../.venv/bin/python" ]; then
    python_bin="$project/../.venv/bin/python"
fi
case "${1:-}" in
    ""|-*) cd "$project" ;;
esac
exec "$python_bin" -m RecSys.scripts.benchmark "$@"
