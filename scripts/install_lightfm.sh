#!/bin/sh
# LightFM's PyPI sdist has obsolete generated C on Python 3.12. Regenerate
# from the upstream template with Cython supporting this Python version.
set -eu
RECSYS_PYTHON=${RECSYS_PYTHON:-python3}
LIGHTFM_BUILD=$(mktemp -d "${TMPDIR:-/tmp}/recsys-lightfm.XXXXXX")
trap 'rm -rf "$LIGHTFM_BUILD"' EXIT HUP INT TERM
"$RECSYS_PYTHON" -m pip install 'Cython==0.29.37' wheel
git clone --quiet https://github.com/lyst/lightfm.git "$LIGHTFM_BUILD/source"
cd "$LIGHTFM_BUILD/source"
git checkout --quiet 0c9c31e027b976beab2385e268b58010fff46096
"$RECSYS_PYTHON" setup.py cythonize
"$RECSYS_PYTHON" -m pip install --no-build-isolation .
