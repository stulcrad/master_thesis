#!/usr/bin/env bash
# One XGrammar config on one input; prints one JSON line (bench.py --help lists the configs and builds).
#   bash run.sh --config xgr029 --input 2500 [--rss-limit-mb 10500] [--trace 200] [--mask-sha]
# bench.py puts the build that the config names first on sys.path (XGRAMMAR_*_DIR, default ENGINES_LIBS/xgrammar-*).
# Python: $ENGINES_PYTHON, default `python` on PATH.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${ENGINES_PYTHON:-python}"
export TOKENIZERS_PARALLELISM=false TRANSFORMERS_VERBOSITY=error
exec "$PY" "$HERE/bench.py" "$@"
