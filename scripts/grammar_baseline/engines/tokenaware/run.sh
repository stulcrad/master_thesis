#!/usr/bin/env bash
# Token-Aware processor baseline: bash run.sh --config ta --input <input_N.json | N>
# Python: $ENGINES_PYTHON, default `python` on PATH.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${ENGINES_PYTHON:-python}"
export TOKENIZERS_PARALLELISM=false TRANSFORMERS_VERBOSITY=error
exec "$PY" "$HERE/bench.py" "$@"
