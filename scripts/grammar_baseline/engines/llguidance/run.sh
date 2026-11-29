#!/usr/bin/env bash
# One llguidance config on one input; prints exactly one JSON line (bench.py --help lists the configs).
#   bash run.sh --config <name> --input <input_N.json | N> [--max-chars K] [--compile-only]
# Stack: `ulimit -s unlimited`, except for configs ending in -8mb (8192 KB, the usual default).
# Timeout: $TIMEOUT seconds (default 600). A crash, OOM kill or timeout still yields a JSON line (status from the
# exit code). Python: $ENGINES_PYTHON, default `python` on PATH.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${ENGINES_PYTHON:-python}"
export TOKENIZERS_PARALLELISM=false TRANSFORMERS_VERBOSITY=error
TIMEOUT="${TIMEOUT:-600}"

CONFIG="" INPUT=""
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[$i]}" in
    --config) CONFIG="${args[$((i + 1))]}" ;;
    --input) INPUT="${args[$((i + 1))]}" ;;
  esac
done

if [[ "$CONFIG" == *-8mb ]]; then STACK=8192; else STACK=unlimited; fi
ulimit -s "$STACK" || { echo "{\"engine\": \"llguidance\", \"config\": \"$CONFIG\", \"status\": \"setup_error\", \"error\": \"ulimit -s $STACK failed\"}"; exit 0; }

ERR="$(mktemp)"
OUT="$(timeout "$TIMEOUT" "$PY" "$HERE/bench.py" "$@" 2>"$ERR")"
RC=$?
LINE="$(printf '%s\n' "$OUT" | grep '^{' | tail -n 1)"
if [[ -n "$LINE" ]]; then
  # add the stack setting to the JSON line
  printf '%s\n' "$LINE" | "$PY" -c 'import json,sys; d=json.loads(sys.stdin.read()); d["stack"]=sys.argv[1]; print(json.dumps(d))' "$STACK"
else
  case $RC in
    124) ST="timeout_${TIMEOUT}s" ;;
    137) ST="killed_oom_or_sigkill" ;;
    139) ST="segfault" ;;
    134) ST="abort" ;;
    *) ST="exit_$RC" ;;
  esac
  TAIL="$(tail -c 400 "$ERR" | tr -c '[:print:]' ' ' | tr '"\\' '  ')"
  N="$(basename "$INPUT")"
  echo "{\"engine\": \"llguidance\", \"config\": \"$CONFIG\", \"version\": null, \"input\": \"$N\", \"chars\": null, \"status\": \"$ST\", \"error\": \"$TAIL\", \"compile_s\": null, \"held_after_compile_mb\": null, \"peak_mb\": null, \"step_ms_mean\": null, \"step_ms_max\": null, \"last_step_ms\": null, \"accepts_end\": null, \"stack\": \"$STACK\", \"exit_code\": $RC}"
fi
rm -f "$ERR"
