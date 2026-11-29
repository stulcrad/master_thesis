#!/usr/bin/env bash
# llama.cpp GBNF bench (llama-cpp-python 0.3.38 CPU wheel in $LLAMACPP_DIR; vocabulary from the Qwen3-0.6B GGUF in
# $LLAMACPP_GGUF; defaults under ENGINES_LIBS, see bench.py).
#   bash run.sh --config llamacpp-full|llamacpp-lazy --input <input_N.json | N> [--ids ta_path] [--time-budget S]
# Prints exactly one JSON line. If bench.py dies without printing (segfault, abort, OOM kill) or this script gets
# SIGTERM/SIGINT (e.g. from an outer `timeout`), prints a status "crash"/"timeout" line instead.
# stderr goes to $ENGINES_RUNS/logs/ (default engines/runs/logs/). Python: $ENGINES_PYTHON, default `python`.
D="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
PY="${ENGINES_PYTHON:-python}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
LOGS="${ENGINES_RUNS:-$(dirname "$D")/runs}/logs"

CONFIG="?"; INPUT="?"
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[$i]}" in
    --config) CONFIG="${args[$((i + 1))]}" ;;
    --input) INPUT="${args[$((i + 1))]}" ;;
  esac
done

mkdir -p "$LOGS"
TAG="llamacpp_${CONFIG}_$(basename "$INPUT" .json)"
ERR="$LOGS/${TAG}.stderr"
OUTF="$(mktemp "$LOGS/${TAG}.XXXXXX.out")"

fallback() {  # $1 status, $2 exit code
  local chars
  chars="$("$PY" -c 'import json,os,sys; a=sys.argv[1]; a=os.path.join(sys.argv[2],"input_%s.json"%a) if a.isdigit() else a; print(len(json.load(open(a))["text"]))' "$INPUT" "${ENGINES_INPUTS:-$(dirname "$D")/inputs}" 2>/dev/null || echo null)"
  "$PY" - "$CONFIG" "$chars" "$2" "$ERR" "$1" <<'EOF'
import json, sys
config, chars, rc, err, status = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
try:
    tail = open(err, errors="replace").read()[-600:]
except OSError:
    tail = ""
sig = f" (signal {rc - 128})" if rc > 128 else ""
print(json.dumps({"engine": "llama.cpp", "config": config, "version": None,
                  "chars": None if chars == "null" else int(chars), "status": status,
                  "error": f"exit code {rc}{sig}: {tail.strip()}", "compile_s": None, "held_after_compile_mb": None,
                  "peak_mb": None, "step_ms_mean": None, "step_ms_max": None, "last_step_ms": None,
                  "accepts_end": None}))
EOF
}

"$PY" "$D/bench.py" "$@" >"$OUTF" 2>"$ERR" &
PID=$!
trap 'kill -9 "$PID" 2>/dev/null; wait "$PID" 2>/dev/null; L="$(grep "^{" "$OUTF" | tail -n 1)"; if [ -n "$L" ]; then printf "%s\n" "$L"; else fallback timeout 124; fi; rm -f "$OUTF"; exit 0' TERM INT
wait "$PID"
RC=$?
trap - TERM INT
LINE="$(grep '^{' "$OUTF" | tail -n 1)"
rm -f "$OUTF"
if [ -n "$LINE" ]; then
  printf '%s\n' "$LINE"
else
  fallback crash "$RC"
fi
exit 0
