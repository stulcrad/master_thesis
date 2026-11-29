#!/usr/bin/env bash
# kbnf 0.4.2 bench: bash run.sh --config <kbnf-default|kbnf-nocache|...> --input <input_N.json | N> [diagnostic flags]
# Prints one JSON line; if the Python process dies (signal, OOM kill, timeout) a JSON line with that status is
# printed instead. KBNF_TIMEOUT (seconds, default 3600) bounds one run. Python: $ENGINES_PYTHON, default `python`.
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${ENGINES_PYTHON:-python}"
export TOKENIZERS_PARALLELISM=false TRANSFORMERS_VERBOSITY=error
cfg=""; inp=""; args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
  case "${args[$i]}" in --config) cfg="${args[$((i+1))]}";; --input) inp="${args[$((i+1))]}";; esac
done
ERR="$(mktemp)"
out="$(timeout "${KBNF_TIMEOUT:-3600}" "$PY" "$W/bench.py" "$@" 2>"$ERR")"; rc=$?
line="$(printf '%s\n' "$out" | grep '^{' | tail -1)"
if [ -n "$line" ]; then
  printf '%s\n' "$line"
else
  case $rc in 124) st="timeout";; 137) st="killed_oom_or_sigkill";; 139) st="segfault";; 134) st="abort_or_rust_panic";; *) st="crash_exit_$rc";; esac
  err="$(tail -c 300 "$ERR" | tr -c '[:print:]' ' ' | tr '"\\' '  ')"
  printf '{"engine": "kbnf", "config": "%s", "input": "%s", "status": "%s", "error": "%s"}\n' "$cfg" "$(basename "$inp")" "$st" "$err"
fi
rm -f "$ERR"
