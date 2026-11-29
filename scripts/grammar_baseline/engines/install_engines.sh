#!/usr/bin/env bash
# Install the exact engine builds the results were measured with, each into its own `pip --target` directory under
# ENGINES_LIBS (default engines/libs/, git-ignored), so the benchmark environment itself is not modified and several
# XGrammar versions can coexist. The benches find them there (see common/benchenv.py for the per-engine overrides).
#
#   bash install_engines.sh [xgrammar] [llguidance] [kbnf] [llamacpp] [gguf] [patched] [all]
#
#   xgrammar    0.2.3, 0.2.5.post1, 0.2.6, 0.2.9 (PyPI wheels)
#   llguidance  1.9.1
#   kbnf        0.4.2
#   llamacpp    llama-cpp-python 0.3.38, CPU wheel from the project's wheel index (PyPI has only the sdist),
#               plus diskcache 5.6.3, which it imports
#   gguf        Qwen/Qwen3-0.6B-GGUF, Qwen3-0.6B-Q8_0.gguf (640 MB = 610 MiB) at a fixed revision, checked by SHA-256. Only
#               its vocabulary is read; it is the same tokenizer as Qwen3-8B (llama.cpp tokenizes the gold taggings
#               exactly as the HF tokenizer does)
#   patched     XGrammar 0.2.9 from the sdist with flags_cache.patch, and the unpatched control build
#               (xgrammar/build_patched.sh; needs a C++17 compiler and cmake)
#
# Installed with --no-deps: the Python environment must already have what the engines import at run time. The
# recorded runs used Python 3.12.13, torch 2.12.1, transformers 5.13.0, numpy 2.5.1, apache-tvm-ffi 0.1.12 (every
# XGrammar version here needs it; 0.2.9 needs >= 0.1.11), pydantic, jinja2 and psutil (orchestrate.py).
# Python: $ENGINES_PYTHON, default `python` on PATH.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIBS="${ENGINES_LIBS:-$HERE/libs}"
PY="${ENGINES_PYTHON:-python}"
GGUF_REPO=Qwen/Qwen3-0.6B-GGUF
GGUF_FILE=Qwen3-0.6B-Q8_0.gguf
GGUF_REV=23749fefcc72300e3a2ad315e1317431b06b590a
GGUF_SHA256=9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031

pipt() {  # pipt DIR SPEC... : pip install --no-deps --target DIR SPEC..., skipped if DIR exists
  local dir="$1"; shift
  if [ -d "$dir" ]; then echo "exists, skipped: $dir"; return; fi
  echo "== $* -> $dir"
  "$PY" -m pip install -q --no-deps --target "$dir" "$@"
}

do_xgrammar() {
  for v in 0.2.3 0.2.5.post1 0.2.6 0.2.9; do
    pipt "$LIBS/xgrammar-$v" --only-binary=:all: "xgrammar==$v"
  done
}
do_llguidance() { pipt "$LIBS/llguidance-1.9.1" --only-binary=:all: "llguidance==1.9.1"; }
do_kbnf() { pipt "$LIBS/kbnf-0.4.2" --only-binary=:all: "kbnf==0.4.2"; }
do_llamacpp() {
  local dir="$LIBS/llama-cpp-python-0.3.38"
  if [ -d "$dir" ]; then echo "exists, skipped: $dir"; return; fi
  pipt "$dir" --only-binary=:all: --index-url https://abetlen.github.io/llama-cpp-python/whl/cpu "llama-cpp-python==0.3.38"
  "$PY" -m pip install -q --no-deps --target "$dir" "diskcache==5.6.3"
}
do_gguf() {
  local dest="$LIBS/gguf"
  if [ -f "$dest/$GGUF_FILE" ]; then echo "exists, skipped: $dest/$GGUF_FILE"; else
    echo "== $GGUF_REPO $GGUF_FILE @ $GGUF_REV -> $dest"
    "$PY" -c 'import sys; from huggingface_hub import hf_hub_download as d; print(d(sys.argv[1], sys.argv[2], revision=sys.argv[3], local_dir=sys.argv[4]))' \
      "$GGUF_REPO" "$GGUF_FILE" "$GGUF_REV" "$dest"
  fi
  echo "$GGUF_SHA256  $dest/$GGUF_FILE" | sha256sum -c -
}
do_patched() {
  for flag in "" --control; do
    local d
    if [ -z "$flag" ]; then d="${XGRAMMAR_029P_DIR:-$LIBS/xgrammar-0.2.9-patched}"; else d="${XGRAMMAR_029C_DIR:-$LIBS/xgrammar-0.2.9-srcbuild}"; fi
    if [ -d "$d" ]; then echo "exists, skipped: $d"; continue; fi
    ENGINES_LIBS="$LIBS" bash "$HERE/xgrammar/build_patched.sh" $flag
  done
}

[ $# -gt 0 ] || { sed -n '2,22p' "$0"; exit 2; }
mkdir -p "$LIBS"
for what in "$@"; do
  case "$what" in
    xgrammar|llguidance|kbnf|llamacpp|gguf|patched) "do_$what" ;;
    all) do_xgrammar; do_llguidance; do_kbnf; do_llamacpp; do_gguf; do_patched ;;
    *) echo "unknown target: $what" >&2; exit 2 ;;
  esac
done
