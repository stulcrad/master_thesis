#!/usr/bin/env bash
# Build XGrammar 0.2.9 from its PyPI sdist, with flags_cache.patch (default) or without it (--control), and install
# the wheel into its own directory for bench.py:
#   patched: ${XGRAMMAR_029P_DIR:-$ENGINES_LIBS/xgrammar-0.2.9-patched}   (config xgr029p*)
#   control: ${XGRAMMAR_029C_DIR:-$ENGINES_LIBS/xgrammar-0.2.9-srcbuild}  (config xgr029c; rules out build differences)
#
#   bash build_patched.sh [--control] [--jobs N] [--keep]
#
# Needs: network (pip), a C++17 compiler and cmake >= 3.18 on PATH. Tested with g++ 9.4 and cmake 3.31; g++ 9.4 stops
# on a warning that XGrammar's -Werror turns into an error (unused-but-set-parameter in cpp/support/reflection.h),
# hence -Wno-error. Python: $ENGINES_PYTHON (default `python`), the interpreter the benches run with; the wheel is
# built against the apache-tvm-ffi version installed in it. The build tools go into a throwaway venv.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINES="$(dirname "$HERE")"
LIBS="${ENGINES_LIBS:-$ENGINES/libs}"
PY="${ENGINES_PYTHON:-python}"
SDIST_SHA256=87b466bca2475e29bb0323abc62c6c33cbcbcff47e5fb800a3e2099ac9620b90  # xgrammar-0.2.9.tar.gz on PyPI

CONTROL=0 KEEP=0 JOBS="${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
while [ $# -gt 0 ]; do
  case "$1" in
    --control) CONTROL=1 ;;
    --keep) KEEP=1 ;;
    --jobs) JOBS="$2"; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done
if [ "$CONTROL" = 1 ]; then DEST="${XGRAMMAR_029C_DIR:-$LIBS/xgrammar-0.2.9-srcbuild}"; else DEST="${XGRAMMAR_029P_DIR:-$LIBS/xgrammar-0.2.9-patched}"; fi
if [ -e "$DEST" ]; then echo "$DEST exists; remove it first" >&2; exit 1; fi

WORK="$(mktemp -d)"
cleanup() { if [ "$KEEP" = 1 ]; then echo "build directory kept: $WORK"; else rm -rf "$WORK"; fi; }
trap cleanup EXIT

TVM_FFI="$("$PY" -c 'import importlib.metadata as m; print(m.version("apache-tvm-ffi"))')"
echo "== build venv (scikit-build-core 1.1.2, apache-tvm-ffi $TVM_FFI)"
"$PY" -m venv "$WORK/venv"
"$WORK/venv/bin/pip" install -q "scikit-build-core==1.1.2" "setuptools-scm>=8.1" "apache-tvm-ffi==$TVM_FFI" ninja

echo "== sdist"
"$WORK/venv/bin/pip" download -q --no-deps --no-binary=:all: --no-build-isolation xgrammar==0.2.9 -d "$WORK/dl"
echo "$SDIST_SHA256  $WORK/dl/xgrammar-0.2.9.tar.gz" | sha256sum -c -
tar -xzf "$WORK/dl/xgrammar-0.2.9.tar.gz" -C "$WORK"
if [ "$CONTROL" = 0 ]; then
  echo "== patch"
  (cd "$WORK/xgrammar-0.2.9" && patch -p1 < "$HERE/flags_cache.patch")
fi

echo "== wheel (CMAKE_BUILD_PARALLEL_LEVEL=$JOBS)"
CMAKE_ARGS="-DCMAKE_CXX_FLAGS=-Wno-error" CMAKE_BUILD_PARALLEL_LEVEL="$JOBS" \
  "$WORK/venv/bin/pip" wheel -q --no-deps --no-build-isolation -w "$WORK/wheel" "$WORK/xgrammar-0.2.9"
"$PY" -m pip install -q --no-deps --target "$DEST" "$WORK"/wheel/xgrammar-0.2.9-*.whl
{
  echo "xgrammar 0.2.9 built from the PyPI sdist (sha256 $SDIST_SHA256)"
  if [ "$CONTROL" = 0 ]; then echo "patch: flags_cache.patch sha256 $(sha256sum "$HERE/flags_cache.patch" | cut -d' ' -f1)"; else echo "patch: none (control build)"; fi
  echo "compiler: $(c++ --version | head -n 1)"
  echo "cmake: $(cmake --version | head -n 1)"
  echo "apache-tvm-ffi: $TVM_FFI"
  echo "built: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$DEST/BUILD_INFO.txt"
echo "== installed into $DEST"
cat "$DEST/BUILD_INFO.txt"
