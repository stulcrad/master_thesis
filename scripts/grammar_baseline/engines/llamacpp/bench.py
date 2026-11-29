"""
One llama.cpp GBNF walk: per-document tagging grammar, gold tagged output fed token by token.

  bench.py --config llamacpp-full|llamacpp-lazy --input input_N.json [--ids canonical_ids|ta_path] [--gguf PATH]

llamacpp-full : before every token the grammar sampler is applied to a candidate array holding the WHOLE vocabulary
                (what llama-cpp-python's high-level Llama does: grammar sits in the sampler chain before top-k/dist).
llamacpp-lazy : before every token the grammar is applied to a 1-candidate array holding only the gold token
                (llama.cpp's own common_sampler_sample: sample first, check that one token, resample only on reject).

Prints exactly one JSON line on stdout. Memory is relative to rss right before the grammar is initialised (vocab
loaded, candidate array preallocated, GBNF text already built): held_after_compile_mb = rss after init,
peak_mb = VmHWM during init + walk. Step stats cover the N token steps plus the final end-of-output mask (EOS check);
last_step_ms is that final mask. apply_ms_* time the native llama_sampler_apply call alone; step_ms_* the full step
(logit reset + apply + gold check + accept).

The GGUF is used only for its vocabulary (vocab_only=True; the weights are never loaded). Locations:
  llama-cpp-python  $LLAMACPP_DIR   default ENGINES_LIBS/llama-cpp-python-0.3.38 (else the environment's llama_cpp)
  GGUF              --gguf, else $LLAMACPP_GGUF, default ENGINES_LIBS/gguf/Qwen3-0.6B-Q8_0.gguf
"""
import argparse
import ctypes
import json
import os
import sys
import tempfile
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
import benchenv  # noqa: E402

benchenv.add_repo_paths()
benchenv.prepend_lib(benchenv.lib_dir("LLAMACPP_DIR", "llama-cpp-python-0.3.38"))
DEFAULT_GGUF = os.environ.get("LLAMACPP_GGUF") or os.path.join(benchenv.LIBS, "gguf", "Qwen3-0.6B-Q8_0.gguf")

from memmeter import rss_mb, peak_mb, reset_peak  # noqa: E402


def import_grammar_tagging():
    """utils.grammar_tagging imports torch/transformers only for its HF processors; stub them so the text builders
    load without pulling torch into this process (keeps the baseline RSS small and the import fast)."""
    stubs = {}
    for name in ("torch", "transformers"):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.LongTensor = m.FloatTensor = object
            m.LogitsProcessor = object
            stubs[name] = m
    sys.modules.update(stubs)
    try:
        import utils.grammar_tagging as gt
    finally:
        for name in stubs:
            sys.modules.pop(name, None)
    return gt


def gbnf_lit(s):
    """GBNF string literal. llama.cpp's parse_char knows \\x \\u \\U \\t \\r \\n \\\\ \\" \\[ \\] \\- only (no JSON \\b \\f \\/);
    other control chars go as \\xHH, everything else as raw UTF-8 (decode_utf8)."""
    out = []
    for c in s:
        o = ord(c)
        if c == '"':
            out.append('\\"')
        elif c == "\\":
            out.append("\\\\")
        elif c == "\n":
            out.append("\\n")
        elif c == "\r":
            out.append("\\r")
        elif c == "\t":
            out.append("\\t")
        elif o < 0x20 or o == 0x7F:
            out.append("\\x%02x" % o)
        else:
            out.append(c)
    return '"' + "".join(out) + '"'


def build_gbnf(gt, text, labels):
    """The repo's build_ebnf (same rules o_i/t_i/s_i) with GBNF literal escaping."""
    orig = gt._lit
    gt._lit = gbnf_lit
    try:
        return gt.build_ebnf(text, labels)
    finally:
        gt._lit = orig


class _MallInfo(ctypes.Structure):
    _fields_ = [(n, ctypes.c_int) for n in ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks",
                                            "uordblks", "fordblks", "keepcost")]


try:
    _libc = ctypes.CDLL("libc.so.6")
    _libc.mallinfo.restype = _MallInfo
except (OSError, AttributeError):
    _libc = None


def heap_mb():
    """Bytes in use by malloc (all arenas, incl. mmapped chunks), MB. glibc 2.31 has mallinfo (no mallinfo2);
    int fields wrap above 2 GB, which this engine never approaches. Python's pymalloc arenas are not included."""
    if _libc is None:
        return float("nan")
    m = _libc.mallinfo()
    return ((m.uordblks & 0xFFFFFFFF) + (m.hblkhd & 0xFFFFFFFF)) / 2**20


class StderrCapture:
    """Capture C-level stderr (fd 2): llama.cpp's parser fprintf's errors there (followed by the whole grammar)."""

    def __enter__(self):
        sys.stderr.flush()
        self.tmp = tempfile.TemporaryFile(mode="w+b")
        self.saved = os.dup(2)
        os.dup2(self.tmp.fileno(), 2)
        return self

    def __exit__(self, *a):
        sys.stderr.flush()
        os.dup2(self.saved, 2)
        os.close(self.saved)
        self.tmp.seek(0)
        self.text = self.tmp.read(4000).decode("utf-8", "replace")
        self.tmp.close()
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=["llamacpp-full", "llamacpp-lazy"])
    ap.add_argument("--input", required=True)
    ap.add_argument("--ids", default="canonical_ids", choices=["canonical_ids", "ta_path"])
    ap.add_argument("--gguf", default=DEFAULT_GGUF)
    ap.add_argument("--time-budget", type=float, default=None,
                    help="stop the walk after this many seconds and report status 'timeout' with the stats so far")
    args = ap.parse_args()
    args.input = benchenv.resolve_input(args.input)

    d = json.load(open(args.input))
    text, labels, ids, eos = d["text"], d["labels"], list(d[args.ids]), int(d["eos_token_id"])
    res = {"engine": "llama.cpp", "config": args.config, "version": None, "chars": len(text), "status": None,
           "error": None, "compile_s": None, "held_after_compile_mb": None, "peak_mb": None, "step_ms_mean": None,
           "step_ms_max": None, "last_step_ms": None, "accepts_end": None,
           "ids": args.ids, "n_tokens": len(ids)}

    def emit():
        print(json.dumps(res), flush=True)

    import llama_cpp
    from llama_cpp import llama_cpp as L

    # the llama.cpp commit bundled with the 0.3.38 wheel (llama-cpp-python's vendor/llama.cpp submodule)
    res["version"] = f"llama-cpp-python {llama_cpp.__version__}" + (" (llama.cpp f5e6915)"
                                                                    if llama_cpp.__version__ == "0.3.38" else "")

    log_lines = []

    @ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)
    def _log_cb(level, msg, user):
        if level >= 3:  # GGML_LOG_LEVEL_WARN=3, ERROR=4
            log_lines.append(msg.decode("utf-8", "replace") if msg else "")

    L.llama_log_set(_log_cb, ctypes.c_void_p(0))
    L.llama_backend_init()
    mp = L.llama_model_default_params()
    mp.vocab_only = True
    model = L.llama_model_load_from_file(args.gguf.encode(), mp)
    if not model:
        res.update(status="crash", error="could not load GGUF vocab")
        return emit()
    vocab = L.llama_model_get_vocab(model)
    V = L.llama_vocab_n_tokens(vocab)
    res["vocab_size"] = V

    # Candidate arrays, preallocated: whole vocabulary (full) and one slot (lazy). numpy views reset the logits.
    tdtype = np.dtype([("id", "<i4"), ("logit", "<f4"), ("p", "<f4")])
    assert tdtype.itemsize == ctypes.sizeof(L.llama_token_data)
    full = np.zeros(V, dtype=tdtype)
    full["id"] = np.arange(V, dtype=np.int32)
    full_logit = full["logit"]
    full_arr = L.llama_token_data_array(data=ctypes.cast(full.ctypes.data, L.llama_token_data_p), size=V,
                                        selected=-1, sorted=False)
    full_p = ctypes.pointer(full_arr)
    one = np.zeros(1, dtype=tdtype)
    one_arr = L.llama_token_data_array(data=ctypes.cast(one.ctypes.data, L.llama_token_data_p), size=1,
                                       selected=-1, sorted=False)
    one_p = ctypes.pointer(one_arr)

    gt = import_grammar_tagging()
    t = time.perf_counter()
    gbnf = build_gbnf(gt, text, labels)
    res["gbnf_build_s"] = round(time.perf_counter() - t, 4)
    res["gbnf_equals_build_ebnf"] = gbnf == gt.build_ebnf(text, labels)
    res["n_rules"] = gbnf.count("\n") + 1
    gbnf_b = gbnf.encode("utf-8")
    del gbnf
    res["gbnf_bytes"] = len(gbnf_b)

    apply_fn, accept_fn = L.llama_sampler_apply, L.llama_sampler_accept
    lazy = args.config == "llamacpp-lazy"
    NEG_INF = float("-inf")

    # Return heap freed by the Python-side GBNF build to the OS, so the grammar's own allocations show in rss
    # instead of silently reusing that free memory (without this, held_after_compile reads 0 MB up to 10k chars).
    if _libc is not None:
        _libc.malloc_trim(0)
    rss0 = rss_mb()
    res["rss_before_mb"] = round(rss0, 1)
    heap0 = heap_mb()
    reset_peak()
    t = time.perf_counter()
    with StderrCapture() as cap:
        smpl = L.llama_sampler_init_grammar(vocab, gbnf_b, b"root")
    res["compile_s"] = round(time.perf_counter() - t, 4)
    res["held_after_compile_mb"] = round(rss_mb() - rss0, 2)
    res["heap_after_compile_mb"] = round(heap_mb() - heap0, 3)
    if not smpl:
        msg = (" | ".join(l.strip() for l in log_lines if l.strip()) + " | " + cap.text.split("\n\n")[0]).strip(" |")
        res.update(status="grammar_error", error=msg[:600], peak_mb=round(peak_mb() - rss0, 2))
        return emit()

    step_ms, apply_ms, accept_ms, allowed = [], [], [], []
    pc = time.perf_counter_ns

    def mask_full():
        t0 = pc()
        full_logit.fill(0.0)
        full_arr.size = V
        full_arr.selected = -1
        t1 = pc()
        apply_fn(smpl, full_p)
        t2 = pc()
        return t0, t1, t2

    def mask_one(tok):
        t0 = pc()
        one[0] = (tok, 1.0, 0.0)
        one_arr.size = 1
        one_arr.selected = -1
        t1 = pc()
        apply_fn(smpl, one_p)
        t2 = pc()
        return t0, t1, t2

    status, error = "ok", None
    walk_start = time.perf_counter()
    for k, tok in enumerate(ids):
        if args.time_budget is not None and k % 64 == 0 and time.perf_counter() - walk_start > args.time_budget:
            status = "timeout"
            error = f"time budget {args.time_budget}s exceeded after {k}/{len(ids)} steps (all gold tokens accepted so far)"
            break
        if lazy:
            t0, t1, t2 = mask_one(tok)
            ok = one["logit"][0] != NEG_INF
        else:
            t0, t1, t2 = mask_full()
            ok = full_logit[tok] != NEG_INF
        t3 = pc()
        if not ok:
            step_ms.append((t3 - t0) / 1e6)
            apply_ms.append((t2 - t1) / 1e6)
            piece = ctypes.create_string_buffer(256)
            n = L.llama_token_to_piece(vocab, tok, piece, 256, 0, True)
            status = "rejected_valid_output"
            error = f"gold token rejected at step {k}/{len(ids)}: id {tok} {piece.raw[:n]!r}"
            break
        accept_fn(smpl, tok)
        t4 = pc()
        step_ms.append((t4 - t0) / 1e6)
        apply_ms.append((t2 - t1) / 1e6)
        accept_ms.append((t4 - t3) / 1e6)
        if not lazy:
            allowed.append(int(np.count_nonzero(full_logit == 0.0)))

    if status == "ok":
        # Final mask after the whole output: termination (EOS) must be allowed.
        if lazy:
            t0, t1, t2 = mask_one(eos)
            acc = bool(one["logit"][0] != NEG_INF)
        else:
            t0, t1, t2 = mask_full()
            acc = bool(full_logit[eos] != NEG_INF)
            allowed_end = int(np.count_nonzero(full_logit == 0.0))
            res["allowed_at_end"] = allowed_end
        t3 = pc()
        step_ms.append((t3 - t0) / 1e6)
        apply_ms.append((t2 - t1) / 1e6)
        res["last_step_ms"] = round((t3 - t0) / 1e6, 4)
        res["accepts_end"] = acc
        if not acc:
            status, error = "rejected_valid_output", f"EOS {eos} not allowed after all {len(ids)} tokens"
    elif status == "timeout":
        res["accepts_end"] = None
        res["steps_done"] = len(accept_ms)
    else:
        res["accepts_end"] = False

    res["peak_mb"] = round(peak_mb() - rss0, 2)
    res["held_after_walk_mb"] = round(rss_mb() - rss0, 2)
    res["heap_after_walk_mb"] = round(heap_mb() - heap0, 3)
    res["status"], res["error"] = status, error
    if not step_ms:
        return emit()
    a = np.array(step_ms)
    b = np.array(apply_ms)
    res["step_ms_mean"] = round(float(a.mean()), 4)
    res["step_ms_max"] = round(float(a.max()), 4)
    res["step_ms_p50"] = round(float(np.median(a)), 4)
    res["apply_ms_mean"] = round(float(b.mean()), 4)
    res["apply_ms_max"] = round(float(b.max()), 4)
    if accept_ms:
        c = np.array(accept_ms)
        res["accept_ms_mean"] = round(float(c.mean()), 4)
        res["accept_ms_max"] = round(float(c.max()), 4)
    if len(a) >= 20:  # trend inside one walk: first vs last 10% of steps
        m = max(1, len(a) // 10)
        res["step_ms_first10pct"] = round(float(a[:m].mean()), 4)
        res["step_ms_last10pct"] = round(float(a[-m:].mean()), 4)
    if allowed:
        res["allowed_mean"] = round(float(np.mean(allowed)), 1)
        res["allowed_max"] = int(np.max(allowed))
    res["walk_s"] = round(float(a.sum()) / 1e3, 3)
    emit()
    L.llama_sampler_free(smpl)
    L.llama_model_free(model)


if __name__ == "__main__":
    main()
