"""XGrammar per-input grammar walk: one config on one input, in-process. Prints exactly one JSON line.

Walk protocol (the one in the supervisor's report): build the per-input grammar, compile it, then feed the Qwen3
tokenizer's canonical tokenization of the gold tagged output (canonical_ids) token by token. Before every token the
full next-token bitmask is computed, and the gold token must be set in it and be accepted. After the last token the
mask is computed once more and EOS must be allowed and accepted.

Memory (MB) is relative to VmRSS right before the grammar text is built (tokenizer, TokenizerInfo and compiler already
loaded; gc.collect() and malloc_trim() first). peak_mb = VmHWM over build + compile + walk (VmHWM reset right before
building); held_after_compile_mb = VmRSS after compiling minus the base. step_ms_* time fill_next_token_bitmask only,
accept_ms_* time accept_token.

Usage: bench.py --config <name> --input <input_N.json | N> [--trace K] [--rss-limit-mb M] [--mask-sha]
  --trace K        also record (step, rss_mb - base) every K steps (key "trace")
  --rss-limit-mb M exit with status "killed_rss_limit" once the process RSS exceeds M MB (0 = no limit)
  --mask-sha       SHA-256 over every mask the walk computes (key "mask_sha256"; hashing is outside the timed calls;
                   the nomask/acceptstr diagnostics compute only the final mask). Use it to check that two builds
                   compute the same masks, e.g. xgr029 against xgr029p.

Builds ("ver" in CONFIGS). Each lives in its own `pip install --target` directory (see README.md):
  023  0.2.3        XGRAMMAR_023_DIR   default ENGINES_LIBS/xgrammar-0.2.3
  025  0.2.5.post1  XGRAMMAR_025_DIR   default ENGINES_LIBS/xgrammar-0.2.5.post1   (last release before PR #706)
  026  0.2.6        XGRAMMAR_026_DIR   default ENGINES_LIBS/xgrammar-0.2.6         (first release with PR #706)
  029  0.2.9        XGRAMMAR_029_DIR   default ENGINES_LIBS/xgrammar-0.2.9
  029p 0.2.9 built from the sdist with flags_cache.patch      XGRAMMAR_029P_DIR  default ENGINES_LIBS/xgrammar-0.2.9-patched
  029c 0.2.9 built from the sdist the same way, no patch       XGRAMMAR_029C_DIR  default ENGINES_LIBS/xgrammar-0.2.9-srcbuild
For an official release whose directory does not exist, the environment's own xgrammar is used if its version is the
required one. The source builds need the BUILD_INFO.txt that build_patched.sh writes into the install directory.
"""
import argparse
import gc
import hashlib
import json
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import benchenv  # noqa: E402

benchenv.add_repo_paths()

# ver -> (env var, default folder under ENGINES_LIBS, version string reported, required xgrammar version, source build)
BUILDS = {
    "023": ("XGRAMMAR_023_DIR", "xgrammar-0.2.3", "0.2.3", "0.2.3", False),
    "025": ("XGRAMMAR_025_DIR", "xgrammar-0.2.5.post1", "0.2.5.post1", "0.2.5.post1", False),
    "026": ("XGRAMMAR_026_DIR", "xgrammar-0.2.6", "0.2.6", "0.2.6", False),
    "029": ("XGRAMMAR_029_DIR", "xgrammar-0.2.9", "0.2.9", "0.2.9", False),
    "029p": ("XGRAMMAR_029P_DIR", "xgrammar-0.2.9-patched", "0.2.9+flagspatch", "0.2.9", True),
    "029c": ("XGRAMMAR_029C_DIR", "xgrammar-0.2.9-srcbuild", "0.2.9-srcbuild", "0.2.9", True),
}

# name -> settings. ver: build (BUILDS). fmt: grammar encoding. compiler / matcher: keyword arguments.
# mode: walk variant ("full" is the protocol; the others are diagnostics).
CONFIGS = {
    # --- 0.2.9, the report's setting ---------------------------------------------------------------------------
    "xgr029":             dict(ver="029", fmt="char"),
    # max_rollback_tokens is deprecated and ignored in C++ (grammar_matcher.cc: "max_rollback_tokens_ is deprecated
    # and not used"); these configs show that it changes nothing
    "xgr029-rollback0":   dict(ver="029", fmt="char", matcher=dict(max_rollback_tokens=0)),
    "xgr029-rollback1":   dict(ver="029", fmt="char", matcher=dict(max_rollback_tokens=1)),
    "xgr029-rollback10":  dict(ver="029", fmt="char", matcher=dict(max_rollback_tokens=10)),
    # compiler settings
    "xgr029-1thread":     dict(ver="029", fmt="char", compiler=dict(max_threads=1)),
    "xgr029-cache":       dict(ver="029", fmt="char", compiler=dict(cache_enabled=True)),
    "xgr029-dynamic":     dict(ver="029", fmt="char", compiler=dict(enable_dynamic_compilation=True)),
    # matcher settings
    "xgr029-noterm":      dict(ver="029", fmt="char", matcher=dict(terminate_without_stop_token=True)),
    "xgr029-recdepth":    dict(ver="029", fmt="char", recursion_depth=1_000_000),
    # other front ends / encodings
    "xgr029-lark":        dict(ver="029", fmt="lark"),
    "xgr029-2rules":      dict(ver="029", fmt="2rules"),
    "xgr029-word":        dict(ver="029", fmt="word"),
    # diagnostics (NOT the protocol): where does the walk's memory go?
    "xgr029-nomask":      dict(ver="029", fmt="char", mode="nomask"),     # accept only, no mask computation
    "xgr029-acceptstr":   dict(ver="029", fmt="char", mode="acceptstr"),  # accept the whole output as one string
    # --- 0.2.9 from the sdist: patched flags cache (029p) and unpatched control (029c) ------------------------------
    "xgr029p":            dict(ver="029p", fmt="char"),
    "xgr029p-2rules":     dict(ver="029p", fmt="2rules"),
    "xgr029p-word":       dict(ver="029p", fmt="word"),
    "xgr029c":            dict(ver="029c", fmt="char"),
    # --- release bisection: 0.2.5.post1 (before PR #706 "Cache parser state properties"), 0.2.6 (first with it) ----
    "xgr025":             dict(ver="025", fmt="char"),
    "xgr026":             dict(ver="026", fmt="char"),
    # --- 0.2.3 ----------------------------------------------------------------------------------------------------
    "xgr023":             dict(ver="023", fmt="char"),
    "xgr023-rollback0":   dict(ver="023", fmt="char", matcher=dict(max_rollback_tokens=0)),
    "xgr023-1thread":     dict(ver="023", fmt="char", compiler=dict(max_threads=1)),
    "xgr023-2rules":      dict(ver="023", fmt="2rules"),
    "xgr023-word":        dict(ver="023", fmt="word"),
}


def select_build(ver):
    """Put the requested XGrammar build first on sys.path (before any import of xgrammar). Returns (dir or None,
    reported version) or raises RuntimeError with what to install."""
    env_var, default_name, reported, required, source_build = BUILDS[ver]
    xdir = benchenv.lib_dir(env_var, default_name)
    others = {os.path.abspath(benchenv.lib_dir(e, n)) for v, (e, n, *_) in BUILDS.items() if v != ver}
    sys.path[:] = [p for p in sys.path if os.path.abspath(p) not in others]
    if os.path.isdir(xdir):
        if source_build and not os.path.exists(os.path.join(xdir, "BUILD_INFO.txt")):
            raise RuntimeError(f"{xdir} has no BUILD_INFO.txt; build it with xgrammar/build_patched.sh")
        benchenv.prepend_lib(xdir)
        return xdir, reported
    if source_build:
        raise RuntimeError(f"{xdir} not found; build it with xgrammar/build_patched.sh (or set {env_var})")
    from importlib.metadata import version, PackageNotFoundError
    try:
        have = version("xgrammar")
    except PackageNotFoundError:
        have = None
    if have != required:
        raise RuntimeError(f"{xdir} not found and the environment has xgrammar {have}, not {required}: "
                           f"pip install --no-deps --target {xdir} xgrammar=={required} (or set {env_var})")
    return None, reported


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--input", required=True)
    ap.add_argument("--trace", type=int, default=0)
    ap.add_argument("--rss-limit-mb", type=float, default=0)
    ap.add_argument("--mask-sha", action="store_true")
    a = ap.parse_args()
    a.input = benchenv.resolve_input(a.input)
    cfg = CONFIGS[a.config]

    out = dict(engine="xgrammar", config=a.config, version=None, chars=None, steps=None, status=None, error="",
               compile_s=None, held_after_compile_mb=None, peak_mb=None, step_ms_mean=None, step_ms_max=None,
               last_step_ms=None, accepts_end=None)
    try:
        xdir, out["version"] = select_build(cfg["ver"])
    except RuntimeError as e:
        out.update(status="setup_error", error=str(e))
        print(json.dumps(out), flush=True)
        return
    warnings.simplefilter("ignore", DeprecationWarning)

    import numpy as np
    from transformers import AutoTokenizer
    import xgrammar as xgr
    from memmeter import rss_mb, peak_mb, reset_peak, malloc_trim
    from utils.grammar_tagging import build_ebnf, build_lark
    from scaling_test import build_2rules, build_word

    if xdir:
        assert os.path.abspath(xgr.__file__).startswith(os.path.abspath(xdir)), (cfg["ver"], xgr.__file__)

    d = json.load(open(a.input))
    text, labels, ids, eos = d["text"], d["labels"], d["canonical_ids"], d["eos_token_id"]
    out.update(chars=len(text), steps=len(ids))
    tok = AutoTokenizer.from_pretrained(d["tokenizer"])
    vocab = len(tok)
    info = xgr.TokenizerInfo.from_huggingface(tok, vocab_size=vocab)
    ckw = dict(max_threads=8, cache_enabled=False)
    ckw.update(cfg.get("compiler", {}))
    compiler = xgr.GrammarCompiler(info, **ckw)
    if cfg.get("recursion_depth"):
        xgr.set_max_recursion_depth(cfg["recursion_depth"])
    bm = xgr.allocate_token_bitmask(1, vocab)
    bmn = bm.numpy()[0].view(np.uint32)
    sha = hashlib.sha256() if a.mask_sha else None

    trace = []
    gc.collect()
    malloc_trim()  # return free heap left by tokenizer loading, so later growth shows up in RSS at once
    base = rss_mb()
    out["base_rss_mb"] = round(base, 1)
    if a.rss_limit_mb:
        import threading

        def _watch():
            while True:
                if rss_mb() > a.rss_limit_mb:
                    out.update(status="killed_rss_limit", error=f"process RSS exceeded {a.rss_limit_mb} MB",
                               peak_mb=round(peak_mb() - base, 1))
                    print(json.dumps(out), flush=True)
                    os._exit(3)
                time.sleep(0.05)
        threading.Thread(target=_watch, daemon=True).start()
    reset_peak()
    times, acc_times = [], []
    try:
        t0 = time.perf_counter()
        fmt = cfg["fmt"]
        if fmt == "char":
            g = build_ebnf(text, labels)
        elif fmt == "lark":  # inline literals, as recorded (build_lark later got shared_chars, default True)
            import inspect
            g = (build_lark(text, labels, shared_chars=False)
                 if "shared_chars" in inspect.signature(build_lark).parameters else build_lark(text, labels))
        elif fmt == "2rules":
            g = build_2rules(text, labels, "ebnf")
        else:
            g = build_word(text, labels, "ebnf")
        if fmt == "lark":
            if not hasattr(xgr.Grammar, "from_lark"):
                raise RuntimeError("this XGrammar version has no Grammar.from_lark")
            grammar = xgr.Grammar.from_lark(g)
        else:
            grammar = xgr.Grammar.from_ebnf(g)
        out["parse_s"] = round(time.perf_counter() - t0, 4)
        compiled = compiler.compile_grammar(grammar)
        out["compile_s"] = round(time.perf_counter() - t0, 4)
        out["xgr_reported_mb"] = round(compiled.memory_size_bytes / 2**20, 1)
        out["compile_peak_mb"] = round(peak_mb() - base, 1)
        out["held_after_compile_mb"] = round(rss_mb() - base, 1)
        m = xgr.GrammarMatcher(compiled, **cfg.get("matcher", {}))
    except Exception as e:  # noqa: BLE001
        out.update(status="grammar_error", error=f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}",
                   peak_mb=round(peak_mb() - base, 1))
        print(json.dumps(out), flush=True)
        return

    allowed = lambda t: bool((bmn[t >> 5] >> np.uint32(t & 31)) & np.uint32(1))
    mode = cfg.get("mode", "full")
    status = None
    if mode == "acceptstr":
        t0 = time.perf_counter()
        okk = m.accept_string(d["tagged"])
        times.append(time.perf_counter() - t0)
        if not okk:
            status, out["error"] = "rejected_valid_output", "accept_string failed"
    else:
        for k, t in enumerate(ids):
            if a.trace and k % a.trace == 0:
                trace.append((k, round(rss_mb() - base, 1)))
            if mode != "nomask":
                t0 = time.perf_counter()
                m.fill_next_token_bitmask(bm)
                times.append(time.perf_counter() - t0)
                if sha:
                    sha.update(bmn.tobytes())
                if not allowed(t):
                    status, out["error"], out["at_step"] = "rejected_valid_output", f"gold token {t} masked out", k
                    break
            t0 = time.perf_counter()
            okk = m.accept_token(t)
            acc_times.append(time.perf_counter() - t0)
            if not okk:
                status, out["error"], out["at_step"] = "rejected_valid_output", f"accept_token({t}) returned False", k
                break
    if status is None:
        t0 = time.perf_counter()
        m.fill_next_token_bitmask(bm)
        last = time.perf_counter() - t0
        times.append(last)
        if sha:
            sha.update(bmn.tobytes())
        out["last_step_ms"] = round(last * 1e3, 3)
        eos_in_mask = allowed(eos)
        if cfg.get("matcher", {}).get("terminate_without_stop_token"):
            # This mode ends on completion instead of EOS: the matcher terminates once the root rule is matched.
            out["accepts_end"] = bool(m.is_completed() or m.is_terminated())
            out["end_via"] = "completion"
        else:
            out["accepts_end"] = bool(eos_in_mask and m.accept_token(eos))
            out["end_via"] = "eos"
        status = "ok" if out["accepts_end"] else "end_not_accepted"
    if a.trace:
        trace.append((len(ids), round(rss_mb() - base, 1)))
        out["trace"] = trace
    out["status"] = status
    out["peak_mb"] = round(peak_mb() - base, 1)
    out["final_rss_mb"] = round(rss_mb() - base, 1)
    if times:
        out["step_ms_mean"] = round(float(np.mean(times)) * 1e3, 4)
        out["step_ms_max"] = round(float(np.max(times)) * 1e3, 3)
    if acc_times:
        out["accept_ms_mean"] = round(float(np.mean(acc_times)) * 1e3, 4)
        out["accept_ms_max"] = round(float(np.max(acc_times)) * 1e3, 3)
    if sha:
        out["mask_sha256"] = sha.hexdigest()[:16]
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
