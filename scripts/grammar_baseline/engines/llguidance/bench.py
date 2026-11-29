"""
One llguidance configuration on one input, in-process; prints exactly one JSON line.

    bench.py --config <name> --input <input_N.json | N> [--max-chars K] [--compile-only]

Walk protocol (the one in the supervisor's report): feed canonical_ids (Qwen3's own tokenization of the gold tagging)
token by token; before every token compute the full next-token mask; the gold token must be set in the mask and be
consumed; at the end the mask must allow EOS and the matcher must be accepting. The llg-tokenaware-* configs walk the
Token-Aware processor's tokenization (ta_path) instead, because their grammar admits only that one.

Memory (MB) is relative to the RSS right before the grammar string is built (tokenizer, llguidance tokenizer tables
and the bitmask already loaded; unlike the other benches, no malloc_trim first, as in the recorded runs):
peak_mb = VmHWM over build + compile + walk (reset just before), held_after_compile_mb = RSS right after compiling.
step_ms_* = mask + consume of one token; mask_ms_mean = the mask alone; last_step_ms = the last gold token's step
(the one that completes the output); end_mask_ms = the final mask (EOS check).

The stack size is NOT set here: run.sh sets `ulimit -s unlimited` unless the config name ends with -8mb. The
*-thread-8mb configs compile in a Python thread with a 1 GB stack and walk on the 8 MB main thread: the deep
recursion is in grammar compilation only.

--max-chars K cuts the input at the last sentence end (" .") at or before K characters that is outside every span
(used to run an encoding just below its symbol cap). The llguidance build: $LLGUIDANCE_DIR (default
ENGINES_LIBS/llguidance-1.9.1) if it exists, else the environment's llguidance.

Configs: <encoding>-<limits>[-thread][-8mb]; encodings in grammars.py, limits: default (llguidance's own), raised
(utils.grammar_tagging.llguidance_limits: parser item and grammar-size limits), maxed (raised + lexer fuel).
"""
import argparse
import json
import os
import re
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
import benchenv  # noqa: E402

benchenv.add_repo_paths()
benchenv.prepend_lib(benchenv.lib_dir("LLGUIDANCE_DIR", "llguidance-1.9.1"))

# config -> (grammar encoding, limits)
CONFIGS = {
    "llg-default": ("perchar", "default"),
    "llg-default-8mb": ("perchar", "default"),
    "llg-raised": ("perchar", "raised"),
    "llg-raised-8mb": ("perchar", "raised"),
    "llg-2rules-raised": ("2rules", "raised"),
    "llg-2rules-default": ("2rules", "default"),
    "llg-sharedterm-raised": ("sharedterm", "raised"),
    "llg-sharedterm-default": ("sharedterm", "default"),
    "llg-sharedterm-upper-raised": ("sharedterm-upper", "raised"),
    "llg-sharedterm2-raised": ("sharedterm2", "raised"),
    "llg-sharedterm2-maxed": ("sharedterm2", "maxed"),
    "llg-leftrec-default": ("leftrec", "default"),
    "llg-leftrec-default-8mb": ("leftrec", "default"),
    "llg-leftrec-raised": ("leftrec", "raised"),
    "llg-leftrec-shared-default": ("leftrec-shared", "default"),
    "llg-leftrec-shared-raised": ("leftrec-shared", "raised"),
    "llg-word-raised": ("word", "raised"),
    "llg-regex-default": ("regex", "default"),
    "llg-regex-default-8mb": ("regex", "default"),
    "llg-regex-raised": ("regex", "raised"),
    "llg-regex-maxed": ("regex", "maxed"),
    # Token-Aware copying as a token-id grammar (token_grammar.build_token_grammar, shared k<id> rules); walks ta_path
    "llg-tokenaware-default": ("tokenaware", "default"),
    "llg-tokenaware-raised": ("tokenaware", "raised"),
    # compile in a thread with a 1 GB stack, walk on the main thread (8 MB ulimit)
    "llg-default-thread-8mb": ("perchar", "default"),
    "llg-raised-thread-8mb": ("perchar", "raised"),
    "llg-sharedterm-raised-thread-8mb": ("sharedterm", "raised"),
}


def truncate(d, max_chars):
    """Cut the input at the last ' .' (sentence end) at or before max_chars that is outside every span;
    returns (text, tagged, canonical_ids) for the cut."""
    from transformers import AutoTokenizer
    from utils.grammar_tagging import OPEN_PREFIX, OPEN_SUFFIX, CLOSE
    text, tagged = d["text"], d["tagged"]
    # map text index -> tagged index, and inside-span flag at each text boundary
    t2g, inside, gi, ins = [], [], 0, False
    tag_re = re.compile(re.escape(OPEN_PREFIX) + r"[A-Z]+" + re.escape(OPEN_SUFFIX) + "|" + re.escape(CLOSE))
    ti = 0
    while True:
        m = tag_re.match(tagged, gi)
        while m:
            ins = not m.group(0) == CLOSE
            gi = m.end()
            m = tag_re.match(tagged, gi)
        t2g.append(gi); inside.append(ins)
        if ti == len(text):
            break
        assert tagged[gi] == text[ti]
        gi += 1; ti += 1
    cut = None
    for k in range(min(max_chars, len(text)), 0, -1):
        if text[k - 2:k] == " ." and not inside[k] and (k == len(text) or text[k] == " "):
            cut = k
            break
    assert cut
    tok = AutoTokenizer.from_pretrained(d["tokenizer"])
    tagged_cut = tagged[:t2g[cut]]
    return text[:cut], tagged_cut, tok.encode(tagged_cut, add_special_tokens=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--input", required=True)
    ap.add_argument("--max-chars", type=int, help="truncate the input at a sentence end <= this many chars")
    ap.add_argument("--compile-only", action="store_true", help="build the matcher only (no walk)")
    a = ap.parse_args()
    a.input = benchenv.resolve_input(a.input)

    out = {"engine": "llguidance", "config": a.config, "version": None, "chars": None, "status": None, "error": None,
           "compile_s": None, "held_after_compile_mb": None, "peak_mb": None, "step_ms_mean": None,
           "step_ms_max": None, "last_step_ms": None, "accepts_end": None}
    try:
        import numpy as np
        import llguidance
        import llguidance.hf
        import llguidance.torch as lgt
        from importlib.metadata import version
        from transformers import AutoTokenizer
        from utils.grammar_tagging import llguidance_limits, llguidance_matcher
        from memmeter import rss_mb, peak_mb, reset_peak
        import grammars

        out["version"] = version("llguidance")
        enc, lim = CONFIGS[a.config]
        d = json.load(open(a.input))
        if a.max_chars:
            text, tagged, ids = truncate(d, a.max_chars)
        else:
            text, tagged, ids = d["text"], d["tagged"], d["canonical_ids"]
        tok = AutoTokenizer.from_pretrained(d["tokenizer"])
        if enc == "tokenaware":
            # walk the Token-Aware processor's own tokenization (the canonical one is not Token-Aware-admissible)
            from utils.TokTrie import build_toktrie_from_tokenizer
            from utils.TrieSpanConstrainedProcessorTokenAware import TrieSpanConstrainedProcessorTokenAware as TAProc
            import token_grammar
            toktrie = build_toktrie_from_tokenizer(tok)
            if a.max_chars:  # rebuild the Token-Aware path of the cut (greedy longest allowed token, as make_inputs)
                ta0 = TAProc(d["labels"], text, tok, toktrie, model_eos_token_id=d["eos_token_id"],
                             tokenizer_eos_token_id=d["eos_token_id"])
                target, pos, ids = tagged.encode(), 0, []
                while pos < len(target):
                    best = max((t for t in ta0._allowed_tokens() if toktrie.token_id_to_bytes.get(t)
                                and target.startswith(toktrie.token_id_to_bytes[t], pos)),
                               key=lambda t: len(toktrie.token_id_to_bytes[t]))
                    ta0._advance_state(best); ids.append(best); pos += len(toktrie.token_id_to_bytes[best])
                del ta0
            else:
                ids = d["ta_path"]
        out.update(chars=len(text), steps=len(ids), encoding=enc, limits=lim, input=os.path.basename(a.input))
        lt = llguidance.hf.from_tokenizer(tok)
        bm = lgt.allocate_token_bitmask(1, lt.vocab_size)
        eos = d["eos_token_id"]
        bits = lambda: np.unpackbits(bm.numpy().view(np.uint8), bitorder="little")

        base = rss_mb(); reset_peak()
        t0 = time.perf_counter()
        if enc == "tokenaware":
            ta = TAProc(d["labels"], text, tok, toktrie, model_eos_token_id=d["eos_token_id"],
                        tokenizer_eos_token_id=d["eos_token_id"])
            g = token_grammar.build_token_grammar(ta, toktrie, "ids", shared=True)
            del ta
        else:
            g = grammars.BUILDERS[enc](text, d["labels"])
        out["build_str_s"] = round(time.perf_counter() - t0, 3)
        if lim == "raised":
            limits = llguidance_limits()
        elif lim == "maxed":
            limits = llguidance.LLParserLimits(max_items_in_row=10_000_000, step_max_items=100_000_000,
                                               max_grammar_size=100_000_000, max_lexer_states=100_000_000,
                                               initial_lexer_fuel=10_000_000_000, step_lexer_fuel=10_000_000_000)
        else:
            limits = None
        if "-thread" in a.config:
            # 1 GB worker-thread stack (LLG_COMPILE_STACK_BYTES), restored afterwards; compile errors re-raised here
            m = llguidance_matcher(lt, g, limits=limits)
        else:
            m = llguidance.LLMatcher(lt, llguidance.grammar_from("lark", g), limits=limits)
        out["compile_s"] = round(time.perf_counter() - t0, 3)
        out["held_after_compile_mb"] = round(rss_mb() - base, 1)
        out["compile_peak_mb"] = round(peak_mb() - base, 1)
        if m.is_error():
            err = m.get_error()
            out.update(status="grammar_error", error=err.splitlines()[0][:300], peak_mb=out["compile_peak_mb"])
            print(json.dumps(out), flush=True); return
        if a.compile_only:
            out.update(status="compiled", peak_mb=round(peak_mb() - base, 1))
            print(json.dumps(out), flush=True); return

        times, mask_times = [], []
        status = None
        for k, t in enumerate(ids):
            t0 = time.perf_counter()
            lgt.fill_next_token_bitmask(m, bm, 0)
            t1 = time.perf_counter()
            allowed = bool((bm[0, t >> 5].item() >> (t & 31)) & 1)
            ok = allowed and m.consume_token(t)
            t2 = time.perf_counter()
            times.append(t2 - t0); mask_times.append(t1 - t0)
            if not ok:
                err = m.get_error() or ""
                status = "rejected_valid_output"
                out.update(at_step=k, gold_in_mask=allowed, n_allowed=int(bits().sum()),
                           error=(err.splitlines()[0][:300] if err else ("gold token not in mask" if not allowed else "")))
                break
        if status is None:
            t0 = time.perf_counter()
            lgt.fill_next_token_bitmask(m, bm, 0)
            out["end_mask_ms"] = round((time.perf_counter() - t0) * 1e3, 3)
            eos_ok = bool((bm[0, eos >> 5].item() >> (eos & 31)) & 1)
            acc = m.is_accepting()
            out["accepts_end"] = bool(eos_ok and acc)
            out["eos_in_mask"], out["is_accepting"] = eos_ok, acc
            if not (eos_ok and acc):
                err = m.get_error() or ""
                out["error"] = err.splitlines()[0][:300] if err else None
            status = "ok" if out["accepts_end"] else "end_not_accepted"
        out["status"] = status
        if times:
            out.update(step_ms_mean=round(float(np.mean(times)) * 1e3, 4), step_ms_max=round(max(times) * 1e3, 3),
                       mask_ms_mean=round(float(np.mean(mask_times)) * 1e3, 4),
                       last_step_ms=round(times[-1] * 1e3, 3),
                       step_ms_max_at=int(np.argmax(times)))
        out["peak_mb"] = round(peak_mb() - base, 1)
        out["held_after_walk_mb"] = round(rss_mb() - base, 1)
    except Exception as e:  # noqa: BLE001
        out.update(status="crash", error=f"{type(e).__name__}: {e}"[:300])
        traceback.print_exc(file=sys.stderr)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
