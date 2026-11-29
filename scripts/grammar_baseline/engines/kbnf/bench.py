"""kbnf (engine behind Formatron) on a per-input tagging grammar: one config on one input, one JSON line.

Walk protocol (as in the supervisor's report): build the per-input grammar, compile it into a kbnf Engine, then feed
the gold tagged output as the Qwen3 tokenizer's own tokenization (canonical_ids). Before every token the full
next-token mask is computed (compute_allowed_token_ids + copy into a torch-layout bitmask); the gold token must be in
it. At the end the engine must report is_finished() (kbnf has no EOS of its own; Formatron forces EOS once the
engine is finished).

Memory is relative to the resident set right before the grammar is built (tokenizer and kbnf Vocabulary already
loaded): held_after_compile_mb = RSS after Engine construction; peak_mb = VmHWM (reset before building) over compile
and walk.

Configs (grammar: 3 rules per character, kbnf_grammar.build_kbnf, unless the name says otherwise):
    kbnf-default         kbnf.Config() as shipped: cache_enabled, compaction_enabled,
                         rejected_token_prefix_cache_enabled
    kbnf-nocache         same with engine_config.cache_enabled = False (the mask cache keyed by the Earley sets)
    kbnf-nocache-2rules  nocache, scripts/grammar_baseline/scaling_test.build_2rules (no t_i: ~2 nonterminals/char)
    kbnf-nocache-word    nocache, scaling_test.build_word (tags only at whitespace word boundaries; a smaller
                         language than the processor's, ~0.6 nonterminals/char)
    kbnf-default-word    default config, word grammar

kbnf build: $KBNF_DIR (default ENGINES_LIBS/kbnf-0.4.2) if it exists, else the environment's kbnf.

Usage:
    bench.py --config kbnf-default --input <input_N.json | N>
Diagnostics (do not change the JSON line's keys):
    --truncate N      use only the first N characters of the input text (gold tagging rebuilt for that prefix)
    --empty-end       end the grammar with o_n ::= "" (as build_ebnf) instead of omitting o_n (as build_lark)
    --trace FILE      write per-step ms and RSS (every --trace-every steps) to FILE as JSON
    --compile-only    stop after building the Engine (for the nonterminal cap)
    --ids ta          walk the Token-Aware processor's tokenization (ta_path) instead of canonical_ids
"""
import argparse
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
import benchenv  # noqa: E402

benchenv.add_repo_paths()
benchenv.prepend_lib(benchenv.lib_dir("KBNF_DIR", "kbnf-0.4.2"))
import memmeter  # noqa: E402

CONFIGS = ["kbnf-default", "kbnf-nocache", "kbnf-nocache-2rules", "kbnf-nocache-word", "kbnf-default-word"]


def make_config(kbnf, name):
    cfg = kbnf.Config()
    ec = cfg.engine_config  # pyo3 returns a copy: modify, then assign back
    if name.startswith("kbnf-nocache"):
        ec.cache_enabled = False
    elif not name.startswith("kbnf-default"):
        raise ValueError(name)
    cfg.engine_config = ec
    return cfg


def truncate_input(d, n_chars, tok):
    """Prefix of the input with the gold spans that lie fully inside it; canonical ids re-tokenized."""
    from utils.grammar_tagging import OPEN_PREFIX, OPEN_SUFFIX, CLOSE
    import re
    tagged, text = d["tagged"], d["text"]
    # Rebuild spans from the tagged string.
    pat = re.compile(re.escape(OPEN_PREFIX) + r"(\w+)" + re.escape(OPEN_SUFFIX) + r"(.*?)" + re.escape(CLOSE))
    spans, plain, cur = [], [], 0
    pos = 0
    for m in pat.finditer(tagged):
        plain.append(tagged[cur:m.start()]); pos += m.start() - cur
        spans.append((pos, pos + len(m.group(2)), m.group(1)))
        plain.append(m.group(2)); pos += len(m.group(2)); cur = m.end()
    plain.append(tagged[cur:])
    assert "".join(plain) == text
    t2 = text[:n_chars]
    parts, cur = [], 0
    for s, e, lab in spans:
        if e > n_chars:
            break
        parts += [t2[cur:s], f"{OPEN_PREFIX}{lab}{OPEN_SUFFIX}{t2[s:e]}{CLOSE}"]
        cur = e
    tagged2 = "".join(parts + [t2[cur:]])
    return dict(d, text=t2, tagged=tagged2, canonical_ids=tok.encode(tagged2, add_special_tokens=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, choices=CONFIGS)
    ap.add_argument("--input", required=True)
    ap.add_argument("--truncate", type=int)
    ap.add_argument("--empty-end", action="store_true")
    ap.add_argument("--trace")
    ap.add_argument("--trace-every", type=int, default=50)
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--ids", choices=["canonical", "ta"], default="canonical")
    a = ap.parse_args()
    a.input = benchenv.resolve_input(a.input)

    import importlib.metadata
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from utils.TokTrie import build_toktrie_from_tokenizer
    import kbnf
    from kbnf_grammar import build_kbnf, build_variant

    out = {"engine": "kbnf", "config": a.config, "version": importlib.metadata.version("kbnf"), "chars": None,
           "status": None, "error": "", "compile_s": None, "held_after_compile_mb": None, "peak_mb": None,
           "step_ms_mean": None, "step_ms_max": None, "last_step_ms": None, "accepts_end": None}
    d = json.load(open(a.input))
    tok = AutoTokenizer.from_pretrained(d["tokenizer"])
    if a.truncate:
        d = truncate_input(d, a.truncate, tok)
    if a.ids == "ta" and a.truncate:
        raise SystemExit("--ids ta cannot be combined with --truncate")
    text, ids, labels = d["text"], d["canonical_ids" if a.ids == "canonical" else "ta_path"], d["labels"]
    out["chars"] = len(text)
    out["steps"] = len(ids)
    if a.ids == "ta":
        out["ids"] = "ta_path"
    variant = {"2rules": "2rules", "word": "word"}.get(a.config.rsplit("-", 1)[-1], "3rules")
    out["grammar"] = variant + ("-emptyend" if a.empty_end else "")

    # kbnf Vocabulary: token id -> real bytes (byte-level BPE decoded by the repo's TokTrie helper).
    trie = build_toktrie_from_tokenizer(tok)
    id_to_bytes = trie.token_id_to_bytes
    vocab = kbnf.Vocabulary({i: kbnf.Token(b) for i, b in id_to_bytes.items()},
                            {i: tok.convert_ids_to_tokens(i) for i in id_to_bytes})
    vocab_size = vocab.get_vocab_size()
    bitmask = torch.zeros(((vocab_size + 63) // 64) * 2, dtype=torch.int32)  # fill_torch_bitmask copies u64 blocks
    cfg = make_config(kbnf, a.config)
    # Free the trie and other garbage now, so a GC run or heap trim during compile does not lower RSS below the base.
    del trie, id_to_bytes
    import gc
    gc.collect()
    memmeter.malloc_trim()

    base = memmeter.rss_mb()
    memmeter.reset_peak()
    t0 = time.perf_counter()
    try:
        grammar = build_kbnf(text, labels, empty_end=a.empty_end) if variant == "3rules" \
            else build_variant(text, labels, variant)
        out["grammar_build_s"] = round(time.perf_counter() - t0, 3)
        engine = kbnf.Engine(grammar, vocab, cfg)
    except Exception as e:  # grammar / value-range errors
        out.update(status="grammar_error", error=f"{type(e).__name__}: {' '.join(str(e).split())}"[:400],
                   compile_s=round(time.perf_counter() - t0, 3), peak_mb=round(memmeter.peak_mb() - base, 1))
        print(json.dumps(out), flush=True)
        return
    out["compile_s"] = round(time.perf_counter() - t0, 3)
    del grammar
    out["held_after_compile_mb"] = round(memmeter.rss_mb() - base, 1)
    if a.compile_only:
        out.update(status="compiled", peak_mb=round(memmeter.peak_mb() - base, 1))
        print(json.dumps(out), flush=True)
        return

    ptr = bitmask.data_ptr()

    def mask():
        engine.compute_allowed_token_ids()
        engine.fill_torch_bitmask(ptr)

    times, rss_trace = [], []
    status = None
    for k, t in enumerate(ids):
        t1 = time.perf_counter(); mask(); times.append(time.perf_counter() - t1)
        if not engine.check_if_token_is_allowed(t):
            status = "rejected_valid_output"
            out.update(at_step=k, error=f"gold token {t} {tok.convert_ids_to_tokens(t)!r} not in mask "
                                        f"({engine.get_number_of_allowed_token_ids()} allowed)")
            break
        try:
            r = engine.try_accept_new_token(t)
        except Exception as e:
            status = "rejected_valid_output"
            out.update(at_step=k, error=f"try_accept_new_token: {type(e).__name__}: {e}"[:300])
            break
        if r == kbnf.AcceptTokenResult.Finished and k != len(ids) - 1:
            status = "rejected_valid_output"
            out.update(at_step=k + 1, error="engine finished before the end of the gold output")
            break
        if a.trace and k % a.trace_every == 0:
            rss_trace.append((k, round(memmeter.rss_mb() - base, 1)))
    if status is None:
        # Final mask (kbnf returns an empty set once finished; termination is engine.is_finished()).
        t1 = time.perf_counter(); mask(); times.append(time.perf_counter() - t1)
        out["accepts_end"] = bool(engine.is_finished())
        status = "ok" if out["accepts_end"] else "end_not_accepted"
    out.update(status=status, step_ms_mean=round(float(np.mean(times)) * 1e3, 4),
               step_ms_max=round(max(times) * 1e3, 3), last_step_ms=round(times[-1] * 1e3, 3),
               peak_mb=round(memmeter.peak_mb() - base, 1), final_rss_mb=round(memmeter.rss_mb() - base, 1))
    if a.trace:
        json.dump({"step_ms": [round(x * 1e3, 4) for x in times], "rss": rss_trace, **out}, open(a.trace, "w"))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # anything unexpected still yields one JSON line
        argv = sys.argv
        cfg = argv[argv.index("--config") + 1] if "--config" in argv[:-1] else None
        inp = argv[argv.index("--input") + 1] if "--input" in argv[:-1] else None
        # the traceback goes to stderr only: it holds absolute local paths
        traceback.print_exc(file=sys.stderr)
        print(json.dumps({"engine": "kbnf", "config": cfg, "input": inp and os.path.basename(inp), "status": "crash",
                          "error": f"{type(e).__name__}: {e}"[:400]}), flush=True)
        sys.exit(1)
