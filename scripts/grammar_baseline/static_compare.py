"""
Model-free comparison of the per-input grammar baseline (XGrammar, llguidance) with the trie processors.

For each CoNLL-2003 input, the gold tagging is walked along the Token-Aware path. At every step, the admissible token
sets of all four constraints are computed and compared. Reported per batch size: grammar compile time, per-step mask
time, admissible-set sizes, how many grammar-admissible tokens Token-Aware rejects (split into copy tokens crossing an
input-token boundary, i.e. what Whole-Sequence also admits, and everything else: other splits of the markup and
text+markup merges), and per FSM state. As a check that the two string languages agree, the grammars must accept the
whole Token-Aware path and its end.

No model and no GPU are needed, only the tokenizer.

Usage:
    python scripts/grammar_baseline/static_compare.py --model Qwen/Qwen3-8B --n-bs1 200 --n-bs64 6 --out static_qwen3-8b.json

No `ulimit` is needed: utils.grammar_tagging.llguidance_matcher compiles the llguidance grammar on a large-stack thread.
"""
import argparse
import json
import random
import time

import numpy as np
import llguidance
import llguidance.hf
import llguidance.torch as llg_torch
import xgrammar as xgr
from transformers import AutoTokenizer

from utils.TokTrie import build_toktrie_from_tokenizer
from utils.TrieSpanConstrainedProcessor import TrieSpanConstrainedProcessor
from utils.TrieSpanConstrainedProcessorTokenAware import TrieSpanConstrainedProcessorTokenAware
from utils.span_datasets import load_ner_dataset, bio_tags_to_char_spans
from utils.grammar_tagging import (build_ebnf, build_lark, llguidance_limits, llguidance_matcher, OPEN_PREFIX,
                                  OPEN_SUFFIX, CLOSE)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--model", required=True, help="HF id whose tokenizer is used.")
parser.add_argument("--n-bs1", type=int, default=200, help="Number of single-sentence inputs.")
parser.add_argument("--n-bs64", type=int, default=6, help="Number of 64-sentence inputs.")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out", required=True, help="Per-step records (JSON).")
args = parser.parse_args()

LABELS = ["PER", "ORG", "LOC", "MISC"]
tok = AutoTokenizer.from_pretrained(args.model)
V = len(tok)
toktrie = build_toktrie_from_tokenizer(tok)
llg_tok = llguidance.hf.from_tokenizer(tok)
# Every input gets its own grammar, so the compiler cache would never hit.
xgr_compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tok, vocab_size=V), cache_enabled=False)


def tagged_string(text, spans):
    """Gold tagging in the processors' convention: a tag opens after the space, never before it."""
    out, cur = [], 0
    for sp in sorted(spans, key=lambda s: s["start"]):
        out += [text[cur:sp["start"]], f"{OPEN_PREFIX}{sp['label']}{OPEN_SUFFIX}{text[sp['start']:sp['end']]}{CLOSE}"]
        cur = sp["end"]
    return "".join(out + [text[cur:]])


def mask_to_set(bitmask):
    return set(np.nonzero(np.unpackbits(bitmask.numpy().view(np.uint8), bitorder="little")[:V])[0].tolist())


def make_processor(cls, text):
    return cls(LABELS, text, tok, toktrie, reasoning_model=False,
               model_eos_token_id=tok.eos_token_id, tokenizer_eos_token_id=tok.eos_token_id)


def run_input(text, target):
    rec = {"chars": len(text)}
    t0 = time.perf_counter()
    xm = xgr.GrammarMatcher(xgr_compiler.compile_grammar(build_ebnf(text, LABELS)))
    rec["xgr_compile_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    lm = llguidance_matcher(llg_tok, build_lark(text, LABELS), limits=llguidance_limits())
    rec["llg_init_s"] = time.perf_counter() - t0
    ta, ws = make_processor(TrieSpanConstrainedProcessorTokenAware, text), make_processor(TrieSpanConstrainedProcessor, text)

    xbm, lbm = xgr.allocate_token_bitmask(1, V), llg_torch.allocate_token_bitmask(1, llg_tok.vocab_size)
    tgt, pos, steps = target.encode("utf-8"), 0, []
    while pos < len(tgt):
        t0 = time.perf_counter(); a_ta = ta._allowed_tokens(); t_ta = time.perf_counter() - t0
        a_ws = ws._allowed_tokens()
        t0 = time.perf_counter(); xm.fill_next_token_bitmask(xbm); t_x = time.perf_counter() - t0
        t0 = time.perf_counter(); llg_torch.fill_next_token_bitmask(lm, lbm, 0); t_l = time.perf_counter() - t0
        a_x, a_l = mask_to_set(xbm), mask_to_set(lbm)
        # Token-Aware path: the admissible token covering the most of the remaining gold tagging.
        best = max((t for t in a_ta if toktrie.token_id_to_bytes.get(t) and tgt.startswith(toktrie.token_id_to_bytes[t], pos)),
                   key=lambda t: len(toktrie.token_id_to_bytes[t]), default=None)
        if best is None:
            rec["error"] = f"token_aware dead end at byte {pos}"
            break
        cross = a_ws - a_ta  # copy tokens crossing an input-token boundary
        steps.append({
            "state": ta.STATE, "n_ta": len(a_ta), "n_ws": len(a_ws), "n_xgr": len(a_x), "n_llg": len(a_l),
            "xgr_extra": len(a_x - a_ta), "xgr_extra_cross": len((a_x - a_ta) & cross), "xgr_extra_other": len(a_x - a_ws),
            "llg_extra": len(a_l - a_ta), "llg_extra_cross": len((a_l - a_ta) & cross), "llg_extra_other": len(a_l - a_ws),
            "ta_not_in_xgr": len(a_ta - a_x), "ta_not_in_llg": len(a_ta - a_l),
            "t_ta": t_ta, "t_xgr": t_x, "t_llg": t_l,
        })
        ta._advance_state(best); ws._advance_state(best)
        if not xm.accept_token(best):
            rec["error"] = f"xgrammar rejected the Token-Aware path at byte {pos}"
            break
        if not lm.consume_token(best):
            rec["error"] = f"llguidance rejected the Token-Aware path at byte {pos}: {lm.get_error()}"
            break
        pos += len(toktrie.token_id_to_bytes[best])
    rec["xgr_accepts_end"] = pos >= len(tgt) and bool(xm.accept_token(tok.eos_token_id) or xm.is_completed())
    rec["llg_accepts_end"] = pos >= len(tgt) and bool(lm.is_accepting())
    rec["steps"] = steps
    return rec


conll = load_ner_dataset("conll2003", "all")[0]
rng = random.Random(args.seed)
inputs = []
for ex in rng.sample(conll, args.n_bs1):
    text = " ".join(ex["tokens"])
    inputs.append(("bs1", text, tagged_string(text, bio_tags_to_char_spans(ex["tokens"], ex["tags"]))))
pool = rng.sample(conll, 64 * args.n_bs64)
for k in range(args.n_bs64):
    toks = [t for ex in pool[64 * k: 64 * (k + 1)] for t in ex["tokens"]]
    tags = [t for ex in pool[64 * k: 64 * (k + 1)] for t in ex["tags"]]
    text = " ".join(toks)
    inputs.append(("bs64", text, tagged_string(text, bio_tags_to_char_spans(toks, tags))))

records = []
for kind, text, target in inputs:
    r = run_input(text, target)
    r["kind"] = kind
    records.append(r)
    if "error" in r or not (r["xgr_accepts_end"] and r["llg_accepts_end"]):
        print(f"[{kind}] {r.get('error', 'end not accepted')}", flush=True)
json.dump({"model": args.model, "vocab": V, "inputs": records}, open(args.out, "w"))

print(f"model {args.model}, vocab {V}")
for kind in ("bs1", "bs64"):
    R = [r for r in records if r["kind"] == kind]
    S = [s for r in R for s in r["steps"]]
    if not S:
        continue
    f = lambda k: np.array([s[k] for s in S], dtype=float)
    ok = sum(1 for r in R if "error" not in r and r["xgr_accepts_end"] and r["llg_accepts_end"])
    print(f"\n== {kind}: {len(R)} inputs, {len(S)} steps, median {np.median([r['chars'] for r in R]):.0f} chars; "
          f"both grammars accept the Token-Aware path and its end on {ok}/{len(R)}")
    print(f"  compile: xgrammar {np.mean([r['xgr_compile_s'] for r in R]) * 1e3:.1f} ms, "
          f"llguidance {np.mean([r['llg_init_s'] for r in R]) * 1e3:.1f} ms per input")
    print(f"  mask per step: token_aware {f('t_ta').mean() * 1e3:.3f} ms, xgrammar {f('t_xgr').mean() * 1e3:.3f} ms, "
          f"llguidance {f('t_llg').mean() * 1e3:.3f} ms")
    print(f"  admissible per step: token_aware {f('n_ta').mean():.2f}, whole_sequence {f('n_ws').mean():.2f}, "
          f"xgrammar {f('n_xgr').mean():.2f}, llguidance {f('n_llg').mean():.2f}")
    for eng in ("xgr", "llg"):
        ex = f(f"{eng}_extra")
        print(f"  {eng}: steps admitting tokens Token-Aware rejects {np.mean(ex > 0) * 100:.1f}%; of those tokens, "
              f"{f(f'{eng}_extra_cross').sum() / max(ex.sum(), 1) * 100:.1f}% cross an input-token boundary, "
              f"{f(f'{eng}_extra_other').sum() / max(ex.sum(), 1) * 100:.1f}% are other splits / text+markup merges")
    for st in ("OUTSIDE", "SPAN_TEXT", "TAG_BLOCK", "SPAN_CLOSE"):
        SS = [s for s in S if s["state"] == st]
        if SS:
            print(f"    state {st:10s} {len(SS):6d} steps: xgrammar extra at {np.mean([s['xgr_extra'] > 0 for s in SS]) * 100:5.1f}%, "
                  f"llguidance extra at {np.mean([s['llg_extra'] > 0 for s in SS]) * 100:5.1f}%")
    print(f"  Token-Aware tokens a grammar rejects (tags before a space: a lone ' ' input token or the second space of "
          f"a '  ' token; for llguidance also tokens its forced-token logic leaves out): "
          f"xgrammar {int(f('ta_not_in_xgr').sum())}, llguidance {int(f('ta_not_in_llg').sum())}")
