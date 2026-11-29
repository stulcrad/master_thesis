"""
Does the token-id grammar (token_grammar.build_token_grammar) reproduce the Token-Aware processor exactly?

Walks the input's Token-Aware path (ta_path) and, optionally, random walks whose tokens are drawn from the processor's
allowed set at every step. At every step it compares llguidance's full mask with
TrieSpanConstrainedProcessorTokenAware._allowed_tokens() (EOS ids excluded from the comparison; at the end of a walk
EOS must be allowed by both). Then it feeds the canonical tokenization of the gold tagging, which the processor does
not admit, and reports where the grammar rejects it. Prints one JSON line of counts (no text).
Grammars are compiled in a thread with a 1 GB stack (llguidance's Lark compiler recurses once per rule of the chain),
so no `ulimit -s unlimited` is needed.

    check_token_grammar.py --input <input_N.json | N> [--random-walks 20] [--seed 0] [--limits default|raised]
"""
import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
import benchenv  # noqa: E402

benchenv.add_repo_paths()
benchenv.prepend_lib(benchenv.lib_dir("LLGUIDANCE_DIR", "llguidance-1.9.1"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--random-walks", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=100_000, help="cap on the length of one random walk")
    ap.add_argument("--limits", choices=["default", "raised"], default="default")
    a = ap.parse_args()

    import numpy as np
    import llguidance
    import llguidance.hf
    import llguidance.torch as lgt
    from importlib.metadata import version
    from transformers import AutoTokenizer
    from utils.TokTrie import build_toktrie_from_tokenizer
    from utils.TrieSpanConstrainedProcessorTokenAware import TrieSpanConstrainedProcessorTokenAware as TA
    from utils.grammar_tagging import llguidance_limits, llguidance_matcher
    import token_grammar

    d = json.load(open(benchenv.resolve_input(a.input)))
    tok = AutoTokenizer.from_pretrained(d["tokenizer"])
    toktrie = build_toktrie_from_tokenizer(tok)
    eos = d["eos_token_id"]
    lt = llguidance.hf.from_tokenizer(tok)
    n = lt.vocab_size
    bm = lgt.allocate_token_bitmask(1, n)
    new_ta = lambda: TA(d["labels"], d["text"], tok, toktrie, model_eos_token_id=eos, tokenizer_eos_token_id=eos)
    ta = new_ta()
    eos_ids = set(ta.eos_token_ids)
    out = dict(llguidance=version("llguidance"), chars=len(d["text"]), limits=a.limits)
    t0 = time.perf_counter()
    g = token_grammar.build_token_grammar(ta, toktrie, "ids", shared=True)
    out["grammar_lines"] = len(g.splitlines())
    limits = llguidance_limits() if a.limits == "raised" else None

    def mk(log_level=1):
        return llguidance_matcher(lt, g, limits=limits, log_level=log_level)
    m = mk()
    out["compile_s"] = round(time.perf_counter() - t0, 3)
    if m.is_error():
        out["error"] = m.get_error().splitlines()[0][:200]
        print(json.dumps(out)); return

    def mask_set(mm):
        lgt.fill_next_token_bitmask(mm, bm, 0)
        bits = np.unpackbits(bm.numpy().view(np.uint8), bitorder="little")[:n]
        return set(np.nonzero(bits)[0].tolist())

    def walk(mm, choose):
        """Advance the processor and the matcher in lockstep. Returns (steps, steps with differing sets, ok_end)."""
        proc = new_ta()
        steps = diffs = 0
        while steps <= a.max_steps:
            allowed_ta, allowed_llg = set(proc._allowed_tokens()), mask_set(mm)
            if (allowed_ta - eos_ids) != (allowed_llg - eos_ids):
                diffs += 1
            if allowed_ta & eos_ids:  # end of input reached: EOS must be allowed by the grammar too
                return steps, diffs, bool(allowed_llg & eos_ids) and mm.is_accepting(), None
            t = choose(steps, allowed_ta)
            if t is None:
                return steps, diffs, False, "no token to choose"
            proc._advance_state(t)
            if not mm.consume_token(t):
                return steps, diffs, False, f"grammar rejected a Token-Aware token at step {steps}"
            steps += 1
        return steps, diffs, False, "max_steps reached"

    path = d["ta_path"]
    steps, diffs, ok_end, problem = walk(m, lambda k, allowed: path[k] if k < len(path) else None)
    out.update(ta_path_steps=steps, ta_path_len=len(path), ta_path_steps_with_mask_diff=diffs, ta_path_end_ok=ok_end,
               ta_path_problem=problem)
    rng = random.Random(a.seed)
    tot_steps = tot_diffs = bad_end = 0
    problems = []
    for _ in range(a.random_walks):
        s, df, ok, pr = walk(mk(), lambda k, allowed: rng.choice(sorted(allowed - eos_ids)) if allowed - eos_ids else None)
        tot_steps += s; tot_diffs += df; bad_end += (not ok)
        if pr:
            problems.append(pr)
    if a.random_walks:
        out.update(random_walks=a.random_walks, random_steps=tot_steps, random_steps_with_mask_diff=tot_diffs,
                   random_walks_end_not_ok=bad_end, random_walk_problems=problems[:5])
    # canonical tokenization of the gold tagging: the grammar should reject it where it leaves the Token-Aware path
    m2 = mk(log_level=0)  # its rejection warning would print the rejected token's text
    canon = d["canonical_ids"]
    first_dev = next((i for i, (x, y) in enumerate(zip(canon, path)) if x != y), None)
    rej = next((k for k, t in enumerate(canon) if not m2.consume_token(t)), None)
    out.update(canonical_first_deviation_from_ta_path=first_dev, canonical_rejected_at=rej)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
