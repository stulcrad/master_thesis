"""
Decoding comparison on one GPU: constrained tagging with the Token-Aware processor, the Whole-Sequence processor, a
per-input XGrammar grammar, a per-input llguidance grammar, and no constraint, on the same inputs and seeds.

Every arm sees the same RNG state per input. Per generation it records Semin et al.'s hard/soft overlap counts, wrong
text, time (grammar compilation included), and the first step at which the emitted tokens leave the Token-Aware
admissible set, i.e. whether the model used a tokenization the Token-Aware processor would not allow.

Reasoning off only (the grammar arms have no two-phase logic). The paper-scale run, with the paper's models, is
scripts/NER/evaluationNER_cons_gen.py --processor-classes ...; this script is the quick, self-contained version.

Usage:
    python scripts/grammar_baseline/decode_compare.py --model Qwen/Qwen3-0.6B --dataset conll2003 --n 60 --out conll.jsonl
    python scripts/grammar_baseline/decode_compare.py --model Qwen/Qwen3-0.6B --dataset uner:zh_gsd --n 60 --out zh.jsonl
    python scripts/grammar_baseline/decode_compare.py --summary conll.jsonl zh.jsonl
"""
import argparse
import json
import random
import time

import numpy as np

ARMS = ["token_aware", "whole_sequence", "xgrammar_tagging", "llguidance_tagging", "unconstrained"]


def summarize(paths, n_boot=5000):
    def f1(c):
        o, p, g = c.sum(0)
        pr, rc = (o / p if p else 0.0), (o / g if g else 0.0)
        return 200 * pr * rc / (pr + rc) if pr + rc else 0.0

    for path in paths:
        rows = [json.loads(l) for l in open(path)]
        by = {a: {r["input"]: r for r in rows if r["arm"] == a} for a in ARMS}
        common = sorted(set.intersection(*[set(v) for v in by.values() if v]))
        print(f"\n== {path}: {rows[0]['dataset']}, {rows[0]['model']}, {len(common)} inputs with every arm")
        print(f"{'arm':20s} {'hardF1':>6s} {'P':>5s} {'R':>5s} {'softF1':>6s} {'wrong%':>6s} {'leavesTA%':>9s} {'s/gen':>6s}")
        counts = {}
        for arm in ARMS:
            R = [by[arm][i] for i in common if i in by[arm]]
            if not R:
                continue
            h = np.array([[r["hard"][k] for k in ("overlap_chars", "predicted_chars", "gold_chars")] for r in R], float)
            s = np.array([[r["soft"][k] for k in ("overlap_chars", "predicted_chars", "gold_chars")] for r in R], float)
            counts[arm] = (h, s)
            o, p, g = h.sum(0)
            ok = [r for r in R if not r["wrong_text"]]
            print(f"{arm:20s} {f1(h):6.1f} {100 * o / max(p, 1):5.1f} {100 * o / max(g, 1):5.1f} {f1(s):6.1f} "
                  f"{100 * (len(R) - len(ok)) / len(R):6.1f} "
                  f"{100 * sum(r['ta_deviation_step'] is not None for r in ok) / max(len(ok), 1):9.1f} "
                  f"{np.mean([r['gen_s'] + r['setup_s'] for r in R]):6.2f}")
        idx = np.random.default_rng(0).integers(0, len(common), (n_boot, len(common)))
        for arm in ARMS[1:4]:
            if arm in counts and "token_aware" in counts:
                for k, name in ((0, "hard"), (1, "soft")):
                    a, b = counts[arm][k], counts["token_aware"][k]
                    d = np.array([f1(a[i]) - f1(b[i]) for i in idx])
                    print(f"  {name} F1 {arm} - token_aware = {f1(a) - f1(b):+5.1f}, paired bootstrap 95% CI "
                          f"[{np.percentile(d, 2.5):+5.1f}, {np.percentile(d, 97.5):+5.1f}]")


def main(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    from utils.TokTrie import build_toktrie_from_tokenizer
    from utils.TrieSpanConstrainedProcessor import TrieSpanConstrainedProcessor
    from utils.TrieSpanConstrainedProcessorTokenAware import TrieSpanConstrainedProcessorTokenAware
    from utils.grammar_tagging import GrammarTaggingFactory
    from utils.span_datasets import load_ner_dataset, bio_tags_to_char_spans
    from utils.semin_metrics import compute_overlap_counts
    from utils.system_prompts import SYSTEM_PROMPT_CONSTR_GEN, SYSTEM_PROMPT_CONSTR_GEN_UNER
    from utils.utils_functions import generate_markup, parse_spans_from_tagged_output, validate_reconstruction

    conll = a.dataset == "conll2003"
    labels = ["PER", "ORG", "LOC", "MISC"] if conll else ["PER", "ORG", "LOC"]
    prompt = SYSTEM_PROMPT_CONSTR_GEN if conll else SYSTEM_PROMPT_CONSTR_GEN_UNER
    data = (load_ner_dataset("conll2003", "all") if conll else load_ner_dataset("uner", a.dataset.split(":")[1]))[0]

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype), device_map="auto").eval()
    toktrie = build_toktrie_from_tokenizer(tok)
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    factories = {arm: GrammarTaggingFactory(arm, tok, model, labels) for arm in a.arms if arm.endswith("_tagging")}

    def make_processor(arm, text):
        kw = dict(reasoning_model=False, model_eos_token_id=eos, tokenizer_eos_token_id=tok.eos_token_id)
        if arm == "token_aware":
            return TrieSpanConstrainedProcessorTokenAware(labels, text, tok, toktrie, **kw)
        if arm == "whole_sequence":
            return TrieSpanConstrainedProcessor(labels, text, tok, toktrie, **kw)
        return factories[arm](text) if arm in factories else None

    def ta_deviation(text, ids):
        """First step at which `ids` leaves the Token-Aware admissible set; None if it never does."""
        ta = make_processor("token_aware", text)
        for k, t in enumerate(ids):
            if t not in ta._allowed_tokens():
                return k
            ta._advance_state(t)
        return None

    with open(a.out, "a") as fh:
        for i, ex in enumerate(random.Random(a.seed).sample(data, a.n)):
            text = " ".join(ex["tokens"])
            gold = bio_tags_to_char_spans(ex["tokens"], ex["tags"])
            for arm in a.arms:
                set_seed(a.seed * 100_000 + i)  # same RNG state per input across arms
                t0 = time.perf_counter()
                proc = make_processor(arm, text)
                setup_s = time.perf_counter() - t0
                stats = {}
                out, n_tok, gen_s = generate_markup(
                    model=model, tokenizer=tok, processor=proc,
                    eval_model="unconstrained" if arm == "unconstrained" else "constrained",
                    input_text=text, system_prompt=prompt, max_new_tokens=a.max_new_tokens, do_sample=True,
                    stats_out=stats, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k)
                parsed = parse_spans_from_tagged_output(out, set(labels))
                ok = validate_reconstruction(parsed["reconstructed_text"], text)
                pred = [{"start": e["start"], "end": e["end"], "label": e["label"]} for e in parsed["entities"]] if ok else []
                ids = [t for t in stats.get("raw_token_ids", []) if t not in eos_ids]
                rec = dict(dataset=a.dataset, model=a.model, input=i, arm=arm, seed=a.seed, chars=len(text),
                           n_tokens=n_tok, setup_s=setup_s, gen_s=gen_s, wrong_text=int(not ok), n_pred=len(pred),
                           n_gold=len(gold), hard=compute_overlap_counts(pred, gold, hard_matching=True),
                           soft=compute_overlap_counts(pred, gold, hard_matching=False),
                           ta_deviation_step=ta_deviation(text, ids) if ok else None)
                fh.write(json.dumps(rec) + "\n"); fh.flush()
                print(f"[{i:4d} {arm:18s}] tokens={n_tok:5d} t={gen_s:6.1f}s wrong={int(not ok)} pred={len(pred)} "
                      f"gold={len(gold)} leavesTA={rec['ta_deviation_step']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--dataset", default="conll2003", help="conll2003 or uner:<treebank>, e.g. uner:zh_gsd")
    ap.add_argument("--n", type=int, default=60, help="Number of inputs (single sentences).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--dtype", default="float16", help="float16 for GPUs without bfloat16 (e.g. Turing), else bfloat16.")
    # Qwen3 non-thinking preset, as in the paper; change for other model families.
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--out", help="Results JSONL (appended).")
    ap.add_argument("--summary", nargs="+", help="Only summarize existing results JSONLs.")
    args = ap.parse_args()
    if args.summary:
        summarize(args.summary)
    else:
        main(args)
