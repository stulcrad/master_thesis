"""Regenerate the shared inputs of every engine bench: consecutive CoNLL-2003 test sentences with their gold tags, cut at
whole sentences once the requested character count is reached (as in the supervisor's report and
scripts/grammar_baseline/scaling_test.py).

    python make_inputs.py [--out DIR] [--sizes 1000 2500 ...] [--model Qwen/Qwen3-8B]

Writes DIR/input_<n>.json (default DIR: $ENGINES_INPUTS, else engines/inputs/, which is git-ignored) with:
    text           the input text
    tagged         its gold tagging (<SPAN><LABEL>l</LABEL>...</SPAN>)
    canonical_ids  the Qwen3 tokenizer's own tokenization of `tagged` (what the engine benches feed)
    ta_path        the Token-Aware processor's tokenization of the same string (what the Token-Aware bench and the
                   llg-tokenaware configs feed)
    labels, eos_token_id, tokenizer, n_spans
The files contain CoNLL-2003 text: never commit them. The dataset comes from the Hugging Face Hub
(lhoestq/conll2003, via utils.span_datasets.load_conll2003).

At the end the sizes are compared with the inputs behind results/engines_scale.jsonl (characters, spans, tokens).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# engines/ holds folders named xgrammar/, llguidance/, kbnf/: keep it off sys.path (see common/benchenv.py)
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != HERE]
sys.path.insert(0, os.path.join(HERE, "common"))
import benchenv  # noqa: E402

benchenv.add_repo_paths()

# size -> (characters, gold spans, canonical tokens, Token-Aware tokens) of the inputs used for the recorded results
EXPECTED = {1000: (1081, 21, 499, 504), 2500: (2676, 57, 1312, 1329), 5000: (5284, 129, 2890, 2929),
            10000: (10041, 316, 6997, 7113), 25000: (25006, 817, 17571, 17836), 50000: (50093, 1624, 36279, 36846),
            100000: (100166, 2415, 57719, 58570)}
LABELS = ["PER", "ORG", "LOC", "MISC"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=benchenv.INPUTS)
    ap.add_argument("--sizes", type=int, nargs="+", default=sorted(EXPECTED))
    ap.add_argument("--model", default="Qwen/Qwen3-8B", help="tokenizer (the results use Qwen/Qwen3-8B)")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    import scaling_test as st
    from utils.span_datasets import load_ner_dataset, bio_tags_to_char_spans
    from utils.grammar_tagging import OPEN_PREFIX, OPEN_SUFFIX, CLOSE

    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    st.prepare(a.model, a.sizes, a.out)  # writes input_<n>.json with text + Token-Aware path
    conll = load_ner_dataset("conll2003", "all")[0]
    mismatches = 0
    for n in a.sizes:
        toks, tags = [], []
        for ex in conll:
            if len(" ".join(toks)) >= n:
                break
            toks.extend(ex["tokens"]); tags.extend(ex["tags"])
        text = " ".join(toks)
        spans = sorted(bio_tags_to_char_spans(toks, tags), key=lambda s: s["start"])
        parts, cur = [], 0
        for sp in spans:
            parts += [text[cur:sp["start"]], f"{OPEN_PREFIX}{sp['label']}{OPEN_SUFFIX}{text[sp['start']:sp['end']]}{CLOSE}"]
            cur = sp["end"]
        tagged = "".join(parts + [text[cur:]])
        path = os.path.join(a.out, f"input_{n}.json")
        with open(path) as f:
            d = json.load(f)
        assert d["text"] == text
        d.update(tagged=tagged, ta_path=d.pop("path"), canonical_ids=tok.encode(tagged, add_special_tokens=False),
                 labels=LABELS, eos_token_id=tok.eos_token_id, tokenizer=a.model, n_spans=len(spans))
        with open(path, "w") as f:
            json.dump(d, f)
        got = (len(text), len(spans), len(d["canonical_ids"]), len(d["ta_path"]))
        exp = EXPECTED.get(n) if a.model == "Qwen/Qwen3-8B" else None
        verdict = "" if exp is None else ("  matches the recorded input" if got == exp else f"  DIFFERS from the recorded input {exp}")
        mismatches += exp is not None and got != exp
        print(f"{n}: {got[0]} chars, {got[1]} spans, {got[2]} canonical tokens, {got[3]} Token-Aware tokens{verdict}",
              flush=True)
    if mismatches:
        print(f"{mismatches} size(s) differ from the inputs behind results/engines_scale.jsonl "
              "(dataset or tokenizer version?)", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
