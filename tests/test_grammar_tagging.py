"""
Tests for the per-input grammar baseline (utils.grammar_tagging) against the Token-Aware processor.

What is checked:
  1. Same string language: both grammars accept every Token-Aware path (and its end) on edge cases.
  2. The grammars reject what the processor rejects: a label outside the set, altered text, nesting, empty spans,
     ending before the input is copied.
  3. Tokenization: the grammars admit the model's natural (canonical) tokenization of a correct tagging; the
     Token-Aware processor does not always (documented limitation, e.g. the ".</" token after "U.S.").
  4. The grammar processors work as HF logits processors (the path used by evaluationNER_cons_gen.py).
  5. (slow) Long inputs: the Token-Aware processor on a 100k-character input; llguidance's hard grammar-size cap.

Needs the Qwen3 tokenizer (downloaded on first use), xgrammar and llguidance; no model, no GPU.
    pytest tests/                 # fast tests
    pytest tests/ --runslow       # also the long-input tests
"""
import os
import subprocess
import sys
import tempfile
import textwrap
import types

import pytest
import torch

xgr = pytest.importorskip("xgrammar")
llguidance = pytest.importorskip("llguidance")
import llguidance.hf  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from utils.TokTrie import build_toktrie_from_tokenizer  # noqa: E402
from utils.TrieSpanConstrainedProcessorTokenAware import TrieSpanConstrainedProcessorTokenAware  # noqa: E402
from utils.grammar_tagging import (  # noqa: E402
    GrammarTaggingFactory, build_ebnf, build_lark, llguidance_limits, OPEN_PREFIX, OPEN_SUFFIX, CLOSE,
)

TOKENIZER = "Qwen/Qwen3-0.6B"  # same tokenizer as the paper's Qwen3-8B
LABELS = ["PER", "ORG", "LOC", "MISC"]

# (input text, gold spans as (substring, label), in order of appearance)
CASES = {
    "two_entities": ("Japan began the defence of their Asian Cup title .", [("Japan", "LOC"), ("Asian Cup", "MISC")]),
    "entity_at_end": ("He met Barack Obama", [("Barack Obama", "PER")]),
    "adjacent_entities": ("UK EU talks", [("UK", "LOC"), ("EU", "ORG")]),
    "digits_after_entity": ("Mansfield 21 5 9 7", [("Mansfield", "ORG")]),
    "punctuation_in_entity": ("the U.S. said", [("U.S.", "LOC")]),
    "non_ascii": ("Zürich and 北京 were mentioned", [("Zürich", "LOC"), ("北京", "LOC")]),
    "literal_angle_bracket": ("a < b in Paris", [("Paris", "LOC")]),
    "whole_input": ("Germany", [("Germany", "LOC")]),
    "no_entity": ("nothing to tag here .", []),
}


def tagged(text, spans):
    out, cur = [], 0
    for surface, label in spans:
        start = text.index(surface, cur)
        out += [text[cur:start], f"{OPEN_PREFIX}{label}{OPEN_SUFFIX}{surface}{CLOSE}"]
        cur = start + len(surface)
    return "".join(out + [text[cur:]])


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(TOKENIZER)


@pytest.fixture(scope="module")
def toktrie(tok):
    return build_toktrie_from_tokenizer(tok)


@pytest.fixture(scope="module")
def engines(tok):
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tok, vocab_size=len(tok)), cache_enabled=False)
    return {"xgrammar": compiler, "llguidance": llguidance.hf.from_tokenizer(tok)}


class Matcher:
    """Common interface over one XGrammar / llguidance matcher for one input."""

    def __init__(self, engine, engines, tok, text):
        self.engine, self.tok = engine, tok
        if engine == "xgrammar":
            self.m = xgr.GrammarMatcher(engines["xgrammar"].compile_grammar(build_ebnf(text, LABELS)))
        else:
            self.m = llguidance.LLMatcher(engines["llguidance"], llguidance.grammar_from("lark", build_lark(text, LABELS)),
                                          limits=llguidance_limits())
            assert not self.m.is_error(), self.m.get_error()

    def accept(self, token_id):
        return self.m.accept_token(token_id) if self.engine == "xgrammar" else self.m.consume_token(token_id)

    def accepts_end(self):
        if self.engine == "xgrammar":
            return self.m.accept_token(self.tok.eos_token_id) or self.m.is_completed()
        return self.m.is_accepting()

    def accepts_all(self, ids):
        """True iff every token is accepted and the grammar accepts the end afterwards."""
        return all(self.accept(t) for t in ids) and self.accepts_end()


def token_aware(tok, toktrie, text):
    return TrieSpanConstrainedProcessorTokenAware(LABELS, text, tok, toktrie, model_eos_token_id=tok.eos_token_id,
                                                  tokenizer_eos_token_id=tok.eos_token_id)


def token_aware_path(tok, toktrie, text, target):
    """Greedy path of the Token-Aware processor through `target`; asserts it reaches the end and may stop there."""
    ta, tgt, pos, path = token_aware(tok, toktrie, text), target.encode("utf-8"), 0, []
    while pos < len(tgt):
        best = max((t for t in ta._allowed_tokens()
                    if toktrie.token_id_to_bytes.get(t) and tgt.startswith(toktrie.token_id_to_bytes[t], pos)),
                   key=lambda t: len(toktrie.token_id_to_bytes[t]), default=None)
        assert best is not None, f"Token-Aware dead end at byte {pos} of {target!r}"
        ta._advance_state(best); path.append(best); pos += len(toktrie.token_id_to_bytes[best])
    assert ta._allowed_tokens() & ta.eos_token_ids, "Token-Aware does not allow EOS after the full copy"
    return path


def admissible_under_token_aware(tok, toktrie, text, ids):
    ta = token_aware(tok, toktrie, text)
    for t in ids:
        if t not in ta._allowed_tokens():
            return False
        ta._advance_state(t)
    return True


# 1. same string language -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ["xgrammar", "llguidance"])
@pytest.mark.parametrize("case", list(CASES))
def test_grammar_accepts_token_aware_path(engine, case, tok, toktrie, engines):
    text, spans = CASES[case]
    path = token_aware_path(tok, toktrie, text, tagged(text, spans))
    assert Matcher(engine, engines, tok, text).accepts_all(path)


# 2. rejections ----------------------------------------------------------------------------------------------------

TEXT = "Japan began the defence of their Asian Cup title ."
INVALID = {
    "label_outside_set": "<SPAN><LABEL>PERSON</LABEL>Japan</SPAN> began the defence of their Asian Cup title .",
    "altered_text": "<SPAN><LABEL>LOC</LABEL>Japon</SPAN> began the defence of their Asian Cup title .",
    "nested_span": "<SPAN><LABEL>MISC</LABEL><SPAN><LABEL>LOC</LABEL>Japan</SPAN></SPAN> began the defence of their Asian Cup title .",
    "empty_span": "<SPAN><LABEL>LOC</LABEL></SPAN>Japan began the defence of their Asian Cup title .",
    "unclosed_span": "<SPAN><LABEL>LOC</LABEL>Japan began the defence of their Asian Cup title .",
    "stops_early": "<SPAN><LABEL>LOC</LABEL>Japan</SPAN> began the defence",
    "tag_before_space": "Japan<SPAN><LABEL>MISC</LABEL> began</SPAN> the defence of their Asian Cup title .",
}


@pytest.mark.parametrize("engine", ["xgrammar", "llguidance"])
@pytest.mark.parametrize("case", list(INVALID))
def test_grammar_rejects_invalid_output(engine, case, tok, engines):
    ids = tok.encode(INVALID[case], add_special_tokens=False)
    assert not Matcher(engine, engines, tok, TEXT).accepts_all(ids)


@pytest.mark.parametrize("case", list(INVALID))
def test_token_aware_rejects_invalid_output(case, tok, toktrie):
    ids = tok.encode(INVALID[case], add_special_tokens=False)
    ta = token_aware(tok, toktrie, TEXT)
    for t in ids:
        if t not in ta._allowed_tokens():
            return
        ta._advance_state(t)
    assert not (ta._allowed_tokens() & ta.eos_token_ids), "Token-Aware accepted an invalid output"


# 3. tokenization ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ["xgrammar", "llguidance"])
@pytest.mark.parametrize("case", list(CASES))
def test_grammar_admits_natural_tokenization(engine, case, tok, engines):
    """A grammar constrains the string, so the tokenizer's own tokenization of a correct output is always admissible."""
    text, spans = CASES[case]
    assert Matcher(engine, engines, tok, text).accepts_all(tok.encode(tagged(text, spans), add_special_tokens=False))


def test_token_aware_blocks_natural_close_after_punctuation(tok, toktrie, engines):
    """Documented limitation: the natural tokenization of "U.S.</SPAN>" ends in one ".</" token, which the Token-Aware
    processor never offers (it copies "." as an input token and then writes "</SPAN>" in its fixed tokenization)."""
    text, spans = CASES["punctuation_in_entity"]
    natural = tok.encode(tagged(text, spans), add_special_tokens=False)
    if ".</" not in [tok.decode([t]) for t in natural]:
        pytest.skip("this tokenizer does not merge '.' with '</'")
    assert not admissible_under_token_aware(tok, toktrie, text, natural)
    assert Matcher("xgrammar", engines, tok, text).accepts_all(natural)


# 4. HF logits processors (as used by evaluationNER_cons_gen.py) ---------------------------------------------------

@pytest.mark.parametrize("engine", ["xgrammar_tagging", "llguidance_tagging"])
def test_factory_processor_masks(engine, tok):
    model = types.SimpleNamespace(config=types.SimpleNamespace(vocab_size=len(tok) + 256))  # model vocab > tokenizer
    factory = GrammarTaggingFactory(engine, tok, model, LABELS)
    V = model.config.vocab_size
    good = tok.encode(tagged(TEXT, [("Japan", "LOC"), ("Asian Cup", "MISC")]), add_special_tokens=False) + [tok.eos_token_id]
    proc, seq = factory(TEXT), torch.tensor([[1, 2, 3]])
    for t in good:
        assert torch.isfinite(proc(seq, torch.zeros(1, V))[0, t]), tok.decode([t])
        seq = torch.cat([seq, torch.tensor([[t]])], 1)
    proc, seq = factory(TEXT), torch.tensor([[1, 2, 3]])
    for t in tok.encode(INVALID["label_outside_set"], add_special_tokens=False):
        scores = proc(seq, torch.zeros(1, V))
        if not torch.isfinite(scores[0, t]):
            return
        seq = torch.cat([seq, torch.tensor([[t]])], 1)
    pytest.fail("invalid label was never masked")


# 5. long inputs ---------------------------------------------------------------------------------------------------

def long_input(n_chars):
    unit = "Japan began the defence of their Asian Cup title . "
    reps = n_chars // len(unit) + 1
    text = (unit * reps).strip()
    return text, [("Japan", "LOC"), ("Asian Cup", "MISC")] * reps


@pytest.mark.slow
def test_token_aware_handles_100k_characters(tok, toktrie):
    text, spans = long_input(100_000)
    assert len(token_aware_path(tok, toktrie, text, tagged(text, spans))) > 20_000


@pytest.mark.slow
def test_llguidance_per_character_grammar_hits_symbol_cap():
    """Characterization of llguidance (checked with 1.9.1): grammar symbols use 16-bit ids, so the per-character
    grammar (about 3 symbols per character) cannot be built for ~10k+ characters, whatever the parser limits.
    Runs in a subprocess because the failure is a Rust panic. If a later version lifts the cap, this test fails."""
    code = textwrap.dedent(f"""
        import llguidance, llguidance.hf
        from transformers import AutoTokenizer
        from utils.grammar_tagging import build_lark, llguidance_limits
        text = ("Japan began the defence of their Asian Cup title . " * 400)[:20000]
        m = llguidance.LLMatcher(llguidance.hf.from_tokenizer(AutoTokenizer.from_pretrained("{TOKENIZER}")),
                                 llguidance.grammar_from("lark", build_lark(text, {LABELS!r})), limits=llguidance_limits())
        print("ERROR" if m.is_error() else "OK", (m.get_error() or "").splitlines()[0] if m.is_error() else "")
    """)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
    p = subprocess.run(["bash", "-c", f"ulimit -s unlimited; exec {sys.executable} {f.name}"],
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    os.unlink(f.name)
    assert "ERROR" in p.stdout and ("u16" in p.stdout or "symbols" in p.stdout), p.stdout + p.stderr[-500:]
