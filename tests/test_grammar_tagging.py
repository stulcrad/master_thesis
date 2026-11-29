"""
Tests for the per-input grammar baseline (utils.grammar_tagging) against the Token-Aware processor.

What is checked:
  1. Gold paths: both grammars accept the Token-Aware path (and its end) on edge cases.
  2. The grammars reject what the processor rejects: a label outside the set, altered text, nesting, empty spans,
     ending before the input is copied.
  3. Tokenization: the grammars admit the model's natural (canonical) tokenization of a correct tagging; the
     Token-Aware processor does not always (documented limitation, e.g. the ".</" token after "U.S.").
  4. The grammar processors work as HF logits processors (the path used by evaluationNER_cons_gen.py).
  5. (slow) Long inputs: the Token-Aware processor on a 100k-character input.
  6. The string-language difference: Token-Aware may open a tag before a space (the rest of the input token is " "
     alone, or starts with two spaces), the grammars never do. Along CoNLL-2003 gold walks (single spaces only) the
     lone-space steps are the only place where Token-Aware's mask leaves the grammars'.
  7. build_lark's shared character rules give the same llguidance masks as inline literals at every step of
     CoNLL-2003 gold walks (Token-Aware path and canonical tokenization); (slow) a 15k-character input now compiles.
  8. llguidance_matcher compiles on a large-stack thread: a 5k-character grammar builds and walks in a process with
     an 8 MB stack, where (slow control) llguidance.LLMatcher on the main thread segfaults.
  9. The XGrammar memory warning: affected versions (0.2.6 and later), at most one warning per process.
 10. Edge inputs: an empty input and DEL (U+007F) in the text or a label build and work on both engines.
 11. engines/llguidance/token_grammar.py: the token-id grammar's masks equal Token-Aware's allowed sets on random
     walks, also where a tag's first token is a copy token (" <", "</").

Needs the Qwen3-0.6B and Qwen3-8B tokenizers (downloaded on first use; with HF_HUB_OFFLINE=1 they must be cached).
A test that needs xgrammar or llguidance is skipped, with that reason, when the engine is not installed; the
Token-Aware and pure-Python tests still run. Check the skip reasons (pytest -rs): a run that skips every engine test
has verified only those. The CoNLL-2003 tests also need the dataset (lhoestq/conll2003, loaded at run time, never
stored in the repository) and skip without it. No model, no GPU.
    pytest tests/                 # fast tests
    pytest tests/ --runslow       # also the long-input tests
"""
import importlib.util
import os
import random
import re
import subprocess
import sys
import tempfile
import textwrap
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer

try:
    import xgrammar as xgr
except ImportError:
    xgr = None
try:
    import llguidance
    import llguidance.hf
    import llguidance.torch as llg_torch
except ImportError:
    llguidance = llg_torch = None

needs_xgrammar = pytest.mark.skipif(xgr is None, reason="xgrammar is not installed")
needs_llguidance = pytest.mark.skipif(llguidance is None, reason="llguidance is not installed")
# the engine parameter of the grammar tests; each engine's cases skip when it is missing
ENGINES = [pytest.param("xgrammar", marks=needs_xgrammar), pytest.param("llguidance", marks=needs_llguidance)]

from utils.TokTrie import build_toktrie_from_tokenizer  # noqa: E402
from utils.TrieSpanConstrainedProcessorTokenAware import TrieSpanConstrainedProcessorTokenAware  # noqa: E402
import utils.grammar_tagging as grammar_tagging  # noqa: E402
from utils.grammar_tagging import (  # noqa: E402
    GrammarTaggingFactory, build_ebnf, build_lark, llguidance_limits, llguidance_matcher,
    xgrammar_has_memory_regression, OPEN_PREFIX, OPEN_SUFFIX, CLOSE,
)

TOKENIZER = "Qwen/Qwen3-0.6B"  # same tokenizer as the paper's Qwen3-8B
TOKENIZER_8B = "Qwen/Qwen3-8B"  # the paper's model, for the tests on CoNLL-2003 gold walks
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
    """The installed engines' per-tokenizer data: XGrammar's compiler, llguidance's tokenizer."""
    out = {}
    if xgr is not None:
        out["xgrammar"] = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tok, vocab_size=len(tok)),
                                              cache_enabled=False)
    if llguidance is not None:
        out["llguidance"] = llguidance.hf.from_tokenizer(tok)
    return out


class Matcher:
    """Common interface over one XGrammar / llguidance matcher for one input."""

    def __init__(self, engine, engines, tok, text, labels=LABELS):
        self.engine, self.tok = engine, tok
        if engine == "xgrammar":
            self.m = xgr.GrammarMatcher(engines["xgrammar"].compile_grammar(build_ebnf(text, labels)))
        else:
            self.m = llguidance_matcher(engines["llguidance"], build_lark(text, labels), limits=llguidance_limits())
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


# 1. gold paths: the grammars accept the Token-Aware path ---------------------------------------------------------

@pytest.mark.parametrize("engine", ENGINES)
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


@pytest.mark.parametrize("engine", ENGINES)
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

@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("case", list(CASES))
def test_grammar_admits_natural_tokenization(engine, case, tok, engines):
    """A grammar constrains the string, so the tokenizer's own tokenization of a correct output is always admissible."""
    text, spans = CASES[case]
    assert Matcher(engine, engines, tok, text).accepts_all(tok.encode(tagged(text, spans), add_special_tokens=False))


@needs_xgrammar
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

FACTORY_ENGINES = [pytest.param("xgrammar_tagging", marks=needs_xgrammar),
                   pytest.param("llguidance_tagging", marks=needs_llguidance)]


def hf_model_stub(tok):
    return types.SimpleNamespace(config=types.SimpleNamespace(vocab_size=len(tok) + 256))  # model vocab > tokenizer


@pytest.mark.parametrize("engine", FACTORY_ENGINES)
def test_factory_processor_masks(engine, tok):
    model = hf_model_stub(tok)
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


def run_isolated(code, stack_kb=8192):
    """Run `code` in a fresh Python process whose main-thread stack limit is `stack_kb` (ulimit -s), without core
    dumps. Returns the CompletedProcess; a segfault shows as a negative returncode (the shell execs Python)."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(textwrap.dedent(code))
    try:
        return subprocess.run(["bash", "-c", f"ulimit -s {stack_kb} && ulimit -c 0 && exec {sys.executable} {f.name}"],
                              capture_output=True, text=True, timeout=600,
                              env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    finally:
        os.unlink(f.name)


# 6. the string-language difference: a tag before a space ----------------------------------------------------------

# (input text, an output Token-Aware admits and the grammars reject, the input token that allows it)
SPACE_TAG_CASES = {
    # Qwen3 tokenizes " 21" as " " + "2" + "1": the rest of the input token is " " alone, so Token-Aware offers its
    # unspaced open tag before it.
    "lone_space_span_starts_with_the_space": ("Mansfield 21 5 9 7", "Mansfield<SPAN><LABEL>ORG</LABEL> 21</SPAN> 5 9 7",
                                              " "),
    "lone_space_span_holds_only_the_space": ("Mansfield 21 5 9 7", "Mansfield<SPAN><LABEL>ORG</LABEL> </SPAN>21 5 9 7",
                                             " "),
    # "a   b c" is "a" + "  " + " b" + " c": the spaced open tag consumes one space of "  " and lands before the second.
    "two_space_token": ("a   b c", "a <SPAN><LABEL>PER</LABEL>  b</SPAN> c", "  "),
}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("case", list(SPACE_TAG_CASES))
def test_tag_before_space_admitted_by_token_aware_only(engine, case, tok, toktrie, engines):
    """Documented difference (module docstring of utils.grammar_tagging): Token-Aware opens a tag before a space when
    the rest of the input token is " " alone (unspaced open tag) or starts with two spaces (the spaced open tag eats
    one); the grammars never open a tag before a space. Compare INVALID["tag_before_space"]: before " began" (space
    and text in one input token) Token-Aware writes " <SPAN>..." instead, and both reject the tag before the space."""
    text, output, needed = SPACE_TAG_CASES[case]
    if needed not in [tok.decode([t]) for t in tok.encode(text, add_special_tokens=False)]:
        pytest.skip(f"this tokenizer makes no {needed!r} input token here")
    path = token_aware_path(tok, toktrie, text, output)  # asserts Token-Aware reaches the end and allows EOS
    assert not Matcher(engine, engines, tok, text).accepts_all(path)
    assert not Matcher(engine, engines, tok, text).accepts_all(tok.encode(output, add_special_tokens=False))


@pytest.mark.parametrize("engine", ENGINES)
def test_no_tag_before_literal_angle_bracket_after_space(engine, tok, toktrie, engines):
    """Not a difference: after "a" in "a < b in Paris", Token-Aware offers its spaced open tag, whose first token
    ' <' is also the copy of the next input token ' <'. The processor reads it as the copy, so no tag can open
    before the '<'."""
    text = CASES["literal_angle_bracket"][0]
    output = "a <SPAN><LABEL>LOC</LABEL>< b in Paris"
    ids = tok.encode(output, add_special_tokens=False)
    assert not admissible_under_token_aware(tok, toktrie, text, ids)
    assert not Matcher(engine, engines, tok, text).accepts_all(ids)


# CoNLL-2003 gold walks with the paper's tokenizer ----------------------------------------------------------------

@pytest.fixture(scope="module")
def tok8b():
    try:
        return AutoTokenizer.from_pretrained(TOKENIZER_8B)
    except OSError as e:
        pytest.skip(f"{TOKENIZER_8B} tokenizer not available: {e}")


@pytest.fixture(scope="module")
def toktrie8b(tok8b):
    return build_toktrie_from_tokenizer(tok8b)


@pytest.fixture(scope="module")
def llg8b(tok8b):
    if llguidance is None:
        pytest.skip("llguidance is not installed")
    return llguidance.hf.from_tokenizer(tok8b)


@pytest.fixture(scope="module")
def conll_test():
    """CoNLL-2003 test sentences, loaded at run time; the repository holds no CoNLL text."""
    from utils.span_datasets import load_ner_dataset

    try:
        return load_ner_dataset("conll2003", "all")[0]
    except Exception as e:  # no network and no cache, or the datasets library is missing
        pytest.skip(f"CoNLL-2003 not available: {e}")


def conll_gold(conll, n_chars):
    """Consecutive CoNLL-2003 test sentences joined by spaces until n_chars is reached (as scaling_test.py), and
    their gold tagging. Returns (text, tagged)."""
    from utils.span_datasets import bio_tags_to_char_spans

    toks, tags = [], []
    for ex in conll:
        if len(" ".join(toks)) >= n_chars:
            break
        toks.extend(ex["tokens"])
        tags.extend(ex["tags"])
    text = " ".join(toks)
    out, cur = [], 0
    for sp in sorted(bio_tags_to_char_spans(toks, tags), key=lambda s: s["start"]):
        out += [text[cur:sp["start"]], f"{OPEN_PREFIX}{sp['label']}{OPEN_SUFFIX}{text[sp['start']:sp['end']]}{CLOSE}"]
        cur = sp["end"]
    return text, "".join(out + [text[cur:]])


def bit(mask, t):
    return bool((int(mask[0, t >> 5]) >> (t & 31)) & 1)


@pytest.fixture(scope="module")
def xgr8b(tok8b):
    if xgr is None:
        pytest.skip("xgrammar is not installed")
    return xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tok8b, vocab_size=len(tok8b)), cache_enabled=False)


@pytest.mark.parametrize("n_chars", [1000, 2500, pytest.param(5000, marks=pytest.mark.slow)])
def test_token_aware_leaves_grammar_masks_only_before_lone_spaces(n_chars, tok8b, toktrie8b, llg8b, xgr8b, conll_test):
    """Along the Token-Aware gold walk, every token Token-Aware allows is also in the grammar's mask (build_ebnf on
    XGrammar, build_lark on llguidance with forced tokens off), except at lone-space input tokens outside a span.
    There the extra tokens are exactly the first tokens of the unspaced open tags."""
    text, target = conll_gold(conll_test, n_chars)
    path = token_aware_path(tok8b, toktrie8b, text, target)
    ta = token_aware(tok8b, toktrie8b, text)
    nospace_open = {block[0] for block in ta.label_open_blocks_nospace.values()}
    xm = xgr.GrammarMatcher(xgr8b.compile_grammar(build_ebnf(text, LABELS)))
    # With forced tokens on, llguidance narrows some masks to the canonical token, which hides 1-3 Token-Aware tokens.
    lm = llguidance_matcher(llg8b, '%llguidance { "no_forcing": true }\n' + build_lark(text, LABELS),
                            limits=llguidance_limits())
    assert not lm.is_error(), lm.get_error()
    xbm, lbm = xgr.allocate_token_bitmask(1, len(tok8b)), llg_torch.allocate_token_bitmask(1, llg8b.vocab_size)
    lone_steps = 0
    for k, t in enumerate(path):
        allowed = ta._allowed_tokens() - ta.eos_token_ids
        xm.fill_next_token_bitmask(xbm, 0)
        llg_torch.fill_next_token_bitmask(lm, lbm, 0)
        extra = {a for a in allowed if not (bit(xbm, a) and bit(lbm, a))}
        if ta.STATE == "OUTSIDE" and ta._current_remaining_bytes() == b" ":
            lone_steps += 1
            assert extra and extra == nospace_open & allowed, f"step {k}: {[tok8b.decode([a]) for a in extra]}"
        else:
            assert not extra, f"step {k} ({ta.STATE}): {[tok8b.decode([a]) for a in extra]}"
        ta._advance_state(t)
        assert xm.accept_token(t) and lm.consume_token(t), f"token {k} rejected"
    assert lone_steps > 0, "no lone-space step in this input, so nothing was tested"


# 7. build_lark: shared character rules -----------------------------------------------------------------------------

def assert_same_llguidance_masks(m_a, m_b, ids, vocab_size, eos, canonical):
    """Walk ids through two matchers in lockstep; the full mask must be identical before every token and at the end.
    For the canonical tokenization each token must also be in the mask (llguidance's forced-token logic may leave
    1-3 Token-Aware tokens out of its masks, which is not what is tested here)."""
    bm_a, bm_b = llg_torch.allocate_token_bitmask(1, vocab_size), llg_torch.allocate_token_bitmask(1, vocab_size)
    for k, t in enumerate(ids + [None]):
        llg_torch.fill_next_token_bitmask(m_a, bm_a, 0)
        llg_torch.fill_next_token_bitmask(m_b, bm_b, 0)
        assert torch.equal(bm_a, bm_b), f"masks differ before token {k} of {len(ids)}"
        if t is None:
            break
        if canonical:
            assert bit(bm_a, t), f"canonical token {k} not in the mask"
        assert m_a.consume_token(t) and m_b.consume_token(t), f"token {k} rejected"
    assert bit(bm_a, eos) and m_a.is_accepting() and m_b.is_accepting()


@pytest.mark.parametrize("n_chars", [1000, pytest.param(5000, marks=pytest.mark.slow),
                                     pytest.param(9000, marks=pytest.mark.slow)])
@pytest.mark.parametrize("walk", ["token_aware", "canonical"])
def test_build_lark_shared_chars_gives_same_masks(walk, n_chars, tok8b, toktrie8b, llg8b, conll_test):
    """Shared one-character rules (build_lark's default) and inline literals (the former encoding) give bit-identical
    llguidance masks at every step of a CoNLL-2003 gold walk and at its end. 9,000 characters stays below the
    inline encoding's symbol cap (~9.7k)."""
    text, target = conll_gold(conll_test, n_chars)
    if walk == "canonical":
        ids = tok8b.encode(target, add_special_tokens=False)
    else:
        ids = token_aware_path(tok8b, toktrie8b, text, target)
    shared = llguidance_matcher(llg8b, build_lark(text, LABELS), limits=llguidance_limits())
    inline = llguidance_matcher(llg8b, build_lark(text, LABELS, shared_chars=False), limits=llguidance_limits())
    assert not shared.is_error(), shared.get_error()
    assert not inline.is_error(), inline.get_error()
    assert_same_llguidance_masks(shared, inline, ids, llg8b.vocab_size, tok8b.eos_token_id, walk == "canonical")


@needs_llguidance
def test_build_lark_declares_each_character_once(tok, engines):
    """Each distinct character (quotes, backslash, DEL and non-ASCII included) and "</SPAN>" is declared once; the
    position rules o_i, t_i, s_i only reference them. The grammar compiles and accepts the untagged text."""
    text = 'a "b" a\\b, Zürich 北京 < c\x7f'
    g = build_lark(text, LABELS)
    for ch in set(text):
        assert g.count(f"\nc{ord(ch)}: ") == 1, repr(ch)
    assert g.count('"</SPAN>"') == 1
    position_rules = [line for line in g.splitlines() if re.match(r"[ots]\d+: ", line)]
    assert len(position_rules) > len(text) and not any('"' in line for line in position_rules)
    m = llguidance_matcher(engines["llguidance"], g, limits=llguidance_limits())
    assert not m.is_error(), m.get_error()
    assert all(m.consume_token(t) for t in tok.encode(text, add_special_tokens=False)) and m.is_accepting()


@pytest.mark.slow
def test_build_lark_shared_chars_lifts_symbol_cap(tok8b, llg8b):
    """A 15k-character input exceeds llguidance's 16-bit symbol cap with inline literals (6.6 symbols per character,
    cap ~9.7k) but compiles with shared character rules (about 2.8 per character, cap ~23k), and its gold tagging
    walks to the end. If a later llguidance lifts the cap, the first assertion fails (checked with 1.9.1)."""
    text, spans = long_input(15_000)
    inline = llguidance_matcher(llg8b, build_lark(text, LABELS, shared_chars=False), limits=llguidance_limits())
    assert inline.is_error() and "u16" in inline.get_error(), inline.get_error()
    shared = llguidance_matcher(llg8b, build_lark(text, LABELS), limits=llguidance_limits())
    assert not shared.is_error(), shared.get_error()
    ids = tok8b.encode(tagged(text, spans), add_special_tokens=False)
    assert all(shared.consume_token(t) for t in ids) and shared.is_accepting()


# 8. llguidance_matcher: compilation on a large-stack thread ------------------------------------------------------

STACK_TEST_CODE = """
    import resource
    import llguidance, llguidance.hf, llguidance.torch as llg_torch
    from transformers import AutoTokenizer
    from utils.grammar_tagging import build_lark, llguidance_limits, llguidance_matcher
    print("STACK_LIMIT", resource.getrlimit(resource.RLIMIT_STACK)[0], flush=True)
    tok = AutoTokenizer.from_pretrained({tokenizer!r})
    lt = llguidance.hf.from_tokenizer(tok)
    text, target, labels = {text!r}, {target!r}, {labels!r}
    if {direct!r}:
        m = llguidance.LLMatcher(lt, llguidance.grammar_from("lark", build_lark(text, labels)), limits=llguidance_limits())
    else:
        m = llguidance_matcher(lt, build_lark(text, labels), limits=llguidance_limits())
    assert not m.is_error(), m.get_error()
    print("COMPILED", flush=True)
    bm = llg_torch.allocate_token_bitmask(1, lt.vocab_size)
    for t in tok.encode(target, add_special_tokens=False):  # walk on the 8 MB main thread
        llg_torch.fill_next_token_bitmask(m, bm, 0)
        assert (int(bm[0, t >> 5]) >> (t & 31)) & 1 and m.consume_token(t)
    llg_torch.fill_next_token_bitmask(m, bm, 0)
    print("WALKED" if m.is_accepting() else "NOT_ACCEPTING", flush=True)
"""


def stack_test(direct):
    text, spans = long_input(5000)
    return run_isolated(STACK_TEST_CODE.format(tokenizer=TOKENIZER, text=text, target=tagged(text, spans),
                                               labels=LABELS, direct=direct), stack_kb=8192)


@needs_llguidance
def test_llguidance_matcher_works_with_8mb_stack():
    """A 5k-character grammar compiles through llguidance_matcher, and its gold tagging walks with full masks on the
    main thread, in a process limited to an 8 MB stack: no `ulimit -s unlimited` needed."""
    p = stack_test(direct=False)
    assert f"STACK_LIMIT {8192 * 1024}" in p.stdout, p.stdout + p.stderr[-2000:]
    assert p.returncode == 0 and "WALKED" in p.stdout, p.stdout + p.stderr[-2000:]


@needs_llguidance
@pytest.mark.slow
def test_llguidance_direct_compile_overflows_8mb_stack():
    """Control for the test above (checked with llguidance 1.9.1): the same grammar built with llguidance.LLMatcher on
    the 8 MB main thread segfaults during compilation. If a later llguidance compiles without deep recursion, this
    fails, and the worker thread in llguidance_matcher is no longer needed."""
    p = stack_test(direct=True)
    assert f"STACK_LIMIT {8192 * 1024}" in p.stdout, p.stdout + p.stderr[-2000:]
    assert p.returncode < 0 and "COMPILED" not in p.stdout, (p.returncode, p.stdout, p.stderr[-2000:])


@needs_llguidance
def test_llguidance_matcher_reraises_on_caller_thread(engines):
    with pytest.raises(TypeError):
        llguidance_matcher(engines["llguidance"], None)
    quiet = llguidance_matcher(engines["llguidance"], build_lark("ab", LABELS), log_level=0)  # passed to LLMatcher
    assert not quiet.is_error() and not quiet.consume_token(engines["llguidance"].eos_token)


# 9. XGrammar memory warning ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("version, affected", [("0.2.3", False), ("0.2.5.post1", False), ("0.2.6", True),
                                               ("0.2.8", True), ("0.2.9", True), ("0.2.9+local", True),
                                               ("0.2.10", True), ("0.3.0", True), ("1.0.0", True), ("", False)])
def test_xgrammar_memory_regression_versions(version, affected):
    """Open upper end: InitializeFsmStateFlags is unchanged on XGrammar's main branch after 0.2.9 (checked
    2026-11-18), so later versions count as affected until a fixed release is measured."""
    assert xgrammar_has_memory_regression(version) is affected


def test_xgrammar_long_input_warns_once(monkeypatch):
    monkeypatch.setattr(grammar_tagging, "_xgrammar_warned", False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        grammar_tagging.warn_xgrammar_long_input("0.2.5.post1", 100_000)  # linear version: silent
        grammar_tagging.warn_xgrammar_long_input("0.2.9", 5_000)  # short input: silent
        grammar_tagging.warn_xgrammar_long_input("0.2.9", 5_001)
        grammar_tagging.warn_xgrammar_long_input("0.2.8", 50_000)  # already warned in this process
    assert len(caught) == 1 and issubclass(caught[0].category, RuntimeWarning)
    assert "0.2.9" in str(caught[0].message) and "0.2.5.post1" in str(caught[0].message)


# 10. edge inputs --------------------------------------------------------------------------------------------------

# (input text, labels, outputs that must be accepted). json.dumps leaves DEL raw, and llguidance's Lark lexer rejects
# a raw DEL in a string literal; an empty input once gave build_lark an undefined start rule.
EDGE_CASES = {
    "empty_input": ("", LABELS, [""]),
    "del_in_text": ("a\x7fb c", LABELS, ["a\x7fb c", "<SPAN><LABEL>PER</LABEL>a\x7fb</SPAN> c"]),
    "del_in_label": ("ab c", ["I\x7fJ"], ["ab c", "<SPAN><LABEL>I\x7fJ</LABEL>ab</SPAN> c"]),
}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("case", list(EDGE_CASES))
def test_grammar_edge_inputs(engine, case, tok, engines):
    text, labels, outputs = EDGE_CASES[case]
    for output in outputs:
        ids = tok.encode(output, add_special_tokens=False)
        assert Matcher(engine, engines, tok, text, labels).accepts_all(ids), repr(output)
    altered = tok.encode(text + "x", add_special_tokens=False)
    assert not Matcher(engine, engines, tok, text, labels).accepts_all(altered)


@pytest.mark.parametrize("engine", FACTORY_ENGINES)
@pytest.mark.parametrize("case", list(EDGE_CASES))
def test_factory_edge_inputs(engine, case, tok):
    """GrammarTaggingFactory builds a processor for every edge input (it used to raise RuntimeError on llguidance)."""
    text, labels, outputs = EDGE_CASES[case]
    model = hf_model_stub(tok)
    proc, seq = GrammarTaggingFactory(engine, tok, model, labels)(text), torch.tensor([[1, 2, 3]])
    for t in tok.encode(outputs[-1], add_special_tokens=False) + [tok.eos_token_id]:
        assert torch.isfinite(proc(seq, torch.zeros(1, model.config.vocab_size))[0, t]), tok.decode([t])
        seq = torch.cat([seq, torch.tensor([[t]])], 1)


@pytest.mark.parametrize("engine", FACTORY_ENGINES)
def test_factory_rejects_normalized_input(engine, tok):
    """A decomposed e + U+0301 comes back precomposed from Qwen3's tokenizer, so no grammar over it can be matched."""
    with pytest.raises(ValueError, match="round-trip"):
        GrammarTaggingFactory(engine, tok, hf_model_stub(tok), ["PER"])("cafe\u0301 x")


# 11. engines/llguidance/token_grammar.py: Token-Aware as a token-id grammar -------------------------------------

TOKEN_GRAMMAR_PY = Path(__file__).resolve().parents[1] / "scripts/grammar_baseline/engines/llguidance/token_grammar.py"

# Inputs where the processor's copy-first rule decides: the spaced open tag's first token " <" is also the copy of the
# input token " <", and the close tag's first token "</" is also the copy of the input token "</". Plus the space cases.
TOKEN_GRAMMAR_TEXTS = {"spaced_open_tag_is_a_copy": "a < b in Paris", "close_tag_is_a_copy": "Paris x</y z",
                       "lone_space": "Mansfield 21 5", "two_space_token": "a   b c", "non_ascii": "Zürich 北京 ."}


def load_token_grammar():
    """The bench module, loaded from its file (engines/ itself must not go on sys.path, see benchenv)."""
    spec = importlib.util.spec_from_file_location("engines_llguidance_token_grammar", TOKEN_GRAMMAR_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@needs_llguidance
@pytest.mark.parametrize("case", list(TOKEN_GRAMMAR_TEXTS))
def test_token_grammar_masks_equal_token_aware(case, tok, toktrie, engines):
    """At every step of 40 random walks through the processor (and at their end), llguidance's mask for
    build_token_grammar(..., "ids") equals Token-Aware's allowed set (EOS ids aside). Where a tag's first token is also
    a copy token, Token-Aware reads it as the copy, so the grammar must not let the tag continue after it."""
    text = TOKEN_GRAMMAR_TEXTS[case]
    lt, vocab, rng = engines["llguidance"], engines["llguidance"].vocab_size, random.Random(0)
    grammar = load_token_grammar().build_token_grammar(token_aware(tok, toktrie, text), toktrie, "ids", shared=True)
    bm = llg_torch.allocate_token_bitmask(1, vocab)
    for walk in range(40):
        m, ta = llguidance_matcher(lt, grammar), token_aware(tok, toktrie, text)
        assert not m.is_error(), m.get_error()
        for step in range(10_000):
            allowed = ta._allowed_tokens()
            llg_torch.fill_next_token_bitmask(m, bm, 0)
            mask = set(np.flatnonzero(np.unpackbits(bm.numpy().view(np.uint8), bitorder="little")[:vocab]).tolist())
            extra, missing = (mask - allowed) - ta.eos_token_ids, (allowed - mask) - ta.eos_token_ids
            assert not extra and not missing, (walk, step, [tok.decode([t]) for t in sorted(extra | missing)])
            if allowed & ta.eos_token_ids:
                assert tok.eos_token_id in mask and m.is_accepting(), (walk, step)
                break
            t = rng.choice(sorted(allowed - ta.eos_token_ids))
            ta._advance_state(t)
            assert m.consume_token(t), (walk, step)
