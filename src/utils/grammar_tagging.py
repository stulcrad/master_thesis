"""
Per-input grammar baseline for constrained tagging, on off-the-shelf grammar engines (XGrammar, llguidance).

For a fixed input text, the valid tagged outputs form a regular language, so they can be compiled into a grammar
per input instead of being enforced by the trie processors. The grammars' string language:
  - the output with markup removed is exactly the input;
  - a span is <SPAN><LABEL>l</LABEL>...</SPAN> with l in labels, not nested, holding at least one character;
  - a tag may open before character i unless input[i] is a space or a literal '<';
  - a span may close at any character boundary once it holds text.

This is the string language of TrieSpanConstrainedProcessorTokenAware except for tags before a space. The grammars
never open a tag before a space. Token-Aware does in two cases, decided by the rest of the current input token:
  - it is " " alone: Token-Aware offers its unspaced open tag before that space, so it admits a span that starts
    with the space or holds only the space:
        "Mansfield<SPAN><LABEL>ORG</LABEL> 21</SPAN> 5"   and   "Mansfield<SPAN><LABEL>ORG</LABEL> </SPAN>21 5".
    Qwen3's tokenizer makes such a token, for example, before a digit run (" 21" is " " + "2" + "1") and for the
    first of two spaces.
  - it starts with two spaces: the spaced open tag consumes one space and lands before the next, as in
    "a <SPAN><LABEL>PER</LABEL>  b</SPAN> c" for "a   b c" (Qwen3: "a" + "  " + " b" + " c"). Qwen3 makes such
    tokens for runs of three or more spaces (indentation) and for trailing double spaces.
The grammars reject these outputs. A space followed by other text in the same input token (" Japan") is not
affected: Token-Aware then writes " <SPAN>..." and the tag lands after the space, as in the grammars. CoNLL-2003 and
UNER inputs are joined with single spaces, so only the first case occurs there. Along CoNLL-2003 gold walks with
the Qwen3-8B tokenizer, Token-Aware's mask holds a token that the grammar's mask lacks at 4 of 504 steps (1,081
characters), 12 of 1,329 (2,676) and 35 of 2,929 (5,284). Each of these steps is a lone-space step outside a span;
there is no other difference with build_ebnf on XGrammar and with build_lark on llguidance without forced tokens.
With llguidance's default forced tokens (used by GrammarTaggingFactory), llguidance also leaves one Token-Aware token
out of its mask at a few steps (1 of 504 at 1,081 characters, 2 of 1,329 at 2,676), where it forces the canonical
token. tests/test_grammar_tagging.py checks the property (forced tokens off); the counts are from a separate
measurement.

What else differs is the tokenization: a grammar engine admits every token whose bytes keep the output in the
language, while the processors copy along the input's own tokens and write tags in one fixed tokenization.

States per character position i, as right-linear rules:
  o_i  outside a span,  t_i  span just opened (nothing copied yet),  s_i  inside a span with text copied.

Only reasoning-off runs are supported: the two-phase reasoning logic lives in the trie processors.
"""
import json
import re
import threading
import warnings
from typing import List

import numpy as np
import torch
from transformers import LogitsProcessor

OPEN_PREFIX = "<SPAN><LABEL>"
OPEN_SUFFIX = "</LABEL>"
CLOSE = "</SPAN>"

# Stack of the worker thread that compiles an llguidance grammar (see llguidance_matcher). The Lark compiler recurses
# about once per rule of the right-linear chain: build_lark needs 8-16 MB at 5k input characters and 16-32 MB at 10k
# (llguidance 1.9.1). On the default 8 MB main-thread stack, compilation segfaults from about 2.5k characters.
# 1 GB covers inputs well past the 16-bit symbol cap (~23k characters). The stack is reserved address space: only
# the pages the compiler touches become resident.
LLG_COMPILE_STACK_BYTES = 1 << 30

# XGrammar 0.2.6 and later grow ~16.6 * n^2 bytes per matcher while decoding an n-character per-input grammar.
XGRAMMAR_LONG_INPUT_CHARS = 5000


def _lit(s: str) -> str:
    """
    String literal; JSON escaping is valid in both XGrammar EBNF and llguidance Lark.

    json.dumps leaves DEL (U+007F) raw, and llguidance's Lark lexer rejects a raw DEL inside a string literal
    ("lexer error"), so it is written as the JSON escape \\u007f, which both engines read.
    """
    return json.dumps(s, ensure_ascii=False).replace("\x7f", "\\u007f")


def _can_open(text: str, i: int) -> bool:
    """Whether the grammars let a tag open before character i (see the module docstring)."""
    return i < len(text) and text[i] not in (" ", "<")


def build_ebnf(text: str, labels: List[str]) -> str:
    """XGrammar EBNF grammar of all valid taggings of `text`."""
    n = len(text)
    lab = " | ".join(_lit(l) for l in labels)
    lines = ["root ::= o0", f"open ::= {_lit(OPEN_PREFIX)} ({lab}) {_lit(OPEN_SUFFIX)}"]
    for i, ch in enumerate(text):
        c = _lit(ch)
        alts = [f"{c} o{i + 1}"]
        if _can_open(text, i):
            alts.append(f"open t{i}")
            lines.append(f"t{i} ::= {c} s{i + 1}")
        lines.append(f"o{i} ::= " + " | ".join(alts))
        # s_0 is unreachable: a span must copy one character before it can be inside at s_i.
        if i > 0:
            lines.append(f"s{i} ::= {c} s{i + 1} | {_lit(CLOSE)} o{i}")
    lines.append(f'o{n} ::= ""')
    lines.append(f"s{n} ::= {_lit(CLOSE)} o{n}")
    return "\n".join(lines)


def build_lark(text: str, labels: List[str], shared_chars: bool = True) -> str:
    """
    llguidance Lark grammar with the same rules as build_ebnf; o_n is the empty alternative.

    llguidance turns every occurrence of an inline string literal into its own grammar symbol, and grammar symbol
    ids are 16-bit. With shared_chars (the default), each distinct input character, and "</SPAN>", is declared once
    as a one-character rule (`c74: "J"`) that every position references. That leaves about 2.8 symbols per input
    character instead of 6.6 with the literals written inline (shared_chars=False, the encoding before this option
    existed). Both encodings give identical masks at every step (tests/test_grammar_tagging.py). See llguidance_limits
    for the input sizes each one reaches.
    """
    n = len(text)
    if n == 0:
        return 'start: ""'  # o_0 is the end: only the empty output (a span must hold a character)
    lab = " | ".join(_lit(l) for l in labels)
    lines = ["start: o0", f"open: {_lit(OPEN_PREFIX)} ({lab}) {_lit(OPEN_SUFFIX)}"]
    if shared_chars:
        sym = {ch: f"c{ord(ch)}" for ch in sorted(set(text))}
        close = "close"
        lines.append(f"close: {_lit(CLOSE)}")
        lines += [f"{name}: {_lit(ch)}" for ch, name in sym.items()]
    else:
        sym = {ch: _lit(ch) for ch in set(text)}
        close = _lit(CLOSE)

    def o(j):
        return "" if j == n else f"o{j}"

    for i, ch in enumerate(text):
        c = sym[ch]
        alts = [f"{c} {o(i + 1)}".strip()]
        if _can_open(text, i):
            alts.append(f"open t{i}")
            lines.append(f"t{i}: {c} s{i + 1}")
        lines.append(f"o{i}: " + " | ".join(alts))
        if i > 0:
            lines.append(f"s{i}: {c} s{i + 1} | {close} {o(i)}".rstrip())
    lines.append(f"s{n}: {close}")
    return "\n".join(lines)


def llguidance_limits():
    """
    Parser limits raised far above llguidance's defaults.

    With the defaults, the right-recursive grammar is rejected at the last token of a valid output from about 2,000
    input characters. The end-of-input completion row exceeds max_items_in_row=2000: accepted at 1,937 characters,
    rejected at 2,066 with "Current row has 2108 items; max is 2000". The raised limits remove this failure.

    No limit lifts llguidance's 16-bit cap on grammar symbols (`grammar.symbols.len() < u16::MAX`). How far an input
    gets depends on the encoding. Measured with llguidance 1.9.1 on CoNLL-2003 text:
      - build_lark (shared character rules), 2.81 symbols per character: compiles at 23,209 characters, not at 25,006;
      - build_lark(shared_chars=False), inline literals, 6.6 symbols per character: compiles at 9,712, not at 9,919.
    A single-regex encoding of the whole language has no symbol cap (100k characters with raised lexer limits; see
    scripts/grammar_baseline/engines/README.md).
    """
    import llguidance

    return llguidance.LLParserLimits(max_items_in_row=10_000_000, step_max_items=100_000_000,
                                     max_grammar_size=100_000_000, max_lexer_states=100_000_000)


_stack_size_lock = threading.Lock()


def llguidance_matcher(llg_tokenizer, lark: str, limits=None, stack_bytes: int = LLG_COMPILE_STACK_BYTES,
                       log_level: int = 1):
    """
    llguidance.LLMatcher for a Lark grammar, compiled on a worker thread with a `stack_bytes` stack.

    Only grammar compilation recurses deeply (about once per rule of the right-linear chain). The returned matcher is
    then used on the caller's thread with its normal stack, so callers need no `ulimit -s unlimited`. Building
    llguidance.LLMatcher directly on a thread with the default 8 MB stack segfaults from about 2.5k input characters.
    Grammar errors, including the 16-bit symbol cap, are reported by matcher.is_error() / get_error(), not raised.
    log_level is LLMatcher's (0 silent, 1 warnings, 2 verbose).
    """
    import llguidance

    box = {}

    def compile_grammar():
        try:
            box["matcher"] = llguidance.LLMatcher(llg_tokenizer, llguidance.grammar_from("lark", lark),
                                                  log_level=log_level, limits=limits)
        except BaseException as e:  # re-raised on the caller's thread
            box["error"] = e

    # threading.stack_size is process-wide: set it only while this thread is created.
    with _stack_size_lock:
        previous = threading.stack_size(stack_bytes)
        try:
            worker = threading.Thread(target=compile_grammar, name="llguidance-compile", daemon=True)
            worker.start()
        finally:
            threading.stack_size(previous)
    worker.join()
    if "error" in box:
        raise box["error"]
    return box["matcher"]


def xgrammar_has_memory_regression(version: str) -> bool:
    """
    Whether an XGrammar version has the decoding-time memory regression, i.e. is 0.2.6 or later.

    The upper end is open: 0.2.6 to 0.2.9 (the latest release) were checked, and InitializeFsmStateFlags on the main
    branch is unchanged (commit 3fe3932, 2026-11-18). Close the range once a release with a fix has been measured.

    In these versions EarleyParser::InitializeFsmStateFlags (cpp/earley_parser.cc) does
    `flags_cache.resize(fsm.NumStates())`, where `fsm` is a view into the FSM of the whole grammar (about 16.6 states
    per input character here). Every rule the parser visits for the first time therefore allocates an array the size
    of the whole grammar, so one matcher grows by about 16.6 * n^2 bytes for an n-character input: 1.7 GB at 10k
    characters, 9.7 GB at 25k. The cache was added in commit 09a12a1, "Cache parser state properties (#706)", first
    released in 0.2.6. No XGrammar setting changes it (max_rollback_tokens is ignored). 0.2.5.post1 is linear: 79 MB
    at 10k, 463 MB at 100k. A build patched to key the cache by (rule, state) reports 0.2.9 as well and does not
    have the problem.
    """
    m = re.match(r"(\d+)\.(\d+)\.(\d+)", version or "")
    return bool(m) and tuple(int(x) for x in m.groups()) >= (0, 2, 6)


_xgrammar_warned = False


def warn_xgrammar_long_input(version: str, n_chars: int) -> None:
    """Warn once per process when an XGrammar version with the memory regression gets a long per-input grammar."""
    global _xgrammar_warned
    if _xgrammar_warned or n_chars <= XGRAMMAR_LONG_INPUT_CHARS or not xgrammar_has_memory_regression(version):
        return
    _xgrammar_warned = True
    warnings.warn(
        f"xgrammar {version}: versions from 0.2.6 on (checked up to 0.2.9; the main branch is unchanged as of "
        f"2026-11-18) grow memory quadratically while decoding a per-input grammar "
        f"(about 16.6 * n^2 bytes per matcher for n input characters: 1.7 GB at 10k, 9.7 GB at 25k), because "
        f"EarleyParser::InitializeFsmStateFlags sizes a per-rule cache to the whole grammar (xgrammar PR #706). No "
        f"setting avoids it. xgrammar 0.2.5.post1 is linear (79 MB at 10k). This input has {n_chars} characters. "
        f"Ignore this warning for a build patched to key the cache by (rule, state).",
        RuntimeWarning, stacklevel=3)


class LLGuidanceTaggingProcessor(LogitsProcessor):
    """
    HF LogitsProcessor around one llguidance.LLMatcher (batch size 1).

    GrammarTaggingFactory builds the matcher with llguidance_matcher, which compiles the grammar on a large-stack
    worker thread, so no `ulimit -s unlimited` is needed. The deep recursion is in compilation only; this processor
    computes masks and consumes tokens on the generation thread with its normal stack.
    """

    def __init__(self, matcher, vocab_size: int):
        import llguidance.torch as llg_torch

        self._llg_torch = llg_torch
        self.matcher = matcher
        self.vocab_size = vocab_size
        self.bitmask = llg_torch.allocate_token_bitmask(1, vocab_size)
        self.prompt_len = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.prompt_len is None:
            self.prompt_len = input_ids.shape[1]
        elif input_ids.shape[1] > self.prompt_len:
            self.matcher.consume_token(int(input_ids[0, -1]))
        self._llg_torch.fill_next_token_bitmask(self.matcher, self.bitmask, 0)
        bits = np.unpackbits(self.bitmask.numpy().view(np.uint8), bitorder="little")[: self.vocab_size]
        # The model's logits row can be longer (padded vocab) or, in principle, shorter than the tokenizer's vocab.
        n = min(bits.shape[0], scores.shape[-1])
        allowed = torch.zeros(scores.shape[-1], dtype=torch.bool, device=scores.device)
        allowed[:n] = torch.from_numpy(bits[:n].copy()).bool().to(scores.device)
        return scores.masked_fill(~allowed, -float("inf"))


class GrammarTaggingFactory:
    """Builds a fresh per-input grammar processor; the engine's tokenizer data is prepared once per model."""

    def __init__(self, engine: str, tokenizer, model, labels: List[str]):
        self.engine = engine
        self.labels = labels
        self.tokenizer = tokenizer
        if engine == "xgrammar_tagging":
            import xgrammar as xgr

            vocab_size = getattr(model.config, "vocab_size", None)
            if vocab_size is None:
                vocab_size = model.config.text_config.vocab_size
            info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size)
            # Every input gets its own grammar, so the compiler cache would never hit.
            self.compiler = xgr.GrammarCompiler(info, cache_enabled=False)
            self.xgrammar_version = _package_version("xgrammar")
        elif engine == "llguidance_tagging":
            import llguidance.hf

            self.llg_tokenizer = llguidance.hf.from_tokenizer(tokenizer)
        else:
            raise ValueError(f"unknown grammar engine {engine!r}")

    def __call__(self, input_text: str) -> LogitsProcessor:
        # The grammar spells the raw text, so the model must be able to emit exactly its bytes. A tokenizer that
        # normalizes (Qwen3 applies NFC) cannot, and the gold tokenization would be rejected at the first change.
        if self.tokenizer.decode(self.tokenizer.encode(input_text, add_special_tokens=False)) != input_text:
            raise ValueError("tokenizer does not round-trip the input text (normalization); grammar cannot match it")
        if self.engine == "xgrammar_tagging":
            import xgrammar as xgr

            warn_xgrammar_long_input(self.xgrammar_version, len(input_text))
            return xgr.contrib.hf.LogitsProcessor(self.compiler.compile_grammar(build_ebnf(input_text, self.labels)))
        matcher = llguidance_matcher(self.llg_tokenizer, build_lark(input_text, self.labels), limits=llguidance_limits())
        if matcher.is_error():
            raise RuntimeError(f"llguidance grammar error: {matcher.get_error()}")
        return LLGuidanceTaggingProcessor(matcher, self.llg_tokenizer.vocab_size)


def _package_version(name: str) -> str:
    """Installed distribution version, or "" if unknown (e.g. a source tree without metadata)."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return ""
