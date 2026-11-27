"""
Per-input grammar baseline for constrained tagging, on off-the-shelf grammar engines (XGrammar, llguidance).

For a fixed input text, the valid tagged outputs form a regular language, so they can be compiled into a grammar
per input instead of being enforced by the trie processors. The grammar mirrors the string language of
TrieSpanConstrainedProcessorTokenAware:
  - the output with markup removed is exactly the input;
  - a span is <SPAN><LABEL>l</LABEL>...</SPAN> with l in labels, not nested, holding at least one character;
  - a tag may open at character i unless input[i] is a space (the processors open after it) or a literal '<';
  - a span may close at any character boundary once it holds text.
What differs is the tokenization: a grammar engine admits every token whose bytes keep the output in the language,
while the processors copy along the input's own tokens and write tags in one fixed tokenization.

States per character position i, as right-linear rules:
  o_i  outside a span,  t_i  span just opened (nothing copied yet),  s_i  inside a span with text copied.

Only reasoning-off runs are supported: the two-phase reasoning logic lives in the trie processors.
"""
import json
from typing import List

import numpy as np
import torch
from transformers import LogitsProcessor

OPEN_PREFIX = "<SPAN><LABEL>"
OPEN_SUFFIX = "</LABEL>"
CLOSE = "</SPAN>"


def _lit(ch: str) -> str:
    """String literal for one character; JSON escaping is valid in both XGrammar EBNF and llguidance Lark."""
    return json.dumps(ch, ensure_ascii=False)


def _can_open(text: str, i: int) -> bool:
    """Whether a tag may open before character i (same rule as the trie processors, see module docstring)."""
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


def build_lark(text: str, labels: List[str]) -> str:
    """llguidance Lark grammar, same rules as build_ebnf; o_n is the empty alternative."""
    n = len(text)
    lab = " | ".join(_lit(l) for l in labels)
    lines = ["start: o0", f"open: {_lit(OPEN_PREFIX)} ({lab}) {_lit(OPEN_SUFFIX)}"]

    def o(j):
        return "" if j == n else f"o{j}"

    for i, ch in enumerate(text):
        c = _lit(ch)
        alts = [f"{c} {o(i + 1)}".strip()]
        if _can_open(text, i):
            alts.append(f"open t{i}")
            lines.append(f"t{i}: {c} s{i + 1}")
        lines.append(f"o{i}: " + " | ".join(alts))
        if i > 0:
            lines.append(f"s{i}: {c} s{i + 1} | {_lit(CLOSE)} {o(i)}".rstrip())
    lines.append(f"s{n}: {_lit(CLOSE)}")
    return "\n".join(lines)


def llguidance_limits():
    """
    Parser limits raised far above llguidance's defaults. With the defaults, a grammar of a ~2.5k-character input
    already rejects the final token of a valid output (the end-of-input completion exceeds the per-step item
    budget). Raising them gives the engine its best shot; inputs of ~10k characters still fail on a hard internal
    cap (16-bit grammar symbol ids, about 3 symbols per character here).
    """
    import llguidance

    return llguidance.LLParserLimits(max_items_in_row=10_000_000, step_max_items=100_000_000,
                                     max_grammar_size=100_000_000, max_lexer_states=100_000_000)


class LLGuidanceTaggingProcessor(LogitsProcessor):
    """
    HF LogitsProcessor around one llguidance.LLMatcher (batch size 1).

    Long inputs build deep right-recursive grammars: run with `ulimit -s unlimited`, otherwise llguidance
    segfaults on inputs from ~2.5k characters (one batch-64 CoNLL input is ~4.7k).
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
        if engine == "xgrammar_tagging":
            import xgrammar as xgr

            vocab_size = getattr(model.config, "vocab_size", None)
            if vocab_size is None:
                vocab_size = model.config.text_config.vocab_size
            info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size)
            # Every input gets its own grammar, so the compiler cache would never hit.
            self.compiler = xgr.GrammarCompiler(info, cache_enabled=False)
        elif engine == "llguidance_tagging":
            import llguidance.hf

            self.llg_tokenizer = llguidance.hf.from_tokenizer(tokenizer)
        else:
            raise ValueError(f"unknown grammar engine {engine!r}")

    def __call__(self, input_text: str) -> LogitsProcessor:
        if self.engine == "xgrammar_tagging":
            import xgrammar as xgr

            return xgr.contrib.hf.LogitsProcessor(self.compiler.compile_grammar(build_ebnf(input_text, self.labels)))
        import llguidance

        matcher = llguidance.LLMatcher(self.llg_tokenizer, llguidance.grammar_from("lark", build_lark(input_text, self.labels)),
                                       limits=llguidance_limits())
        if matcher.is_error():
            raise RuntimeError(f"llguidance grammar error: {matcher.get_error()}")
        return LLGuidanceTaggingProcessor(matcher, self.llg_tokenizer.vocab_size)
