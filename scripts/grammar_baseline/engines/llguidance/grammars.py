"""
llguidance Lark encodings of the per-input tagging grammar. Every encoding has the same string language as the repo's
build_lark, except `word`, which allows tags only at whitespace word boundaries.

  perchar      the repo's utils.grammar_tagging.build_lark with every character an inline literal, the encoding the
               recorded results used (build_lark(..., shared_chars=False) since build_lark got that option): rules
               o_i / t_i / s_i.
               llguidance makes every inline literal occurrence its own grammar symbol (about 6.6 symbols per
               character), so the 16-bit symbol index runs out at about 9.7k characters.
  2rules       scaling_test.build_2rules: t_i folded into o_i
  sharedterm   as perchar, but every distinct character (and "</SPAN>") is ONE lowercase rule `cNN: "x"`, referenced
               everywhere, so all its occurrences share one symbol (2.83 symbols per character; compiles up to
               about 23k characters)
  sharedterm-upper  as perchar, but every distinct character is ONE uppercase Lark terminal `C_NN: "x"`
  sharedterm2  sharedterm + 2rules (ran at 32.5k characters, fails to compile at 50k)
  leftrec      left-linear: po_i / pt_i / ps_i = prefixes whose text without tags is x[:i] (outside / span just
               opened / inside a span with text); start -> po_n. Inline literals, so it runs out of symbols early too.
  leftrec-shared  leftrec with shared one-character rules. Passes with llguidance's DEFAULT parser limits. The
               Earley parser has no Leo optimization, so in the right-recursive encodings the row that completes the
               output holds about n items (default limit 2000 per row); in the left-linear one the work moves to
               row 0, which is not limit-checked, and every step costs O(n) instead.
  word         scaling_test.build_word (tags only at word boundaries)
  regex        the whole language as ONE Lark terminal (a DAG of token definitions O_i / S_i): the Earley parser sees
               a single lexeme and llguidance's derivative-based lexer does all the work. No symbol cap; with default
               lexer limits it fails at 50k ("initial lexer configuration too big"), with raised lexer limits
               (limits "maxed" in bench.py) it runs at 100k.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import benchenv  # noqa: E402

benchenv.add_repo_paths()

from utils.grammar_tagging import build_lark, _lit, _can_open, OPEN_PREFIX, OPEN_SUFFIX, CLOSE  # noqa: E402
import scaling_test as st  # noqa: E402


# An empty input admits only the empty output (a span must hold a character); the builders below would reference an
# undefined o0 / po0 / O_0 for it.
EMPTY_INPUT = 'start: ""'


def build_lark_inline(text, labels):
    """utils.grammar_tagging.build_lark with inline literals, whichever version of build_lark is installed."""
    import inspect
    if "shared_chars" in inspect.signature(build_lark).parameters:
        return build_lark(text, labels, shared_chars=False)
    return build_lark(text, labels)


def _open_rule(labels):
    return f"open: {_lit(OPEN_PREFIX)} (" + " | ".join(_lit(l) for l in labels) + f") {_lit(OPEN_SUFFIX)}"


def _char_rules(text, upper=False):
    """A name for each distinct character, plus the definitions."""
    names, lines = {}, []
    for ch in sorted(set(text)):
        nm = (f"C_{ord(ch)}" if upper else f"c{ord(ch)}")
        names[ch] = nm
        lines.append(f"{nm}: {_lit(ch)}")
    return names, lines


def build_sharedterm(text, labels, upper=False):
    n = len(text)
    if n == 0:
        return EMPTY_INPUT
    names, defs = _char_rules(text, upper)
    close = "CLOSE" if upper else "close"
    lines = ["start: o0", _open_rule(labels), f"{close}: {_lit(CLOSE)}"] + defs

    def o(j):
        return "" if j == n else f"o{j}"

    for i, ch in enumerate(text):
        c = names[ch]
        alts = [f"{c} {o(i + 1)}".strip()]
        if _can_open(text, i):
            alts.append(f"open t{i}")
            lines.append(f"t{i}: {c} s{i + 1}")
        lines.append(f"o{i}: " + " | ".join(alts))
        if i > 0:
            lines.append(f"s{i}: {c} s{i + 1} | {close} {o(i)}".rstrip())
    lines.append(f"s{n}: {close}")
    return "\n".join(lines)


def build_sharedterm2(text, labels):
    n = len(text)
    if n == 0:
        return EMPTY_INPUT
    names, defs = _char_rules(text)
    lines = ["start: o0", _open_rule(labels), f"close: {_lit(CLOSE)}"] + defs
    o = lambda j: "" if j == n else f"o{j}"
    for i, ch in enumerate(text):
        c = names[ch]
        alts = [f"{c} {o(i + 1)}".strip()]
        if _can_open(text, i):
            alts.append(f"open {c} s{i + 1}")
        lines.append(f"o{i}: " + " | ".join(alts))
        if i > 0:
            lines.append(f"s{i}: {c} s{i + 1} | close {o(i)}".rstrip())
    lines.append(f"s{n}: close")
    return "\n".join(lines)


def build_leftrec(text, labels, shared=False):
    """
    Left-linear grammar of the same language.
      po_i: text without tags x[:i], outside a span       (i >= 1)
      pt_i: text without tags x[:i], a span just opened    (only if a tag may open before x[i])
      ps_i: text without tags x[:i], inside a span with >= 1 character copied (i >= 1)
      po_{i+1} -> po_i c_i          po_i -> ps_i CLOSE
      pt_i     -> po_i OPEN         (pt_0 -> OPEN)
      ps_{i+1} -> ps_i c_i | pt_i c_i
    po_0 is the empty prefix, so it is inlined (po_1 -> c_0, pt_0 -> OPEN). start -> po_n.
    """
    n = len(text)
    if n == 0:
        return EMPTY_INPUT
    if shared:
        names, defs = _char_rules(text)
        lit = lambda ch: names[ch]
        close = "close"
        lines = ["start: po" + str(n), _open_rule(labels), f"close: {_lit(CLOSE)}"] + defs
    else:
        lit = _lit
        close = _lit(CLOSE)
        lines = ["start: po" + str(n), _open_rule(labels)]
    po = lambda i: "" if i == 0 else f"po{i}"
    has_ps = [False] * (n + 1)
    for i in range(1, n + 1):
        has_ps[i] = (i >= 2 and has_ps[i - 1]) or _can_open(text, i - 1)
    for i in range(1, n + 1):
        c = lit(text[i - 1])
        alts = [f"{po(i - 1)} {c}".strip()]
        if has_ps[i]:
            alts.append(f"ps{i} {close}")
        lines.append(f"po{i}: " + " | ".join(alts))
        if has_ps[i]:
            alts = []
            if i >= 2 and has_ps[i - 1]:
                alts.append(f"ps{i - 1} {c}")
            if _can_open(text, i - 1):
                alts.append(f"pt{i - 1} {c}")
            lines.append(f"ps{i}: " + " | ".join(alts))
    for i in range(n):
        if _can_open(text, i):
            lines.append(f"pt{i}: {po(i)} open".strip())
    return "\n".join(lines)


def build_regex(text, labels):
    """The whole language as one terminal: O_i / S_i are token (regex) definitions referencing each other."""
    n = len(text)
    if n == 0:
        return EMPTY_INPUT
    lab = " | ".join(_lit(l) for l in labels)
    lines = ["start: DOC", f"OPEN: {_lit(OPEN_PREFIX)} ({lab}) {_lit(OPEN_SUFFIX)}", f"CLOSE: {_lit(CLOSE)}"]
    o = lambda j: "" if j == n else f"O_{j}"
    for i, ch in enumerate(text):
        c = _lit(ch)
        alts = [f"{c} {o(i + 1)}".strip()]
        if _can_open(text, i):
            alts.append(f"OPEN {c} S_{i + 1}")
        lines.append(f"O_{i}: " + " | ".join(alts))
        if i > 0:
            lines.append(f"S_{i}: {c} S_{i + 1} | CLOSE {o(i)}".rstrip())
    lines.append(f"S_{n}: CLOSE")
    lines.append("DOC: O_0")
    return "\n".join(lines)


BUILDERS = {
    "perchar": lambda t, l: build_lark_inline(t, l),
    "2rules": lambda t, l: st.build_2rules(t, l, "lark"),
    "sharedterm": lambda t, l: build_sharedterm(t, l),
    "sharedterm-upper": lambda t, l: build_sharedterm(t, l, upper=True),
    "sharedterm2": lambda t, l: build_sharedterm2(t, l),
    "leftrec": lambda t, l: build_leftrec(t, l),
    "leftrec-shared": lambda t, l: build_leftrec(t, l, shared=True),
    "word": lambda t, l: st.build_word(t, l, "lark"),
    "regex": lambda t, l: build_regex(t, l),
}
