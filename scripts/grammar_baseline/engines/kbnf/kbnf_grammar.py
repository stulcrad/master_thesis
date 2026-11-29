"""Per-input KBNF grammars, the same rules as utils.grammar_tagging.build_ebnf / build_lark.

States per character position i (right-linear): o_i outside, t_i span just opened, s_i inside a span with text.
KBNF syntax: `name ::= body;`, concatenation by whitespace, double-quoted literals with backslash escapes.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import benchenv  # noqa: E402

benchenv.add_repo_paths()
from utils.grammar_tagging import _can_open, OPEN_PREFIX, OPEN_SUFFIX, CLOSE  # noqa: E402


def lit(s: str) -> str:
    out = []
    for ch in s:
        if ch in '"\\':
            out.append("\\" + ch)
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20:
            out.append("\\u{%x}" % ord(ch))
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def build_kbnf(text, labels, empty_end=False):
    """3 rules per character. empty_end=True: o_n ::= "" as in build_ebnf; False: o_n omitted as in build_lark.
    An empty input has no kbnf grammar: kbnf 0.4.2 rejects a grammar whose only string is the empty one ("The grammar
    after simplification is empty")."""
    n = len(text)
    lab = " | ".join(lit(l) for l in labels)
    lines = ["start ::= o0;", f"open ::= {lit(OPEN_PREFIX)} ({lab}) {lit(OPEN_SUFFIX)};"]

    def o(j):
        return f" o{j}" if (j < n or empty_end) else ""

    for i, ch in enumerate(text):
        c = lit(ch)
        alts = [f"{c}{o(i + 1)}"]
        if _can_open(text, i):
            alts.append(f"open t{i}")
            lines.append(f"t{i} ::= {c} s{i + 1};")
        lines.append(f"o{i} ::= " + " | ".join(alts) + ";")
        if i > 0:
            lines.append(f"s{i} ::= {c} s{i + 1} | {lit(CLOSE)}{o(i)};")
    if empty_end:
        lines.append(f'o{n} ::= "";')
    lines.append(f"s{n} ::= {lit(CLOSE)}{o(n)};")
    return "\n".join(lines)


def from_xgrammar_ebnf(ebnf: str) -> str:
    """scaling_test.build_2rules / build_word in 'ebnf' format -> KBNF: start rule name, ';' terminators.
    Their literals are json.dumps(ensure_ascii=False) strings, whose escapes (\\" and \\\\) KBNF also reads."""
    out = []
    for line in ebnf.splitlines():
        if line.startswith("root ::= "):
            line = "start ::= " + line[len("root ::= "):]
        out.append(line + ";")
    return "\n".join(out)


def build_variant(text, labels, variant):
    """variant: '3rules' (build_kbnf), '2rules' (no t_i rules), 'word' (tags only at whitespace word boundaries)."""
    if variant == "3rules":
        return build_kbnf(text, labels)
    import scaling_test as st
    fn = {"2rules": st.build_2rules, "word": st.build_word}[variant]
    return from_xgrammar_ebnf(fn(text, labels, "ebnf"))
