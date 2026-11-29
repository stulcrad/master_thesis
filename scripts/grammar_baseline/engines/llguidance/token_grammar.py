"""
The Token-Aware processor written as an llguidance grammar over TOKEN IDS (`<[id]>` terminals).

build_token_grammar() generates a right-linear Lark grammar from the processor's own state space for one input:
(input token k, byte offset b inside it) x {outside, span opened without text, span with text}. The copy alternatives
are every vocabulary token whose bytes are a prefix of the remaining bytes of input token k (exactly
TrieSpanConstrainedProcessorTokenAware._allowed_copy_tokens); the tags are the processor's fixed token sequences
(variants with and without a leading space, under the same conditions as in _allowed_tokens).

Copy first, as in _advance_state: when a tag's first token is also a copy token at that position, the processor reads
it as the copy, so the tag can never start there. Examples: the spaced open tag's first token " <" when the input
token is " <" ("a < b"), or the close tag's first token "</" when the input token is "</" ("x</y"). The grammar
leaves those tag alternatives out; otherwise, after that token, its mask would also allow the tag's second token.

  variant "ids"    copy AND tags as token ids    -> the processor's admissible sets (bench config llg-tokenaware-*)
  variant "mixed"  copy as token ids, tags as text literals (tags in any tokenization)
  shared=True      every token id is one rule `k<id>: <[id]>`, so all its occurrences share one grammar symbol

check_token_grammar.py compares the grammar's masks with the processor's allowed sets at every step.
"""
from utils.grammar_tagging import OPEN_PREFIX, OPEN_SUFFIX, CLOSE, _lit


def build_token_grammar(ta, toktrie, variant="ids", shared=True):
    """ta: a fresh TrieSpanConstrainedProcessorTokenAware for the input; toktrie: its TokTrie."""
    labels = list(ta.labels)
    tb = ta.input_token_bytes
    starts = ta._token_start_offsets
    bounds = ta._char_boundary_offsets
    K = len(tb)

    def norm(k, b):
        while k < K and b >= len(tb[k]):
            k, b = k + 1, 0
        return k, b

    def name(kind, k, b):
        return "" if (kind == "o" and k == K) else f"{kind}_{k}_{b}"

    used = set()

    def T(t):
        if not shared:
            return f"<[{t}]>"
        used.add(t)
        return f"k{t}"
    ids = lambda seq: " ".join(T(t) for t in seq)
    blocks = {"open_sp": ta.label_open_blocks, "open_ns": ta.label_open_blocks_nospace}
    if variant == "ids":
        def open_body(kind, labs):
            return " | ".join(f"({ids(blocks[kind][l])})" for l in labs)
        close = ids(ta.SPAN_CLOSE)
    elif variant == "mixed":
        def open_body(kind, labs):
            lab = " | ".join(_lit(l) for l in labs)
            return f"{_lit((' ' if kind == 'open_sp' else '') + OPEN_PREFIX)} ({lab}) {_lit(OPEN_SUFFIX)}"
        close = _lit(CLOSE)
    else:
        raise ValueError(variant)

    def open_ref(kind, copies):
        """The open tag of `kind` for the labels whose block cannot be read as a copy here ("" if none)."""
        labs = [l for l in labels if blocks[kind][l][0] not in copies]
        if not labs:
            return ""
        return kind if len(labs) == len(labels) else f"({open_body(kind, labs)})"

    lines = ["start: " + ("o_0_0" if K else '""'), f"open_ns: {open_body('open_ns', labels)}",
             f"open_sp: {open_body('open_sp', labels)}", f"close: {close}"]
    for k in range(K):
        for b in range(len(tb[k])):
            rem = tb[k][b:]
            at_bound = (starts[k] + b) in bounds
            copy_set = toktrie.prefix_search(rem)
            copies = sorted(copy_set)
            nxt = {t: norm(k, b + len(toktrie.token_id_to_bytes[t])) for t in copies}
            # outside
            alts = [f"{T(t)} {name('o', *nxt[t])}".strip() for t in copies]
            if not rem.startswith(b"<") and at_bound:
                if rem.startswith(b" ") and rem[1:] and toktrie.prefix_search(rem[1:]):
                    ref, nxt_open = open_ref("open_sp", copy_set), norm(k, b + 1)
                else:
                    ref, nxt_open = open_ref("open_ns", copy_set), (k, b)
                if ref:
                    alts.append(f"{ref} {name('s0', *nxt_open)}")
            lines.append(f"o_{k}_{b}: " + " | ".join(alts))
            # span opened, nothing copied yet
            lines.append(f"s0_{k}_{b}: " + " | ".join(f"{T(t)} {name('s1', *nxt[t])}" for t in copies))
            # span with text
            alts = [f"{T(t)} {name('s1', *nxt[t])}" for t in copies]
            if at_bound and not (k == 0 and b == 0) and ta.SPAN_CLOSE[0] not in copy_set:
                alts.append(f"close {name('o', k, b)}".strip())
            lines.append(f"s1_{k}_{b}: " + " | ".join(alts))
    lines.append(f"s1_{K}_0: close")
    lines += [f"k{t}: <[{t}]>" for t in sorted(used)]
    return "\n".join(lines)
