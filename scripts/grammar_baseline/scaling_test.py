"""
Scaling of the per-input grammar baseline (XGrammar, llguidance) against the Token-Aware processor on long inputs.

Inputs are built from CoNLL-2003 test sentences (in order, with their gold tags) up to each requested size. For every
size, the Token-Aware processor walks the gold tagging and the path is saved; then every engine configuration runs in
its own subprocess (so a crash, an out-of-memory kill or a timeout is recorded instead of ending the test). Each run
builds and compiles the grammar, walks the saved path computing the full mask before every token, and checks that the
end is accepted. Memory is measured from /proc/self/status relative to the resident set just before the grammar is
built: peak_mb is the peak (VmHWM, reset before building) over compile and decoding, held_after_compile_mb what stays
resident after compiling. For XGrammar, xgr_reported_mb is the compiled grammar's own `memory_size_bytes` estimate.

Engine configurations (--configs):
    xgrammar            XGrammar, per-character grammar (utils.grammar_tagging.build_ebnf)
    xgrammar-1thread    same, GrammarCompiler(max_threads=1)
    xgrammar-2rules     per-character grammar without the t_i rules (2 instead of 3 rules per character)
    xgrammar-word       tags only at whitespace word boundaries (2 rules per word; a smaller language, enough for
                        CoNLL/UNER, whose gold spans are word-aligned, but not for in-word spans such as ESA-MT's)
    llguidance          llguidance, per-character grammar (utils.grammar_tagging.build_lark with shared_chars=False,
                        the inline-literal encoding of results/scaling_*.jsonl), default parser limits
    llguidance-raised   same, with utils.grammar_tagging.llguidance_limits()
    llguidance-2rules   2 rules per character, raised limits
    llguidance-word     word-boundary grammar, raised limits
Each configuration runs with the default 8 MB stack and, if --stacks says so, with `ulimit -s unlimited`.

Usage:
    python scripts/grammar_baseline/scaling_test.py --model Qwen/Qwen3-8B --sizes 1000 5000 10000 25000 50000 100000 \
        --out scaling_qwen3-8b.jsonl
    python scripts/grammar_baseline/scaling_test.py --summary scaling_qwen3-8b.jsonl
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

CONFIGS = ["xgrammar", "xgrammar-1thread", "xgrammar-2rules", "xgrammar-word",
           "llguidance", "llguidance-raised", "llguidance-2rules", "llguidance-word"]
LABELS = ["PER", "ORG", "LOC", "MISC"]


def _status_mb(field):
    """VmRSS (resident now) or VmHWM (peak resident since the last reset) of this process, in MB."""
    for line in open("/proc/self/status"):
        if line.startswith(field + ":"):
            return int(line.split()[1]) / 1024
    raise KeyError(field)


def rss_mb():
    return _status_mb("VmRSS")


def reset_peak():
    """Reset VmHWM to the current RSS (Linux >= 4.0), so the peak of one phase can be measured on its own."""
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")


def peak_mb():
    return _status_mb("VmHWM")


def _empty_input(fmt):
    """Grammar of an empty input: only the empty output (a span must hold a character)."""
    return 'root ::= ""' if fmt == "ebnf" else 'start: ""'


def _render(rules, fmt):
    """rules: list of (name, [alternative, ...]), an alternative being a list of literals ('"x"') and rule names.
    The first rule is the start rule. fmt: 'ebnf' (XGrammar) or 'lark' (llguidance, which has no empty literal)."""
    lines = []
    for k, (name, alts) in enumerate(rules):
        if fmt == "ebnf":
            name = "root" if k == 0 else name
            body = " | ".join(" ".join(a) if a else '""' for a in alts)
            lines.append(f"{name} ::= {body}")
        else:
            name = "start" if k == 0 else name
            body = " | ".join(" ".join(a) for a in alts)
            lines.append(f"{name}: {body}")
    return "\n".join(lines)


def build_2rules(text, labels, fmt):
    """Per-character grammar with the span-opening step folded into o_i (no t_i rules): 2 rules per character."""
    from utils.grammar_tagging import _lit, _can_open, OPEN_PREFIX, OPEN_SUFFIX, CLOSE

    n = len(text)
    if n == 0:
        return _empty_input(fmt)
    o = lambda j: [] if j == n else [f"o{j}"]  # o_n is the empty string
    rules = [("start", [["o0"]]), ("open", [[_lit(OPEN_PREFIX), "(" + " | ".join(_lit(l) for l in labels) + ")", _lit(OPEN_SUFFIX)]])]
    for i, ch in enumerate(text):
        c = _lit(ch)
        rules.append((f"o{i}", [[c] + o(i + 1)] + ([["open", c, f"s{i + 1}"]] if _can_open(text, i) else [])))
        if i > 0:
            rules.append((f"s{i}", [[c, f"s{i + 1}"], [_lit(CLOSE)] + o(i)]))
    rules.append((f"s{n}", [[_lit(CLOSE)]]))
    return _render(rules, fmt)


def build_word(text, labels, fmt):
    """Tags open only at the start of a whitespace-delimited word and close only at the end of one."""
    from utils.grammar_tagging import _lit, OPEN_PREFIX, OPEN_SUFFIX, CLOSE

    parts = re.findall(r"\S+|\s+", text)  # words and the whitespace between them, in order
    m = len(parts)
    if m == 0:
        return _empty_input(fmt)
    w = lambda k: [f"w{k}"] if k < m else []  # w_m is the empty string
    rules = [("start", [["w0"]]), ("open", [[_lit(OPEN_PREFIX), "(" + " | ".join(_lit(l) for l in labels) + ")", _lit(OPEN_SUFFIX)]])]
    for k, p in enumerate(parts):
        if p.isspace() or p.startswith("<"):
            rules.append((f"w{k}", [[_lit(p)] + w(k + 1)]))
            continue
        # w_k: outside, before word k.  in_k: inside a span, right after word k.
        rules.append((f"w{k}", [[_lit(p)] + w(k + 1), ["open", _lit(p), f"in{k}"]]))
        alts = [[_lit(CLOSE)] + w(k + 1)]
        if k + 2 < m:  # the span may continue over the following whitespace and word
            alts.append([_lit(parts[k + 1]), _lit(parts[k + 2]), f"in{k + 2}"])
        rules.append((f"in{k}", alts))
    return _render(rules, fmt)


def prepare(model_id, sizes, work):
    """Build the inputs, walk them with Token-Aware, save text + path per size; returns the Token-Aware records."""
    from transformers import AutoTokenizer
    from utils.TokTrie import build_toktrie_from_tokenizer
    from utils.TrieSpanConstrainedProcessorTokenAware import TrieSpanConstrainedProcessorTokenAware
    from utils.span_datasets import load_ner_dataset, bio_tags_to_char_spans
    from utils.grammar_tagging import OPEN_PREFIX, OPEN_SUFFIX, CLOSE

    tok = AutoTokenizer.from_pretrained(model_id)
    toktrie = build_toktrie_from_tokenizer(tok)
    conll = load_ner_dataset("conll2003", "all")[0]
    records = []
    for n in sizes:
        toks, tags = [], []
        for ex in conll:
            if len(" ".join(toks)) >= n:
                break
            toks.extend(ex["tokens"]); tags.extend(ex["tags"])
        text = " ".join(toks)
        spans = sorted(bio_tags_to_char_spans(toks, tags), key=lambda s: s["start"])
        target, cur = [], 0
        for sp in spans:
            target += [text[cur:sp["start"]], f"{OPEN_PREFIX}{sp['label']}{OPEN_SUFFIX}{text[sp['start']:sp['end']]}{CLOSE}"]
            cur = sp["end"]
        target = "".join(target + [text[cur:]]).encode("utf-8")

        base = rss_mb(); reset_peak()
        t0 = time.perf_counter()
        ta = TrieSpanConstrainedProcessorTokenAware(LABELS, text, tok, toktrie, model_eos_token_id=tok.eos_token_id,
                                                    tokenizer_eos_token_id=tok.eos_token_id)
        init_s = time.perf_counter() - t0
        path, times, pos = [], [], 0
        while pos < len(target):
            t0 = time.perf_counter(); allowed = ta._allowed_tokens(); times.append(time.perf_counter() - t0)
            best = max((t for t in allowed if toktrie.token_id_to_bytes.get(t) and target.startswith(toktrie.token_id_to_bytes[t], pos)),
                       key=lambda t: len(toktrie.token_id_to_bytes[t]))
            ta._advance_state(best); path.append(best); pos += len(toktrie.token_id_to_bytes[best])
        rec = {"config": "token_aware", "size": n, "chars": len(text), "spans": len(spans), "steps": len(path),
               "status": "ok" if set(ta._allowed_tokens()) & ta.eos_token_ids else "end_not_accepted",
               "compile_s": round(init_s, 4), "step_ms_mean": round(np.mean(times) * 1e3, 4),
               "step_ms_max": round(max(times) * 1e3, 3), "peak_mb": round(peak_mb() - base, 1)}
        json.dump({"text": text, "path": path}, open(f"{work}/input_{n}.json", "w"))
        records.append(rec)
        print(json.dumps(rec), flush=True)
    return records


def run_engine(model_id, config, input_file):
    """One engine configuration on one saved input (called in a subprocess). Prints one JSON line."""
    from transformers import AutoTokenizer
    from utils.grammar_tagging import build_ebnf, build_lark, llguidance_limits

    d = json.load(open(input_file))
    text, path = d["text"], d["path"]
    tok = AutoTokenizer.from_pretrained(model_id)
    out = {"chars": len(text), "steps": len(path)}
    if config.startswith("xgrammar"):
        import xgrammar as xgr
        compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tok, vocab_size=len(tok)), cache_enabled=False,
                                       max_threads=1 if config == "xgrammar-1thread" else 8)
        bm = xgr.allocate_token_bitmask(1, len(tok))
        g_text = {"xgrammar-2rules": lambda: build_2rules(text, LABELS, "ebnf"),
                  "xgrammar-word": lambda: build_word(text, LABELS, "ebnf")}.get(config, lambda: build_ebnf(text, LABELS))
        base = rss_mb(); reset_peak()
        t0 = time.perf_counter(); grammar = xgr.Grammar.from_ebnf(g_text())
        out["parse_s"] = round(time.perf_counter() - t0, 3)
        t0 = time.perf_counter(); compiled = compiler.compile_grammar(grammar)
        out["compile_s"] = round(time.perf_counter() - t0, 3)
        # XGrammar's own estimate of the compiled grammar's size; compare with the measured RSS below.
        out["xgr_reported_mb"] = round(compiled.memory_size_bytes / 2**20, 1)
        m = xgr.GrammarMatcher(compiled)
        mask, accept = (lambda: m.fill_next_token_bitmask(bm)), m.accept_token
        end_ok = lambda: m.accept_token(tok.eos_token_id) or m.is_completed()
    else:
        import llguidance, llguidance.hf, llguidance.torch as lgt
        lt = llguidance.hf.from_tokenizer(tok)
        bm = lgt.allocate_token_bitmask(1, lt.vocab_size)
        base = rss_mb(); reset_peak()
        t0 = time.perf_counter()
        # Per-character configs use inline literals, the encoding results/scaling_*.jsonl were measured with. build_lark's
        # default now shares one rule per character, which moves the symbol cap from ~9.7k to ~23k characters with
        # identical masks.
        g_text = {"llguidance-2rules": lambda: build_2rules(text, LABELS, "lark"),
                  "llguidance-word": lambda: build_word(text, LABELS, "lark")}.get(
            config, lambda: build_lark(text, LABELS, shared_chars=False))
        # Every variant except plain "llguidance" gets the raised parser limits.
        m = llguidance.LLMatcher(lt, llguidance.grammar_from("lark", g_text()),
                                 limits=None if config == "llguidance" else llguidance_limits())
        out["compile_s"] = round(time.perf_counter() - t0, 3)
        if m.is_error():
            out.update(status="grammar_error", error=m.get_error().splitlines()[0][:200])
            print(json.dumps(out)); return
        mask, accept = (lambda: lgt.fill_next_token_bitmask(m, bm, 0)), m.consume_token
        end_ok = m.is_accepting
    out["compile_peak_mb"] = round(peak_mb() - base, 1)
    out["held_after_compile_mb"] = round(rss_mb() - base, 1)
    times = []
    for k, t in enumerate(path):
        t0 = time.perf_counter(); mask(); times.append(time.perf_counter() - t0)
        if not accept(t):
            err = m.get_error() if config.startswith("llguidance") else ""
            out.update(status="rejected_valid_output", at_step=k, error=(err or "").splitlines()[0][:200] if err else "")
            break
    else:
        t0 = time.perf_counter(); mask(); times.append(time.perf_counter() - t0)
        out["status"] = "ok" if end_ok() else "end_not_accepted"
    out.update(step_ms_mean=round(np.mean(times) * 1e3, 4), step_ms_max=round(max(times) * 1e3, 3),
               peak_mb=round(peak_mb() - base, 1))
    print(json.dumps(out), flush=True)


def summarize(path):
    rows = [json.loads(l) for l in open(path)]
    print(f"{'config':18s} {'stack':9s} {'size':>7s} {'status':22s} {'compile_s':>9s} {'xgr_rep':>7s} {'held_MB':>7s} {'peak_MB':>7s} "
          f"{'step_ms':>8s} {'max_ms':>8s}")
    for r in sorted(rows, key=lambda r: (r["size"], CONFIGS.index(r["config"]) if r["config"] in CONFIGS else -1, r.get("stack", ""))):
        g = lambda k, f: f.format(r[k]) if k in r else "-"
        print(f"{r['config']:18s} {r.get('stack', '-'):9s} {r['size']:7d} {r['status']:22s} {g('compile_s', '{:9.3f}'):>9s} "
              f"{g('xgr_reported_mb', '{:7.1f}'):>7s} {g('held_after_compile_mb', '{:7.1f}'):>7s} {g('peak_mb', '{:7.1f}'):>7s} "
              f"{g('step_ms_mean', '{:8.4f}'):>8s} {g('step_ms_max', '{:8.3f}'):>8s}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 2500, 5000, 10000, 25000, 50000, 100000])
    ap.add_argument("--configs", nargs="+", default=CONFIGS, choices=CONFIGS)
    ap.add_argument("--stacks", nargs="+", default=["8192", "unlimited"], help="ulimit -s values to try per config.")
    ap.add_argument("--timeout", type=int, default=900, help="Seconds per engine run.")
    ap.add_argument("--out", help="Results JSONL (appended).")
    ap.add_argument("--summary", help="Only print the table for an existing results JSONL.")
    ap.add_argument("--_engine", nargs=2, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.summary:
        summarize(a.summary); sys.exit(0)
    if a._engine:
        run_engine(a.model, *a._engine); sys.exit(0)

    work = tempfile.mkdtemp(prefix="grammar_scaling_")
    with open(a.out, "a") as fh:
        for rec in prepare(a.model, a.sizes, work):
            fh.write(json.dumps(rec) + "\n")
        for n in a.sizes:
            for config in a.configs:
                for stack in a.stacks:
                    cmd = f"ulimit -s {stack}; exec {sys.executable} {os.path.abspath(__file__)} --model {a.model} --_engine {config} {work}/input_{n}.json"
                    try:
                        p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=a.timeout)
                        lines = [l for l in p.stdout.splitlines() if l.startswith("{")]
                        rec = json.loads(lines[-1]) if lines else {"status": {-11: "segfault", 139: "segfault", -9: "killed_oom",
                                                                               137: "killed_oom"}.get(p.returncode, f"exit_{p.returncode}")}
                    except subprocess.TimeoutExpired:
                        rec = {"status": f"timeout_{a.timeout}s"}
                    rec.update(config=config, size=n, stack=stack)
                    fh.write(json.dumps(rec) + "\n"); fh.flush()
                    print(json.dumps(rec), flush=True)
    summarize(a.out)
