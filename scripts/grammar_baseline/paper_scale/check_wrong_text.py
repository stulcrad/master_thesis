"""Independent wrong-text check: strip markup from raw_output and compare with input_text byte for byte."""
import collections, glob, json, re, sys

LABELS = {"PER", "ORG", "LOC", "MISC"}
OPEN = re.compile(r"<SPAN><LABEL>([^<]*)</LABEL>")
TAG = re.compile(r"<SPAN><LABEL>[^<]*</LABEL>|</SPAN>")
stats = collections.defaultdict(collections.Counter)
examples = collections.defaultdict(list)
for f in sorted(glob.glob(sys.argv[1] + "/**/Predictions/*.jsonl", recursive=True)):
    for line in open(f):
        r = json.loads(line)
        arm, raw, inp = r["processor_class"], r["raw_output"], r["input_text"]
        s = stats[arm]
        s["n"] += 1
        s["reported_wrong_text"] += r["wrong_text"]
        plain = TAG.sub("", raw)
        exact = plain == inp
        s["exact_copy"] += exact
        if not exact:
            s["not_exact"] += 1
            s["match_after_strip"] += plain.strip() == inp.strip()
            if len(examples[arm]) < 2:
                i = next((k for k, (a, b) in enumerate(zip(plain, inp)) if a != b), min(len(plain), len(inp)))
                examples[arm].append(f"key {r['key']}: len out {len(plain)} vs in {len(inp)}; first diff at {i}: "
                                     f"out {plain[max(0,i-20):i+20]!r} | in {inp[max(0,i-20):i+20]!r}")
        # markup well-formedness: alternating open/close, no nesting, labels in set, no empty span
        depth, bad, empty = 0, False, 0
        pos = 0
        for m in TAG.finditer(raw):
            if m.group(0) == "</SPAN>":
                if depth != 1:
                    bad = True
                depth = 0
                if m.start() == pos:
                    empty += 1
            else:
                if depth != 0:
                    bad = True
                depth = 1
                if OPEN.match(m.group(0)).group(1) not in LABELS:
                    s["bad_label"] += 1
            pos = m.end()
        s["malformed"] += bad or depth != 0
        s["empty_spans"] += empty
        s["stray_markup_text"] += ("<SPAN" in plain or "</SPAN" in plain or "<LABEL" in plain)
        s["hit_token_budget"] += r["num_output_tokens"] >= 18000
for arm, s in sorted(stats.items()):
    print(f"{arm:20s} n={s['n']:3d} exact={s['exact_copy']:3d} not_exact={s['not_exact']} "
          f"(of which equal after strip: {s['match_after_strip']}) reported_wrong_text={s['reported_wrong_text']} "
          f"malformed={s['malformed']} bad_label={s['bad_label']} empty_spans={s['empty_spans']} "
          f"stray_markup={s['stray_markup_text']} budget_hits={s['hit_token_budget']}")
    for e in examples[arm]:
        print("   ", e)
