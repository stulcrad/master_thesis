"""Classify predicted spans that overlap a gold span but do not match its boundaries; show what the extra/missing text is."""
import collections, glob, json, sys
rows = [json.loads(l) for f in sorted(glob.glob(sys.argv[1] + "/**/Predictions/*.jsonl", recursive=True)) for l in open(f)]
for arm in sorted({r["processor_class"] for r in rows}):
    c = collections.Counter(); extra = collections.Counter(); lens = []
    for r in rows:
        if r["processor_class"] != arm: continue
        t = r["input_text"]
        gold = [(s["start"], s["end"]) for s in r["gold_spans"]]
        for s in r["pred_spans"]:
            a, b = s["start"], s["end"]; lens.append(b - a)
            ov = [(ga, gb) for ga, gb in gold if a < gb and ga < b]
            if not ov: c["no_overlap"] += 1; continue
            if (a, b) in gold: c["exact"] += 1; continue
            ga, gb = ov[0]
            if len(ov) > 1: c["covers_several_gold"] += 1; continue
            if a <= ga and b >= gb:
                c["longer"] += 1
                ext = (t[a:ga] + "|" + t[gb:b])
                extra[("L:" + t[a:ga].strip()[:12] if a < ga else "") + (" R:" + t[gb:b].strip()[:12] if b > gb else "")] += 1
            elif a >= ga and b <= gb: c["shorter"] += 1
            else: c["shifted"] += 1
    n = sum(c.values())
    print(f"{arm:20s} pred spans {n}, mean len {sum(lens)/len(lens):.1f} chars: " + ", ".join(f"{k} {v} ({100*v/n:.0f}%)" for k, v in c.most_common()))
    print("    most common extra text on longer spans:", extra.most_common(8))
