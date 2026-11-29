import collections, glob, json, sys
rows = [json.loads(l) for f in sorted(glob.glob(sys.argv[1] + "/**/Predictions/*.jsonl", recursive=True)) for l in open(f)]
def inside(t, i):  # boundary at char index i splits a word
    return 0 < i < len(t) and t[i - 1].isalnum() and t[i].isalnum()
for arm in sorted({r["processor_class"] for r in rows}):
    n = mid = mid_gold = 0; by_seed = collections.Counter()
    for r in rows:
        if r["processor_class"] != arm: continue
        t = r["input_text"]
        for s in r["pred_spans"]:
            n += 1
            if inside(t, s["start"]) or inside(t, s["end"]):
                mid += 1
        for s in r["gold_spans"]:
            mid_gold += inside(t, s["start"]) or inside(t, s["end"])
    print(f"{arm:20s} predicted spans {n}: with a boundary inside a word {mid} ({100*mid/n:.1f}%); gold spans with one: {mid_gold}")
