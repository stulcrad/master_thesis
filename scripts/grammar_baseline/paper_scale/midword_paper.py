"""Mid-word predicted boundaries in the paper's constrained runs (CoNLL, UNER: gold never splits a word)."""
import glob, json, os, re, sys, collections
def inside(t, i):
    return 0 < i < len(t) and t[i - 1].isalnum() and t[i].isalnum()
res = collections.OrderedDict()
for ds in ("CoNLL", "UNER"):
    for f in sorted(glob.glob(f"{sys.argv[1]}/{ds}/Constrained-Gen/Predictions/*.jsonl")):
        name = os.path.basename(f)
        if "_constrained_" not in name: continue
        m = re.search(r"_([A-Za-z0-9.\-]+)_think_(True|False)_(sampling|greedy)_constrained_(.*)_bs(\d+)\.jsonl", name)
        if not m: continue
        model, think, bs = m.group(1), m.group(2), m.group(5)
        extra = m.group(4)
        key = (ds, model, f"think={think}", extra.replace("token_aware", "").strip("_"), f"bs{bs}")
        c = res.setdefault(key, collections.Counter())
        for line in open(f):
            try: r = json.loads(line)
            except Exception: continue
            t = r.get("input_text", "")
            for s in r.get("pred_spans", []):
                c["pred"] += 1
                c["mid"] += inside(t, s["start"]) or inside(t, s["end"])
            for s in r.get("gold_spans", []):
                c["gold_mid"] += inside(t, s["start"]) or inside(t, s["end"])
            c["gens"] += 1
tot = collections.Counter()
for k, c in res.items():
    if not c["pred"]: continue
    tot["pred"] += c["pred"]; tot["mid"] += c["mid"]
    print(f"{' '.join(k):75s} gens {c['gens']:6d} pred spans {c['pred']:7d} mid-word {100*c['mid']/c['pred']:5.1f}%  gold mid-word {c['gold_mid']}")
print(f"TOTAL pred spans {tot['pred']} mid-word {100*tot['mid']/tot['pred']:.1f}%")
