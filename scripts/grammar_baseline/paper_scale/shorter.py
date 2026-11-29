import collections, glob, json, sys
rows = [json.loads(l) for f in sorted(glob.glob(sys.argv[1] + "/**/Predictions/*.jsonl", recursive=True)) for l in open(f)]
for arm in ("token_aware", "xgrammar_tagging"):
    miss = collections.Counter(); side = collections.Counter(); ex = []
    for r in rows:
        if r["processor_class"] != arm: continue
        t = r["input_text"]; gold = [(s["start"], s["end"]) for s in r["gold_spans"]]
        for s in r["pred_spans"]:
            a, b = s["start"], s["end"]
            ov = [(ga, gb) for ga, gb in gold if a < gb and ga < b]
            if len(ov) == 1 and (a, b) != ov[0] and a >= ov[0][0] and b <= ov[0][1]:
                ga, gb = ov[0]
                L, R = t[ga:a], t[b:gb]
                side["left" if L and not R else "right" if R and not L else "both"] += 1
                key = ("missing-left " + repr(L[-6:]) if L else "") + (" missing-right " + repr(R[:6]) if R else "")
                miss[("L" if L else "") + ("R:" + ("<1 char>" if len(R) == 1 else "<short>" if len(R) <= 3 else "<word+>") if R else "")] += 1
                if len(ex) < 6: ex.append(f"gold {t[ga:gb]!r} -> pred {t[a:b]!r}")
    print(arm, dict(side), miss.most_common(6))
    for e in ex: print("   ", e)
