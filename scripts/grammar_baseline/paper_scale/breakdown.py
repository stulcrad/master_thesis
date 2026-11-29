"""Per-arm breakdown + text-free per-generation export."""
import collections, glob, json, sys

root, out = sys.argv[1], sys.argv[2]
rows = []
for f in sorted(glob.glob(root + "/**/Predictions/*.jsonl", recursive=True)):
    for line in open(f):
        rows.append(json.loads(line))
print("record span format:", json.dumps(rows[0]["pred_spans"][:1])[:200], "| gold:", json.dumps(rows[0]["gold_spans"][:1])[:200])

def spans(lst):
    res = set()
    for s in lst:
        if isinstance(s, dict):
            res.add((s["start"], s["end"], s["label"]))
        else:
            res.add(tuple(s[:3]))
    return res

agg = collections.defaultdict(collections.Counter)
with open(out, "w") as fh:
    for r in rows:
        arm = r["processor_class"]
        g, p = spans(r["gold_spans"]), spans(r["pred_spans"])
        gu, pu = {(a, b) for a, b, _ in g}, {(a, b) for a, b, _ in p}
        a = agg[arm]
        a["gold"] += len(g); a["pred"] += len(p); a["exact"] += len(g & p)
        a["span_match_any_label"] += len(gu & pu)
        for k in ("hard_overlap", "hard_predicted", "hard_gold", "soft_overlap", "soft_predicted", "soft_gold"):
            a[k] += r["semin_" + k]
        a["out_tok"] += r["num_output_tokens"]; a["n"] += 1
        fh.write(json.dumps({**{k: r[k] for k in ("key", "seed", "batch_idx", "processor_class", "wrong_text", "span_count",
                 "num_output_tokens", "semin_hard_overlap", "semin_hard_predicted", "semin_hard_gold",
                 "semin_soft_overlap", "semin_soft_predicted", "semin_soft_gold")},
                 **{"n_gold_spans": len(g), "n_pred_spans": len(p), "n_exact_spans": len(g & p),
                    "n_boundary_match_spans": len(gu & pu)}}) + "\n")

def prf(o, p, g):
    P = o / p if p else 0; R = o / g if g else 0
    return 100 * P, 100 * R, (200 * P * R / (P + R) if P + R else 0)

print(f"{'arm':20s} {'hardP':>6s} {'hardR':>6s} {'hardF':>6s} | {'spanP':>6s} {'spanR':>6s} {'spanF':>6s} | pred/gold spans | boundary-match, wrong label | tok/gen")
for arm, a in sorted(agg.items()):
    hp, hr, hf = prf(a["hard_overlap"], a["hard_predicted"], a["hard_gold"])
    sp, sr, sf = prf(a["exact"], a["pred"], a["gold"])
    print(f"{arm:20s} {hp:6.1f} {hr:6.1f} {hf:6.1f} | {sp:6.1f} {sr:6.1f} {sf:6.1f} | {a['pred']:5d}/{a['gold']:5d} | "
          f"{a['span_match_any_label']:5d}, {a['span_match_any_label'] - a['exact']:4d} | {a['out_tok'] / a['n']:.0f}")
