"""Re-score the paper's constrained runs with predicted span boundaries snapped outward to word boundaries.
Diagnostic only: it estimates how much hard F1 the mid-word cuts cost; the model's later choices would differ."""
import collections, glob, json, os, re, statistics, sys
sys.path.insert(0, os.path.expanduser("~/mt_grammar_baseline/src"))
from utils.semin_metrics import compute_overlap_counts, f1_from_counts

def snap(t, s):
    a, b = s["start"], s["end"]
    while 0 < a < len(t) and t[a - 1].isalnum() and t[a].isalnum(): a -= 1
    while 0 < b < len(t) and t[b - 1].isalnum() and t[b].isalnum(): b += 1
    return {"start": a, "end": b, "label": s["label"]}

root = sys.argv[1]
for ds in ("CoNLL", "UNER"):
    for f in sorted(glob.glob(f"{root}/{ds}/Constrained-Gen/Predictions/*_constrained_*token_aware*.jsonl")):
        m = re.search(r"_([A-Za-z0-9.\-]+)_think_(True|False)_\w+?_constrained_(.*)_token_aware_bs(\d+)\.jsonl", os.path.basename(f))
        per_seed = collections.defaultdict(lambda: collections.Counter())
        for line in open(f):
            r = json.loads(line); t = r["input_text"]
            snapped = list({(x["start"], x["end"], x["label"]): x for x in (snap(t, s) for s in r["pred_spans"])}.values())
            for tag, preds in (("orig", r["pred_spans"]), ("snap", snapped)):
                c = compute_overlap_counts(preds, r["gold_spans"], hard_matching=True)
                for k, v in c.items(): per_seed[r["seed"]][(tag, k)] += v
        def mean_f1(tag):
            vals = [100 * f1_from_counts(c[(tag, "overlap_chars")], c[(tag, "predicted_chars")], c[(tag, "gold_chars")])["f1"] for c in per_seed.values()]
            return statistics.mean(vals)
        o, s = mean_f1("orig"), mean_f1("snap")
        print(f"{ds:5s} {m.group(1):16s} think={m.group(2):5s} {m.group(3):24s} bs{m.group(4):>2s}  hard F1 {o:5.1f} -> snapped {s:5.1f} ({s - o:+5.1f})", flush=True)
