"""Pooled (all files of a config: shards / treebanks) hard F1 per seed, mean over seeds; original vs word-snapped boundaries;
plus the mid-word rate. Diagnostic only."""
import collections, glob, json, os, re, statistics, sys
sys.path.insert(0, os.path.expanduser("~/mt_grammar_baseline/src"))
from utils.semin_metrics import compute_overlap_counts, f1_from_counts
def inside(t, i): return 0 < i < len(t) and t[i - 1].isalnum() and t[i].isalnum()
def snap(t, s):
    a, b = s["start"], s["end"]
    while inside(t, a): a -= 1
    while inside(t, b): b += 1
    return {"start": a, "end": b, "label": s["label"]}
root = sys.argv[1]
cfg = collections.OrderedDict()
for ds in ("CoNLL", "UNER"):
    for f in sorted(glob.glob(f"{root}/{ds}/Constrained-Gen/Predictions/*_constrained_*token_aware*.jsonl")):
        m = re.search(r"_([A-Za-z0-9.\-]+?)_think_(True|False)_\w+?_constrained_(.*)_token_aware_bs(\d+)\.jsonl", os.path.basename(f))
        cfg.setdefault((ds, m.group(1), m.group(3), "bs" + m.group(4)), []).append(f)
for key, files in cfg.items():
    per_seed = collections.defaultdict(collections.Counter); mid = n = 0
    for f in files:
        for line in open(f):
            r = json.loads(line); t = r["input_text"]
            snapped = list({(x["start"], x["end"], x["label"]): x for x in (snap(t, s) for s in r["pred_spans"])}.values())
            for s in r["pred_spans"]:
                n += 1; mid += inside(t, s["start"]) or inside(t, s["end"])
            for tag, preds in (("orig", r["pred_spans"]), ("snap", snapped)):
                for k, v in compute_overlap_counts(preds, r["gold_spans"], hard_matching=True).items():
                    per_seed[r["seed"]][(tag, k)] += v
    f1 = {tag: statistics.mean(100 * f1_from_counts(c[(tag, "overlap_chars")], c[(tag, "predicted_chars")], c[(tag, "gold_chars")])["f1"]
                               for c in per_seed.values()) for tag in ("orig", "snap")}
    print(f"{key[0]:5s} {key[1]:15s} {key[2]:22s} {key[3]:4s} files {len(files):2d}  mid-word {100*mid/max(n,1):5.1f}%  hard F1 {f1['orig']:5.1f} -> snapped {f1['snap']:5.1f} ({f1['snap']-f1['orig']:+5.1f})", flush=True)
