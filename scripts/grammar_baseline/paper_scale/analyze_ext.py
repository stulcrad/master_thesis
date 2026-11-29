"""
Pair new grammar-arm generations with the paper's own Token-Aware generations by (seed, example_ids).

usage: python3 analyze_ext.py MODEL_SHORT EXT_GLOB [--paper ROOT] [--boot 10000]
  MODEL_SHORT: e.g. Qwen3.8-27B or gemma-4-31B-it (as in the paper's prediction file names)
  EXT_GLOB:    e.g. 'ext/qwen38_*'  (directories holding the new runs)
"""
import argparse, collections, glob, json, os, random, statistics


def f1(o, p, g):
    P = o / p if p else 0.0
    R = o / g if g else 0.0
    return 100 * 2 * P * R / (P + R) if P + R else 0.0


def pooled(rows, kind):
    return f1(sum(r[f"semin_{kind}_overlap"] for r in rows), sum(r[f"semin_{kind}_predicted"] for r in rows),
              sum(r[f"semin_{kind}_gold"] for r in rows))


def inside(t, i):
    return 0 < i < len(t) and t[i - 1].isalnum() and t[i].isalnum()


def load(files):
    out = {}
    for f in files:
        for line in open(f):
            r = json.loads(line)
            k = (r["seed"], tuple(r["example_ids"]))
            if k in out:
                raise SystemExit(f"duplicate {k[0]} {k[1][:3]} in {f}")
            out[k] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("ext_glob")
    ap.add_argument("--paper", default=os.path.expanduser("~/master_thesis/Experiment_results_publication"))
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    pfiles = sorted(glob.glob(f"{a.paper}/CoNLL/Constrained-Gen/Predictions/conll2003_all*_{a.model}_think_False_sampling_constrained_think0_token_aware_bs64.jsonl"))
    efiles = sorted(glob.glob(os.path.join(a.ext_glob, "CoNLL/Constrained-Gen/Predictions/*.jsonl")))
    print("paper TA files:", [os.path.basename(f) for f in pfiles])
    print("new files:", len(efiles))
    ta, gr = load(pfiles), load(efiles)
    arm = {r["processor_class"] for r in gr.values()}
    keys = sorted(set(ta) & set(gr))
    print(f"paired generations: {len(keys)} (TA only {len(set(ta) - set(gr))}, new only {len(set(gr) - set(ta))}); new arm {arm}")
    for name, d in (("token_aware (paper)", ta), ("grammar (new)", gr)):
        rows = [d[k] for k in keys]
        by_seed = collections.defaultdict(list)
        for r in rows:
            by_seed[r["seed"]].append(r)
        hs = [pooled(v, "hard") for _, v in sorted(by_seed.items())]
        ss = [pooled(v, "soft") for _, v in sorted(by_seed.items())]
        n = mid = 0
        for r in rows:
            for s in r["pred_spans"]:
                n += 1
                mid += inside(r["input_text"], s["start"]) or inside(r["input_text"], s["end"])
        wt = sum(r["wrong_text"] for r in rows)
        print(f"{name:20s} hard {statistics.mean(hs):5.2f} +- {statistics.stdev(hs) if len(hs) > 1 else 0:4.2f} "
              f"(seeds {', '.join(f'{x:.2f}' for x in hs)})  soft {statistics.mean(ss):5.2f}  wrong-text {wt}/{len(rows)}  "
              f"mid-word {100 * mid / max(n, 1):.1f}% of {n} spans")
    rng = random.Random(0)
    strata = collections.defaultdict(list)
    for k in keys:
        strata[k[0]].append(k)
    for kind in ("hard", "soft"):
        obs = pooled([gr[k] for k in keys], kind) - pooled([ta[k] for k in keys], kind)
        diffs = sorted(pooled([gr[k] for k in s], kind) - pooled([ta[k] for k in s], kind)
                       for s in ([k for st in strata.values() for k in (rng.choice(st) for _ in st)] for _ in range(a.boot)))
        lo, hi = diffs[int(0.025 * a.boot)], diffs[int(0.975 * a.boot) - 1]
        p = min(1.0, 2 * min(sum(d <= 0 for d in diffs), sum(d >= 0 for d in diffs)) / a.boot)
        per = [f1(gr[k][f"semin_{kind}_overlap"], gr[k][f"semin_{kind}_predicted"], gr[k][f"semin_{kind}_gold"]) -
               f1(ta[k][f"semin_{kind}_overlap"], ta[k][f"semin_{kind}_predicted"], ta[k][f"semin_{kind}_gold"]) for k in keys]
        print(f"grammar - token_aware {kind}: {obs:+5.2f} [{lo:+5.2f}, {hi:+5.2f}] p_boot={p:.3f} "
              f"wins/losses {sum(d > 0 for d in per)}/{sum(d < 0 for d in per)}")


if __name__ == "__main__":
    main()
