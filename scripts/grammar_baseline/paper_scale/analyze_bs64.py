"""
Paired comparison of processor arms from evaluationNER_cons_gen.py prediction JSONLs.

usage: python analyze_bs64.py ROOT [--ref token_aware] [--boot 10000] [--json out.json]

Finds every Predictions/*.jsonl under ROOT, groups lines by processor_class, and pairs generations by key
(seed:batch_idx; the same seed samples the same sentences for every arm). Reports per arm: pooled Semin hard/soft F1
(per seed, then mean +- sample std, the paper's convention), wrong-text rate, output tokens; and, against --ref, the
paired bootstrap of the difference in pooled hard/soft F1 over generations (resampling within each seed, so every seed
keeps its weight), plus a sign test over generations.
"""
import argparse
import collections
import glob
import json
import math
import os
import random
import statistics


def comb(n, k):
    r = 1
    for i in range(1, k + 1):
        r = r * (n - k + i) // i
    return r


def f1(o, p, g):
    prec = o / p if p else 0.0
    rec = o / g if g else 0.0
    return 100 * 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def pooled(rows, kind):
    return f1(sum(r[f"semin_{kind}_overlap"] for r in rows), sum(r[f"semin_{kind}_predicted"] for r in rows),
              sum(r[f"semin_{kind}_gold"] for r in rows))


def load(root):
    arms = collections.defaultdict(dict)
    files = sorted(glob.glob(os.path.join(root, "**", "Predictions", "*.jsonl"), recursive=True))
    for f in files:
        for line in open(f):
            if not line.strip():
                continue
            r = json.loads(line)
            arm = r["processor_class"]
            if r["key"] in arms[arm]:
                raise SystemExit(f"duplicate key {r['key']} for {arm} in {f}")
            arms[arm][r["key"]] = r
    return arms, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--ref", default="token_aware")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    arms, files = load(a.root)
    print(f"{len(files)} prediction files; arms: " + ", ".join(f"{k} ({len(v)})" for k, v in sorted(arms.items())))
    out = {"arms": {}, "paired": {}}
    for arm, rows in sorted(arms.items()):
        by_seed = collections.defaultdict(list)
        for r in rows.values():
            by_seed[r["seed"]].append(r)
        res = {}
        for kind in ("hard", "soft"):
            per_seed = [pooled(v, kind) for _, v in sorted(by_seed.items())]
            res[kind] = {"per_seed": per_seed, "mean": statistics.mean(per_seed),
                         "std": statistics.stdev(per_seed) if len(per_seed) > 1 else 0.0}
        res["wrong_text"] = sum(r["wrong_text"] for r in rows.values()) / len(rows)
        res["out_tokens_mean"] = statistics.mean(r["num_output_tokens"] for r in rows.values())
        res["n"] = len(rows)
        res["seeds"] = {s: len(v) for s, v in sorted(by_seed.items())}
        out["arms"][arm] = res
        print(f"{arm:20s} n={len(rows):3d} hard {res['hard']['mean']:5.2f} +- {res['hard']['std']:4.2f} "
              f"(seeds {', '.join(f'{x:.2f}' for x in res['hard']['per_seed'])})  soft {res['soft']['mean']:5.2f} +- "
              f"{res['soft']['std']:4.2f}  wrong-text {100 * res['wrong_text']:.1f}%  out-tok {res['out_tokens_mean']:.0f}")
    if a.ref not in arms:
        print(f"reference arm {a.ref} missing")
        return
    ref = arms[a.ref]
    rng = random.Random(0)
    for arm, rows in sorted(arms.items()):
        if arm == a.ref:
            continue
        keys = sorted(set(rows) & set(ref), key=lambda k: tuple(map(int, k.split(":"))))
        missing = (set(rows) ^ set(ref))
        strata = collections.defaultdict(list)
        for k in keys:
            strata[k.split(":")[0]].append(k)
        res = {"n_pairs": len(keys), "unpaired": len(missing)}
        for kind in ("hard", "soft"):
            obs = pooled([rows[k] for k in keys], kind) - pooled([ref[k] for k in keys], kind)
            diffs = []
            for _ in range(a.boot):
                sample = [k for s in strata.values() for k in (rng.choice(s) for _ in s)]
                diffs.append(pooled([rows[k] for k in sample], kind) - pooled([ref[k] for k in sample], kind))
            diffs.sort()
            lo, hi = diffs[int(0.025 * a.boot)], diffs[int(0.975 * a.boot) - 1]
            p_two = 2 * min(sum(d <= 0 for d in diffs), sum(d >= 0 for d in diffs)) / a.boot
            per_gen = [f1(rows[k][f"semin_{kind}_overlap"], rows[k][f"semin_{kind}_predicted"], rows[k][f"semin_{kind}_gold"])
                       - f1(ref[k][f"semin_{kind}_overlap"], ref[k][f"semin_{kind}_predicted"], ref[k][f"semin_{kind}_gold"])
                       for k in keys]
            wins, losses = sum(d > 0 for d in per_gen), sum(d < 0 for d in per_gen)
            n = wins + losses
            sign_p = min(1.0, 2 * sum(comb(n, i) for i in range(0, min(wins, losses) + 1)) / 2 ** n) if n else 1.0
            res[kind] = {"diff_pooled": obs, "ci95": [lo, hi], "p_boot": min(1.0, p_two), "wins": wins,
                         "losses": losses, "sign_p": sign_p}
            print(f"{arm:20s} - {a.ref}: {kind} {obs:+5.2f} [{lo:+5.2f}, {hi:+5.2f}] p_boot={min(1.0, p_two):.3f} "
                  f"wins/losses {wins}/{losses} sign p={sign_p:.3f}  (pairs {len(keys)}, unpaired {len(missing)})")
        out["paired"][arm] = res
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
