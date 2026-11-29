"""Print the table of a scale sweep (latest line per run key; skipped steps listed too).

    python summarize.py [RESULTS.jsonl]     default: scripts/grammar_baseline/results/engines_scale.jsonl

Columns: compile = grammar build + compile (s); held_mb / peak_mb = RSS after compiling / peak over compile + walk,
both above the pre-grammar baseline (MB); step_mean / step_max = per-token step (ms; what a step contains differs
per engine, see each bench.py); last_ms = the final step (llguidance: the step that completes the output; others:
the end-of-output mask); wall_s = the whole subprocess; rc = its exit code. kind: small / scale / extra / cut, see
orchestrate.py.
"""
import json
import os
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                         "results", "engines_scale.jsonl")
rows, skips = {}, {}
for line in open(OUT):
    d = json.loads(line)
    if d.get("phase") == "scale":
        rows[d["run_key"]] = d
    elif d.get("phase") == "scale_skip":
        skips[(d["engine"], d["config"], d["input_n"])] = d
ran = {(d["engine"], d["config"], d["input_n"]) for d in rows.values() if not d["args"] or d["args"][0] != "--max-chars"}
fmt = "{:<11} {:<27} {:>6} {:<5} {:<24} {:>8} {:>9} {:>9} {:>9} {:>9} {:>9} {:>8} {:>4}"
print(fmt.format("engine", "config", "chars", "kind", "status", "compile", "held_mb", "peak_mb", "step_mean", "step_max",
                 "last_ms", "wall_s", "rc"))
order = []
for d in rows.values():
    order.append(((d["engine"], d["config"]), d["input_n"], d["kind"] == "cut", d))
for k, sd in skips.items():
    if k not in ran:
        order.append(((sd["engine"], sd["config"]), sd["input_n"], False, sd))
seen = []
for (ec, n, cut, d) in sorted(order, key=lambda x: (x[0], x[2], x[1])):
    if ec not in seen:
        seen.append(ec)
f = lambda v, p=3: "-" if v is None else (f"{v:.{p}f}" if isinstance(v, float) else str(v))
for ec in seen:
    for (e2, n, cut, d) in sorted([o for o in order if o[0] == ec], key=lambda x: (x[2], x[1])):
        if d.get("phase") == "scale_skip":
            print(fmt.format(d["engine"], d["config"], d["chars"], "skip", d["status"], "", "", "", "", "", "", "", ""),
                  " ", d["error"][:70])
            continue
        print(fmt.format(d["engine"], d["config"], d["chars"], d["kind"], str(d["status"])[:24], f(d.get("compile_s"), 2),
                         f(d.get("held_after_compile_mb"), 1), f(d.get("peak_mb"), 1), f(d.get("step_ms_mean"), 4),
                         f(d.get("step_ms_max"), 2), f(d.get("last_step_ms"), 3), f(d.get("wall_s"), 1),
                         d.get("exit_code")))
