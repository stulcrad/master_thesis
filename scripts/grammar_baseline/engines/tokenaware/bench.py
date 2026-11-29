"""Token-Aware processor (the paper's baseline) on one shared input, in-process. Prints exactly one JSON line.

    bench.py --config ta --input <input_N.json | N>

Same protocol and fields as the engine benches, adapted to the processor's API:
  base     = RSS after the tokenizer and the TokTrie are built (gc.collect + malloc_trim first);
  compile  = TrieSpanConstrainedProcessorTokenAware(...) constructor (encodes the input, builds offsets);
  walk     = for every token t of ta_path: allowed = proc._allowed_tokens(); t must be in allowed;
             proc._advance_state(t). At the end _allowed_tokens() must contain EOS.
  step_ms_*  = time of _allowed_tokens() (the full allowed set, i.e. the mask content);
  accept_ms_* = time of _advance_state(t);
  mask_ms_*  = time to turn the allowed set into a full-vocab boolean mask (preallocated torch.bool tensor,
               fill + index), which is what __call__ does on top of _allowed_tokens() via _mask_except.
  peak_mb = VmHWM over compile + walk minus base; held_after_compile_mb = RSS after constructor minus base.
"""
import argparse
import contextlib
import gc
import io
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import benchenv  # noqa: E402

benchenv.add_repo_paths()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="ta", choices=["ta", "ta-nomask"])
    ap.add_argument("--input", required=True)
    a = ap.parse_args()
    a.input = benchenv.resolve_input(a.input)

    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from utils.TokTrie import build_toktrie_from_tokenizer
    from utils.TrieSpanConstrainedProcessorTokenAware import TrieSpanConstrainedProcessorTokenAware
    from memmeter import rss_mb, peak_mb, reset_peak, malloc_trim

    d = json.load(open(a.input))
    text, labels, ids, eos = d["text"], d["labels"], list(d["ta_path"]), int(d["eos_token_id"])
    tok = AutoTokenizer.from_pretrained(d["tokenizer"])
    toktrie = build_toktrie_from_tokenizer(tok)
    V = len(tok)
    mask = torch.ones(V, dtype=torch.bool)
    out = dict(engine="tokenaware", config=a.config, version="repo TrieSpanConstrainedProcessorTokenAware",
               chars=len(text), steps=len(ids), ids="ta_path", status=None, error="", compile_s=None,
               held_after_compile_mb=None, peak_mb=None, step_ms_mean=None, step_ms_max=None, last_step_ms=None,
               accepts_end=None)
    gc.collect()
    malloc_trim()
    base = rss_mb()
    out["base_rss_mb"] = round(base, 1)
    reset_peak()
    t0 = time.perf_counter()
    try:
        proc = TrieSpanConstrainedProcessorTokenAware(labels, text, tok, toktrie, model_eos_token_id=eos,
                                                      tokenizer_eos_token_id=eos)
    except Exception as e:  # noqa: BLE001
        out.update(status="grammar_error", error=f"{type(e).__name__}: {str(e)[:300]}", peak_mb=round(peak_mb() - base, 1))
        print(json.dumps(out), flush=True)
        return
    out["compile_s"] = round(time.perf_counter() - t0, 4)
    out["held_after_compile_mb"] = round(rss_mb() - base, 1)

    times, acc, mtimes, n_allowed = [], [], [], []
    status = None
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):  # the processor prints warnings; keep stdout one JSON line
        for k, t in enumerate(ids):
            t0 = time.perf_counter()
            allowed = proc._allowed_tokens()
            times.append(time.perf_counter() - t0)
            n_allowed.append(len(allowed))
            if a.config == "ta":
                t0 = time.perf_counter()
                mask.fill_(True)
                if allowed:
                    mask[list(allowed)] = False
                mtimes.append(time.perf_counter() - t0)
            if t not in allowed:
                status, out["error"], out["at_step"] = "rejected_valid_output", f"gold token {t} not allowed", k
                break
            t0 = time.perf_counter()
            proc._advance_state(t)
            acc.append(time.perf_counter() - t0)
        if status is None:
            t0 = time.perf_counter()
            allowed = proc._allowed_tokens()
            last = time.perf_counter() - t0
            times.append(last)
            out["last_step_ms"] = round(last * 1e3, 4)
            out["accepts_end"] = eos in allowed
            status = "ok" if out["accepts_end"] else "end_not_accepted"
    out["status"] = status
    out["peak_mb"] = round(peak_mb() - base, 1)
    out["final_rss_mb"] = round(rss_mb() - base, 1)
    out["step_ms_mean"] = round(float(np.mean(times)) * 1e3, 4)
    out["step_ms_max"] = round(float(np.max(times)) * 1e3, 3)
    if acc:
        out["accept_ms_mean"] = round(float(np.mean(acc)) * 1e3, 4)
        out["accept_ms_max"] = round(float(np.max(acc)) * 1e3, 3)
    if mtimes:
        out["mask_ms_mean"] = round(float(np.mean(mtimes)) * 1e3, 4)
        out["mask_ms_max"] = round(float(np.max(mtimes)) * 1e3, 3)
    out["allowed_mean"] = round(float(np.mean(n_allowed)), 2)
    out["allowed_max"] = int(np.max(n_allowed))
    w = sink.getvalue()
    if w:
        out["warnings"] = w.count("\n")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
