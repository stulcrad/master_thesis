"""Sequential scale sweep: runs every planned (engine, config, input) ONE AT A TIME through the engine's run.sh and
appends one JSON line per run to --out (adds engine/config/chars/wall_s/exit_code and a few harness fields).
exit_code is the bench process's exit code. When run.sh prints its own line for a dead bench and exits 0 itself
(llguidance/run.sh reports the bench's code in that line), wrapper_exit_code and exit_code_note record that.
Absolute paths in error text (tracebacks, stderr tails) are shortened to their last component.
results/engines_scale.jsonl was produced by this plan on a 12 GB machine (8 threads, WSL2), sizes 1k to 100k.

Rules implemented:
  * "small" steps (2500, 5000) always run (clean re-runs of the probe numbers);
  * "scale" steps (10000, 25000, 50000, 100000) run in increasing order and stop at the first failure
    (anything but status ok), or when the previous peak extrapolates beyond EXTRAP_LIMIT_MB (local exponent from
    the last two ok sizes, at least 1, default 2) unless the step is flagged limit_probe/bypass (then it runs under
    an RSS limit so the failure is recorded, not a machine OOM);
  * "cut" steps (a --max-chars truncation at a known cap) and "extra" steps (documenting the error past the first
    failure; compile-only failures, seconds each) always run.
  * Watchdog: kills the run's process tree if its RSS exceeds the step's limit (default 10500 MB) or if
    MemAvailable + SwapFree drops below 600 MB; records killed_rss_limit_watchdog / killed_low_memory.
  * Resumable: a step whose key is already in the results file is not re-run.

Usage: python orchestrate.py [--only ENGINE[,ENGINE]] [--configs CFG[,CFG]] [--max-size N] [--dry]
                             [--inputs DIR] [--out FILE]
  --only         engines: tokenaware, xgrammar, llguidance, kbnf, llama.cpp (llamacpp also works)
  --configs      config names as in PLAN (python orchestrate.py --dry lists them); unknown names are an error
  --max-size N   skip every step whose nominal input size (1000, 2500, ..., 100000) is above N
  --inputs DIR   default $ENGINES_INPUTS, else engines/inputs (make_inputs.py writes them)
  --out FILE     default $ENGINES_RUNS/scale_results.jsonl, else engines/runs/scale_results.jsonl; the log goes
                 next to it (orchestrate.log). Point it at a copy of results/engines_scale.jsonl to rerun only the
                 steps that are missing there.
The recorded sweep took about 1.4 h of run time (17 min for the steps up to 10k; the llama.cpp full-mask walks
alone 32 min). Its XGrammar 0.2.3/0.2.9 steps may grow to 10.5 GB RSS (11.5 GB for two steps): on a smaller machine
the watchdog stops them first and records killed_low_memory, so lower the limits in PLAN or use --max-size.
"""
import argparse
import json
import math
import os
import re
import signal
import subprocess
import time

import psutil

ENG = os.path.dirname(os.path.abspath(__file__))
INP = os.environ.get("ENGINES_INPUTS") or os.path.join(ENG, "inputs")
OUT = os.path.join(os.environ.get("ENGINES_RUNS") or os.path.join(ENG, "runs"), "scale_results.jsonl")
LOG = None  # next to OUT, set in main()
RUNSH = {"xgrammar": f"{ENG}/xgrammar/run.sh", "llguidance": f"{ENG}/llguidance/run.sh",
         "llama.cpp": f"{ENG}/llamacpp/run.sh", "kbnf": f"{ENG}/kbnf/run.sh", "tokenaware": f"{ENG}/tokenaware/run.sh"}
ENGINE_ALIASES = {"llamacpp": "llama.cpp"}  # the folder name
EXTRAP_LIMIT_MB = 10000
DEFAULT_LIMIT = 10500
TIMEOUT = 1500
# input size -> characters of the generated input (make_inputs.EXPECTED); used for extrapolation and failed runs
CHARS = {1000: 1081, 2500: 2676, 5000: 5284, 10000: 10041, 25000: 25006, 50000: 50093, 100000: 100166}


# An absolute path (at least two components) not preceded by a word character or "<" (so "</SPAN>" and "a/b" stay),
# and a path cut at the start of a stderr tail ("rs/<user>/Desktop/...": run.sh keeps the last 300-400 bytes).
_PATH_CHARS = r"[^\s/\"'<>()\[\],:;]"
_ABS_PATH = re.compile(rf"(?<![\w<>.~-])/(?:{_PATH_CHARS}+/)+{_PATH_CHARS}*")
_CUT_PATH = re.compile(rf"^{_PATH_CHARS}*/(?:{_PATH_CHARS}+/)*{_PATH_CHARS}*")


def shorten_paths(s):
    """'/any/local/dir/kbnf/bench.py' -> '.../bench.py': recorded lines must not carry local (user) directories."""
    last = lambda m: ".../" + m.group(0).rstrip("/").rsplit("/", 1)[-1]
    return _ABS_PATH.sub(last, _CUT_PATH.sub(last, s.lstrip()))


def S(n, kind="scale", args=(), limit=None, timeout=TIMEOUT, flag=None):
    return dict(n=n, kind=kind, args=list(args), limit=limit, timeout=timeout, flag=flag)


def series(engine, config, steps, cli_config=None, base_args=(), env=None, timeout_nonfatal=False):
    return dict(engine=engine, config=config, cli_config=cli_config or config, steps=steps, base_args=list(base_args),
                env=env or {}, timeout_nonfatal=timeout_nonfatal)


SMALL = [S(2500, "small"), S(5000, "small")]
SCALE4 = [S(10000), S(25000), S(50000), S(100000)]


def xgr(cfg, steps):
    return series("xgrammar", cfg, steps)


def xs(n, kind="scale", limit=DEFAULT_LIMIT, flag=None):  # xgrammar step: pass the bench's own RSS limit too
    return S(n, kind, args=["--rss-limit-mb", str(limit)], limit=limit + 100, flag=flag)


def llg(cfg, steps):
    return series("llguidance", cfg, steps, env={"TIMEOUT": str(TIMEOUT)})


def kb(cfg, steps):
    return series("kbnf", cfg, steps, env={"KBNF_TIMEOUT": str(TIMEOUT)})


def llg_cut(n, maxc):
    return S(n, "cut", args=["--max-chars", str(maxc)])


XS_SMALL = [xs(2500, "small"), xs(5000, "small")]
XS_SCALE = [xs(10000), xs(25000), xs(50000), xs(100000)]
PLAN = [
    # ---- baseline -------------------------------------------------------------------------------------------
    series("tokenaware", "ta", [S(1000), S(2500), S(5000), S(10000), S(25000), S(50000), S(100000)]),
    # ---- llama.cpp lazy --------------------------------------------------------------------------------------
    series("llama.cpp", "llamacpp-lazy", SMALL + SCALE4),
    series("llama.cpp", "llamacpp-lazy-ta", SMALL + SCALE4, cli_config="llamacpp-lazy", base_args=["--ids", "ta_path"]),
    # ---- XGrammar --------------------------------------------------------------------------------------------
    xgr("xgr025", XS_SMALL + XS_SCALE),
    xgr("xgr029p", XS_SMALL + XS_SCALE),
    xgr("xgr029p-2rules", XS_SMALL + XS_SCALE),
    xgr("xgr029p-word", XS_SMALL + XS_SCALE),
    xgr("xgr023-word", XS_SMALL + XS_SCALE),
    xgr("xgr029-word", XS_SMALL + XS_SCALE),
    xgr("xgr023", XS_SMALL + [xs(10000), xs(25000), xs(50000, flag="limit_probe"), xs(100000)]),
    xgr("xgr029-2rules", XS_SMALL + [xs(10000), xs(25000, limit=11500), xs(50000), xs(100000)]),
    xgr("xgr029", XS_SMALL + [xs(10000), xs(25000, limit=11500, flag="bypass"), xs(50000, flag="limit_probe"), xs(100000)]),
    xgr("xgr026", XS_SMALL + [xs(10000)]),
    # ---- llguidance ------------------------------------------------------------------------------------------
    llg("llg-default", SMALL + [S(10000, "extra"), S(25000, "extra"), S(50000, "extra"), S(100000, "extra")]),
    llg("llg-raised", SMALL + [S(10000, "extra"), S(25000, "extra"), S(50000, "extra"), S(100000, "extra")]),
    llg("llg-default-8mb", SMALL + SCALE4),
    llg("llg-2rules-raised", SMALL + SCALE4),
    llg("llg-sharedterm-raised", SMALL + SCALE4 + [llg_cut(25000, 23209)]),
    llg("llg-sharedterm2-raised", SMALL + SCALE4 + [llg_cut(50000, 32536)]),
    llg("llg-word-raised", SMALL + SCALE4),
    llg("llg-leftrec-shared-default", SMALL + SCALE4 + [llg_cut(25000, 23209)]),
    llg("llg-leftrec-shared-raised", SMALL + SCALE4 + [llg_cut(25000, 23209)]),
    llg("llg-regex-default", SMALL + SCALE4),
    llg("llg-regex-raised", SMALL + SCALE4),
    llg("llg-regex-maxed", SMALL + SCALE4),
    llg("llg-tokenaware-default", SMALL + SCALE4 + [llg_cut(25000, 20838)]),
    llg("llg-leftrec-raised", SMALL + SCALE4),
    llg("llg-leftrec-default", SMALL + SCALE4),
    # ---- kbnf ------------------------------------------------------------------------------------------------
    kb("kbnf-default", SMALL + [S(10000), S(25000, flag="bypass"), S(50000), S(100000)]),
    kb("kbnf-nocache", SMALL + SCALE4),
    kb("kbnf-nocache-2rules", SMALL + SCALE4),
    kb("kbnf-nocache-word", SMALL + SCALE4),
    kb("kbnf-default-word", SMALL + [S(10000)]),
    # ---- llama.cpp full mask (slow: ~20 ms per step) ---------------------------------------------------------
    series("llama.cpp", "llamacpp-full", [S(2500, "small", ["--time-budget", "1430"]),
                                          S(5000, "small", ["--time-budget", "1430"])] +
           [S(n, "scale", ["--time-budget", "1430"]) for n in (10000, 25000, 50000, 100000)], timeout_nonfatal=True),
]


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def key(engine, config, n, args):
    return f"{engine}|{config}|{n}|{' '.join(args)}"


def skip_recorded(engine, config, input_n):
    """True if OUT already holds a scale_skip row for this step (a resume must not append it again)."""
    if not os.path.exists(OUT):
        return False
    for line in open(OUT):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if (d.get("phase") == "scale_skip" and d.get("engine") == engine and d.get("config") == config
                and d.get("input_n") == input_n):
            return True
    return False


def load_done():
    done = {}
    if os.path.exists(OUT):
        for line in open(OUT):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("phase") == "scale" and d.get("run_key"):
                done[d["run_key"]] = d
    return done


def meminfo():
    m = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":", 1)
        m[k] = int(v.split()[0]) / 1024
    return m


def tree_rss(p):
    tot = 0
    try:
        procs = [p] + p.children(recursive=True)
    except psutil.NoSuchProcess:
        return 0
    for q in procs:
        try:
            tot += q.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return tot / 2**20


def kill_tree(p):
    try:
        procs = p.children(recursive=True) + [p]
    except psutil.NoSuchProcess:
        return
    for q in procs:
        try:
            q.send_signal(signal.SIGKILL)
        except psutil.NoSuchProcess:
            pass


def run_one(sr, st):
    inp = f"{INP}/input_{st['n']}.json"
    args = sr["base_args"] + st["args"]
    cmd = ["timeout", str(st["timeout"] + (60 if sr["engine"] in ("llguidance", "kbnf") else 0)), "bash",
           RUNSH[sr["engine"]], "--config", sr["cli_config"], "--input", inp] + args
    env = dict(os.environ)
    env.update(sr["env"])
    limit = st["limit"] or DEFAULT_LIMIT
    mi = meminfo()
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, start_new_session=True)
    p = psutil.Process(proc.pid)
    maxrss, wd = 0.0, None
    import threading
    out_chunks, err_chunks = [], []
    to = threading.Thread(target=lambda: out_chunks.append(proc.stdout.read()))
    te = threading.Thread(target=lambda: err_chunks.append(proc.stderr.read()))
    to.start(); te.start()
    reaped = None
    while True:
        wp, wst, wru = os.wait4(proc.pid, os.WNOHANG)
        if wp != 0:
            reaped = (wst, wru)
            break
        r = tree_rss(p)
        maxrss = max(maxrss, r)
        if r > limit:
            wd = "killed_rss_limit_watchdog"
        else:
            m = meminfo()
            if m["MemAvailable"] + m["SwapFree"] < 600:
                wd = "killed_low_memory"
        if wd:
            # give the bench's own limit thread (xgrammar) a moment to print its line first
            time.sleep(0.3)
            kill_tree(p)
            break
        time.sleep(0.1)
    if reaped is None:
        _, wst, wru = os.wait4(proc.pid, 0)
        reaped = (wst, wru)
    rc, ru = os.waitstatus_to_exitcode(reaped[0]), reaped[1]
    to.join(); te.join()
    proc.returncode = rc
    wall = time.time() - t0
    stdout = (out_chunks[0] if out_chunks else b"").decode("utf-8", "replace")
    stderr = (err_chunks[0] if err_chunks else b"").decode("utf-8", "replace")
    exit_code = 128 - rc if rc < 0 else rc  # of run.sh (or of the bench itself where run.sh execs it)
    lines = [l for l in stdout.splitlines() if l.startswith("{")]
    d = None
    if lines:
        try:
            d = json.loads(lines[-1])
        except ValueError:
            d = None
    if d is None:
        st_name = {124: "timeout", 137: "killed_oom_or_sigkill", 139: "segfault", 134: "abort"}.get(exit_code,
                                                                                                  f"exit_{exit_code}")
        if wd:
            st_name = wd
        d = dict(status=st_name, error=stderr[-400:].replace("\n", " "), compile_s=None, held_after_compile_mb=None,
                 peak_mb=None, step_ms_mean=None, step_ms_max=None, last_step_ms=None, accepts_end=None)
    elif wd and d.get("status") in (None, "ok"):
        d["status"] = wd
    if wd:
        d["watchdog"] = wd
    if exit_code == 124 and d.get("status") == "ok":
        d["status"] = "timeout"
    wrapper_exit_code = None
    if isinstance(d.get("exit_code"), int) and d["exit_code"] != exit_code:
        # run.sh printed this line for a dead bench and reported the bench's own exit code in it
        wrapper_exit_code, exit_code = exit_code, d["exit_code"]
        sig = f" ({signal.Signals(exit_code - 128).name})" if 128 < exit_code < 128 + 65 else ""
        d["exit_code_note"] = (f"bench process exit {exit_code}{sig} mapped by "
                               f"{os.path.basename(os.path.dirname(RUNSH[sr['engine']]))}/run.sh; "
                               f"run.sh itself exits {wrapper_exit_code}")
    for field in ("error", "traceback"):
        if isinstance(d.get(field), str):
            d[field] = shorten_paths(d[field])
    d["engine_reported"] = d.get("engine")
    d["engine"] = sr["engine"]
    d["config"] = sr["config"]
    if d.get("chars") is None:
        d["chars"] = CHARS[st["n"]]
    d.update(input=os.path.basename(inp), input_n=st["n"], args=args, kind=st["kind"], wall_s=round(wall, 2),
             exit_code=exit_code, proc_tree_peak_rss_mb=round(maxrss, 1),
             **({"wrapper_exit_code": wrapper_exit_code} if wrapper_exit_code is not None else {}),
             ru_maxrss_mb=round(ru.ru_maxrss / 1024, 1) if ru else None,
             mem_available_before_mb=round(mi["MemAvailable"], 0), swap_free_before_mb=round(mi["SwapFree"], 0),
             phase="scale", run_key=key(sr["engine"], sr["config"], st["n"], args),
             ts=time.strftime("%Y-%m-%dT%H:%M:%S"))
    with open(OUT, "a") as f:
        f.write(json.dumps(d) + "\n")
    return d


def extrapolate(prev):
    """prev: list of (chars, peak_mb) ok points in increasing order -> function n -> estimated peak."""
    if not prev:
        return None
    c1, p1 = prev[-1]
    e = 2.0
    if len(prev) >= 2:
        c0, p0 = prev[-2]
        if p0 and p0 > 5 and p1 > 5 and c1 > c0:
            e = max(1.0, min(2.5, math.log(p1 / p0) / math.log(c1 / c0)))
    return lambda c: p1 * (c / c1) ** e, e


def main():
    global INP, OUT, LOG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="",
                    help="engines, comma-separated (tokenaware, xgrammar, llguidance, kbnf, llama.cpp or llamacpp)")
    ap.add_argument("--configs", default="", help="configs, comma-separated")
    ap.add_argument("--max-size", type=int, default=0)
    ap.add_argument("--inputs", default=INP)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    INP, OUT = a.inputs, a.out
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    LOG = os.path.join(os.path.dirname(os.path.abspath(OUT)), "orchestrate.log")
    only = {ENGINE_ALIASES.get(e, e) for e in filter(None, a.only.split(","))}
    cfgs = set(filter(None, a.configs.split(",")))
    for given, valid, what in ((only, {sr["engine"] for sr in PLAN}, "--only engine"),
                               (cfgs, {sr["config"] for sr in PLAN}, "--configs config")):
        if given - valid:
            ap.error(f"unknown {what}(s) {sorted(given - valid)}; valid: {', '.join(sorted(valid))}")
    done = load_done()
    for sr in PLAN:
        if only and sr["engine"] not in only:
            continue
        if cfgs and sr["config"] not in cfgs:
            continue
        stopped = None
        okpts = []
        for st in sorted(sr["steps"], key=lambda s: (s["kind"] == "cut", s["n"])):
            if a.max_size and st["n"] > a.max_size:
                continue
            k = key(sr["engine"], sr["config"], st["n"], sr["base_args"] + st["args"])
            if st["kind"] == "scale" and stopped:
                log(f"SKIP {k}: {stopped}")
                continue
            if st["kind"] == "scale" and okpts and st["flag"] not in ("limit_probe", "bypass"):
                ex = extrapolate(okpts)
                est = ex[0](CHARS[st["n"]])
                if est > EXTRAP_LIMIT_MB:
                    stopped = f"skipped_extrapolated (est {est:.0f} MB, exponent {ex[1]:.2f})"
                    log(f"SKIP {k}: {stopped}")
                    if skip_recorded(sr["engine"], sr["config"], st["n"]):
                        continue
                    with open(OUT, "a") as f:
                        f.write(json.dumps(dict(engine=sr["engine"], config=sr["config"], chars=CHARS[st["n"]],
                                                input_n=st["n"], status="skipped_extrapolated",
                                                error=stopped, phase="scale_skip", kind=st["kind"])) + "\n")
                    continue
            if a.dry:
                log(f"DRY  {k} kind={st['kind']} limit={st['limit']} timeout={st['timeout']}")
                continue
            if k in done:
                d = done[k]
                log(f"DONE {k}: {d.get('status')}")
            else:
                log(f"RUN  {k} kind={st['kind']}")
                d = run_one(sr, st)
                log(f"  -> {d.get('status')} chars={d.get('chars')} compile_s={d.get('compile_s')} "
                    f"peak_mb={d.get('peak_mb')} held={d.get('held_after_compile_mb')} step_mean={d.get('step_ms_mean')} "
                    f"wall={d.get('wall_s')} rc={d.get('exit_code')} tree_peak={d.get('proc_tree_peak_rss_mb')} "
                    f"err={str(d.get('error') or '')[:160]}")
            stat = d.get("status")
            ok = stat == "ok" or (sr["timeout_nonfatal"] and stat == "timeout")
            if ok and d.get("peak_mb") is not None and st["kind"] in ("small", "scale"):
                okpts.append((d.get("chars") or CHARS[st["n"]], float(d["peak_mb"])))
            if st["kind"] == "scale" and not ok:
                stopped = f"after failure at {st['n']}: {stat}"


if __name__ == "__main__":
    main()
