# Engine benchmarks: per-input grammars from 1k to 100k characters

These scripts measure off-the-shelf grammar engines enforcing the per-input tagging grammar on long inputs:
XGrammar (five builds in the results, plus an unpatched source build as a control), llguidance, kbnf and llama.cpp,
with the Token-Aware processor on the same walk for comparison. They produced the 171 runs and 3 recorded skips (174
lines) in [`../results/engines_scale.jsonl`](../results/engines_scale.jsonl). The results file holds no input text.

## What is measured

- **Inputs.** Consecutive CoNLL-2003 test sentences with their gold tags, cut at a whole sentence once the requested
  size is reached: 1,081 / 2,676 / 5,284 / 10,041 / 25,006 / 50,093 / 100,166 characters (named 1k ... 100k).
  `make_inputs.py` rebuilds them from the Hugging Face dataset.
- **Grammar.** One grammar per input. The baseline is the repo's 3-rules-per-character grammar
  (`utils.grammar_tagging.build_ebnf`; for llguidance the same rules in Lark with inline literals). Variants: 2 rules
  per character and a word-level grammar (`scaling_test.build_2rules`, `build_word`), the llguidance encodings in
  `llguidance/grammars.py`, and Token-Aware itself as an llguidance token-id grammar (`llguidance/token_grammar.py`).
- **Walk** (the protocol of the supervisor's report). The gold tagging, tokenized by the Qwen3-8B tokenizer
  (`canonical_ids`), is fed token by token. Before every token the full next-token mask is computed and the gold
  token must be allowed and accepted. After the last token, EOS must be allowed. Exceptions:
  - Token-Aware and `llg-tokenaware-*` walk the processor's own tokenization (`ta_path`): the processor does not
    admit the canonical one (on the 1k input it leaves the processor's path at token 12).
  - `llamacpp-lazy*` checks only the gold token instead of computing the full mask: this is what llama.cpp's own
    sampler does (sample first, check that token, compute the full mask only if it is rejected).
- **Memory.** Read from `/proc/self/status`, relative to the resident set just before the grammar is built (tokenizer
  and engine tables already loaded; llama.cpp: just before the GBNF text is parsed). `peak_mb` is the peak (VmHWM,
  reset before building) over build, compile and walk; `held_after_compile_mb` is what stays resident after
  compiling. All benches except llguidance's call `malloc_trim` before taking the baseline, as in the recorded runs.
  MB means MiB (kB / 1024).
- **Time per token.** What one step contains differs per engine:
  - XGrammar: `fill_next_token_bitmask` (`step_ms`), with `accept_token` timed separately (`accept_ms`);
  - Token-Aware: `_allowed_tokens()` (`step_ms`), with `_advance_state` separately (`accept_ms`); turning the
    allowed set into a full-vocabulary boolean mask adds about 0.018 ms (`mask_ms_mean`);
  - llguidance: mask and `consume_token` together; `last_step_ms` is the token that completes the output;
  - kbnf: `compute_allowed_token_ids` and the bitmask copy (accepting is not timed);
  - llama.cpp: the whole step (logit reset, sampler apply, check, accept).
- **Isolation.** Every run is a fresh process. `orchestrate.py` runs them one at a time, stops a series at its first
  failure, and kills a run whose process tree exceeds its RSS limit (10,500 MB, 11,500 MB for two steps).
  `exit_code` is the bench process's exit code. For a bench that dies without printing (the `llg-default-8mb`
  segfaults), `llguidance/run.sh` prints the line itself and exits 0; `wrapper_exit_code` and `exit_code_note`
  record that.
- **Machine.** Intel i5-10300H (8 threads), 12 GB RAM, WSL2, Python 3.12.13, torch 2.12.1, transformers 5.13.0.
  Times on other machines differ; memory and the trends should compare.

Two properties of the grammars to keep in mind:
- The string grammars (`build_ebnf`, `build_lark`) never open a tag before a space. Token-Aware opens one when the
  rest of the current input token is " " alone (Qwen3 splits " 1996" into " " and single digits) or starts with two
  spaces (runs of three or more spaces), so the two string languages differ slightly. This does not affect these
  walks: llama.cpp accepts every `ta_path` with the string grammar (`llamacpp-lazy-ta`).
- The token-id grammar of `llg-tokenaware-*` gives Token-Aware's allowed set at every step that
  `llguidance/check_token_grammar.py` compared (see "Reproduction check"). Like the processor, it reads a token that
  could start a tag and also copy the input as the copy: where a tag's first token (" <", "</") equals a copy token,
  that tag is left out. On the CoNLL inputs this never happens, so the grammar text there is the same as before
  this rule was added.

## Files

| Path | What it does |
|---|---|
| `make_inputs.py` | rebuilds `inputs/input_<n>.json` (git-ignored; CoNLL-2003 text, never commit it) and checks the sizes against the recorded inputs |
| `install_engines.sh` | installs every engine build into its own `pip --target` folder under `libs/` (git-ignored) |
| `orchestrate.py` | the sweep: every (engine, config, size) of the plan, one at a time, with the RSS watchdog; resumable |
| `summarize.py` | prints the table of a results file (default: `../results/engines_scale.jsonl`) |
| `common/benchenv.py` | locations (env vars, defaults relative to the repo) and `sys.path` setup shared by the benches |
| `common/memmeter.py` | RSS / VmHWM from `/proc`, `reset_peak`, `malloc_trim` |
| `<engine>/bench.py`, `<engine>/run.sh` | one config on one input; prints one JSON line. `run.sh` sets the stack (llguidance), a timeout (llguidance, kbnf), and prints a JSON line for a crash (llguidance, kbnf, llama.cpp) |
| `xgrammar/flags_cache.patch` | the fix of XGrammar 0.2.9's memory growth: 27 changed lines in `cpp/earley_parser.h` and `.cc` (the header explains it) |
| `xgrammar/build_patched.sh` | builds 0.2.9 from the sdist with the patch, or without it as a control (`--control`) |
| `llguidance/grammars.py` | the Lark encodings (inline literals, shared rules, 2 rules, left-linear, word, single regex) |
| `llguidance/token_grammar.py`, `llguidance/check_token_grammar.py` | Token-Aware as a token-id grammar, and the mask-by-mask comparison with the processor |
| `kbnf/kbnf_grammar.py` | the same grammars in kbnf syntax |

Configs are listed in each `bench.py` (`--help`). Besides the ones in the sweep, the XGrammar bench keeps the
settings that were tried and change nothing (`xgr029-rollback0/1/10`, `-1thread`, `-cache`, `-dynamic`, `-noterm`,
`-recdepth`, `-lark`) and two diagnostics (`-nomask`, `-acceptstr`).

## Setup

Run everything from a clone of this repository with Python 3.12 and the repo's `requirements.txt`, plus `psutil` for
the orchestrator. The benches put `src/` and `scripts/grammar_baseline/` on `sys.path` themselves.

```bash
cd scripts/grammar_baseline/engines
export ENGINES_PYTHON="$(command -v python)"   # the interpreter run.sh uses (default: python on PATH)

# 1. Engines, each into libs/<name> (no change to the environment; pip --no-deps)
bash install_engines.sh xgrammar llguidance kbnf llamacpp gguf   # about 1.0 GB, 640 MB of it the GGUF
bash install_engines.sh patched     # XGrammar 0.2.9 + patch, and the unpatched control; needs g++ and cmake

# 2. Inputs (downloads the dataset and the Qwen3-8B tokenizer once; afterwards HF_HUB_OFFLINE=1 is enough)
python make_inputs.py               # all sizes; --sizes 1000 2500 for a quick check
export HF_HUB_OFFLINE=1
```

What `install_engines.sh` installs (exact versions):

| Folder under `libs/` | Package | Source |
|---|---|---|
| `xgrammar-0.2.3`, `xgrammar-0.2.5.post1`, `xgrammar-0.2.6`, `xgrammar-0.2.9` | `xgrammar==<version>` | PyPI wheels |
| `xgrammar-0.2.9-patched`, `xgrammar-0.2.9-srcbuild` | XGrammar 0.2.9 sdist (SHA-256 `87b466bc…`), built with and without `flags_cache.patch` | `xgrammar/build_patched.sh` |
| `llguidance-1.9.1` | `llguidance==1.9.1` | PyPI wheel |
| `kbnf-0.4.2` | `kbnf==0.4.2` | PyPI wheel |
| `llama-cpp-python-0.3.38` | `llama-cpp-python==0.3.38` (bundles llama.cpp f5e6915) and `diskcache==5.6.3` | CPU wheel from `https://abetlen.github.io/llama-cpp-python/whl/cpu` (PyPI has only the sdist) |
| `gguf/Qwen3-0.6B-Q8_0.gguf` | `Qwen/Qwen3-0.6B-GGUF` at revision `23749fef…`, SHA-256 `9465e63a…` | Hugging Face Hub |

The GGUF is read with `vocab_only=True` and is used only for its vocabulary, which is the Qwen3-8B tokenizer's.
The XGrammar wheels need `apache-tvm-ffi` in the environment (0.1.12 in the recorded runs; 0.2.9 needs ≥ 0.1.11).
For an official XGrammar release whose folder is missing, the bench falls back to the environment's own `xgrammar`
if it has exactly that version.

How the patched build was made (what `build_patched.sh` does): download the 0.2.9 sdist and check its SHA-256,
apply `flags_cache.patch` with `patch -p1`, and build the wheel in a throwaway venv with scikit-build-core 1.1.2,
ninja and the environment's apache-tvm-ffi version, using `pip wheel --no-build-isolation` and
`CMAKE_ARGS=-DCMAKE_CXX_FLAGS=-Wno-error`. The flag is needed with g++ 9.4, on which XGrammar's `-Werror` stops at an
unused-but-set-parameter warning in `cpp/support/reflection.h`. The script writes `BUILD_INFO.txt` into the install
folder; the bench refuses a source build without it.

Locations can be changed with environment variables (all optional):

| Variable | Default | Meaning |
|---|---|---|
| `ENGINES_PYTHON` | `python` | interpreter used by `run.sh`, `install_engines.sh`, `build_patched.sh` |
| `ENGINES_INPUTS` | `engines/inputs` | generated inputs |
| `ENGINES_LIBS` | `engines/libs` | engine installs |
| `ENGINES_RUNS` | `engines/runs` | results and logs of new runs (git-ignored; llama.cpp stderr logs can contain grammar text). `orchestrate.py` shortens absolute paths in recorded error text to the file name; a bench run by hand prints its error as is. Check new lines before copying them into `results/` (below) |
| `XGRAMMAR_023_DIR` … `XGRAMMAR_029P_DIR`, `XGRAMMAR_029C_DIR` | `$ENGINES_LIBS/xgrammar-<version>` | one XGrammar build each |
| `LLGUIDANCE_DIR`, `KBNF_DIR`, `LLAMACPP_DIR` | `$ENGINES_LIBS/<package>-<version>` | if missing, the environment's package is used |
| `LLAMACPP_GGUF` | `$ENGINES_LIBS/gguf/Qwen3-0.6B-Q8_0.gguf` | vocabulary for llama.cpp |

Before copying new result lines into `../results/`, check that they hold no local paths; this should print nothing:

```bash
grep -nE '/home/|/mnt/|/tmp/|/Users/' runs/*.jsonl
```

## How to run

One config on one input (`--input` takes a path or a size):

```bash
bash xgrammar/run.sh   --config xgr029  --input 2500 --rss-limit-mb 10500
bash xgrammar/run.sh   --config xgr029p --input 2500 --mask-sha    # same mask_sha256 as xgr029: same masks
bash llguidance/run.sh --config llg-regex-maxed --input 10000
bash llguidance/run.sh --config llg-default --input 2500 --max-chars 1937   # cut at a sentence end <= 1937 chars
bash kbnf/run.sh       --config kbnf-nocache --input 10000
bash llamacpp/run.sh   --config llamacpp-lazy --input 10000 --ids ta_path
bash tokenaware/run.sh --config ta --input 100000
python llguidance/check_token_grammar.py --input 2500 --random-walks 5
```

The whole sweep, or part of it. A run whose key is already in `--out` is skipped, so an interrupted sweep resumes:

```bash
python orchestrate.py --dry                         # list the plan
python orchestrate.py --max-size 10000              # every config up to 10k (17 min of runs here)
python orchestrate.py --only llguidance,kbnf        # some engines, all sizes (tokenaware, xgrammar, llguidance,
                                                    #   kbnf, llama.cpp or llamacpp; unknown names are an error)
python orchestrate.py --configs xgr025,xgr029p      # some configs (names as in --dry)
python orchestrate.py                               # everything: about 1.4 h of runs here, up to 11.5 GB RSS
python summarize.py runs/scale_results.jsonl        # table of the new runs
python summarize.py                                 # table of the recorded runs
```

In the plan, the steps at 2.5k and 5k always run. The steps at 10k, 25k, 50k and 100k stop at the first failure,
or when the peak extrapolated from the two previous sizes exceeds 10,000 MB. A few steps are forced past that to
record the failure. Truncated runs just below a cap (`--max-chars`) and the compile-only failures past the first one
also always run.

## Results

From `../results/engines_scale.jsonl` (the latest line per run key; `python summarize.py` prints all columns). A cell
reads: peak memory above the baseline · time per token (XGrammar and Token-Aware: step + accept) · for llguidance,
the step that completes the output · setup time (`compile_s`: building and compiling the grammar; llama.cpp: parsing
the GBNF; Token-Aware: the processor's constructor). "—" means not run because the series had already stopped.
No run rejected a valid output except through a limit (llguidance's item limit with default parser limits); the
other failures are memory, symbol and nonterminal caps, the lexer-size limit and the stack.

#### Token-Aware

| config | setting | 10k | 25k | 100k | stops at; other sizes |
|---|---|---|---|---|---|
| `ta` | the repo's processor; walks its own tokenization (ta_path) | 5.2 MB · 0.004 + 0.0022 ms · 0.01 s | 8.8 MB · 0.004 + 0.0023 ms · 0.02 s | 20 MB · 0.0043 + 0.0021 ms · 0.06 s | no failure up to 100,166 chars |

#### XGrammar

| config | setting | 10k | 25k | 100k | stops at; other sizes |
|---|---|---|---|---|---|
| `xgr025` | 0.2.5.post1, build_ebnf | 79 MB · 0.0021 + 0.0012 ms · 0.59 s | 137 MB · 0.002 + 0.0011 ms · 1.3 s | 463 MB · 0.0023 + 0.0013 ms · 6.0 s | no failure up to 100,166 chars |
| `xgr029p` | 0.2.9 + flags_cache.patch, build_ebnf | 111 MB · 0.0024 + 0.0019 ms · 2.3 s | 197 MB · 0.0025 + 0.002 ms · 17.3 s | 777 MB · 0.0025 + 0.0024 ms · 469 s | no failure up to 100,166 chars |
| `xgr029p-2rules` | 0.2.9 + patch, 2 rules per character | 94 MB · 0.0028 + 0.002 ms · 1.7 s | 174 MB · 0.0025 + 0.002 ms · 9.9 s | 674 MB · 0.0025 + 0.0025 ms · 317 s | no failure up to 100,166 chars |
| `xgr029p-word` | 0.2.9 + patch, word-level grammar | 44 MB · 0.0023 + 0.0014 ms · 0.31 s | 101 MB · 0.0024 + 0.0016 ms · 1.4 s | 228 MB · 0.0023 + 0.0017 ms · 21.3 s | no failure up to 100,166 chars |
| `xgr029` | 0.2.9, build_ebnf | 1738 MB · 0.029 + 0.302 ms · 7.5 s | 9696 MB · 0.086 + 1.1 ms · 71.5 s | — | 50,093 chars: killed by the 10,500 MB RSS limit (9575 MB above base) |
| `xgr026` | 0.2.6, build_ebnf | 1732 MB · 0.0092 + 0.075 ms · 7.5 s | — | — | no failure; run up to 10,041 chars only |
| `xgr029-2rules` | 0.2.9, 2 rules per character | 1523 MB · 0.024 + 0.433 ms · 3.8 s | 9172 MB · 0.029 + 0.438 ms · 47.0 s | — | 50,093 chars: not run, peak projected at 35,994 MB |
| `xgr029-word` | 0.2.9, word-level grammar | 242 MB · 0.0049 + 0.024 ms · 0.37 s | 1405 MB · 0.0053 + 0.05 ms · 2.0 s | not run (projected) | 100,166 chars: not run, peak projected at 22,108 MB; 50k: 5584 MB · 0.0089 + 0.11 ms · 19.6 s |
| `xgr023` | 0.2.3, build_ebnf | 613 MB · 0.0022 + 0.0014 ms · 1.1 s | 3598 MB · 0.006 + 0.0044 ms · 4.4 s | — | 50,093 chars: killed by the 10,500 MB RSS limit (9546 MB above base) |
| `xgr023-word` | 0.2.3, word-level grammar | 63 MB · 0.0021 + 0.0011 ms · 0.24 s | 297 MB · 0.0021 + 0.0011 ms · 0.65 s | 3987 MB · 0.002 + 0.0012 ms · 7.2 s | no failure up to 100,166 chars |

#### llguidance 1.9.1

| config | setting | 10k | 25k | 100k | stops at; other sizes |
|---|---|---|---|---|---|
| `llg-default` | inline literals (`perchar`), default limits | symbol cap (u16) | symbol cap (u16) | grammar-size limit | 2,676 chars: rejects the valid output (2734 items in a row, limit 2000) |
| `llg-default-8mb` | inline literals, default limits, 8 MB stack | segfault while compiling | — | — | 2,676 chars: segfault while compiling |
| `llg-raised` | inline literals, raised limits | symbol cap (u16) | symbol cap (u16) | symbol cap (u16) | 10,041 chars: symbol cap (u16) |
| `llg-2rules-raised` | 2 rules per character, raised | 85 MB · 0.041 ms · last 39.3 ms · 0.65 s | symbol cap (u16) | — | 25,006 chars: symbol cap (u16) |
| `llg-sharedterm-raised` | shared one-character rules (= `build_lark(shared_chars=True)`), raised | 52 MB · 0.04 ms · last 39.6 ms · 0.55 s | symbol cap (u16) | — | 25,006 chars: symbol cap (u16); cut at 23,209 chars: 229 MB · 0.045 ms · last 286 ms · 1.3 s |
| `llg-sharedterm2-raised` | shared rules + 2 rules per character, raised | 52 MB · 0.04 ms · last 39.1 ms · 0.46 s | 190 MB · 0.036 ms · last 159 ms · 1.1 s | — | 50,093 chars: symbol cap (u16); cut at 32,536 chars: 275 MB · 0.051 ms · last 561 ms · 1.5 s |
| `llg-word-raised` | word-level grammar, raised | 14 MB · 0.034 ms · last 6.4 ms · 0.17 s | 65 MB · 0.03 ms · last 12.7 ms · 0.47 s | — | 50,093 chars: symbol cap (u16) |
| `llg-leftrec-default` | left-linear, inline literals, default limits | symbol cap (u16) | — | — | 10,041 chars: symbol cap (u16) |
| `llg-leftrec-raised` | left-linear, inline literals, raised | symbol cap (u16) | — | — | 10,041 chars: symbol cap (u16) |
| `llg-leftrec-shared-default` | left-linear, shared rules, **default limits** | 49 MB · 0.205 ms · last 0.304 ms · 0.88 s | symbol cap (u16) | — | 25,006 chars: symbol cap (u16); cut at 23,209 chars: 204 MB · 0.445 ms · last 1.0 ms · 3.3 s |
| `llg-leftrec-shared-raised` | left-linear, shared rules, raised | 54 MB · 0.204 ms · last 0.321 ms · 0.88 s | symbol cap (u16) | — | 25,006 chars: symbol cap (u16); cut at 23,209 chars: 232 MB · 0.443 ms · last 1.0 ms · 3.3 s |
| `llg-regex-default` | one regex terminal, default limits | 73 MB · 0.058 ms · last 0.089 ms · 0.29 s | 206 MB · 0.064 ms · last 0.192 ms · 0.68 s | — | 50,093 chars: lexer-size limit |
| `llg-regex-raised` | one regex terminal, raised parser limits | 73 MB · 0.058 ms · last 0.087 ms · 0.28 s | 206 MB · 0.065 ms · last 0.184 ms · 0.68 s | — | 50,093 chars: lexer-size limit |
| `llg-regex-maxed` | one regex terminal, raised parser and lexer limits | 73 MB · 0.059 ms · last 0.089 ms · 0.31 s | 205 MB · 0.064 ms · last 0.182 ms · 0.67 s | 882 MB · 0.076 ms · last 0.318 ms · 2.6 s | no failure up to 100,166 chars |
| `llg-tokenaware-default` | Token-Aware as a token-id grammar, default limits; walks ta_path | 128 MB · 0.023 ms · last 4.8 ms · 1.1 s | symbol cap (u16) | — | 25,006 chars: symbol cap (u16); cut at 20,838 chars: 321 MB · 0.026 ms · last 8.8 ms · 2.3 s |

#### kbnf 0.4.2

| config | setting | 10k | 25k | 100k | stops at; other sizes |
|---|---|---|---|---|---|
| `kbnf-default` | build_ebnf rules, kbnf defaults (mask cache on) | 3125 MB · 0.937 ms · 0.73 s | nonterminal cap (u16) | — | 25,006 chars: nonterminal cap (u16) |
| `kbnf-nocache` | same, mask cache off | 77 MB · 0.333 ms · 0.68 s | nonterminal cap (u16) | — | 25,006 chars: nonterminal cap (u16) |
| `kbnf-nocache-2rules` | 2 rules per character, cache off | 65 MB · 0.324 ms · 0.46 s | 243 MB · 0.356 ms · 2.3 s | — | 50,093 chars: nonterminal cap (u16) |
| `kbnf-nocache-word` | word-level grammar, cache off | 35 MB · 0.298 ms · 0.09 s | 57 MB · 0.304 ms · 0.28 s | 352 MB · 0.387 ms · 2.9 s | no failure up to 100,166 chars |
| `kbnf-default-word` | word-level grammar, cache on | 1187 MB · 0.531 ms · 0.09 s | — | — | no failure; run up to 10,041 chars only |

#### llama.cpp (llama-cpp-python 0.3.38)

| config | setting | 10k | 25k | 100k | stops at; other sizes |
|---|---|---|---|---|---|
| `llamacpp-full` | full-vocabulary mask every step | 27 MB · 16.3 ms · 0.03 s | 35 MB · 16.2 ms · 0.08 s | 90 MB · 14.9 ms · 0.35 s | no failure up to 100,166 chars |
| `llamacpp-lazy` | checks only the gold token (llama.cpp's sample-then-check) | 9.3 MB · 0.0049 ms · 0.03 s | 22 MB · 0.0049 ms · 0.08 s | 88 MB · 0.0052 ms · 0.36 s | no failure up to 100,166 chars |
| `llamacpp-lazy-ta` | same, on ta_path | 9.3 MB · 0.005 ms · 0.03 s | 22 MB · 0.0052 ms · 0.08 s | 90 MB · 0.0052 ms · 0.35 s | no failure up to 100,166 chars |

## Why each engine behaves this way

Numbers in this section come from the table above, except those marked *(threshold runs)*. Those come from
truncated inputs (`--max-chars`, `--truncate`) and from other runs of the same campaign, and are not in
`engines_scale.jsonl`. The llguidance ones were rerun with these scripts (commands below).

### XGrammar

- **0.2.6 to 0.2.9 grow about 16.6·n² bytes per matcher while decoding.** In `cpp/earley_parser.cc`,
  `EarleyParser::InitializeFsmStateFlags` caches per-state flags in one vector per rule and sizes it with
  `flags_cache.resize(fsm.NumStates())`. But `fsm` is a view into the grammar's single complete FSM (about 16.6
  states per input character for `build_ebnf`), so every rule the parser visits for the first time allocates an array
  the size of the whole grammar. The cache was added in commit 09a12a1, "Cache parser state properties (#706)",
  first released in 0.2.6. The memory is not freed by rollback or reset, and every new matcher pays it again.
  `accept_token` slows down with it: 0.30 ms per token at 10k and 1.1 ms at 25k on 0.2.9, against 0.0012 ms on
  0.2.5.post1.
- **No setting changes it.** `max_rollback_tokens` is deprecated and ignored by the C++ matcher; the other configs in
  `xgrammar/bench.py` (one thread, compiler cache, dynamic compilation, `terminate_without_stop_token`, recursion
  depth, the Lark front end) gave the same growth *(threshold runs: 471–513 MB at 5.3k for every setting; rerun at
  2.7k with these scripts: 125–146 MB for every setting, 137 MB with the defaults)*. The word-level grammar shrinks
  it but does not remove it (5,584 MB at 50k).
- **0.2.5.post1**, the last release before the change, is linear with default settings: 463 MB at 100k, 6.0 s
  compile.
- **`flags_cache.patch`** keys the cache by (rule, state) instead. The patched build no longer grows while decoding
  (at 100k its 777 MB peak is reached while compiling, and the walk adds nothing), and its masks are identical to
  the official build's (`--mask-sha`). Compilation also runs the
  parser, so it gets faster (17 s instead of 72 s at 25k), but it still grows faster than linearly (469 s at 100k,
  where 0.2.5.post1 needs 6 s). The control build (`xgr029c`, same sdist and compiler without the patch) has the
  growth, so the build procedure is not the cause.
- **0.2.3** pays a superlinear cost at compile time instead: 611 MB is already held after compiling at 10k (peak
  613 MB), 3,595 MB at 25k (peak 3,598 MB).

### llguidance

- **Item limit (default limits).** llguidance's Earley parser has no Leo optimization: completing an item scans the
  whole origin row. With the right-recursive grammar, the row that completes the output holds about n items, and the
  default `max_items_in_row` is 2,000. The valid output is rejected at its last token: at 2,676 characters the row has
  2,734 items *(threshold runs: accepted at 1,937 characters, rejected at 2,066 with 2,108 items in the row)*.
  `utils.grammar_tagging.llguidance_limits()` raises the limits. The completing step then grows superlinearly
  (`sharedterm2`: 39 ms at 10k, 159 ms at 25k, 561 ms at 32.5k), once per output.
- **16-bit symbol cap.** Grammar symbols are indexed by `CSymIdx(u16)`, and compilation asserts
  `grammar.symbols.len() < u16::MAX - 10`; no limit changes it. How soon it binds depends on the encoding, because
  llguidance makes every occurrence of an inline literal its own symbol:
  - inline literals (`perchar`, `build_lark` as recorded), about 6.6 symbols per character: fails at 10k
    *(threshold runs: compiles at 9,712 characters, not at 9,919)*;
  - each distinct character declared once as a lowercase rule (`sharedterm`, the same grammar as
    `build_lark(shared_chars=True)`), 2.81 symbols per character: runs at 23,209 characters, fails at 25k;
  - shared rules with 2 rules per character (`sharedterm2`): runs at 32,536, fails at 50k;
  - word-level grammar: runs at 25k, fails at 50k.
- **Left-linear grammar.** Every regular language has a left-linear grammar (`leftrec`). With shared character rules
  it passes with the **default** limits (49 MB at 10k, completing step 0.3 ms). The work moves into row 0, which is
  not limit-checked, so every step costs O(n): 0.205 ms at 10k, 0.445 ms at 23.2k.
- **Single regex.** Writing the whole language as one Lark terminal (`regex`) leaves the Earley parser a single
  lexeme, so there is no symbol cap. llguidance's lexer then does the work: its default lexer limits fail at 50k
  ("initial lexer configuration too big"), and with raised lexer limits (`llg-regex-maxed`) it runs at 100k, 882 MB,
  0.076 ms per token.
- **Stack.** The Lark compiler recurses about once per rule of the right-linear chain, so with the usual 8 MB stack
  compilation segfaults from 2.7k characters. Only compilation needs the deep stack: the `*-thread-8mb` configs
  compile in a thread with a 1 GB stack and walk on the 8 MB main thread. `run.sh` sets `ulimit -s unlimited` for
  every config not ending in `-8mb`.
- **Token-Aware as a grammar.** `token_grammar.py` writes the processor's state space as a grammar over token ids
  (`<[id]>` terminals). It runs with default limits up to 10k (128 MB, 0.023 ms per token) and up to a 20,838-character
  cut, and hits the symbol cap at 25k (the cap in between was not bisected).

The llguidance thresholds above can be rerun in seconds (inputs of 2.5k and 10k):

```bash
bash llguidance/run.sh --config llg-default --input 2500 --max-chars 1937                 # ok
bash llguidance/run.sh --config llg-default --input 2500 --max-chars 2066                 # 2108 items in a row
bash llguidance/run.sh --config llg-raised  --input 10000 --max-chars 9712 --compile-only  # compiled
bash llguidance/run.sh --config llg-raised  --input 10000 --max-chars 9919 --compile-only  # symbol cap
bash llguidance/run.sh --config llg-sharedterm-raised --input 10000 --compile-only        # compiled
```

### kbnf

- **Mask cache (default config).** kbnf caches each mask under a key that is the entire Earley-set history
  (`cache: AHashMap<EarleySets, FixedBitSet>` in `engine_base.rs`). On a copy walk no history repeats, so the cache
  never hits, and each key is O(position) in size: memory is quadratic (3,125 MB at 10k) and steps slow down
  (0.94 ms at 10k).
- **Cache off.** 77 MB at 10k and about 0.33 ms per token. Memory is still not linear: each accepted byte keeps a
  bitset sized to the number of nonterminals, so it grows as bytes × nonterminals with a small constant
  *(threshold runs: 204 MB at 20k)*.
- **16-bit nonterminal cap.** The Python `Engine` picks u8 or u16 ids for nonterminals and refuses larger grammars
  (`check_id_length(..., u16::MAX)` in `engine.rs`), although the generic Rust engine also supports u32. The 3-rule
  grammar fails at 25k *(threshold runs: compiles at 23,365 characters, not at 23,400)*. That is later than
  65,536 / 3 ≈ 21.8k characters because spaces get no t_i rule. The 2-rule grammar runs at 25k and fails at 50k;
  the word-level grammar runs at 100k (352 MB).

### llama.cpp

- **Full mask (`llamacpp-full`).** Applying the grammar sampler to the whole vocabulary costs about 15–16 ms per
  token at every size, because llama.cpp decodes all 151,936 token pieces and checks each one at every step. This is
  what llama-cpp-python's high-level API and an HF-style logits processor do. The pieces are decoded into a temporary
  buffer, which is the ~22 MB peak seen at small sizes. The grammar itself grows linearly, at about 0.8 KB per
  character (82 MB held at 100k).
- **Sample, then check (`llamacpp-lazy`).** llama.cpp's own sampler (`common_sampler_sample` in `sampling.cpp`)
  samples first, applies the grammar to that one token, and computes the full mask only if it is rejected. Checking
  one token costs 0.005 ms at every size up to 100k. For greedy decoding and plain temperature sampling this gives
  the same distribution as masking first; how often a real model's sample is rejected was not measured.
- **No cap.** Grammar elements use 32-bit ids, and compiling the 100k grammar takes 0.35 s.
- **Escaping.** llama.cpp's GBNF parser does not accept JSON's `\b` and `\f` escapes, which `build_ebnf` can emit, so
  `llamacpp/bench.py` rebuilds the grammar with GBNF escaping (`gbnf_lit`). On the CoNLL inputs the two texts are
  identical (`gbnf_equals_build_ebnf`).

### Token-Aware

No compilation per input (0.06 s of setup at 100k), 20 MB at 100k, and 0.004–0.006 ms per token at every size. Like for
like it is not the fastest per step: XGrammar 0.2.5.post1 computes a mask in 0.002 ms. It needs none of the
engine-specific choices above (version, patch, encoding, limits, stack).

## Reproduction check

After the port, on the same machine:
- `install_engines.sh` installed wheels whose shared libraries are byte-identical to the ones the recorded runs used,
  and `build_patched.sh` built the patched and the control XGrammar from scratch.
- `make_inputs.py --sizes 1000 2500 10000` rebuilt inputs identical to the recorded ones.
- Every bench ran from this folder on the 1k and 2.5k inputs. `orchestrate.py --max-size 2500` (35 runs) gave the
  recorded status for every run, with peaks within a few MB of the recorded ones; times were 1.2–2x slower
  because the machine was shared.
- All XGrammar builds (0.2.3, 0.2.5.post1, 0.2.6, 0.2.9, patched, control) gave the same `mask_sha256` on the 2.5k
  walk. The fresh patched build peaked at 40–45 MB there, the control build at 138 MB.
- `check_token_grammar.py` found no step where the token-id grammar's mask differs from the processor's allowed set
  (1k: 504 path steps and 16,584 steps of 10 random walks; 2.5k: 1,329 path steps and 8,191 steps of 2 random walks;
  same counts in a rerun after the copy-first rule was added). Before that rule, two short inputs with a `" <"` and
  a `"</"` input token (`a < b in Paris`, `Paris x</y z`) differed at 86 of 5,751 and 63 of 5,827 random-walk steps;
  with it, at none (200 random walks each, two seeds). `tests/test_grammar_tagging.py` checks these inputs.

## Not ported

The one-off diagnostics of the campaign stay out: massif heap profiles of XGrammar, the kbnf cache-hit counters and
Earley-row probes, llguidance's row-size probes and forced-token analysis, and the threshold bisection script. Their
conclusions are in the sections above.
