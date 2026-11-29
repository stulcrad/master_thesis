# Per-input grammar baseline (XGrammar, llguidance)

Reviewer 68Kr asks whether constrained tagging needs a custom processor at all: for a fixed input, the valid tagged
outputs form a regular language, so an off-the-shelf byte-level engine can enforce them with a grammar built per
input. This folder implements that baseline and compares it with the Token-Aware processor in three ways:
1. step by step without a model;
2. in real decoding;
3. on long inputs.

## The grammar

`src/utils/grammar_tagging.py` builds one grammar per input: XGrammar EBNF via `build_ebnf`, llguidance Lark via
`build_lark`. Three right-linear rules per character position: outside a span, span just opened, inside a span with
text.

`build_lark` declares each distinct input character once as a one-character rule and references it from every
position. llguidance makes every inline literal a grammar symbol of its own, and its symbol ids are 16-bit. Shared
rules need 2.8 symbols per character instead of 6.6, which moves llguidance's input limit from ~9.7k to ~23k
characters. The masks are the same at every step (tested). `build_lark(..., shared_chars=False)` gives the former
inline-literal encoding.

The grammars' **string** language:
- the output without markup is exactly the input;
- spans are `<SPAN><LABEL>l</LABEL>…</SPAN>` with `l` from the label set, not nested, and not empty;
- a tag may open at any character except before a space or a literal `<`;
- a span may close at any character boundary.

This is the processor's string language except for tags before a space, which the grammars never open. Token-Aware
opens one in two cases, decided by the rest of the current input token:
- **It is `" "` alone.** Qwen3 splits `" 21"` into `" "` + `"2"` + `"1"`. Before such a `" "`, Token-Aware offers
  its unspaced open tag, so it admits a span that starts with the space, e.g.
  `Mansfield<SPAN><LABEL>ORG</LABEL> 21</SPAN> 5`.
- **It starts with two spaces.** Qwen3 makes `"  "` and `"   "` tokens for runs of three or more spaces and for
  trailing double spaces. The spaced open tag consumes one space and lands before the next, e.g.
  `a <SPAN><LABEL>PER</LABEL>  b</SPAN> c` for `a   b c`.

The grammars reject both. CoNLL-2003 and UNER inputs are joined with single spaces, so only the first case occurs
there. Along CoNLL-2003 gold walks (Qwen3-8B tokenizer), the lone-space steps are the only steps where Token-Aware's
mask holds a token that the grammars' masks lack: 4 of 504 steps at 1k characters, 35 of 2,929 at 5.3k. This holds
for XGrammar, and for llguidance with forced tokens off. With its default forced tokens, which
`GrammarTaggingFactory` uses, llguidance also leaves one Token-Aware token out of its mask at a few steps, where it
forces the canonical token: 1 of 504 steps at 1k, 2 of 1,329 at 2.7k.

The tests check that both grammars accept the Token-Aware path on the test cases (except the space cases above) and
reject invalid outputs. The other difference is the **tokenization**:
- **Grammar engines** admit every token whose bytes keep the output in the language.
- **The processor** copies along the input's own tokens and writes tags in one fixed tokenization.

## Files

| File | What it does |
|---|---|
| `src/utils/grammar_tagging.py` | grammar builders; `llguidance_matcher` (compiles on a large-stack thread); HF logits processor for llguidance; `GrammarTaggingFactory` (one compiled grammar per input) |
| `scripts/NER/evaluationNER_cons_gen.py` | new flags: `--processor-classes` takes one or more of `token_aware`, `whole_sequence`, `xgrammar_tagging`, `llguidance_tagging` (default `token_aware`); `--eval-modes`; `--results-root` (paper-scale runs) |
| `scripts/grammar_baseline/static_compare.py` | model-free: admissible token sets of all four constraints at every step of the gold tagging |
| `scripts/grammar_baseline/decode_compare.py` | decoding on one GPU: Token-Aware, Whole-Sequence, both grammars, unconstrained; same seeds |
| `scripts/grammar_baseline/scaling_test.py` | long inputs (1k–100k characters): time, memory, crashes, for several engine settings (first round, section 3) |
| `scripts/grammar_baseline/engines/` | second round, 1k–100k characters: XGrammar 0.2.3–0.2.9, llguidance encodings, kbnf, llama.cpp, Token-Aware ([engines/README.md](engines/README.md)) |
| `scripts/grammar_baseline/results/` | the results below (text-free JSONL) |
| `tests/test_grammar_tagging.py` | 103 fast tests plus 8 slow ones (see "Tests") |

## Setup

```bash
pip install -r requirements.txt            # now includes xgrammar, llguidance, pytest
pip install -e . --no-deps                 # makes `utils` importable
python scripts/data/prepare_semin_data.py  # Semin et al.'s metrics.py, needed by decode_compare and the eval script
```

**XGrammar version.** `requirements.txt` installs the newest XGrammar (0.2.9 at the time of writing), because the
repo's JSON-schema XGrammar baseline (`evaluationNER_HF_context.py --xgrammar`) uses it as well. For this baseline,
install 0.2.5.post1 after it (`pip install xgrammar==0.2.5.post1`; the XGrammar tests pass with it). Versions 0.2.6
to 0.2.9 have a memory regression that grows with the square of the input length (see "XGrammar 0.2.9" below).
0.2.9 is the latest release, and the code that causes it is unchanged on XGrammar's main branch (built and measured at 3fe3932, 2026-11-18).
`GrammarTaggingFactory` therefore warns once per process for 0.2.6 and every later version when an input is longer
than 5,000 characters, until a release with a fix has been measured.

## How to run

```bash
# 1. Tests (tokenizers and the CoNLL-2003 dataset, no model; 40–50 s on an idle 4-core / 8-thread machine, slower when it
#    is shared; --runslow adds the slow tests, about 2 min)
pytest tests/ [--runslow]

# 2. Model-free comparison (CPU; no ulimit needed, see below)
python scripts/grammar_baseline/static_compare.py --model Qwen/Qwen3-8B --n-bs1 200 --n-bs64 6 --out static.json

# 3. Scaling (CPU). Each engine run is a subprocess, so crashes and OOM kills are recorded, not fatal.
#    The second, larger round is in engines/ (see its README).
python scripts/grammar_baseline/scaling_test.py --model Qwen/Qwen3-8B --sizes 1000 5000 10000 25000 50000 100000 \
    --out scaling.jsonl
python scripts/grammar_baseline/scaling_test.py --summary scripts/grammar_baseline/results/scaling_Qwen3-8B.jsonl

# 4. Decoding (one GPU; Qwen3-0.6B fits in 4 GB)
python scripts/grammar_baseline/decode_compare.py --model Qwen/Qwen3-0.6B --dataset conll2003 --n 60 --out conll.jsonl
python scripts/grammar_baseline/decode_compare.py --model Qwen/Qwen3-0.6B --dataset uner:zh_gsd --n 60 --out zh.jsonl
python scripts/grammar_baseline/decode_compare.py --summary scripts/grammar_baseline/results/decode_*.jsonl

# 5. Paper-scale comparison with the paper's models: the grammar arms next to token_aware, reasoning off.
#    --processor-classes takes a list; one job runs the arms one after another into one CSV.
#    --results-root is REQUIRED for extra runs: CSV names do not contain the processor class and the prediction JSONLs
#    are truncated on open, so writing into the publication root would overwrite the paper's results.
#    If the arms run as separate jobs, give each job its own --results-root: their CSVs have the same name.
python scripts/NER/evaluationNER_cons_gen.py --model google/gemma-4-31B-it --dataset conll2003 --batch_size 1 \
    --max-examples 1152 --max-new-tokens 18000 --seeds 42 --no-enable-thinking --eval-modes constrained \
    --processor-classes token_aware xgrammar_tagging llguidance_tagging --results-root ~/grammar_baseline_runs
#    UNER: --dataset uner --subset zh_gsd zh_gsdsimp zh_pud en_ewt --max-examples 250
#    On RCI, through the existing batch file (model = array index: 0 gemma-4-E2B, 1 gemma-4-31B, 2 Qwen3.8-27B, 5 Qwen3-8B):
sbatch --partition=h200 --gres=gpu:1 --array=1 --time=12:00:00 slurm/scripts/NER/evaluationNER_cons_gen.batch \
    --dataset conll2003 --batch_size 1 --max-examples 1152 --max-new-tokens 18000 --seeds 42 --no-enable-thinking \
    --eval-modes constrained --processor-classes token_aware xgrammar_tagging llguidance_tagging \
    --results-root /home/<user>/master_thesis/Experiment_results_grammar_baseline
```

The eval script, `static_compare.py`, `decode_compare.py` and the tests need no `ulimit -s unlimited`, at any batch
size. llguidance's grammar compiler recurses once per rule of the right-linear chain, so it needs a deep stack.
`llguidance_matcher` therefore compiles on a worker thread with a 1 GB stack, and decoding then runs on the normal
stack. `scaling_test.py` still sets the stack itself, because the stack size is one of the things it measures.

With shared character rules llguidance compiles inputs up to ~23k characters of CoNLL text, so every UNER batch-64
input (at most 10.5k characters) should fit. 10.5k-character inputs from en_ewt and zh_gsd compile; en_ewt failed
with the inline encoding.

## Results so far (local machine: 4 cores / 8 threads, GTX 1650 4 GB, 12 GB RAM)

Sections 1–3 used XGrammar 0.2.3 unless marked 0.2.9, llguidance 1.9.1, and `build_lark` with inline literals.
The shared-rule encoding gives the same llguidance masks, so the static and decoding results stand; its effect is
on the size limit (section 3).

### 1. Static comparison (Qwen3-8B tokenizer; 200 CoNLL sentences plus 6 inputs of 64 sentences)

- **Same on the gold path:** both grammars accept the Token-Aware path and its end on all inputs. Same result with
  the Qwen3.8-27B, gpt-oss-20b and gemma-4-E2B tokenizers.
- **Compile time:** about 15 ms per sentence; 0.5–0.9 s per 64-sentence input (4.7k characters).
- **Extra tokens:** the grammars admit tokens Token-Aware rejects at 64–75% (XGrammar) and 33–53% (llguidance) of
  steps.
  - About 90–96% of these are other splits of the markup, or one token covering text and markup (e.g. `.</` after
    `U.S.`).
  - 4–10% are copy tokens crossing an input-token boundary.
  - Inside the fixed tag text, llguidance admits only the canonical split; XGrammar admits any split.

### 2. Decoding (Qwen3-0.6B, reasoning off, same seed per input; `results/decode_*.jsonl`)

| Data | Arm | Hard F1 | Soft F1 | Wrong text | Outputs using a tokenization Token-Aware forbids |
|---|---|---|---|---|---|
| CoNLL, 60 sentences | Token-Aware | 25.8 | 43.7 | 0% | 0% |
| | Whole-Sequence | 24.8 | 42.9 | 0% | 5% |
| | XGrammar grammar | 26.9 | 46.4 | 0% | 33% |
| | llguidance grammar | 26.9 | 46.5 | 0% | 37% |
| | unconstrained | 8.0 | 24.9 | 68% | 37% of correct copies |
| UNER zh_gsd, 60 sentences | Token-Aware | 31.7 | 40.5 | 0% | 0% |
| | Whole-Sequence | 34.1 | 46.7 | 0% | 87% |
| | XGrammar grammar | 33.5 | 46.6 | 0% | 85% |
| | llguidance grammar | 33.5 | 46.6 | 0% | 85% |
| | unconstrained | 1.9 | 2.2 | 97% | — |

- **No significant difference.** Paired bootstrap 95% CIs of grammar minus Token-Aware include 0: CoNLL +1.1
  [−2.6, +5.6]; zh +1.8 [−11.0, +12.3].
- **The grammar is not worse than Token-Aware.** Given the freedom, the model uses tokenizations Token-Aware forbids.
- **On Chinese, Token-Aware loses recall** (25.8 vs 38.5): span starts that the model naturally writes with a token
  crossing the input's token split are masked.
- **Caveat:** a 0.6B model and 60 inputs per dataset. Indicative only; see the paper-scale comparison below.

### 3. Scaling, first round (Qwen3-8B tokenizer; `results/scaling_*.jsonl`)

Real CoNLL text with gold tags. The whole tagged output is walked, computing the full mask before every token.
- **Memory:** measured from `/proc/self/status` relative to the resident set before the grammar is built. "peak" is
  over compile and decoding.
  This round takes the baseline without `malloc_trim`, so heap freed after loading the tokenizer is reused without
  raising the resident set. The second round trims first, which adds a roughly constant 45–65 MB for XGrammar 0.2.3
  (2.7k: 11.5 vs 58 MB; 10k: 552 vs 613 MB; 25k: 3.53 vs 3.60 GB). Rerun of the second-round bench at 2.7k: 10 MB
  without the trim, 54 MB with it.
- **XGrammar's self-report:** its `memory_size_bytes` (column `xgr_rep` in the summary) overstates real memory by
  120× or more in 0.2.3 (up to about 1,500× at 2.7k), and in 0.2.9 it misses the growth during decoding; ignore
  it.
- **Versions:** XGrammar 0.2.3, llguidance 1.9.1 with inline literals ("per-char"), on 4 cores / 8 threads.

| Input chars | Token-Aware | XGrammar per-char | XGrammar 2 rules/char | XGrammar word-level | llguidance per-char, defaults | llguidance per-char, raised limits, unlimited stack | llguidance 2 rules/char | llguidance word-level |
|---|---|---|---|---|---|---|---|---|
| 1k | ok, <2 MB | ok, 4 MB | ok, 3 MB | ok, 2 MB | ok | ok, 5 MB | ok | ok |
| 2.5k | ok | ok, 11 MB | ok, 10 MB | ok, 3 MB | **segfault** (8 MB stack); with unlimited stack **rejects the final token of the valid output** | ok, 11 MB | ok | ok |
| 5k | ok | ok, 123 MB, 0.3 s | ok, 66 MB | ok, 6 MB | same | ok, 30 MB | ok, 19 MB | ok, 9 MB |
| 10k | ok | ok, 552 MB, 0.7–1.2 s | ok, 348 MB | ok, 14 MB | segfault (8 MB stack); with unlimited stack **cannot build grammar** (symbol cap) | **cannot build grammar** | ok, 73 MB | ok, 14 MB |
| 25k | ok, 0.8 MB | ok, **3.5 GB**, 3.7–7.4 s | ok, 2.3 GB | ok, 238 MB | segfault; cannot build (symbol cap) | cannot build | cannot build | ok, 48 MB |
| 50k | ok, 1.8 MB | **out of memory** | ok, **9.2 GB**, 11 s | ok, 1.0 GB | segfault; cannot build (default grammar-size limit) | cannot build | cannot build | cannot build |
| 100k | ok, **<10 MB, 0.07 s init** | out of memory | out of memory | ok, **3.9 GB**, 5.3 s | segfault; cannot build (default grammar-size limit) | cannot build | cannot build | cannot build |

- **Per-step time** (the second round measured it per version and encoding):
  - Token-Aware: 3–6 µs to compute the allowed set, at every size. Turning it into a full-vocabulary mask adds
    about 20 µs.
  - XGrammar 0.2.3 and 0.2.5.post1: 2–6 µs per mask. In 0.2.3 the masks are precomputed at compile time, which is
    where its memory goes; 0.2.5.post1 is linear in memory. In 0.2.6–0.2.9 the cost grows with the input, mostly in
    `accept_token`. For 0.2.9: 0.03 ms mask plus 0.30 ms accept at 10k, 0.09 ms plus 1.1 ms at 25k.
  - llguidance: 30–45 µs. The one large step is the last one, where the right-recursive grammar completes the whole
    chain: 4 ms at 2.7k, 15 ms at 5.3k, 39 ms at 10k, 286 ms at 23k. It is paid once per output. A left-linear
    grammar removes it (0.3 ms at 10k), but every step then costs O(n): 0.20 ms at 10k, 0.44 ms at 23k.
- **"Cannot build grammar":** `panic: assertion failed: grammar.symbols.len() < u16::MAX`. llguidance numbers grammar
  symbols with 16 bits, and no parser limit changes that. The encoding does: these runs used inline literals (6.6
  symbols per character, cap ~9.7k). `build_lark` now shares one rule per character (2.8 per character, cap ~23k).
  Writing the whole language as a single regex terminal avoids the cap (100k characters with raised lexer limits;
  second round).
- **llguidance's default-limit error:** "Current row has 2734 items; max is 2000; consider making your grammar
  left-recursive". Every regular language has a left-linear grammar, and the second round tried one. It gives the
  same masks and passes with default parser limits (49 MB at 10k with shared rules). Each step then costs O(n),
  because the work moves into row 0, which llguidance does not limit-check. The symbol count, and so the cap, is the
  same as for the right-linear grammar with the same literal declarations.

**XGrammar 0.2.9** (the paper's cluster runs used 0.2.8; `results/scaling_Qwen3-8B_xgrammar-0.2.9.jsonl`).

0.2.9 has a memory regression that came with version 0.2.6. Memory held after compiling is small, but each matcher
grows by about 16.6·n² bytes while decoding an n-character input. The cause is in
`EarleyParser::InitializeFsmStateFlags` (`cpp/earley_parser.cc`), which calls `flags_cache.resize(fsm.NumStates())`.
There `fsm` is a view into the FSM of the whole grammar (16.6 states per input character), so every rule the parser
visits for the first time allocates an array the size of the whole grammar. It came with commit 09a12a1, "Cache
parser state properties (#706)", first released in 0.2.6.
- The growth survives rollback and reset. `max_rollback_tokens` is ignored by the C++ code, and no other setting
  changes it.
- 0.2.5.post1, the release before, is linear: 79 MB at 10k, 463 MB at 100k, with default settings.
- A patched 0.2.9 that keys the cache by (rule, state) removes the growth, with identical masks: 111 MB at 10k,
  777 MB at 100k. Its compile time still grows about as n^2.3 from 10k to 100k (2.3 s to 469 s).
- 0.2.7 and 0.2.8 (the paper's cluster version) were not run on the tagging grammar. On a synthetic chain grammar they
  grow like 0.2.6 and 0.2.9 (287 MiB per matcher at 10,000 rules; 0.2.5.post1: 0.4 MiB), and so does a source build of
  main at 3fe3932 (campaign measurements, not in the repo).

Peak memory and compile time from the first round:

| Input chars | per-char, 0.2.3 | per-char, 0.2.9 | 2 rules/char, 0.2.9 | word-level, 0.2.3 | word-level, 0.2.9 |
|---|---|---|---|---|---|
| 5k | 123 MB, 0.3 s | 435 MB, 1.0 s | 378 MB | 6 MB | 9 MB |
| 10k | 552 MB, 0.7–1.2 s | **1.7 GB**, 7.7 s | 1.5 GB | 14 MB | 182 MB |
| 25k | 3.5 GB, 3.7–7.4 s | **10.1 GB, 67 s** | 9.1 GB, 46 s | 238 MB | 1.3 GB |
| 50k | out of memory | not run | not run | 1.0 GB | **5.5 GB**, 20 s |
| 100k | out of memory | not run | not run | 3.9 GB | **out of memory** |

In the first round, the mean mask time per step under 0.2.9 also grew with the input: 0.05 ms at 25k characters,
with spikes up to 5.6 ms. 0.2.3 pays a superlinear cost at compile time and 0.2.6–0.2.9 pay it while decoding.
0.2.5.post1 pays neither.

## Scaling to 100k characters, second round (`engines/`)

The scripts are in `engines/` and described in [engines/README.md](engines/README.md). The 171 runs, and 3 steps
recorded as skipped, are in `results/engines_scale.jsonl`. The protocol is like section 3's, extended to 100k
characters, with two changes: the engines walk the canonical tokenization of the gold tagging (section 3 walked the
Token-Aware path), and the baseline is taken after malloc_trim. Each run is a fresh process. The Qwen3-8B tokenization of the CoNLL-2003 gold tagging is walked with the full mask computed before
every token. Every gold token must be allowed, and the end accepted. Token-Aware walks its own tokenization. Memory
is the peak above the resident set before the grammar is built. Times are the mean per step of the walk: the full
mask for XGrammar, kbnf and Token-Aware (its allowed set), and the mask plus consuming the token for llguidance and
llama.cpp. engines/README.md defines them per engine.

| Engine, configuration | 10k characters | 25k characters | 100k characters |
|---|---|---|---|
| Token-Aware | 5 MB | 9 MB | 20 MB, 0.004 ms, 0.06 s setup |
| XGrammar 0.2.5.post1, defaults | 79 MB, compile 0.6 s | 137 MB | 463 MB, 0.002 ms, compile 6 s |
| XGrammar 0.2.9 | 1.7 GB, compile 7.5 s | 9.7 GB, compile 72 s | killed at 50k (10.5 GB limit) |
| XGrammar 0.2.9, flags-cache patch | 111 MB | 197 MB | 777 MB, compile 469 s |
| XGrammar 0.2.3 | 613 MB | 3.6 GB | killed at 50k |
| llguidance, inline literals, raised limits | symbol cap (from 9.9k) | — | — |
| llguidance, shared rules (`build_lark`), raised limits | 52 MB, 0.04 ms, last step 40 ms | symbol cap; 23.2k: 229 MB, last step 286 ms | — |
| llguidance, left-linear, shared rules, default limits | 49 MB, 0.20 ms | symbol cap; 23.2k: 204 MB, 0.44 ms | — |
| llguidance, single regex, raised lexer limits | 73 MB, 0.06 ms | 205 MB | 882 MB, 0.08 ms (max step 147 ms), compile 2.6 s |
| kbnf 0.4.2, defaults | 3.1 GB, 0.9 ms | 16-bit nonterminal cap (from 23.4k) | — |
| llama.cpp (llama-cpp-python 0.3.38), full mask each step | 27 MB, 16 ms | 35 MB | 90 MB, 15 ms |
| llama.cpp, sampled token checked first | 9 MB, 0.005 ms | 22 MB | 88 MB, 0.005 ms |

- Every engine that compiled the grammar accepted every gold token and the end, except llguidance with default
  parser limits: its item limit rejects the end of the valid output from ~2.0k characters. All other failures are
  limits too: memory, symbol caps and stack.
- Four setups enforce the per-document grammar to 100k characters with linear memory: XGrammar 0.2.5.post1, patched
  XGrammar 0.2.9, llama.cpp, and llguidance with a single regex.
- llguidance can also express Token-Aware itself, with token-id terminals (`engines/llguidance/token_grammar.py`).
  Its masks equal the processor's allowed sets at every step checked: on CoNLL text, 504 gold-path and 16,584
  random-walk steps at 1k, and 1,329 and 8,191 at 2.7k. The same holds on inputs where a tag's first token is also a
  copy token (`" <"`, `"</"`), which the processor reads as the copy (a test checks this). It runs with default
  limits to 10k (128 MB), compiles at 20.8k and fails at 25k (symbol cap).

## Paper-scale comparison (Qwen3-8B, CoNLL-2003, batch size 64)

This run is in progress; results will be added here. It compares Token-Aware with a grammar engine and
Whole-Sequence, reasoning off, through step 5 above. Appendix E found the largest Token-Aware vs Whole-Sequence
gap in this setting. With `--max-examples 1152` it takes 18 generations per seed and arm, on inputs of at most
5.7k characters.

## Is it the settings? Why does the processor not fail?

**Settings that matter:**
- **The XGrammar version.** 0.2.5.post1 is linear (463 MB at 100k with defaults). 0.2.6–0.2.9 grow ~16.6·n² bytes
  while decoding because of the regression above (1.7 GB at 10k, 9.7 GB at 25k). 0.2.3 grows superlinearly at
  compile time (613 MB at 10k, 3.6 GB at 25k).
- **The grammar encoding.**
  - XGrammar: two instead of three rules per character cuts memory by about a third on 0.2.3 (about 10% on
    0.2.9). Tags only at word boundaries cut it about 15–40× on 0.2.3 and get it to 100k characters (3.9 GB). But
    that grammar can no longer place a span boundary inside a word. That costs nothing on CoNLL/UNER (0% of gold
    boundaries), but 22% of ESA-MT gold spans start or end inside a word.
  - llguidance: the way literals are declared sets the symbol cap:
    - inline literals: ~9.7k characters;
    - shared one-character rules (current `build_lark`): ~23k;
    - shared rules with 2 rules per character: 32.5k;
    - a single regex for the whole language: no cap (100k with raised lexer limits).

    A left-linear grammar passes with default parser limits but costs O(n) per step.
- **llguidance's parser limits and stack.** With default parser limits, the right-recursive grammar rejects the valid
  output from about 2,000 characters; `llguidance_limits()` fixes that. Only grammar compilation recurses deeply,
  and `llguidance_matcher` runs it on a 1 GB-stack thread, so no `ulimit` is needed.

**Settings that do not matter for XGrammar's memory:** on 0.2.9 at 5.3k characters, all of these give 471–513 MB:
- `max_rollback_tokens` (ignored by the C++ code);
- the thread count;
- the compiler cache (each grammar is used once);
- dynamic compilation;
- `terminate_without_stop_token`;
- the recursion depth;
- the Lark front end.

The stack size does not matter for XGrammar either.

**Why the engines degrade:**
- Both are built for small, fixed grammars (JSON schemas, tool calls) that are compiled once and reused.
- A per-input grammar turns the input length into grammar size: about 3 rules per character here.
- XGrammar 0.2.6–0.2.9: the decoding-time memory is quadratic because of the regression above. 0.2.3 precomputes
  token masks per grammar state at compile time; its memory and compile time grow faster than linearly. Memory
  grows about ×3.3–3.8 per doubling of the input (exponent 1.7–1.9, from 2.7k to 25k), compile time with an
  exponent of 1.0–1.9 (1.5 overall). 0.2.5.post1 shows neither problem.
- llguidance has three limits, each with a workaround:
  - 16-bit symbol ids cap the grammar size. Shared character rules raise the cap; a single regex removes it.
  - Its Earley parser has no Leo optimization, so the right-recursive chain costs one O(n) completion at the end and
    exceeds the default item limit. Raised limits or a left-linear grammar avoid the failure.
  - Its Lark compiler recurses once per rule. A large-stack compile thread avoids the crash.

For XGrammar 0.2.6–0.2.9 this is a bug, which a small patch removes. For llguidance these are design limits.
llama.cpp's grammar sampler runs the same grammar to 100k characters in 90 MB. It is rewritten with GBNF escaping;
on the CoNLL inputs the text is identical to `build_ebnf`'s (engines/README.md, "Escaping").

**Why the processor does not degrade:**
- It treats the input as data, not as grammar. Its state is a cursor (input token, byte offset), the FSM state and
  the progress inside a tag.
- Each step does one trie prefix search over the rest of the current input token, so its cost is bounded by the
  longest token, plus O(|labels|) checks.
- Nothing is precomputed per input position. Memory is O(n) small Python objects: about 20 MB peak at 100k
  characters, with 0.06 s setup.
- It is not faster per step than every engine: XGrammar 0.2.5.post1 computes a full mask in about 2 µs. Token-Aware
  needs 4 µs for its allowed set, plus about 20 µs to turn it into a full-vocabulary mask.
- A "copy from input" primitive inside an engine would do the same. That is what the processor is.

**Realistic scope:**
- **The paper's benchmark inputs are short.** Batch size 1: at most 2.4k characters (LegalQAEval); CoNLL batch 64:
  at most 5.7k. At these sizes a correctly set-up engine costs tens of MB and under a second of compile time per
  input.
- **UNER batch 64 is the exception:** median 7.5k, at most 10.5k characters over the paper's 183 generations per
  arm.
  - Tuned llguidance with inline literals could not build the grammar for 2–12% of them (the cap lies between 9.0k
    and 10.0k). With shared character rules (cap ~23k) they fit.
  - Untuned llguidance fails on all of them.
  - XGrammar handles them: 0.3–0.6 GB on 0.2.3, about 1–1.7 GB on 0.2.9. 0.2.5.post1 needs 79 MB at 10k
    characters of CoNLL text (not run on UNER).
- **So the scaling advantage is real but matters mainly for long documents** (whole contracts, essays, transcripts),
  not for the paper's reported numbers. The robust engineering difference is that the engines needed a version
  choice or a patch (XGrammar), a non-obvious encoding, raised limits and a big-stack compile thread (llguidance),
  and their own escaping (llama.cpp's GBNF: JSON's `\b` and `\f` break it). Token-Aware needs none of this.
- **On accuracy,** the grammar arms scored equal or slightly higher locally, with no significant difference
  (section 2); see the paper-scale comparison above.

## Tests

`tests/test_grammar_tagging.py` (`pytest tests/`; `--runslow` adds the long-input tests). A test whose engine
(xgrammar or llguidance) is not installed is skipped with the reason "... is not installed"; the other tests still
run. Check the skip reasons with `pytest -rs`: a green run that skipped the engine tests has not tested the grammars.
- **Gold paths:** both grammars accept the Token-Aware path and its end on edge cases. They reject what Token-Aware
  rejects.
- **The space difference:** Token-Aware admits a tag before a lone `" "` input token and before the second space of
  a `"  "` token, and the grammars reject both. Along CoNLL-2003 gold walks the lone-space steps are the only place
  where Token-Aware's mask leaves the grammars' masks (XGrammar, and llguidance with forced tokens off).
- **Edge inputs:** an empty input and DEL (U+007F) in the text or in a label build and work on both engines and
  through `GrammarTaggingFactory`.
- **Token-id grammar:** `engines/llguidance/token_grammar.py` gives Token-Aware's allowed sets at every step of
  random walks, including inputs where a tag's first token is also a copy token (`" <"`, `"</"`).
- **Tokenization:** the grammars admit the natural tokenization, which Token-Aware does not always admit (`.</`).
- **Encodings:** shared character rules and inline literals give identical llguidance masks at every step of
  CoNLL-2003 gold walks, on both the Token-Aware path and the canonical tokenization. The slow tests use 5k and
  9k characters. (slow) A 15k-character input fails with inline literals and compiles and walks with shared rules.
- **Stack:** a 5k-character grammar compiles through `llguidance_matcher` and walks in a process limited to an 8 MB
  stack. (slow) As a control, `llguidance.LLMatcher` on the main thread of such a process segfaults.
- **XGrammar warning:** the affected versions (0.2.6 and later), and one warning per process.
- **HF processors:** the processors work as HF logits processors, the path used by `evaluationNER_cons_gen.py`.
- **(slow) Long input:** Token-Aware on 100k characters.

The CoNLL-2003 tests load the dataset at run time and skip without it; no dataset text is stored in the repository.
