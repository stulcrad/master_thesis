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

It mirrors the processor's **string** language:
- the output without markup is exactly the input;
- spans are `<SPAN><LABEL>l</LABEL>…</SPAN>` with `l` from the label set, not nested, and not empty;
- a tag may open at any character except before a space or a literal `<`;
- a span may close at any character boundary.

The tests check that both grammars accept every Token-Aware output and reject invalid ones. What differs is the
**tokenization**:
- **Grammar engines** admit every token whose bytes keep the output in the language.
- **The processor** copies along the input's own tokens and writes tags in one fixed tokenization.

## Files

| File | What it does |
|---|---|
| `src/utils/grammar_tagging.py` | grammar builders; HF logits processor for llguidance; `GrammarTaggingFactory` (one compiled grammar per input) |
| `scripts/NER/evaluationNER_cons_gen.py` | new flags `--processor-classes {token_aware, whole_sequence, xgrammar_tagging, llguidance_tagging}`, `--eval-modes`, `--results-root` (paper-scale runs) |
| `scripts/grammar_baseline/static_compare.py` | model-free: admissible token sets of all four constraints at every step of the gold tagging |
| `scripts/grammar_baseline/decode_compare.py` | decoding on one GPU: Token-Aware, Whole-Sequence, both grammars, unconstrained; same seeds |
| `scripts/grammar_baseline/scaling_test.py` | long inputs (1k–100k characters): time, memory, crashes, for several engine settings |
| `scripts/grammar_baseline/results/` | the results below (text-free JSONL) |
| `tests/test_grammar_tagging.py` | 60 fast tests plus 2 slow ones (see "Tests") |

## Setup

```bash
pip install -r requirements.txt            # now includes xgrammar, llguidance, pytest
pip install -e . --no-deps                 # makes `utils` importable
python scripts/data/prepare_semin_data.py  # Semin et al.'s metrics.py, needed by decode_compare and the eval script
```

## How to run

```bash
# 1. Tests (tokenizer only, about 30 s; --runslow adds the 100k-character and llguidance-cap tests)
pytest tests/ [--runslow]

# 2. Model-free comparison (CPU)
ulimit -s unlimited   # llguidance overflows the default 8 MB stack on the batch-64 inputs
python scripts/grammar_baseline/static_compare.py --model Qwen/Qwen3-8B --n-bs1 200 --n-bs64 6 --out static.json

# 3. Scaling (CPU). Each engine run is a subprocess, so crashes and OOM kills are recorded, not fatal.
python scripts/grammar_baseline/scaling_test.py --model Qwen/Qwen3-8B --sizes 1000 5000 10000 25000 50000 100000 \
    --out scaling.jsonl
python scripts/grammar_baseline/scaling_test.py --summary scripts/grammar_baseline/results/scaling_Qwen3-8B.jsonl

# 4. Decoding (one GPU; Qwen3-0.6B fits in 4 GB)
python scripts/grammar_baseline/decode_compare.py --model Qwen/Qwen3-0.6B --dataset conll2003 --n 60 --out conll.jsonl
python scripts/grammar_baseline/decode_compare.py --model Qwen/Qwen3-0.6B --dataset uner:zh_gsd --n 60 --out zh.jsonl
python scripts/grammar_baseline/decode_compare.py --summary scripts/grammar_baseline/results/decode_*.jsonl

# 5. Paper-scale comparison with the paper's models: the grammar arms next to token_aware, reasoning off.
#    --results-root is REQUIRED for extra runs: CSV names do not contain the processor class and the prediction JSONLs
#    are truncated on open, so writing into the publication root would overwrite the paper's results.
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

For batch size 64, add `ulimit -s unlimited` to the batch file. Expect llguidance to fail on some UNER batch-64
inputs (see "Scaling").

## Results so far (local machine: 8 CPU cores, GTX 1650 4 GB, 12 GB RAM)

### 1. Static comparison (Qwen3-8B tokenizer; 200 CoNLL sentences plus 6 inputs of 64 sentences)

- **Same language:** both grammars accept the Token-Aware path and its end on all inputs. Same result with the
  Qwen3.8-27B, gpt-oss-20b and gemma-4-E2B tokenizers.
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
- **Caveat:** a 0.6B model and 60 inputs per dataset. Indicative only; run step 5 for real numbers.

### 3. Scaling (Qwen3-8B tokenizer; `results/scaling_*.jsonl`)

Real CoNLL text with gold tags. The whole tagged output is walked, computing the full mask before every token.
- **Memory:** measured from `/proc/self/status` relative to the resident set before the grammar is built. "peak" is
  over compile and decoding.
- **XGrammar's self-report:** its `memory_size_bytes` (column `xgr_rep` in the summary) overstates real memory by
  ~100×; ignore it.
- **Versions:** XGrammar 0.2.3, llguidance 1.9.1, on 8 cores.

| Input chars | Token-Aware | XGrammar per-char | XGrammar 2 rules/char | XGrammar word-level | llguidance per-char, defaults | llguidance per-char, raised limits, unlimited stack | llguidance 2 rules/char | llguidance word-level |
|---|---|---|---|---|---|---|---|---|
| 1k | ok, <2 MB | ok, 4 MB | ok, 3 MB | ok, 2 MB | ok | ok, 5 MB | ok | ok |
| 2.5k | ok | ok, 11 MB | ok, 10 MB | ok, 3 MB | **segfault** (8 MB stack); with unlimited stack **rejects the final token of the valid output** | ok, 11 MB | ok | ok |
| 5k | ok | ok, 123 MB, 0.3 s | ok, 66 MB | ok, 6 MB | same | ok, 30 MB | ok, 19 MB | ok, 9 MB |
| 10k | ok | ok, 552 MB, 0.7–1.2 s | ok, 348 MB | ok, 14 MB | same | **cannot build grammar** | ok, 73 MB | ok, 14 MB |
| 25k | ok, 0.8 MB | ok, **3.5 GB**, 3.7–7.4 s | ok, 2.3 GB | ok, 238 MB | same | cannot build | cannot build | ok, 48 MB |
| 50k | ok, 1.8 MB | **out of memory** | ok, **9.2 GB**, 11 s | ok, 1.0 GB | same | cannot build | cannot build | cannot build |
| 100k | ok, **<10 MB, 0.07 s init** | out of memory | out of memory | ok, **3.9 GB**, 5.3 s | same | cannot build | cannot build | cannot build |

- **Per-step mask time:**
  - Token-Aware: about 3 µs at every size.
  - XGrammar: about 2 µs. Its masks are precomputed at compile time, which is where its memory goes.
  - llguidance: about 30 µs, with single-step spikes that grow with the input (up to 25 ms).
- **"Cannot build grammar":** `panic: assertion failed: grammar.symbols.len() < u16::MAX`. llguidance numbers grammar
  symbols with 16 bits; no setting changes it.
- **llguidance's default-limit error:** "Current row has 2734 items; max is 2000; consider making your grammar
  left-recursive". A left-recursive encoding would reduce the per-step items, but not the symbol count. Not tried.

**XGrammar 0.2.9** (latest; the paper's cluster runs used 0.2.8; `results/scaling_Qwen3-8B_xgrammar-0.2.9.jsonl`).

The newer version computes masks lazily while decoding instead of at compile time. Memory held after compiling is
small, but the **peak during decoding is larger**, and compilation is slower. Peak memory and compile time:

| Input chars | per-char, 0.2.3 | per-char, 0.2.9 | 2 rules/char, 0.2.9 | word-level, 0.2.3 | word-level, 0.2.9 |
|---|---|---|---|---|---|
| 5k | 123 MB, 0.3 s | 435 MB, 1.0 s | 378 MB | 6 MB | 9 MB |
| 10k | 552 MB, 0.7–1.2 s | **1.7 GB**, 7.7 s | 1.5 GB | 14 MB | 182 MB |
| 25k | 3.5 GB, 3.7–7.4 s | **10.1 GB, 67 s** | 9.1 GB, 46 s | 238 MB | 1.3 GB |
| 50k | out of memory | not run | not run | 1.0 GB | **5.5 GB**, 20 s |
| 100k | out of memory | not run | not run | 3.9 GB | **out of memory** |

Mean mask time per step also grows with the input under 0.2.9 (0.05 ms at 25k characters, spikes up to 5.6 ms). The
version changes when the cost is paid, not whether it is paid. On the 12 GB machine, 0.2.3 goes further.

## Is it the settings? Why does the processor not fail?

**Settings that matter:**
- **The grammar encoding, by far.**
  - Two instead of three rules per character cuts XGrammar's memory by about a third.
  - Tags only at word boundaries cut it about 15–40× and get XGrammar to 100k characters (3.9 GB). But that grammar
    can no longer place a span boundary inside a word. That costs nothing on CoNLL/UNER (0% of gold boundaries),
    but 22% of ESA-MT gold spans start or end inside a word.
- **llguidance's stack and parser limits.** The defaults break at 2.5k characters; raising them works up to about 9k.
- **The XGrammar version.** 0.2.9 shifts the cost from compilation to decoding and is worse on long inputs than 0.2.3 (see above).

**Settings that do not matter:** XGrammar's thread count, its compiler cache (each grammar is used once), and the
stack size for XGrammar.

**Why the engines degrade:**
- Both are built for small, fixed grammars (JSON schemas, tool calls) that are compiled once and reused.
- A per-input grammar turns the input length into grammar size: about 3 rules per character here.
- XGrammar precomputes token masks per grammar state; memory and compile time grow faster than linearly
  (about ×4–5 per doubling of the input).
- llguidance parses with an Earley parser whose symbol ids are 16-bit, and its grammar analysis recurses deeply on
  right-linear rules.

This is a mismatch of use case, not a bug in either engine.

**Why the processor does not degrade:**
- It treats the input as data, not as grammar. Its state is a cursor (input token, byte offset), the FSM state and
  the progress inside a tag.
- Each step does one trie prefix search over the rest of the current input token, so its cost is bounded by the
  longest token, plus O(|labels|) checks.
- Nothing is precomputed per input position. Memory is O(n) small Python objects: under 10 MB at 100k characters.
- A "copy from input" primitive inside an engine would do the same. That is what the processor is.

**Realistic scope:**
- **The paper's benchmark inputs are short.** Batch size 1: at most 2.4k characters (LegalQAEval); CoNLL batch 64:
  at most 5.7k.
- **UNER batch 64 is the exception:** median 7.5k, at most 10.5k characters over the paper's 183 generations per
  arm. Tuned llguidance cannot build the per-char grammar for 2–12% of them (the cap lies between 9.0k and 10.0k).
  Untuned llguidance fails on all of them. XGrammar handles them: 0.3–0.6 GB on 0.2.3, about 1–1.7 GB on 0.2.9.
- **So the scaling advantage is real but matters mainly for long documents** (whole contracts, essays, transcripts),
  not for the paper's reported numbers.
- **On accuracy,** the grammar is at least as good locally (section 2); confirm with step 5.
