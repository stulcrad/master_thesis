# Paper-scale grammar-engine comparison and word-cut diagnosis (2026-11-29)

All numbers below were computed by the main session from the cluster outputs. Raw text-free per-generation metrics:
`per_generation_metrics.jsonl`; paired statistics: `final_stats.json`; paper-wide diagnostics:
`midword_paper.txt`, `snap_pooled.txt` (pooled over shards/treebanks; for Qwen3-8B bs64 the
pooled file set includes an unsharded run and three shard runs, so use the paper's reported numbers for accuracy and the
pooled numbers only as diagnostics). Analysis scripts: `analyze_bs64.py`, `breakdown.py`, `boundary.py`,
`midword.py`, `midword_paper.py`, `snap_pooled.py`, `check_wrong_text.py`.

## 1. Experiment

- Qwen3-8B, CoNLL-2003, batch size 64 (64 sentences per input, as in the paper), reasoning off, the paper's sampling
  preset, seeds 42/43/44, 1,152 sampled sentences per seed = 18 inputs per seed = 54 generations per arm; max 18,000 new
  tokens. Same script as the paper (`scripts/NER/evaluationNER_cons_gen.py`, branch grammar-baseline, commit dde09e0),
  one A100-40GB per job. Engines: XGrammar 0.2.8 (cluster version), llguidance 1.9.1. Arms: Token-Aware (the paper's
  processor), Whole-Sequence (Appendix E variant), per-input XGrammar grammar, per-input llguidance grammar (character-level
  grammars with the processor's string language; see src/utils/grammar_tagging.py).
- Sanity: the Token-Aware rerun reproduces the paper's number exactly (hard 61.19 +- 5.69, soft 79.47).

| Arm | Hard F1 (mean +- std over seeds) | per seed | Soft F1 | Wrong text | Output tokens / generation |
|---|---|---|---|---|---|
| Token-Aware | 61.19 +- 5.69 | 64.22 / 64.72 / 54.62 | 79.47 +- 7.07 | 0/54 | 2,516 |
| Whole-Sequence | 61.36 +- 1.57 | 61.92 / 62.57 / 59.59 | 77.61 +- 3.04 | 0/54 | 2,637 |
| XGrammar grammar | 65.44 +- 3.90 | 66.55 / 68.67 / 61.11 | 82.62 +- 5.33 | 0/54 | 2,436 |
| llguidance grammar | 65.52 +- 4.00 | 66.55 / 68.90 / 61.11 | 82.70 +- 5.37 | 0/54 | 2,436 |

Paired comparison over the 54 generations (pooled hard F1 difference; bootstrap resampling generations within seed,
10,000 resamples; sign test over per-generation F1):

| vs Token-Aware | Hard F1 diff [95% CI], p | wins/losses | Soft F1 diff [95% CI], p |
|---|---|---|---|
| XGrammar | +4.47 [+0.73, +9.81], p = 0.007 | 40/13 (sign p < 0.001) | +3.40 [-0.12, +8.31], p = 0.063 |
| llguidance | +4.56 [+0.89, +9.93], p = 0.004 | 40/13 (sign p < 0.001) | +3.49 [+0.01, +8.25], p = 0.049 |
| Whole-Sequence | +0.30 [-3.72, +5.51], p = 0.996 | 22/31 | -1.72 [-5.82, +3.26], p = 0.421 |

- Wrong text independently verified: for all 216 generations the raw output with all `<SPAN><LABEL>..</LABEL>` and
  `</SPAN>` removed equals the input byte for byte (no strip); no malformed or nested markup, no invalid label, no empty
  span, no generation hit the token budget. The engines give the same guarantee.
- Exact-span (strict boundaries + label) F1: Token-Aware 50.7 (P 53.7, R 48.0), Whole-Sequence 44.5, XGrammar 61.3
  (P 66.1, R 57.1), llguidance 61.3. Predicted spans with exactly the gold boundaries: 3,500 / 3,212 / 4,084 / 4,087 of
  5,682 gold spans.
- Predicted spans strictly inside a gold span (too short): Token-Aware 1,109 (22% of its predicted spans), Whole-Sequence
  1,623 (29%), XGrammar 111 (2%), llguidance 108 (2%).
- Predicted spans with a boundary inside a word (CoNLL gold: none): Token-Aware 826 of 5,078 (16.3%), Whole-Sequence
  1,358 of 5,648 (24.0%), XGrammar 7 of 4,905 (0.1%), llguidance 7 (0.1%). Examples (Token-Aware):
  `<SPAN><LABEL>PER</LABEL>Harri</SPAN>s`, `<SPAN><LABEL>LOC</LABEL>Man</SPAN>sfield`, `<SPAN><LABEL>LOC</LABEL>Ir</SPAN>eland`.
- Appendix E's gap (Token-Aware ahead of Whole-Sequence by ~7 hard F1 for Qwen3 8B at batch 64, earlier experiments)
  does NOT reproduce on the current code: Whole-Sequence 61.36 vs Token-Aware 61.19 (n.s.).

## 2. Mechanism (tokenizer evidence)

The natural tokenization of tagged text merges the end of the label tag with the first letter of the span text in the
Qwen tokenizers: ` <SPAN><LABEL>PER</LABEL>Harris</SPAN>` -> `... '</', 'LABEL', '>H', 'arris', '</', 'SPAN', '>'`
(also `>I`+`reland`, `>D`+`ong`, `>M`+`ans`+`field`); identical for Qwen3-8B and Qwen3.8-27B. Gemma-4 keeps `>`
separate (`'>', 'Harris'`). gpt-oss merges some (`>I`, `>M`) but not others (`'>', 'H', 'arris'`). Token-Aware writes each
tag as a fixed pre-tokenized block ending in a lone `>` and then copies along the input's tokens, so the model must
continue from a token sequence it does not produce naturally; the grammar engines admit the merged tokens. The
word-cut rate follows the tokenizer (section 3). This is a strong correlational explanation, not a proven cause.

## 3. Word cuts across the paper's constrained runs (Token-Aware, existing prediction files)

Share of predicted spans with a boundary inside a word (gold: 0 on CoNLL and UniversalNER): 11.2% of 498,186 predicted
spans overall. By model (range over regimes): gemma-4-31B-it 0.3-0.6%; gemma-4-E2B-it 0.5-3.6%; gpt-oss-120b 1.9-11.4%;
gpt-oss-20b 1.7-23.1%; Qwen3-8B 6.6% (CoNLL bs1), 16.5% (CoNLL bs64), 7.6% (UNER bs1), 17.5% (UNER bs64);
Qwen3.8-27B 9.1-12.6% at batch size 1, 51.0-57.5% at batch size 64.

Diagnostic re-score (pooled over shards/treebanks, Semin hard F1, mean over seeds): moving every predicted boundary that
falls inside a word outward to the word edge changes hard F1 by
- Qwen3.8-27B batch 64: CoNLL +9.6 (reasoning off) and +11.5 (reasoning on); UNER +9.4 (off) and +9.9 (on);
- Qwen3.8-27B batch 1: +1.0 to +1.2; Qwen3-8B: +0.5 to +1.8; gpt-oss: 0.0 to +0.5; gemma: 0.0.
So the cuts cost a lot only for Qwen3.8-27B at batch size 64; they do NOT explain the Qwen3.8-27B UniversalNER loss at
batch size 1 that reviewers cite (only ~1 point). Snapping is a diagnostic upper-bound-style estimate, not a result.

## 4. Extension: other models (XGrammar arm, paired with the paper's own Token-Aware predictions)

Same setup (CoNLL-2003, batch size 64, reasoning off, the paper's sampling preset, seeds 42/43/44); the new XGrammar runs
reuse the paper's sharding, and each generation is paired with the paper's Token-Aware generation for the same seed and
the same sentence IDs (`analyze_ext.py`). Two A100-40GB per job.

Qwen3.8-27B, first of the paper's two shards (27 paired generations = 9 inputs x 3 seeds; second shard running):

| Arm | Hard F1 (mean +- std over seeds) | per seed | Soft F1 | Wrong text | Spans cutting a word |
|---|---|---|---|---|---|
| Token-Aware (paper's predictions; matches the paper's CSV for this shard, 71.05 +- 4.74) | 71.05 +- 4.74 | 76.31 / 67.12 / 69.73 | 79.34 | 0/27 | 52.2% of 3,698 |
| XGrammar grammar | 84.84 +- 1.48 | 86.00 / 83.17 / 85.34 | 94.60 | 0/27 | 0.1% of 2,931 |

Paired: hard +13.76 [+10.42, +17.32], p < 0.001, grammar better on 27 of 27 generations; soft +15.22 [+11.75, +18.91].
For reference, the paper's context-based prompting on the same shard: hard 86.50 +- 0.40 (unsharded run 86.72), so the
gap between constrained tagging and context-based prompting in this cell shrinks from ~15 to ~2 points with a grammar
engine. This is one cell; do not generalize to other datasets.

FINAL (both shards, 54 paired generations): Token-Aware 69.22 +- 5.48 (seeds 75.23 / 67.95 / 64.50), XGrammar 84.92 +- 1.13
(85.76 / 83.63 / 85.36); paired hard +15.82 [+11.92, +20.81], p < 0.001, grammar better in 53 of 54; soft +16.76
[+13.36, +20.68]; word cuts 51.0% vs 0.1%; wrong text 0/54 in both. Context-based prompting for this cell: 86.72 +- 0.36.

gemma-4-31B-it control (seeds 42 and 43; seed 44 cancelled to save GPU time), 36 paired generations: Token-Aware 87.07
+- 0.39, XGrammar 87.07 +- 0.60; paired hard 0.00 [-0.41, +0.41], p = 0.99, 18 wins / 15 losses; soft +0.18 [-0.11, +0.47];
word cuts 0.4% vs 0.0%; wrong text 0/36. No gain where Token-Aware does not cut words, as the tokenizer explanation predicts.

## Files added from the cluster runs

- `runs/full/<arm>_s<seed>/` and `runs/ext/<model>_<shard>_s<seed>/`: the CSV/TXT summaries each job wrote.
- `per_generation_metrics_ext.jsonl`: text-free per-generation counts of the Qwen3.8-27B and gemma-4-31B XGrammar runs.
- `full_stats.txt`, `ext_stats.txt`, `wrong_text_full.txt`, `wrong_text_ext.txt`, `snap_rescore.txt`: outputs of the
  analysis scripts. The prediction JSONLs (raw outputs with dataset text) are not in git; they are kept locally.
