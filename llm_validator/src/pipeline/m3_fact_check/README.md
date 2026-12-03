# M3 Fact Check — KG Comparison Verifier

This module fact-checks claims against knowledge-graph triples using an LLM, and
compares the LLM's verdict **with** KG context against its verdict **without**
KG context, against a reference answer/human evaluation.

## Files

### Core pipeline

- **`kg_comparison_verifier.py`** — `KGComparisonVerifier`, the active experiment
  pipeline. For each claim it:
  1. loads matched triples for that claim (file naming depends on `mode`),
  2. scores each triple's polarity/strength toward the claim via one LLM call
     (`score_triples_with_kg`),
  3. fuses the per-triple scores into a single verdict using the selected
     `fusion_method` (`fuse_scored_triples` → `verify_claim_dst`, `verify_claim_bayesian`,
     or — bypassing scoring/fusion entirely — `verify_with_kg_direct` for `llm_direct`),
  4. also asks the LLM to verdict the claim without KG context (`verify_without_kg`)
     and against the reference answer (`get_answer_verdict`),
  5. writes a CSV of per-claim results plus a report and a stats summary, **and**
     a CSV of every triple's pre-fusion score (see "Reusing scored triples" below).

  `verify_with_kg` is just `score_triples_with_kg` + `fuse_scored_triples` composed
  together for convenience — call the two steps separately (or fuse previously
  saved scores directly) to compare fusion methods without re-scoring triples.

  `mode` controls which triples files are read and how outputs are named:
  | mode | triples file pattern |
  |---|---|
  | `docs` (default) | `matched_triples{claim_id}_text_embedd.nt` |
  | `gold` | `matched_triples_gold{claim_id}_text_embedd.nt` |
  | `answer` | `matched_triples_answer{claim_id}_text_embedd.nt` |

  `fusion_method` controls how the with-KG verdict is reached:
  | fusion_method | method | notes |
  |---|---|---|
  | `dst` (default) | `verify_claim_dst` | Yager's combination rule: triples are sorted by strength, near-duplicate triples are Shafer-discounted by cosine similarity (`SIM_THRESHOLD = 0.72`), and conflict mass is absorbed into ignorance instead of being normalized away. |
  | `bayesian` | `verify_claim_bayesian` | Baseline: sequential Bayesian odds updating. Each triple contributes a likelihood ratio `exp(score * strength)`; prior odds (0.5/0.5) are multiplied through, then converted back to a posterior probability. `CONFIRMED` if >0.8, `REJECTED` if <0.2, else `INSUFFICIENT_EVIDENCE`. |
  | `llm_direct` | `verify_with_kg_direct` | LLM-as-judge baseline: the LLM gets the same (filtered) triples + claim and is asked for **one** verdict (CONFIRMED/REJECTED/INSUFFICIENT_EVIDENCE) directly — no per-triple scoring, no DST/Bayesian fusion. |

  `dst` and `bayesian` consume the exact same per-triple `score`/`strength` output
  from `score_triples_with_kg`, so runs comparing the two are directly comparable —
  only the fusion step differs. `llm_direct` is a different shape entirely (one LLM
  call, no per-triple scores at all), so it's incompatible with `use_stored_scores`
  (`run_experiment` refuses that combination) and writes no `scored_triples_{mode}.csv`
  at all, since there's nothing to persist for it.

- **`run_kg_comparison.py`**, **`run_kg_comparison_gold.py`**, **`run_kg_comparison_answer.py`**
  — thin wrappers that hardcode `mode="docs"` / `"gold"` / `"answer"` respectively
  and take `--config`/`--model`/`--use-stored-scores`/`--scores-file`/`--output-dir`.
  They don't expose a `--fusion` flag; set `fusion_method: bayesian` in the YAML
  config instead (see below) to switch them to the Bayesian baseline.

### Analysis / reporting scripts (post-hoc, no LLM calls)

Once you have a set of `kg_comparison_result_*.csv` files (from any mix of
`fusion_method`s and modes), these scripts turn them into paper-ready
comparisons. All of them read *only* the CSVs the pipeline already wrote —
no re-scoring, no re-fusion.

- **`compare_fusion_baselines.py`** — reads every `kg_comparison_result_*.csv`
  under a `--parent-dir` (or explicit `--results-dir`s), recomputes accuracy
  and `kg_helps` rate directly from the rows (ignoring whatever the accompanying
  `stats.txt` says, which may predate a fix), and writes:
  1. `baseline_comparison_<timestamp>.csv` — one row per (dir, mode, fusion_method).
  2. `baseline_comparison_<timestamp>.txt` — human-readable summary.
  3. `baseline_comparison_accuracy_<timestamp>.png` — grouped bar chart of
     with-KG vs without-KG accuracy per method.
  4. `baseline_comparison_kg_helps_<timestamp>.png` — bar chart of KG-helps rate.

  Also reports the **verdict distribution** per method (`CONFIRMED`/`REJECTED`/
  `NEI` percentages), so the categorical "threshold-free NEI" property of DST
  is visible in the comparison table alongside accuracy.

- **`bootstrap_ci.py`** — paired bootstrap 95% CI on accuracy differences over
  two result CSVs (or many pairs via `--pairs`). Follows AVeriTeC Table 4
  conventions by also emitting per-class precision/recall/F1 (`CONFIRMED`,
  `REJECTED`, `NEI`) plus macro-F1 for each method. When passed a
  `--scores-file`, it can additionally apply AVeriTeC-Table-3-style
  retrieval-quality conditioning (see below).

  Per-claim retrieval quality is defined as

      q(claim) = max over retrieved triples of ( |E_t| / 2 ) * W_t

  the maximum single-triple mass any GBF variant would put on `{C}` or `{R}`
  before combination. `q(claim) = 0` corresponds exactly to the informal
  criterion *"every retrieved triple is either neutral (E = 0) or zero-weight
  (W = 0)"* — retrieval found nothing decidable — analogous to
  AVeriTeC's Hungarian METEOR < λ.

- **`sweep_retrieval_quality.py`** — runs `bootstrap_ci` at multiple λ
  thresholds in one pass and writes an AVeriTeC-Table-3-style summary: one
  section per (pair, reference) with one row per λ, showing n-kept /
  n-dropped, accuracies, CI, macro-F1. Same signal as running `bootstrap_ci.py`
  N times, but aggregated into a single file.

- **`bayesian_threshold_sensitivity.py`** — repeatable sweep over the
  Bayesian fusion baseline's `(reject, confirm)` decision thresholds
  (default `{(0.10, 0.90), (0.20, 0.80), (0.30, 0.70), (0.40, 0.60)}`),
  using cached scored triples. Reports how accuracy and NEI-verdict rate
  change as thresholds move — direct evidence of the tuning burden that
  GBF's threshold-free `argmax` verdict removes.

- **`make_no_kg_baseline_csv.py`** — one-shot converter that turns any
  `kg_comparison_result_*.csv` into a synthetic *vanilla-LLM, no-KG*
  baseline CSV. Because every pipeline result CSV already carries a
  `without_kg_verdict` column (the LLM's judgment on the claim alone,
  independent of fusion method), any run's output can act as the source.
  The converter maps the `without_kg_*` columns into the `with_kg_*`
  positions, so the resulting file behaves like a real "method run"
  for every downstream tool. Add its output as a row to `pairs.txt`
  to include vanilla-LLM as a first-class ablation comparator without
  changing any of the analysis machinery.

  ```bash
  # 1. Convert an existing GBF result CSV into the no-KG baseline
  python3 m3_fact_check/make_no_kg_baseline_csv.py \
      --source results/scores_averitec_v2/gpt_dst_fresh/kg_comparison_result_docs_dst_20260710_222614.csv \
      --output-dir results/scores_averitec_baseline/vanilla_llm_no_kg

  # → writes results/scores_averitec_baseline/vanilla_llm_no_kg/kg_comparison_result_docs_no_kg_20260710_222614.csv

  # 2. Add it as a first-class comparator by appending to pairs.txt
  #    (tab-separated: label_a<TAB>file_a<TAB>label_b<TAB>file_b)
  printf "GBF\t%s\tVanilla-LLM (no KG)\t%s\n" \
      "results/scores_averitec_v2/gpt_dst_fresh/kg_comparison_result_docs_dst_20260710_222614.csv" \
      "results/scores_averitec_baseline/vanilla_llm_no_kg/kg_comparison_result_docs_no_kg_20260710_222614.csv" \
      >> results/scores_averitec_baseline/bootstrap_ci/pairs.txt
  ```

  Because the pipeline's `without_kg_verdict` is identical across fusion
  methods (fusion doesn't affect the no-KG path), you only ever need to
  convert one source CSV — any fresh scoring run produces an equivalent
  vanilla-LLM baseline. Column swaps are documented in the script's own
  `SWAP_MAP` (with-KG explanation columns are blanked, since there is
  no with-KG reasoning trace for the no-KG method).

- **`extract_answer_verdicts.py`** — extract canonical reference verdicts
  once and cache to a JSON file. `answer_verdict` is not stored in the
  dataset — it's computed per pipeline run by asking the LLM to parse
  the free-text `expected_answer_<id>.txt` into
  `{CONFIRMED, REJECTED, INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE}`.
  Two runs can disagree on that label for the same claim (see
  `AUDIT_NOTES.md` for the drift analysis), which desyncs accuracy
  across runs of the same fusion method. This script does the LLM
  parse **once per claim**, writes each verdict alongside a snapshot of
  the answer text and the model name, and skips claim ids already
  cached on subsequent invocations (idempotent).

  ```bash
  python3 m3_fact_check/extract_answer_verdicts.py \
      --config m3_fact_check/kg_comparison_config.yaml \
      --output m3_fact_check/answer_verdicts.json
  # → adds one entry per expected_answer_<id>.txt to the JSON.
  # Use --topics to restrict to a subset, --force to re-extract
  # verdicts already in the cache.
  ```

- **`backfill_answer_verdicts.py`** — rewrite an existing
  `kg_comparison_result_*.csv` (or every one under a folder) with
  the canonical `answer_verdict` from the JSON cache. Also recomputes
  the four vs-answer correctness columns
  (`{with,without}_kg_vs_answer_is_correct`,
  `{with,without}_kg_direct_match`) from the swapped verdicts, so
  accuracy stats become consistent across runs of the same fusion
  method **without a full pipeline rerun**. Writes a `.bak` sibling
  before overwriting.

  ```bash
  # Single CSV
  python3 m3_fact_check/backfill_answer_verdicts.py \
      --verdicts m3_fact_check/answer_verdicts.json \
      --result-csv results/scores_averitec_v2/gpt_dst_fresh/kg_comparison_result_docs_dst_20260710_222614.csv

  # Every kg_comparison_result_*.csv one level under a folder tree
  python3 m3_fact_check/backfill_answer_verdicts.py \
      --verdicts m3_fact_check/answer_verdicts.json \
      --results-dir results/scores_averitec_v2
  ```

  Explicitly leaves `{with,without}_kg_llm_accuracy` (the
  `compare_with_answer` LLM-judged nuanced accuracy) untouched — that
  column is verified 100% consistent with the direct-match columns in
  practice, and touching it would blur the accountability of the
  `direct_match` vs `llm_accuracy` distinction. See the "LLM-judged
  vs. direct verdict match" section above.

- **`plot_accuracy_vs_lambda.py`** — matplotlib plotter that turns a
  `sweep_summary_<timestamp>.csv` (produced by
  `sweep_retrieval_quality.py`) into an accuracy-vs-λ figure per
  reference (`vs_answer`, `vs_human`) and a companion macro-F1-vs-λ
  figure. Each method gets its own line; every point is annotated with
  the surviving `n` at that λ, so a 50%-at-λ=0.35 reading isn't quietly
  computed over 12 claims without the reader noticing.

  ```bash
  python3 m3_fact_check/plot_accuracy_vs_lambda.py \
      --sweep-csv results/scores_averitec_baseline/retrieval_quality_sweep/sweep_summary_20260711_131349.csv \
      --output-dir results/scores_averitec_baseline/retrieval_quality_sweep
  ```

  Output:
  - `accuracy_vs_lambda_vs_answer_<timestamp>.png`
  - `accuracy_vs_lambda_vs_human_<timestamp>.png`
  - `macroF1_vs_lambda_vs_answer_<timestamp>.png`
  - `macroF1_vs_lambda_vs_human_<timestamp>.png`

  These figures directly answer the reviewer question *"is the method's
  accuracy coming from good retrieval or from good reasoning?"* — a
  method whose line rises with λ (as more retrieval-failed claims are
  excluded) is showing that its reasoning benefits from evidence when
  evidence is actually present.

- **`ablation_kg_verifier.py`** — subclass of `KGComparisonVerifier` that
  adds two ablation-only fusion methods (`--fusion dempster`,
  `--fusion dst_no_discount`) without cluttering the base pipeline. Used
  by `run_all_ablations.sh` to populate the ablation table.

- **`run_all_ablations.sh`** — one-command driver that runs the Dempster
  and DST-no-discount ablations plus the Bayesian threshold sensitivity
  sweep **for each of the three retrieval modes** (`docs`, `gold`,
  `answer`), then invokes `compare_fusion_baselines.py` to build the
  joint comparison report. Uses cached per-triple scores throughout,
  so no LLM calls are made for the fusions themselves (only
  `extract_answer_verdicts.py` in step [0/5] hits the LLM, and it
  skips itself if the cache already exists).

  Per-mode inputs are auto-derived: for mode `M` the shell uses
  `kg_comparison_config_M.yaml` (or the default `kg_comparison_config.yaml`
  for `docs`) and reads cached scores from
  `results/scores_averitec_v2/gpt_dst_fresh/scored_triples_M.csv`.
  Any mode whose scored-triples CSV isn't on disk yet is **skipped
  with a clear message** telling you which `kg_comparison_verifier.py`
  invocation to run first to populate that cache. Outputs are tagged
  by mode so the joint comparison in step 5 can group them:

  ```
  results/scores_averitec_baseline/
      answer_verdicts.json                                 (from step 0, mode-independent)
      gpt_dempster_docs/         gpt_dst_no_discount_docs/
      gpt_dempster_gold/         gpt_dst_no_discount_gold/
      gpt_dempster_answer/       gpt_dst_no_discount_answer/
      bayesian_threshold_sensitivity_{docs,gold,answer}/
  ```

  Usage:

  ```bash
  # All modes (default)
  ./run_all_ablations.sh

  # Restrict to a subset (space- or comma-separated)
  MODES="docs gold" ./run_all_ablations.sh
  ./run_all_ablations.sh --modes docs,gold

  # Smoke-test on a claim subset — 20 claims in each mode without editing YAML:
  ./run_all_ablations.sh --topics 0-19
  TOPICS="0-19"          ./run_all_ablations.sh
  TOPICS="0,1,5,10,100"  ./run_all_ablations.sh --modes docs

  # Override the per-mode config file (paths relative to cwd or absolute)
  CONFIG_DOCS=my_docs.yaml CONFIG_GOLD=my_gold.yaml ./run_all_ablations.sh
  ```

  `--topics` propagates through to `extract_answer_verdicts.py` (so the
  reference-verdict extraction also stays scoped to the subset — no wasted
  LLM calls on claims you're not testing) and to every
  `ablation_kg_verifier.py` invocation. The `--topics` flag is also
  available on `kg_comparison_verifier.py` directly for ad-hoc runs
  outside the shell driver.

- **`AUDIT_NOTES.md`** — running log of paper/code mismatches and bugs
  flagged (and retracted) during ablation work. Read first when picking
  up the project.

- **`test_ablation_math.py`** — self-contained unit tests validating that
  BBA construction, Yager+discount, DST-no-discount, and Dempster's rule
  match the paper's worked example (m(C) = 0.6808 on the Trump-2024
  three-triple case). Run with `python3 test_ablation_math.py` — no
  external dependencies.

Example ablation-table workflow, end to end:

```bash
# 1. Score triples once and produce the main DST result (also writes
#    scored_triples_docs.csv into the same output_dir).
python3 m3_fact_check/kg_comparison_verifier.py \
    --config m3_fact_check/kg_comparison_config.yaml \
    --mode docs --fusion dst \
    --output-dir results/scores_averitec_v2/gpt_dst_fresh

# 2. Rerun every ablation baseline using those cached scores (no LLM calls).
./m3_fact_check/run_all_ablations.sh m3_fact_check/kg_comparison_config.yaml

# 3. Build a headline paired-bootstrap CI table with per-class F1.
python3 m3_fact_check/bootstrap_ci.py \
    --pairs results/scores_averitec_baseline/bootstrap_ci/pairs.txt \
    --n-resamples 1000 \
    --output-dir results/scores_averitec_baseline/bootstrap_ci

# 4. AVeriTeC-Table-3-style retrieval-quality sweep at multiple λ.
python3 m3_fact_check/sweep_retrieval_quality.py \
    --pairs results/scores_averitec_baseline/bootstrap_ci/pairs.txt \
    --scores-file results/scores_averitec_v2/gpt_dst_fresh/scored_triples_docs.csv \
    --output-dir results/scores_averitec_baseline/retrieval_quality_sweep \
    --lambdas 0.0,0.10,0.20,0.35 \
    --n-resamples 1000
```

Steps 2–4 make no LLM calls at all — everything reuses the per-triple scores
written in step 1. Adding a new fusion baseline means adding the fusion
function to `ablation_kg_verifier.py`, one shell line to
`run_all_ablations.sh`, and one line to the pairs file — the rest of the
analysis machinery picks it up automatically.

### Standalone baseline classes (not used by the pipeline above)

These predate `KGComparisonVerifier` and are kept for reference/experimentation
with a `ClaimVerifier` class used directly (not through `run_experiment`). Both use
the Bayesian odds-updating fusion (`verify_claim_bayesian`) that
`kg_comparison_verifier.py`'s `fusion_method="bayesian"` was ported from.

- **`claim_verifier_baysian_baseline.py`** — scores triples individually, first
  narrowing to the most relevant ones via an LLM call (`_select_most_relevant_triples`)
  when there are more than 5.
- **`claim_verifier_class_score_all_individual_triples.py`** — same Bayesian
  fusion, but scores *every* triple individually with no relevance pre-filtering
  step (useful as an ablation of the relevance-selection step).

### LLM callers

All LLM calls go through one provider-agnostic client, `src/pipeline/utility/llm_caller.py`
(OpenAI-compatible Chat Completions API: OpenAI, Claude, Azure OpenAI, vLLM, Ollama, ...),
configured in `.env` (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`; see `.env.example`).

- **`simple_llm_caller_gpt.py`**: default caller of `KGComparisonVerifier` (system prompt
  "You are a fact rating assistant.", as in the paper runs).
- **`simple_llm_caller_gemma.py`**, **`simple_llm_caller_lamma.py`**, **`simple_llm_caller_qwen.py`**:
  same client with the `GEMMA`, `LLAMA` and `QWEN` profiles (`LLM_<PROFILE>_*` variables).
- **`simple_llm_caller.py`**: same client with the default settings.

## Configuration file

```yaml
# Folder of claim_<id>.txt files (id parsed from the filename, file content is
# the claim text) — e.g. data/kg_extraction_all_v2. `claims_dir` also works as
# an alias for this key.
source_triples_dir: "path/to/kg_extraction_folder"

# Folder of expected_answer_<id>.txt files (same id/content-from-file scheme as
# claims). Optional — defaults to source_triples_dir, since answers normally live
# alongside claims in the same folder. `answers_file` also works as an alias.
answers_dir: "path/to/kg_extraction_folder"

# Folder of matched-triples .nt files, named per TRIPLES_FILENAME_TEMPLATES
# (matched_triples{id}_text_embedd.nt / matched_triples_gold{id}_text_embedd.nt /
# matched_triples_answer{id}_text_embedd.nt depending on --mode). `triples_dir`
# also works as an alias for this key and takes precedence if both are set.
matched_triples_dir: "path/to/matched_triples/"

output_dir: "path/to/experiment_results"

# Range ("0-5") or list ("0,1,2,3") of claim IDs to process
topics: "0-5"

llm_name: "gpt-4.1"

# Cap on triples per claim (for faster test runs)
max_triples: 30

# Fusion method. Only used when fusion_method isn't passed explicitly to the
# KGComparisonVerifier constructor — i.e. for run_kg_comparison*.py (which have
# no --fusion CLI flag) or any other code that omits the argument. Ignored by
# kg_comparison_verifier.py's own CLI, which always passes --fusion explicitly
# (defaulting to "dst" if you don't set the flag).
fusion_method: "dst"   # or "bayesian" or "llm_direct"

# Where per-triple scores (polarity/score/strength, pre-fusion) are written after
# a normal LLM-scoring run, and read from when use_stored_scores is true. Defaults
# to <output_dir>/scored_triples_<mode>.csv if omitted. Same precedence rule as
# fusion_method: an explicit scores_file/use_stored_scores arg to run_experiment
# (or --scores-file/--use-stored-scores on the CLI) wins over these config keys.
scores_file: "path/to/scored_triples.csv"
use_stored_scores: false
```

`load_claims` and `load_answers` both read a **folder** of `claim_<id>.txt` /
`expected_answer_<id>.txt` files, not JSON — each file's name gives the claim id
and its content is the claim/answer text. All configs in this folder currently
resolve to the same set: `source_triples_dir: "data/kg_extraction_all_v2"` (138
claims, 134 matching answers, ids 0–137) paired with
`matched_triples_dir: "data/averitec_matched_triples_v2"`, which has matching
`matched_triples{id}_text_embedd.nt` / `matched_triples_gold{id}_text_embedd.nt` /
`matched_triples_answer{id}_text_embedd.nt` files for every one of those ids.
Claims without a matching answer file are skipped (see `run_experiment`).

Existing configs in this folder: `kg_comparison_config.yaml` (docs mode),
`kg_comparison_config_gold.yaml` / `kg_comparison_config_gold_fever_187.yaml` (gold mode),
`kg_comparison_config_answer.yaml` / `kg_comparison_config_answer_fever_187.yaml` (answer mode),
`kg_comparison_config_evidence_fever_187.yaml`.

## Two independent ground truths

Every claim gets compared against **two** ground truths, tracked and reported
separately (never blended into one):

- **`answer_verdict`** — the LLM's own judgment of the claim against the reference
  answer text (`get_answer_verdict`), available for every claim.
- **`human_verdict`** — a real human label, read from `<output_dir>/human_eval.csv`
  if present. That file has **no header and no claim_id column** — it's one
  AVeriTeC-style label per line, where row *i* is the label for `claim_id == str(i)`.
  Labels are mapped onto our vocabulary via `HUMAN_EVAL_LABEL_MAP`:
  `Supported → CONFIRMED`, `Refuted → REJECTED`, `Not Enough Evidence` /
  `Conflicting Evidence/Cherrypicking → INSUFFICIENT_EVIDENCE`. `human_verdict` is
  `None` for any claim_id with no row in that file (or when the file is absent).

This produces four correctness flags per claim — `with_kg_vs_answer_is_correct`,
`without_kg_vs_answer_is_correct`, `with_kg_vs_human_is_correct`,
`without_kg_vs_human_is_correct` (the `_vs_human` pair is `None`, not `False`,
when there's no human label for that claim) — and four percentages in the stats
report, so you can see whether `answer_verdict` and `human_verdict` actually agree
rather than silently collapsing them into one number.

## LLM-judged vs. direct verdict match (`compare_with_answer`)

`compare_with_answer` is the **only** place in the pipeline that asks an LLM to
judge whether two verdicts match — everywhere else (`with_kg_vs_answer_is_correct`,
`with_kg_vs_human_is_correct`, etc.) is plain `==` on already-canonical verdict
strings. `compare_with_answer`'s LLM judgment ("consider nuances, not just exact
word matches") only ever feeds `kg_helps`, not the `_is_correct` flags or the
`with_kg_pct`/`without_kg_pct` stats.

Because that one LLM judgment call is non-deterministic, `compare_with_answer` now
also computes a deterministic `direct_match` (`verdict.strip().upper() ==
answer_verdict.strip().upper()`) alongside its LLM-judged `accuracy`, and **both**
are logged and saved everywhere `compare_with_answer` is used:

- `report.txt`: `With/Without KG - LLM Accuracy: 0.00  Direct Match: True/False` per claim.
- `results.csv`: `{with,without}_kg_llm_accuracy` and `{with,without}_kg_direct_match` columns.
- `stats.txt`: both `KG helps (LLM-judged accuracy)` and `KG helps (direct verdict
  match)` percentages, computed independently (`kg_helps` vs. `kg_helps_direct` —
  the same "with-KG beats without-KG" question, once via the LLM's nuanced judgment,
  once via plain string equality). A large gap between the two numbers tells you how
  much `compare_with_answer`'s LLM call is actually changing the answer.

## Skipped claims are excluded from every calculation, not just silently missing

A claim gets fully skipped — recorded in `skipped_claims`, **never** added to
`results`, and excluded from every percentage/count below — for any of:

- **missing claim file** — expected (per `topics`, or per what's on disk) but no
  `claim_<id>.txt` found. These never even reach the main per-claim loop.
- **missing answer file** — no `expected_answer_<id>.txt` for that claim.
- **missing triples file** / **empty triples file** — no matched-triples `.nt` file
  for that claim/mode, or the file parsed to zero triples.
- **missing stored scores** — `--use-stored-scores` set but no row for that
  claim_id in the scores CSV.
- **with-KG error** / **without-KG error** — the LLM call itself raised.

None of these get a partial/`ERROR` row mixed into `results` — every percentage
(`with_kg_pct`, `without_kg_pct`, the human-eval percentages, `kg_helps`) is
computed purely over `results` (claims that were cleanly, fully evaluated), so
skipped claims can't dilute or bias any of them. The stats report shows
`Claims expected` / `Claims evaluated` / `Claims skipped/errored` (with a
percentage and a breakdown by reason), and a `kg_comparison_skipped_{mode}_
{fusion_method}_{timestamp}.csv` (`claim_id, reason`) is written alongside the
usual results/report/stats files with the full per-claim list.

## Running

`kg_comparison_verifier.py` is the only entry point that exposes both `--mode`
and `--fusion` directly:

```bash
python3 m3_fact_check/kg_comparison_verifier.py --config m3_fact_check/kg_comparison_config.yaml --mode docs --fusion dst
python3 m3_fact_check/kg_comparison_verifier.py --config m3_fact_check/kg_comparison_config.yaml --mode docs --fusion bayesian
```

### All mode × fusion combinations

```bash
# docs mode (triples matched from related documents)
python3 m3_fact_check/kg_comparison_verifier.py --config m3_fact_check/kg_comparison_config.yaml --mode docs --fusion dst
python3 m3_fact_check/kg_comparison_verifier.py --config m3_fact_check/kg_comparison_config.yaml --mode docs --fusion bayesian
python3 m3_fact_check/kg_comparison_verifier.py --config m3_fact_check/kg_comparison_config.yaml --mode docs --fusion llm_direct

# gold mode (triples matched against the gold-standard KG)
python3 m3_fact_check/kg_comparison_verifier.py --config m3_fact_check/kg_comparison_config_gold.yaml --mode gold --fusion dst
python3 m3_fact_check/kg_comparison_verifier.py --config m3_fact_check/kg_comparison_config_gold.yaml --mode gold --fusion bayesian
python3 m3_fact_check/kg_comparison_verifier.py --config m3_fact_check/kg_comparison_config_gold.yaml --mode gold --fusion llm_direct

# answer mode (formula/answer-based experiment)
python3 m3_fact_check/kg_comparison_verifier.py --config m3_fact_check/kg_comparison_config_answer.yaml --mode answer --fusion dst
python3 m3_fact_check/kg_comparison_verifier.py --config m3_fact_check/kg_comparison_config_answer.yaml --mode answer --fusion bayesian
python3 m3_fact_check/kg_comparison_verifier.py --config m3_fact_check/kg_comparison_config_answer.yaml --mode answer --fusion llm_direct
```

`--fusion` defaults to `dst` if omitted. Output filenames encode both the mode
and fusion method, e.g. `kg_comparison_result_docs_bayesian_20260710_143000.csv`,
so `dst`/`bayesian`/`llm_direct` runs over the same config never overwrite each other.

### Reusing scored triples (comparing fusion methods without re-scoring)

Every normal run also writes `scored_triples_<mode>.csv` — the LLM's per-triple
polarity/score/strength for every claim, before fusion — **plus** a sibling
`scored_triples_<mode>.json` cache with just the two numeric scores per triple
(`E` = score, `W` = strength, alongside subject/predicate/object for identification).
The CSV is the full record (also has polarity/reasoning/claim_id) and is what
`--use-stored-scores` reads back in; the JSON is a lighter derived view for
external ablation scripts that only need the two numbers. Neither file's name
has a timestamp (unlike the result/report/stats files), since both are meant to
be read back by a later run — each fresh scoring run overwrites both.

```bash
# 1. Score triples once (this also fuses with --fusion dst and writes
#    scored_triples_docs.csv into output_dir alongside the usual result/report/stats).
python3 m3_fact_check/kg_comparison_verifier.py --config m3_fact_check/kg_comparison_config.yaml --mode docs --fusion dst

# 2. Compare other fusion methods against the SAME scores, with no further LLM calls
#    for triple scoring (get_answer_verdict/verify_without_kg/compare_with_answer still
#    run, since those are independent of fusion_method).
python3 m3_fact_check/kg_comparison_verifier.py --config m3_fact_check/kg_comparison_config.yaml --mode docs --fusion bayesian --use-stored-scores

# Or point at an explicit scores file (e.g. one produced by a different run/config):
python3 m3_fact_check/kg_comparison_verifier.py --config m3_fact_check/kg_comparison_config.yaml --mode docs --fusion bayesian \
    --use-stored-scores --scores-file claim_verifier_with_triple_analysis_lib/experiment_results/scored_triples_docs.csv
```

To fuse stored scores directly in Python, e.g. for ad-hoc analysis outside `run_experiment`:

```python
verifier = KGComparisonVerifier(mode="docs", fusion_method="bayesian")
scores_by_claim = verifier.load_scored_triples_csv("path/to/scored_triples_docs.csv")
result = verifier.verify_scored_triples(scores_by_claim["0"])
print(result["verdict"], result["verification_result"]["explanation"])

# Or fuse without the verify_with_kg-shaped wrapper:
verification_result = verifier.fuse_scored_triples(scores_by_claim["0"])
```

For the lighter (E_i, W_i)-only cache (e.g. from an external ablation script that doesn't need polarity/reasoning):

```python
ew_by_claim = verifier.load_scored_ew_json("path/to/scored_triples_docs.json")
for triple in ew_by_claim["0"]:
    print(triple["subject"], triple["predicate"], triple["object"], "E=", triple["E"], "W=", triple["W"])
```

### Via the mode-specific wrapper scripts

These hardcode `mode` and read `fusion_method` from the config file (no `--fusion`
flag), but do expose `--use-stored-scores`/`--scores-file`/`--output-dir` directly:

```bash
# docs mode, defaults to fusion_method from config (or "dst" if unset)
python3 m3_fact_check/run_kg_comparison.py --config m3_fact_check/kg_comparison_config.yaml --model gpt-4.1

# gold mode — set fusion_method: bayesian in kg_comparison_config_gold.yaml first
python3 m3_fact_check/run_kg_comparison_gold.py --config m3_fact_check/kg_comparison_config_gold.yaml --model gpt-4.1

# answer mode — set fusion_method: bayesian in kg_comparison_config_answer.yaml first
python3 m3_fact_check/run_kg_comparison_answer.py --config m3_fact_check/kg_comparison_config_answer.yaml --model gpt-4.1

# any of the three — rerun against previously saved scores, no re-scoring LLM calls
python3 m3_fact_check/run_kg_comparison_gold.py --config m3_fact_check/kg_comparison_config_gold.yaml \
    --use-stored-scores --scores-file path/to/scored_triples_gold.csv
```

### Standalone Bayesian baseline classes (bypassing the pipeline entirely)

```python
from m3_fact_check.claim_verifier_baysian_baseline import ClaimVerifier
from m3_fact_check.simple_llm_caller import SimpleLLMCaller as LLMCaller

claim_verifier = ClaimVerifier(llm_caller=LLMCaller())

claim = "Hunter Biden had no experience in Ukraine or in the energy sector when he joined the board of Burisma."
triples = claim_verifier.load_triples_from_nt_file("path/to/triples.nt")

result = claim_verifier.verify_claim(claim, triples)
print(f"Decision: {result['verification_result']['decision']}")
print(f"Posterior probability: {result['verification_result']['posterior_probability']:.2f}")
print(f"Explanation: {result['verification_result']['explanation']}")
```

Swap the import to `claim_verifier_class_score_all_individual_triples` to run the
same Bayesian fusion without the relevance pre-filtering step.

## Reproducibility — deterministic LLM + canonical reference verdicts

Two independent hardening steps make the same input reproduce the same
numbers across runs:

**1. Deterministic LLM decoding.** `simple_llm_caller_gpt.py` sends
`temperature=0`, `seed=42`, `top_p=1`, `top_k=1`, `frequency_penalty=0`,
`presence_penalty=0`, and `repetition_penalty=1.0` on every request
(both v1 and v2 payload shapes). That matches OpenAI's recommended
"reproducible outputs" recipe: with a fixed model, prompt, and seed the
completion should be byte-identical across processes. If the Fraunhofer
backend ignores `seed`, `temperature=0` + `top_k=1` still reduce
decoding to pure greedy, which is deterministic given fixed model
weights.

**2. Canonical `answer_verdict` cache.** Even a fully deterministic LLM
doesn't fix the fact that the pipeline used to re-extract the reference
verdict from `expected_answer_<id>.txt` on every run — two runs *of the
same fusion method* could still see different `answer_verdict` values
because the extraction was one LLM call inside `run_experiment`, called
fresh each run. The fix is to extract the reference verdicts once and
freeze the result:

```bash
# One-time step: extract canonical verdicts (idempotent, checkpointed)
python3 m3_fact_check/extract_answer_verdicts.py \
    --config m3_fact_check/kg_comparison_config.yaml \
    --output m3_fact_check/answer_verdicts.json

# Rewrite existing kg_comparison_result_*.csv files with those verdicts.
# Recomputes the four vs-answer correctness columns from the swapped
# verdicts, so accuracy stats become consistent across runs without a
# full pipeline rerun. Writes a .bak sibling by default.
python3 m3_fact_check/backfill_answer_verdicts.py \
    --verdicts m3_fact_check/answer_verdicts.json \
    --results-dir results/scores_averitec_v2

python3 m3_fact_check/backfill_answer_verdicts.py \
    --verdicts m3_fact_check/answer_verdicts.json \
    --results-dir results/scores_averitec_baseline
```

`run_all_ablations.sh` performs both steps automatically (step [0/5]
runs `extract_answer_verdicts.py` if `answer_verdicts.json` doesn't
already exist; step [4/5] backfills every ablation CSV it just
generated). Individual pipeline invocations still call the LLM
directly to keep the `KGComparisonVerifier` self-contained — the
backfill step brings their outputs into the canonical vocabulary
after the fact.

## Crash resilience — checkpointed after every claim

All output files (results/report/stats/skipped, plus the scores CSV+JSON when
scoring fresh) are written after **every single claim**, not just once at the
end. The filenames are decided once at the start of the run (not from an
end-of-run timestamp), so every checkpoint overwrites the same set of files
with progressively more complete data — if the run dies partway through (LLM
timeout, network drop, an unhandled exception, `Ctrl+C`, a hard kill), whatever
was on disk from the last successful claim is a real, inspectable snapshot,
not nothing.

`stats.txt`'s first line tells you which kind of file you're looking at:
`RUN STATUS: COMPLETE` for a run that finished normally, or
`RUN STATUS: IN PROGRESS -- checkpoint after N/M claims attempted` if you're
looking at a checkpoint from a run that's still going (or crashed).

One caveat: a claim whose failure isn't already caught by the existing
with-KG/without-KG `try/except` blocks (i.e. a genuinely unexpected error, not
an LLM-call failure) will still abort the whole run — the checkpoint from the
last successful claim is preserved, but the run does not continue past it.

## Output

Each run writes to `output_dir`:

1. **`kg_comparison_result_{mode}_{fusion_method}_{timestamp}.csv`** — one row per
   **evaluated** claim only (skipped claims never appear here) with `answer_verdict`,
   `human_verdict` (blank if none), `with_kg_verdict`, `without_kg_verdict`, all four
   `{with,without}_kg_vs_{answer,human}_is_correct` flags (the `_vs_human` ones blank
   when there's no human label), `{with,without}_kg_llm_accuracy`/`_direct_match`,
   `kg_helps`/`kg_helps_direct` (see "LLM-judged vs. direct verdict match" below), and
   both the free-text and fusion-method explanations.
2. **`kg_comparison_report_{mode}_{fusion_method}_{timestamp}.txt`** — full execution
   log (per-claim verdicts, accuracy, skip reasons, the human_verdict when present)
   plus the stats summary and the full skipped-claims list appended at the end.
3. **`kg_comparison_stats_{mode}_{fusion_method}_{timestamp}.txt`** — aggregate stats,
   all computed purely over evaluated claims (see "Skipped claims" above): claims
   expected/evaluated/skipped (with a reason breakdown), percentage correct
   with/without KG against **both** `answer_verdict` and `human_verdict` (see "Two
   independent ground truths" above), how many evaluated claims had a human label,
   and how often KG context changed the outcome for the better.
4. **`kg_comparison_skipped_{mode}_{fusion_method}_{timestamp}.csv`** — `claim_id,
   reason` for every claim excluded from evaluation (missing claim/answer/triples
   file, empty triples file, missing stored scores, or a with-KG/without-KG runtime
   error).
5. **`scored_triples_{mode}.csv`** (no timestamp — overwritten each fresh-scoring run,
   skipped entirely when `--use-stored-scores` is set) — one row per triple per claim:
   `claim_id, subject, predicate, object, polarity, score, strength, reasoning`. This
   is what `--use-stored-scores`/`load_scored_triples_csv` reads back in to compare
   fusion methods without re-scoring triples.
6. **`scored_triples_{mode}.json`** — written as a sibling of #5 in the same save
   step, same lifecycle (overwritten each fresh-scoring run, skipped with
   `--use-stored-scores`). `{claim_id: [{subject, predicate, object, E, W}, ...]}` —
   just the two per-triple scores (`E` = score, `W` = strength), for external
   ablation scripts that don't need the full CSV's polarity/reasoning/claim_id
   columns. Not read by `--use-stored-scores` itself (that reads the CSV); load it
   directly via `load_scored_ew_json`.
7. **`kg_comparison_llm_usage_{mode}_{fusion_method}_{timestamp}.txt`** — total LLM
   call count and estimated token usage (prompt/completion split) for the run, plus
   a breakdown by calling method (`score_triples_with_kg`, `get_answer_verdict`,
   `verify_without_kg`, `compare_with_answer`, `verify_with_kg_direct`,
   `filter_relevant_triples_by_llm`). Every LLM call in the class is routed through
   `_call_llm`, which tallies this into `self._llm_stats` (reset at the start of
   each `run_experiment` call). Token counts are **estimates** — `tiktoken`'s
   `cl100k_base` encoding applied locally to the prompt/response text — not the
   backend's real billing tokens, since that API doesn't expose usage data.
   Checkpointed after every claim like every other output file (see above).
