# neg_abs_cross_extractor.py — REJ-precision robustness across extractors

## What it answers

The negation-by-absence operator emits refutation mass
`coverage × (1 − max_support)`, gated by the extractor LLM's
`absence_topical_mass` estimate. The operator's own docstring flags the
mechanism as "dangerous under sparse retrieval," which naturally raises
the reviewer question: does that warning manifest empirically when we
swap the deployed extractor for a weaker one (Gemma, Llama)?

If neg-abs fires spuriously under weaker extractors, we would expect REJ
precision on PubHealth to drop materially with weaker extractors. If REJ
precision does not drop, the docstring warning is a design-time hedge
with no test-time footprint on PubHealth, and can be moved to a one-line
Limitation.

## How to run

From the repository root:

```bash
python src/pipeline/m3_fact_check/neg_abs_cross_extractor.py \
    --results-root results \
    --n-boot 500 --seed 42 \
    --output paper_overview_progess/neg_abs_report.txt
```

Flags:

- `--results-root` — root of the results tree (default `results`).
- `--n-boot` — bootstrap iterations for the REJ-precision 95% CI
  (default 500).
- `--seed` — bootstrap RNG seed.
- `--output` — path to write the report.

Reads only cached hybrid CSVs. No LLM calls.

## Inputs it reads

Per extractor on PubHealth:

- Deployed (main):
  `results/graphical_GBF-DST/deployed_topk_tau060_freshcache/pubhealth/K0_disc_on/kg_comparison_result_docs_hgbf_dst_hybrid_*.csv`
- Llama:
  `results/graphical_GBF-DST/lamma_pubhealth_thr060_4axis/kg_comparison_result_docs_hgbf_dst_hybrid_*.csv`
- Gemma:
  `results/graphical_GBF-DST/gemma_pubhealth_thr060_4axis/kg_comparison_result_docs_hgbf_dst_hybrid_*.csv`

If a given extractor's hybrid CSV is missing, the script falls back to
its non-hybrid counterpart with the same timestamp pattern.

## What it reports

For each extractor:

- Sample size n on PubHealth.
- **REJ precision** with 95% bootstrap CI — the direct neg-abs-spurious-
  fire signal.
- REJ recall and F1 — context for the precision number.
- CONF and NEI precision — sanity that the extractor isn't broken
  elsewhere.
- **Deployed-vs-{Gemma, Llama} gap and CI-overlap flag** — the summary
  the paper cites.

## What the numbers said on the current run (2026-08-01)

| Extractor        | n    | REJ precision      | REJ recall | REJ F1 | CONF prec | NEI prec |
| ---------------- | ---- | ------------------ | ---------- | ------ | --------- | -------- |
| Deployed (main)  | 1166 | **57.4%** [53.2, 61.9] | 70.8%      | 63.4%  | 69.8%     | 35.9%    |
| Llama            | 1166 | 67.3% [61.7, 72.9] | 50.3%      | 57.6%  | 61.0%     | 28.1%    |
| Gemma            | 1166 | 56.2% [51.3, 60.9] | 59.2%      | 57.7%  | 61.1%     | 13.8%    |

- Deployed vs Gemma REJ-precision gap: +1.23 pp — CIs overlap.
- Deployed vs Llama REJ-precision gap: **−9.85 pp** — CIs overlap. Note
  the sign: Llama's REJ precision is **higher** than the deployed
  extractor's, not lower. Llama is more conservative on REJ (lower
  recall, higher precision).

Reading: the neg-abs-under-weaker-extractor concern is not empirically
supported on PubHealth. REJ precision does not degrade; if anything,
Llama does slightly better on REJ precision than the deployed extractor,
by committing to REJ less often.

## What to put in the paper

One sentence in Limitations, defusing not amplifying: *"On PubHealth,
REJ precision is stable across the three extractors we ran (deployed
57.4% [53.2, 61.9], Llama 67.3% [61.7, 72.9], Gemma 56.2% [51.3, 60.9];
95% bootstrap CIs overlap), so the negation-by-absence operator's
design-time coverage-estimate warning does not manifest as a test-time
false-REJ spike under the extractors we evaluated. We flag it as a
generalisation risk for domains outside the evaluation set."*
