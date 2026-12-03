# compute_yager_conflict_k.py — offline recomputation of Yager's conflict K

## What it answers

A reviewer noted that the K column in every `hgbf_masses_*.csv` is exactly
0.0000, and cited this as evidence that H-GBF-DST is "conflict-blind." This
script separates two claims that are being conflated in that critique:

1. The **serialization** claim (empirical): the CSV column K is uniformly 0.
   This is confirmed — but it is a serialization default, not a measurement.
   `graphical_GBF-DST/hgbf_dst.py::yager()` computes K locally as
   `K = 1 - s_C - s_R + s_th` then folds it into m(Θ) and returns only
   `{"m_C", "m_R", "m_theta"}`. The CSV writer
   (`run_hgbf_dst.py`, line 452) reads `mass.get("K", 0.0)` and therefore
   always emits 0.

2. The **structural** claim (design): Yager's rule reassigns the pre-
   redistribution conflict to m(Θ), so the deployed decoder cannot separate
   "no evidence" from "contradictory evidence" using the root masses alone.
   This is real regardless of the CSV bug, and is the design consequence
   worth reporting in Limitations.

The script recomputes the *actual* pre-redistribution K per claim from the
cached scored triples, so the paper can report a truthful K distribution
rather than the 0-defaulted CSV column, and can point to the Smets TBM
m(∅) diagnostic as the additional channel that exposes conflict when it
matters.

## How to run

From the repository root (`kg_rag_llm_validation/`):

```bash
python src/pipeline/m3_fact_check/compute_yager_conflict_k.py \
    --results-root results \
    --output paper_overview_progess/yager_k_report.txt
```

Flags:

- `--results-root` — root of the results tree (default `results`).
- `--output` — where to write the report (default: stdout only).

The script reads only cached CSVs; no LLM calls, no pipeline re-run.

## Inputs it reads

Per benchmark:

- `results/scores_averitec_thr060/<mode>/scored_triples_<mode>_4axis.csv`
  — per-triple scored data used to rebuild L2 BBAs.
- `results/graphical_GBF-DST/deployed_topk_tau060_freshcache/<mode>/K*_disc_on/hgbf_masses_*.csv`
  — used only to cross-check the serialization bug on the deployed K column.

## What it reports

For each of `gold`, `answer`, `docs`, `pubhealth`:

1. **Deployed CSV K column** — confirms zero-fraction (should be 100% for
   all runs; this is the CSV serialization bug).
2. **Recomputed pre-redistribution K distribution** — mean, median, p90,
   max, and zero-fraction over all claims.
3. **K stratified by verdict** — CONF, REJ, NEI. NEI should have higher K
   than CONF/REJ (that is what "conflict absorbs into m(Θ)" looks like
   quantitatively).
4. **"Genuine conflict" subset** — the LLM2 operationalisation of ≥2 pos-E
   AND ≥2 neg-E triples per claim. Reports subset size, K distribution,
   and verdict breakdown. On PubHealth, this subset should be sizable and
   its K should be substantially higher than the whole-corpus mean.

## What the numbers said on the current run (2026-08-01)

| Mode      | n     | Recomp K mean | Zero-frac | Conflict subset n | K on subset (mean/p90) | Subset → NEI |
| --------- | ----- | ------------- | --------- | ----------------- | ---------------------- | ------------ |
| gold      | 565   | 0.16          | 70.3%     | 99                | 0.68 / 1.00            | 78.8%        |
| answer    | 785   | 0.03          | 91.8%     | 18                | 0.51 / 0.94            | 88.9%        |
| docs      | 879   | 0.11          | 78.4%     | 119               | 0.64 / 0.996           | 74.8%        |
| pubhealth | 1116  | 0.21          | 63.7%     | 240               | 0.72 / 1.00            | 79.6%        |

Read: pre-redistribution K is far from zero (the CSV column is a
serialization bug), and the "genuine conflict" subpopulation is exactly
where the Yager rule folds substantial K into m(Θ), driving ~80% of those
claims to NEI. This is the empirical footprint of the design consequence
that gets one paragraph in Limitations.

## Optional follow-up

A one-line patch to `hgbf_dst.py::yager()` — return `{..., "K": K}` instead
of dropping it — would make the CSV column reflect reality. Not paper-
critical, but nice to fix to avoid future reviewers repeating the same
observation.
