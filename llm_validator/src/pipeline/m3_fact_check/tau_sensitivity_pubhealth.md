# tau_sensitivity_pubhealth.py — decoder robustness to the evidence-strength threshold

## What it answers

A reviewer flagged that τ (the score cutoff below which a scored triple is
effectively "no evidence") is tuned on AVeriTeC dev and reused unchanged on
PubHealth. The concern: PubHealth's class balance and evidence style differ,
so the same τ may not transfer. The reviewer's recommendation was a τ-
sensitivity curve per benchmark to bound the concern.

The paper's score axis `score` is quantised by the LLM scoring stage to
integers `{-2, -1, 0, +1, +2}`, so a |score| threshold in (0, 1) filters
exactly nothing. The natural continuous knob is the `strength` axis (in
[0, 1]), which is the LLM's per-triple confidence in the polarity call.
This script sweeps τ on strength across a fine grid, and adds a coarse
|score| sweep on the integer grid for completeness.

## How to run

From the repository root:

```bash
python src/pipeline/m3_fact_check/tau_sensitivity_pubhealth.py \
    --results-root results \
    --modes pubhealth,gold,answer,docs \
    --output paper_overview_progess/tau_sensitivity.txt
```

Flags:

- `--modes` — comma-separated modes to sweep. Default sweeps all four.
- `--results-root` — root of the results tree (default `results`).
- `--output` — path to write the report.

Reads only cached CSVs. No LLM calls, no pipeline re-run.

## Inputs it reads

Per benchmark:

- `results/scores_averitec_thr060/<mode>/scored_triples_<mode>_4axis.csv`
  — per-triple E and strength; the input to the sweep.
- `results/graphical_GBF-DST/deployed_topk_tau060_freshcache/<mode>/K*_disc_on/kg_comparison_result_*_hybrid_*.csv`
  — used only to load `human_verdict` per claim.

## What it reports

For each mode:

- **Continuous strength sweep** τ ∈ {0.00, 0.10, ..., 0.80}: filter
  `strength >= τ` per triple, run L2 BBA + Yager per claim, argmax decode.
  Report Acc, mF1, commit%, and committed-only Acc / mF1.
- **Coarse |score| sweep** τ ∈ {0.0, 1.0, 2.0}: same idea on the integer
  grid, to demonstrate that any τ in (0, 1) collapses to τ = 0 on this
  score column.
- **Best-τ and gap-to-deployed** — argmax τ per benchmark on both mF1 and
  committed-only mF1; ΔmF1 gap between the deployed default (τ = 0.60)
  and the best τ.

## What the numbers said on the current run (2026-08-01)

Deployed default τ = 0.60 vs argmax τ per benchmark (mF1):

| Mode      | Deployed mF1 | Best mF1 | Best τ | ΔmF1 gap |
| --------- | ------------ | -------- | ------ | -------- |
| pubhealth | 44.22        | 44.89    | 0.30   | +0.67    |
| gold      | 36.31        | 37.48    | 0.00   | +1.16    |
| answer    | 42.81        | 44.13    | 0.20   | +1.32    |
| docs      | 21.82        | 28.02    | 0.00   | **+6.20**|

Reading:

- On three benchmarks (pubhealth, gold, answer) the decoder is τ-robust:
  |ΔmF1| < 1.5 across the whole sweep. The AVeriTeC-tuned default is close
  to optimal on PubHealth as well; the transfer concern is not empirically
  supported.
- **Docs is τ-sensitive**: the deployed τ = 0.60 costs 6.20 mF1 versus
  τ = 0.00. That points to Docs being a noise-dominated mode where the
  fusion benefits from including even weak evidence. Docs is already
  discussed in the paper as the retrieval-limited regime; the τ curve
  quantifies one axis of that limitation.
- Committed-only mF1 climbs monotonically with τ across all benchmarks —
  the expected precision/recall trade-off (higher τ → fewer commits,
  higher on-commit accuracy).

## What to put in the paper

One sentence in Limitations plus the small table above (or an inline
range statement). The point is *"we bound the concern"*: on the three
benchmarks where τ = 0.60 was inherited, the ΔmF1 gap to the best τ is
< 1.5 points; Docs is the exception and is separately called out as
retrieval-limited.
