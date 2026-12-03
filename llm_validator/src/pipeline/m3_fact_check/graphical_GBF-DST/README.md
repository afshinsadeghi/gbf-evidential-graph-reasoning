# Hierarchical GBF-DST (H-GBF-DST)

Evidential-DAG generalisation of the paper's flat GBF pipeline. Leaves are per-triple L2 BBAs (unchanged from the paper); internal nodes carry compound propositions produced by type-specific compositional operators; the root Yager combination is applied to the (possibly typed, possibly discounted) top-level BBAs.

Recovers flat GBF as a special case: empty compounds → orphan leaves flow directly into root Yager.

## Files

- `hgbf_dst.py` — pure math. `EvidentialDAG`, `TripleLeaf`, `CompoundNode` + five compositional operators (conjunction, chain, temporal, aggregation, negation-by-absence). Includes a self-test that runs on `python3 hgbf_dst.py`.
- `group_identifier.py` — one LLM call per claim, returns validated compound structure. Aggressive on-disk cache keyed on `(claim_id, sorted triple signatures)`.
- `group_identifier_no4axis.py` — the group identifier used in the paper (compound patterns from (E, W) scores only, without the four-axis features).
- `bootstrap_ci_hgbf_v2.py` — paired bootstrap CIs for accuracy and macro-F1 on the same resamples (Tables 3 and 5, Appendix I).
- The paper's coverage estimate κ (refuting-triple count normalised by the dev-set 95th percentile, "κ_refute") is applied by `evaluation_scripts/reeval_kappa_refute_cross_llm.py` and `evaluation_scripts/generate_kappa_refute_csvs.py`; see `llm_validator/README.md`.
- `run_hgbf_dst.py` — top-level driver. Reads rescored triples + primary GBF result CSV, builds and evaluates a DAG per claim, emits bootstrap-CI-compatible prediction CSVs (both pure DST and Hybrid), a metrics summary, and per-claim DAG dumps for the first 20 claims.
- `run_hgbf_dst.sh` — shell wrapper looping over modes with sensible defaults.
- `validate_hgbf_dst.py` — quick 20-claim sanity check on gold; prints DAG structure + side-by-side flat-Yager comparison. Run this FIRST before the full sweep.

## Quick start

Validate on 20 gold claims first (recommended — ~2 min, ~20 LLM calls):

```bash
python3 src/pipeline/m3_fact_check/graphical_GBF-DST/validate_hgbf_dst.py --mode gold --max-claims 20
```

If the DAG dumps look sane and accuracy hasn't collapsed, run the full sweep:

```bash
./src/pipeline/m3_fact_check/graphical_GBF-DST/run_hgbf_dst.sh
```

Or one mode at a time:

```bash
MAX_CLAIMS=100 ./src/pipeline/m3_fact_check/graphical_GBF-DST/run_hgbf_dst.sh --modes gold
./src/pipeline/m3_fact_check/graphical_GBF-DST/run_hgbf_dst.sh --modes gold
```

## Output structure

```
results/graphical_GBF-DST/
├── docs/
│   ├── kg_comparison_result_docs_hgbf_dst_<ts>.csv          (pure DST predictions)
│   ├── kg_comparison_result_docs_hgbf_dst_hybrid_<ts>.csv   (with Vanilla-LLM fallback)
│   ├── dag_dumps_docs_<ts>.txt                              (first 20 claims, human-readable)
│   ├── hgbf_dst_metrics_docs_<ts>.txt                       (accuracy + macF1 report)
│   └── group_id_cache_docs.json                             (LLM call cache — reusable)
├── gold/
│   └── (same structure)
└── answer/
    └── (same structure)
```

## Bootstrap CI against flat GBF

Once a full run completes, compare against the current flat GBF (Hybrid) result using the existing bootstrap_ci.py:

```bash
BASE=results/graphical_GBF-DST
FLAT=results/scores_averitec_baseline_cluster_aggregation_sweep    # or wherever your flat GBF results live

HGBF_HYB=$(ls -1t $BASE/gold/kg_comparison_result_gold_hgbf_dst_hybrid_*.csv | head -n1)
FLAT_HYB=$(ls -1t $FLAT/gold/kg_comparison_result_gold_representative_hybrid_*.csv | head -n1)

python3 src/pipeline/m3_fact_check/bootstrap_ci.py \
    --label-a hgbf_gold_hyb --file-a "$HGBF_HYB" \
    --label-b flat_gold_hyb --file-b "$FLAT_HYB" \
    --output-dir $BASE/gold/bootstrap_ci \
    --n-resamples 1000 --seed 42
```

## Compositional operators (pointer)

| Type | Formula (compound BBA from children's BBAs) |
|---|---|
| conjunction | m(C) = ∏ m_i(C); m(R) = 1 − ∏ (1 − m_i(R)) |
| chain | m(C) = min m_i(C); m(R) = max m_i(R) |
| temporal | 𝟙[relation holds] × min m_i(polar side) → routed by polarity_hint |
| aggregation | σ(2·(Σ m_i(polar) − threshold)) on polar side |
| negation_by_absence | m(R) = coverage · (1 − max m_i(C)) |

Each operator's compound BBA is Shafer-discounted by the LLM's confidence in the group identification.

## Known limitations (fix later)

1. `polar_indices` remap in `run_hgbf_dst.py` assumes triples have distinct (subject, predicate, object) — collisions are rare but possible. If needed, index polar triples by row position rather than list identity.
2. `negation_by_absence` requires the LLM to correctly estimate `absence_topical_mass`; if the LLM over-confidently sets this on sparse retrieval, false REJECTED verdicts follow. Mitigation: cap `absence_topical_mass` at 0.6 in `_validate_parsed()` as a safety measure (not currently applied).
3. Multi-level DAGs (compound-of-compound) are supported by `_eval_node`'s recursion but the LLM prompt encourages only single-level. Extend prompt if deeper DAGs prove useful.
