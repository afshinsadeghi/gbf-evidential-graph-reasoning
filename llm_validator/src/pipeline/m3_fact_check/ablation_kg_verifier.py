#!/usr/bin/env python3
"""
ablation_kg_verifier.py
-----------------------

ABLATION-ONLY entry point. Subclasses KGComparisonVerifier to add fusion
methods used purely for reviewer-facing ablation experiments. The base
verifier stays clean: main-method fusion (DST/Yager + Shafer discounting,
Bayesian, LLM-as-judge) lives there; every additional fusion variant used
only to answer reviewer questions lives here.

Fusion methods added:
    - "dempster"        : Dempster's rule with (1-K) normalisation, same BBAs
                          and same redundancy-aware Shafer discounting as DST.
                          NEI decided by a tuned threshold on m({C,R}).
                          Tests whether Yager specifically matters vs standard
                          Dempster on the same evidential representation.
    - "dst_no_discount" : DST + Yager but with α_i = 1 for every triple
                          (Shafer discounting disabled). Tests whether the
                          redundancy-aware discounting layer specifically
                          earns its place inside the main GBF method.

Both operate over the same cached (E_i, W_i) scores as the base pipeline;
running them via --use-stored-scores costs no LLM calls.

Usage (CLI):
    python3 ablation_kg_verifier.py \
        --config kg_comparison_config_answer.yaml \
        --fusion dempster \
        --use-stored-scores \
        --scores-file results/scores_averitec_v2/gpt_dst_fresh/scored_triples_docs.csv \
        --output-dir results/scores_averitec_baseline/gpt_dempster

    python3 ablation_kg_verifier.py \
        --config kg_comparison_config_answer.yaml \
        --fusion dst_no_discount \
        --use-stored-scores \
        --scores-file results/scores_averitec_v2/gpt_dst_fresh/scored_triples_docs.csv \
        --output-dir results/scores_averitec_baseline/gpt_dst_no_discount
"""
import argparse
from typing import Any, Dict, List

from kg_comparison_verifier import (
    KGComparisonVerifier,
    FUSION_METHODS,
    TRIPLES_FILENAME_TEMPLATES,
)


# Fusion methods added by this ablation module. Merged with the base
# FUSION_METHODS dict so both are visible to `--fusion`.
ABLATION_FUSION_METHODS = {
    "dempster": (
        "Dempster's rule with (1-K) normalisation over the same BBAs and "
        "Shafer discounting as DST — ABLATION only. NEI decided by a "
        "threshold on m({C,R})."
    ),
    "dst_no_discount": (
        "DST + Yager without Shafer discounting (α=1 for every triple) — "
        "ABLATION only. Tests whether the discounting layer specifically "
        "matters."
    ),
}
ALL_FUSION_METHODS = {**FUSION_METHODS, **ABLATION_FUSION_METHODS}


# NEI threshold for Dempster's rule ablation: if m({C,R}) after (1-K)
# normalisation exceeds this fraction of the mass, output NEI even if
# argmax over {v_C, v_R} would otherwise pick a side. Documented as a
# tuned decision threshold; the whole point of the ablation is to
# expose that Dempster needs one and Yager doesn't.
DEMPSTER_NEI_THRESHOLD = 0.5


class AblationKGComparisonVerifier(KGComparisonVerifier):
    """
    KGComparisonVerifier with additional ablation-only fusion methods.

    The base class contains the paper's headline method (DST/Yager +
    discounting) plus two committed baselines (Bayesian, LLM-as-judge).
    Anything added here is for ablation tables and reviewer-response
    experiments only.
    """

    # Allow the additional fusion methods without altering the base class.
    def __init__(self, llm_caller_=None, config_path=None, mode="docs", fusion_method=None):
        # Temporarily replace FUSION_METHODS at the module level so the base
        # class's validation accepts our new fusion keys, then restore.
        import kg_comparison_verifier as base_module
        original_fusion_methods = base_module.FUSION_METHODS
        base_module.FUSION_METHODS = ALL_FUSION_METHODS
        try:
            super().__init__(
                llm_caller_=llm_caller_,
                config_path=config_path,
                mode=mode,
                fusion_method=fusion_method,
            )
        finally:
            base_module.FUSION_METHODS = original_fusion_methods

    # ------------------------------------------------------------------
    # ABLATION: Dempster's rule (with normalisation)
    # ------------------------------------------------------------------
    def verify_claim_dempster(
        self,
        scored_triples: List[Dict[str, Any]],
        nei_threshold: float = DEMPSTER_NEI_THRESHOLD,
    ) -> Dict[str, Any]:
        """
        Verify a claim using Dempster's rule of combination instead of Yager's.

        Pipeline is identical to verify_claim_dst through Step 3 (BBAs,
        weight-descending sort, Shafer discounting); only the combination
        step differs:

            - Yager (DST default): m({C,R}) = s_Θ + K
            - Dempster (this ablation): renormalise by 1/(1-K); NEI decided
              by a tuned threshold on m({C,R}).

        Since Dempster's rule redistributes conflict onto the singletons
        {C} and {R}, contradictory evidence artificially inflates whichever
        side "wins" — the tuned NEI threshold on m({C,R}) is the only
        remaining lever to abstain, which is exactly the burden the paper
        argues Yager removes.
        """
        if not scored_triples:
            return {
                "m_confirmed": 0.0,
                "m_refuted": 0.0,
                "m_ignorance": 1.0,
                "conflict": 0.0,
                "nei_threshold": nei_threshold,
                "decision": "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE",
                "explanation": "No scored triples available for Dempster fusion.",
            }

        # Steps 1–3: reuse the exact same BBA construction and discounting
        # logic as the DST main method by piggybacking on verify_claim_dst
        # in a "combination-only differs" way. We recompute the raw pieces
        # here to keep this function self-contained and independently
        # inspectable — this mirrors the DST code by design.

        # Step 1: build BBAs
        bbas = []
        for td in scored_triples:
            E_i = max(-2.0, min(2.0, float(td.get("score", 0.0))))
            W_i = max(0.0, min(1.0, float(td.get("strength", 0.5))))
            m_C = (max(E_i, 0.0) / 2.0) * W_i
            m_R = (max(-E_i, 0.0) / 2.0) * W_i
            m_theta = 1.0 - m_C - m_R
            bbas.append({"m_C": m_C, "m_R": m_R, "m_theta": m_theta})

        # Step 2: sort by W_i descending so highest-confidence triple anchors fusion
        paired = sorted(
            zip(scored_triples, bbas),
            key=lambda x: x[0].get("strength", 0.5),
            reverse=True,
        )
        scored_triples, bbas = (list(x) for x in zip(*paired)) if paired else ([], [])

        # Step 3: redundancy-aware Shafer discounting (same as DST)
        def _triple_to_text(td: Dict) -> str:
            t = td.get("triple", {})
            return (
                f"{t.get('subject','')} {t.get('predicate','')} {t.get('object','')}"
                .replace("_", " ")
            )

        def _discount(bba: Dict, alpha: float) -> Dict:
            return {
                "m_C":     alpha * bba["m_C"],
                "m_R":     alpha * bba["m_R"],
                "m_theta": 1.0 - alpha * (bba["m_C"] + bba["m_R"]),
            }

        triple_texts = [_triple_to_text(td) for td in scored_triples]
        discounted_bbas = [bbas[0]]
        for i in range(1, len(bbas)):
            max_sim = max(
                self.text_sim.compare(triple_texts[i], triple_texts[j])
                for j in range(i)
            )
            alpha = max(0.0, 1.0 - max_sim) if max_sim > self.SIM_THRESHOLD else 1.0
            discounted_bbas.append(_discount(bbas[i], alpha))

        # Step 4: Dempster's rule (with normalisation)
        s_C = 1.0
        s_R = 1.0
        s_theta = 1.0
        for bba in discounted_bbas:
            s_C     *= (bba["m_C"] + bba["m_theta"])
            s_R     *= (bba["m_R"] + bba["m_theta"])
            s_theta *= bba["m_theta"]

        K = 1.0 - s_C - s_R + s_theta

        # Dempster: divide by (1 - K) to redistribute conflict onto the singletons.
        # Guard against total conflict (K → 1) which would divide by zero;
        # falling back to pure ignorance is the least-committal safe choice.
        if K >= 1.0 - 1e-9:
            m_fused_C = 0.0
            m_fused_R = 0.0
            m_fused_theta = 1.0
        else:
            norm = 1.0 - K
            m_fused_C = (s_C - s_theta) / norm
            m_fused_R = (s_R - s_theta) / norm
            m_fused_theta = s_theta / norm

        # Step 5: verdict with a tuned NEI threshold on m({C,R}).
        # If ignorance is high, abstain; otherwise, argmax over C/R.
        if m_fused_theta >= nei_threshold:
            decision = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"
        elif m_fused_C >= m_fused_R:
            decision = "CONFIRMED"
        else:
            decision = "REJECTED"

        explanation = (
            f"[Dempster's rule ablation]\n"
            f"  m({{C}})    = {m_fused_C:.4f}\n"
            f"  m({{R}})    = {m_fused_R:.4f}\n"
            f"  m({{C,R}})  = {m_fused_theta:.4f}\n"
            f"  Conflict K = {K:.4f}\n"
            f"  NEI threshold on m({{C,R}}): {nei_threshold}\n"
            f"  Decision:   {decision}\n"
        )

        return {
            "m_confirmed": m_fused_C,
            "m_refuted": m_fused_R,
            "m_ignorance": m_fused_theta,
            "conflict": K,
            "nei_threshold": nei_threshold,
            "decision": decision,
            "explanation": explanation,
        }

    # ------------------------------------------------------------------
    # ABLATION: DST + Yager without Shafer discounting
    # ------------------------------------------------------------------
    def verify_claim_dst_no_discount(self, scored_triples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Verify a claim using DST + Yager's rule with α_i = 1 for every triple.

        Isolates the effect of the redundancy-aware Shafer discounting layer.
        If accuracy is close to verify_claim_dst, discounting is decorative
        on this data. If verify_claim_dst measurably outperforms this variant,
        the discounting layer earns its place.
        """
        if not scored_triples:
            return {
                "m_confirmed": 0.0,
                "m_refuted": 0.0,
                "m_ignorance": 1.0,
                "conflict": 0.0,
                "decision": "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE",
                "explanation": "No scored triples available for DST-no-discount fusion.",
            }

        # Step 1: BBAs (same as DST)
        bbas = []
        for td in scored_triples:
            E_i = max(-2.0, min(2.0, float(td.get("score", 0.0))))
            W_i = max(0.0, min(1.0, float(td.get("strength", 0.5))))
            m_C = (max(E_i, 0.0) / 2.0) * W_i
            m_R = (max(-E_i, 0.0) / 2.0) * W_i
            m_theta = 1.0 - m_C - m_R
            bbas.append({"m_C": m_C, "m_R": m_R, "m_theta": m_theta})

        # Steps 2-3: sort is a no-op when discounting is disabled (no j<i
        # comparison happens); skipped for clarity. All triples are used
        # as-is with α_i = 1.

        # Step 4: Yager combination — same as DST but on undiscounted BBAs
        s_C = 1.0
        s_R = 1.0
        s_theta = 1.0
        for bba in bbas:
            s_C     *= (bba["m_C"] + bba["m_theta"])
            s_R     *= (bba["m_R"] + bba["m_theta"])
            s_theta *= bba["m_theta"]

        K = 1.0 - s_C - s_R + s_theta
        m_fused_C = s_C - s_theta
        m_fused_R = s_R - s_theta
        m_fused_theta = s_theta + K

        # Step 5: verdict (argmax, threshold-free)
        if m_fused_C >= m_fused_R and m_fused_C >= m_fused_theta:
            decision = "CONFIRMED"
        elif m_fused_R >= m_fused_C and m_fused_R >= m_fused_theta:
            decision = "REJECTED"
        else:
            decision = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"

        explanation = (
            f"[DST no-discount ablation]\n"
            f"  m({{C}})    = {m_fused_C:.4f}\n"
            f"  m({{R}})    = {m_fused_R:.4f}\n"
            f"  m({{C,R}})  = {m_fused_theta:.4f}\n"
            f"  Conflict K = {K:.4f}\n"
            f"  Decision:   {decision}\n"
        )

        return {
            "m_confirmed": m_fused_C,
            "m_refuted": m_fused_R,
            "m_ignorance": m_fused_theta,
            "conflict": K,
            "decision": decision,
            "explanation": explanation,
        }

    # ------------------------------------------------------------------
    # Dispatch: extend the base fuse_scored_triples with our new methods
    # ------------------------------------------------------------------
    def fuse_scored_triples(self, scored_triples: List[Dict[str, Any]]) -> Dict[str, Any]:
        if self.fusion_method == "dempster":
            return self.verify_claim_dempster(scored_triples)
        if self.fusion_method == "dst_no_discount":
            return self.verify_claim_dst_no_discount(scored_triples)
        # Fall through to the base class for dst / bayesian / (llm_direct is handled elsewhere).
        return super().fuse_scored_triples(scored_triples)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run an ablation fusion baseline over pre-scored triples. "
            "Dempster's rule and DST-no-discount are ablation-only variants; "
            "dst / bayesian / llm_direct are still available for convenience."
        )
    )
    parser.add_argument("--config", type=str, required=True,
                        help="Path to YAML config file")
    parser.add_argument("--mode", type=str, default="docs",
                        choices=list(TRIPLES_FILENAME_TEMPLATES),
                        help="Which triples/output naming convention to use")
    parser.add_argument("--fusion", type=str, default="dempster",
                        choices=list(ALL_FUSION_METHODS),
                        help="Fusion method. Ablation additions: dempster, dst_no_discount.")
    parser.add_argument("--use-stored-scores", action="store_true",
                        help="Skip LLM triple scoring; fuse scores previously saved to --scores-file")
    parser.add_argument("--scores-file", type=str, default=None,
                        help="Scored-triples CSV to read (with --use-stored-scores); "
                             "defaults to <output_dir>/scored_triples_<mode>.csv")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Where to write results/report/stats; overrides the config's output_dir")
    parser.add_argument("--topics", type=str, default=None,
                        help="Claim id subset to process, overriding the config's 'topics'. "
                             "Range like '0-19' (inclusive) or comma-separated list like '0,1,5,10'. "
                             "Useful for smoke-testing an ablation on a handful of claims without editing YAML.")
    parser.add_argument("--without-kg-cache", type=str, default=None,
                        help="JSON file caching verify_without_kg verdicts keyed by claim id "
                             "(mode-independent; safe to share across every ablation run).")
    parser.add_argument("--with-kg-cache", type=str, default=None,
                        help="JSON file caching verify_with_kg_direct verdicts keyed by claim id, "
                             "used only when --fusion=llm_direct. Use a different file per mode.")
    args = parser.parse_args()

    verifier = AblationKGComparisonVerifier(
        config_path=args.config,
        mode=args.mode,
        fusion_method=args.fusion,
    )
    verifier.run_experiment(
        args.config,
        use_stored_scores=args.use_stored_scores or None,
        scores_file=args.scores_file,
        output_dir=args.output_dir,
        topics=args.topics,
        without_kg_cache_file=args.without_kg_cache,
        with_kg_llm_direct_cache_file=args.with_kg_cache,
    )


if __name__ == "__main__":
    main()
