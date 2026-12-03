#!/usr/bin/env python3
import csv
import json
import os
import sys
import time
import yaml
import math
import re
from datetime import datetime
from typing import Dict, List, Any, Tuple, Optional
from collections import Counter

def Most_Common(lst):
    data = Counter(lst)
    return data.most_common(1)[0][0]

_pipeline_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_src_dir = os.path.dirname(_pipeline_dir)
sys.path.append(_pipeline_dir)
sys.path.append(os.path.join(_src_dir, "relatedness_evaluator"))
sys.path.append(os.path.join(_pipeline_dir, "m2_graph_context_reasoning"))
from m3_fact_check.simple_llm_caller_gpt import SimpleLLMCaller as LLMCaller

# VectorSim (Qwen embedding model) is imported lazily — only when the
# redundancy-aware cosine discounting step actually needs it (i.e. when
# verify_claim_dst is called with at least 2 triples). This avoids loading
# the ~8 GB Qwen model weights on startup for runs that only need the LLM
# scoring step (fusion_method="dst" primary scorer, bayesian, llm_direct).
_VectorSim = None  # module-level lazy reference

def _get_vector_sim(model_name: str):
    """Return a cached VectorSim instance, loading the model on first call."""
    global _VectorSim
    if _VectorSim is None:
        from qwen_vector_sim import VectorSim as _VS
        _VectorSim = _VS(model_name)
    return _VectorSim

TRIPLES_FILENAME_TEMPLATES = {
    "docs":   "matched_triples{claim_id}_text_embedd.nt",
    "gold":   "matched_triples_gold{claim_id}_text_embedd.nt",
    "answer": "matched_triples_answer{claim_id}_text_embedd.nt",
}

FUSION_METHODS = {
    "dst":        "Yager's rule DST fusion with redundancy-aware discounting (default)",
    "bayesian":   "Sequential Bayesian log-likelihood-ratio odds updating (baseline)",
    "llm_direct": "LLM-as-judge baseline: one direct verdict call over claim+triples, no per-triple scoring/fusion",
}

# Columns for the pre-fusion per-triple scores CSV (save_scored_triples_csv /
# load_scored_triples_csv), so different fusion methods can be compared without
# re-running the LLM triple-scoring step.
SCORED_TRIPLES_CSV_FIELDS = ["claim_id", "subject", "predicate", "object", "polarity", "score", "strength", "reasoning"]

# human_eval.csv holds one AVeriTeC-style label per line (no header, no claim_id
# column) — row order corresponds to claim_id order (row i -> claim_id str(i)).
# Maps its 4-way vocabulary onto CONFIRMED/REJECTED/INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE.
HUMAN_EVAL_LABEL_MAP = {
    "supported":                          "CONFIRMED",
    "refuted":                            "REJECTED",
    "not enough evidence":                "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE",
    "conflicting evidence/cherrypicking": "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE",
}


class KGComparisonVerifier:
    """
    A class for comparing LLM performance with and without knowledge graph context.

    `mode` selects which triples files are read and how output files are named:
      - "docs":   triples matched from related documents (default)
      - "gold":   triples matched against the gold-standard KG
      - "answer": triples matched for the formula/answer-based experiment

    `fusion_method` selects how the with-KG verdict is reached:
      - "dst":        Yager's rule DST fusion (default) over per-triple LLM scores,
                       see verify_claim_dst
      - "bayesian":   Bayesian odds-updating fusion over per-triple LLM scores,
                       see verify_claim_bayesian
      - "llm_direct": LLM-as-judge baseline — skips per-triple scoring/fusion
                       entirely and asks the LLM for one verdict over claim+triples,
                       see verify_with_kg_direct
    """

    def __init__(self, llm_caller_=None, config_path=None, mode="docs", fusion_method=None):
        if mode not in TRIPLES_FILENAME_TEMPLATES:
            raise ValueError(f"Unknown mode '{mode}', expected one of {list(TRIPLES_FILENAME_TEMPLATES)}")
        self.mode = mode
        self.llm_caller = llm_caller_ if llm_caller_ is not None else LLMCaller()
        
        self._qwen_model_name = "Qwen/Qwen3-Embedding-0.6B"  # on server "Qwen/Qwen3-Embedding-4B"
        self._text_sim = None  # lazy: loaded on first call to verify_claim_dst with ≥2 triples
        self.top_k_for_relevance_filtering = 7
        self.SIM_THRESHOLD = 0.72   # unified with Qwen entity-matching threshold
        self.config = self.load_config(config_path) if config_path else {}

        # An explicit constructor arg (e.g. --fusion on the CLI) wins; otherwise
        # fall back to the config file's fusion_method, defaulting to "dst".
        self.fusion_method = fusion_method if fusion_method is not None else (self.config or {}).get("fusion_method", "dst")
        if self.fusion_method not in FUSION_METHODS:
            raise ValueError(f"Unknown fusion_method '{self.fusion_method}', expected one of {list(FUSION_METHODS)}")

        # BBA-construction norm and DST combination rule are DST-specific knobs
        # (only used when fusion_method == "dst"). Defaults reproduce the paper's
        # baseline behaviour exactly; set to 2 / "softmax" via constructor or the
        # --bba-power / --combination-rule CLI flags to enable the ablation.
        self.bba_power        = int((self.config or {}).get("bba_power", 1))
        self.combination_rule = (self.config or {}).get("combination_rule", "yager")

        if self.config is not None:
            if self.config.get("llm_name") is not None:
                if hasattr(self.llm_caller, "_set_llm_name"):
                    self.llm_caller._set_llm_name(self.config.get("llm_name"))
                elif hasattr(self.llm_caller, "_llm_name"):
                    self.llm_caller._llm_name = self.config.get("llm_name")
        filter_relevant_triples_by_nli = False
        if self.config is not None:
            filter_relevant_triples_by_nli = self._config_flag("filter_relevant_triples_by_nli", False)
        if filter_relevant_triples_by_nli:
            import triple_relatedness_evaluator
            self.nli_pipeline_model = triple_relatedness_evaluator.load_nli_model("roberta-large-mnli")
        else:
            self.nli_pipeline_model = None

        # Token encoder for _call_llm's usage tracking, cached once. tiktoken's
        # cl100k_base is a GPT-family encoding used here as a consistent ESTIMATE for
        # any model (the backend API doesn't expose real usage/billing token counts).
        try:
            import tiktoken
            self._token_encoder = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self._token_encoder = None

        # Populated fresh at the start of each run_experiment() call; None outside of
        # one, in which case _call_llm just calls the LLM without tracking anything.
        self._llm_stats = None

    def _config_flag(self, key: str, default: bool = False) -> bool:
        """
        Read a boolean-ish config value as bool, whether YAML parsed it as a native
        bool (`true`/`false`, unquoted) or a string (`"true"`/`"false"`, quoted).
        """
        value = self.config.get(key, default) if self.config else default
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() == "true"

    def _estimate_tokens(self, text: str) -> int:
        """Estimated token count for text (tiktoken cl100k_base if available, else a
        rough word-count-based fallback). Not exact API billing tokens."""
        if not text:
            return 0
        if self._token_encoder is not None:
            return len(self._token_encoder.encode(text))
        return max(1, int(len(text.split()) * 1.3))

    def _call_llm(self, prompt: str, purpose: str) -> str:
        """
        Every LLM call in this class should go through here instead of calling
        self.llm_caller.call(...) directly, so run_experiment can track call counts
        and estimated token usage per experiment (see the llm_usage report file).
        `purpose` is the calling method's name, for a per-step breakdown.
        """
        response = self.llm_caller.call(prompt)
        if self._llm_stats is not None:
            prompt_tokens     = self._estimate_tokens(prompt)
            completion_tokens = self._estimate_tokens(response)

            self._llm_stats["total_calls"] += 1
            self._llm_stats["total_prompt_tokens"] += prompt_tokens
            self._llm_stats["total_completion_tokens"] += completion_tokens

            by_purpose = self._llm_stats["by_purpose"].setdefault(
                purpose, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
            )
            by_purpose["calls"] += 1
            by_purpose["prompt_tokens"] += prompt_tokens
            by_purpose["completion_tokens"] += completion_tokens
        return response

    def load_config(self, config_path: str) -> Dict[str, Any]:
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config
        except Exception as e:
            print(f"Error loading config from {config_path}: {e}")
            return {}

    def load_claims(self, claims_dir: str) -> Dict[str, str]:
        """
        Load claims from a folder of claim_<id>.txt files (e.g. data/kg_extraction_all_v2),
        parsing the claim id out of each filename and using the file's content as the claim text.
        """
        claims = {}
        try:
            for filename in os.listdir(claims_dir):
                match = re.match(r'^claim_(\d+)\.txt$', filename)
                if not match:
                    continue
                claim_id = match.group(1)
                with open(os.path.join(claims_dir, filename), 'r') as f:
                    claims[claim_id] = f.read().strip()
            return claims
        except Exception as e:
            print(f"Error loading claims from {claims_dir}: {e}")
            return {}

    def load_answers(self, answers_dir: str) -> Dict[str, str]:
        """
        Load reference answers from a folder of expected_answer_<id>.txt files (e.g.
        data/kg_extraction_all_v2), parsing the claim id out of each filename and using
        the file's content as the answer text — mirrors load_claims.
        """
        answers = {}
        try:
            for filename in os.listdir(answers_dir):
                match = re.match(r'^expected_answer_(\d+)\.txt$', filename)
                if not match:
                    continue
                claim_id = match.group(1)
                with open(os.path.join(answers_dir, filename), 'r') as f:
                    answers[claim_id] = f.read().strip()
            return answers
        except Exception as e:
            print(f"Error loading answers from {answers_dir}: {e}")
            return {}

    def load_triples_from_nt_file(self, file_path: str) -> List[Dict[str, Any]]:
        triples = []
        try:
            with open(file_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    parts = line.split(' ', 2)
                    if len(parts) >= 3:
                        subject = parts[0]
                        predicate = parts[1]
                        obj_parts = parts[2].rsplit(' .', 1)
                        obj = obj_parts[0] if len(obj_parts) > 0 else parts[2]
                        triples.append({
                            "subject": subject,
                            "predicate": predicate,
                            "object": obj,
                        })
            return triples
        except Exception as e:
            print(f"Error loading triples from {file_path}: {e}")
            return []

    def filter_relevant_triples(self, claim: str, triples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not triples:
            return []
        if len(triples) <= 3:
            return triples

        triples_list = []

        for i, triple in enumerate(triples):
            triples_list.append(f"({triple['subject']}, {triple['predicate']}, {triple['object']})")

        print(triples_list)
        try:
            top_results = triple_relatedness_evaluator.top_k_by_informativeness_str(
                claim_triple=claim,
                evidence_triples=triples_list,
                k=self.top_k_for_relevance_filtering,
                nli_pipeline=self.nli_pipeline_model
            )
            print(f"Top {self.top_k_for_relevance_filtering} relevant triples selected by NLI model:")
            top_result_list = []
            for item in top_results:
                ev_str = item["evidence_triple"]
                top_result_list.append(ev_str)
                print(
                    f"#{item['rank']:<5} "
                    f"{ev_str:<45} "
                    f"{item['strength']:>9.3f} "
                )
            return top_result_list

        except Exception as e:
            print(f"Error in fetching triple selection: {e}")
            raise Exception(e)

    def filter_relevant_triples_by_llm(self, claim: str, triples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not triples:
            return []
        if len(triples) <= 3:
            return triples

        triples_text = ""
        for i, triple in enumerate(triples):
            triples_text += f"Triple {i+1}: ({triple['subject']}, {triple['predicate']}, {triple['object']})\n"

        prompt = f"""
        You are an expert at evaluating evidence for claims. Your task is to select the most relevant triples from a knowledge graph that can help verify a claim.
        
        Claim: {claim}
        
        Knowledge Graph Triples:
        {triples_text}
        
        Select between 3 and 10 most relevant triples that would be most useful for verifying the claim. Include triples that could either support or refute the claim to ensure a balanced analysis.
        
        Format your response as a JSON array of triple indices, like this:
        [1, 3, 5, 7, 9]
        
        Only include the JSON array in your response, nothing else.
        """

        try:
            response = self._call_llm(prompt, purpose="filter_relevant_triples_by_llm")
            json_match = re.search(r'\[\s*\d+(?:\s*,\s*\d+)*\s*\]', response, re.DOTALL)
            if json_match:
                indices = json.loads(json_match.group(0))
                indices = [idx - 1 for idx in indices if 1 <= idx <= len(triples)]
                if len(indices) < 3 and len(triples) >= 3:
                    for i in range(len(triples)):
                        if i not in indices:
                            indices.append(i)
                            if len(indices) >= 3:
                                break
                indices = indices[:10]
                return [triples[idx] for idx in indices]
            else:
                raise Exception("No JSON found")
        except Exception as e:
            print(f"Error calling LLM for triple selection: {e}")
            raise Exception("LLM call error")

    def format_triples_for_prompt(self, triples: List[Dict[str, Any]]) -> str:
        if not triples:
            return "No knowledge graph triples available."
        formatted_triples = "Knowledge Graph Triples:\n"
        for triple in triples:
            formatted_triples += f"{triple['subject']}, {triple['predicate']}, {triple['object']} .\n "
        return formatted_triples

    # ------------------------------------------------------------------
    # DST fusion — Yager's rule + redundancy-aware discounting
    # ------------------------------------------------------------------
    def verify_claim_dst(
        self,
        scored_triples: List[Dict[str, Any]],
        bba_power: int = 1,
        combination_rule: str = "yager",
    ) -> Dict[str, Any]:
        """
        Verify a claim using Dempster-Shafer Theory with configurable BBA norm
        and combination rule. Redundancy-aware Shafer discounting is always
        applied (independent of these two knobs).

        Parameters:
          bba_power: 1 (L1, linear amplitude — the paper's default; mass = |E|/2 * W)
                     or 2 (L2, energy / Fisher-information; mass = (|E|/2)² * W).
                     Under L2, N weak-support triples (|E|=1) contribute
                     total mass N·0.25·W rather than N·0.5·W, matching
                     Fisher-information additivity for independent evidence.
          combination_rule: "yager"   — Yager's rule (conflict K absorbed into
                                        ignorance); the paper's default.
                            "softmax" — after multiplicative Yager-style products
                                        s_C, s_R, s_theta are computed, normalize
                                        via softmax(log·) instead of Yager's
                                        subtractive scheme. With β=1 this reduces
                                        to L1 normalization s_./(s_C+s_R+s_theta),
                                        yielding a proper probability distribution
                                        over {C, R, NEI}. Complementary alternative
                                        to Yager: no conflict-absorption bias,
                                        but no principled ignorance channel either.

        Pipeline:
          1. Build a BBA for each triple from (E_i, W_i) under the chosen norm.
          2. Sort triples by W_i descending so the highest-reliability triple anchors fusion.
          3. Redundancy-aware Shafer discounting (independent of bba_power / combination_rule).
          4. Combine discounted BBAs under the chosen combination_rule.
          5. Assign verdict by argmax over the resulting {C, R, NEI} scores.
        """
        if bba_power not in (1, 2):
            raise ValueError(f"bba_power must be 1 or 2, got {bba_power}")
        if combination_rule not in ("yager", "softmax"):
            raise ValueError(f"combination_rule must be 'yager' or 'softmax', got {combination_rule}")
        if not scored_triples:
            return {
                "m_confirmed": 0.0,
                "m_refuted": 0.0,
                "m_ignorance": 1.0,
                "conflict": 0.0,
                "decision": "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE",
                "explanation": "No scored triples available for DST fusion."
            }

        # ── Step 1: build BBAs — L1 (linear amplitude) or L2 (energy) ────
        # L1: m ∝ amplitude × reliability   (paper default)
        # L2: m ∝ amplitude² × reliability  (Fisher-information additivity)
        # In both cases m({Θ}) absorbs the leftover, so masses sum to 1.
        bbas = []
        for td in scored_triples:
            E_i = max(-2.0, min(2.0, float(td.get("score", 0.0))))
            C_i = max(0.0,  min(1.0, float(td.get("strength", 0.5))))
            pos_amp = max(E_i,  0.0) / 2.0    # ∈ [0, 1]
            neg_amp = max(-E_i, 0.0) / 2.0    # ∈ [0, 1]
            if bba_power == 2:
                m_C = (pos_amp ** 2) * C_i
                m_R = (neg_amp ** 2) * C_i
            else:  # bba_power == 1 (linear, default)
                m_C = pos_amp * C_i
                m_R = neg_amp * C_i
            m_theta = 1.0 - m_C - m_R
            bbas.append({"m_C": m_C, "m_R": m_R, "m_theta": m_theta})

        # ── Step 2: sort by C_i descending ───────────────────────────────
        # Most reliable triple first so it is never discounted.
        paired = sorted(
            zip(scored_triples, bbas),
            key=lambda x: x[0].get("strength", 0.5),
            reverse=True
        )
        scored_triples, bbas = (list(x) for x in zip(*paired)) if paired else ([], [])

        # ── Step 3: redundancy-aware Shafer discounting ───────────────────
        def _triple_to_text(td: Dict) -> str:
            t = td.get("triple", {})
            return (
                f"{t.get('subject','')} {t.get('predicate','')} {t.get('object','')}"
                .replace("_", " ")
            )

        def _discount(bba: Dict, alpha: float) -> Dict:
            """
            Shafer's discounting operator.
            alpha = 1 → full trust (no change).
            alpha = 0 → full ignorance (triple neutralised).
            """
            return {
                "m_C":     alpha * bba["m_C"],
                "m_R":     alpha * bba["m_R"],
                "m_theta": 1.0 - alpha * (bba["m_C"] + bba["m_R"])
            }

        triple_texts   = [_triple_to_text(td) for td in scored_triples]
        discounted_bbas = [bbas[0]]   # highest-confidence triple kept as-is

        for i in range(1, len(bbas)):
            text_sim = _get_vector_sim(self._qwen_model_name)
            max_sim = max(
                text_sim.compare(triple_texts[i], triple_texts[j])
                for j in range(i)
            )
            # Clamp alpha to [0, 1] to guard against floating-point overflow
            alpha = max(0.0, 1.0 - max_sim) if max_sim > self.SIM_THRESHOLD else 1.0
            discounted_bbas.append(_discount(bbas[i], alpha))

        # ── Step 4: combine discounted BBAs ──────────────────────────────
        # Multiplicative products across triples are shared by both rules:
        #   s_C     = ∏_i (m_i({C})    + m_i({Θ}))
        #   s_R     = ∏_i (m_i({R})    + m_i({Θ}))
        #   s_theta = ∏_i  m_i({Θ})
        # They differ only in how those products are turned into a mass over
        # the frame {C, R, Θ}. See docstring for the rule semantics.
        s_C     = 1.0
        s_R     = 1.0
        s_theta = 1.0
        for bba in discounted_bbas:
            s_C     *= (bba["m_C"] + bba["m_theta"])
            s_R     *= (bba["m_R"] + bba["m_theta"])
            s_theta *= bba["m_theta"]

        K = 1.0 - s_C - s_R + s_theta   # conflict mass (Yager terminology)

        if combination_rule == "yager":
            # Yager: no division by (1 - K); K goes straight into ignorance.
            # This is the paper's default; contradictory evidence raises NEI
            # rather than artificially inflating whichever side "wins"
            # under Dempster's (1 - K)-normalisation.
            m_fused_C     = s_C - s_theta
            m_fused_R     = s_R - s_theta
            m_fused_theta = s_theta + K
        else:
            # Softmax normalisation of the raw products. At temperature β=1
            # this reduces to L1 normalisation over (s_C, s_R, s_theta),
            # yielding a proper probability distribution over {C, R, NEI}.
            # Unlike Yager, softmax has no conflict-absorbing bias — every
            # unit of s_theta gets the same "vote weight" as a unit of s_C
            # or s_R rather than being augmented by the leftover K.
            # Guard against total-mass = 0 (empty triples) with a fallback
            # to pure ignorance.
            total = s_C + s_R + s_theta
            if total <= 1e-12:
                m_fused_C, m_fused_R, m_fused_theta = 0.0, 0.0, 1.0
            else:
                m_fused_C     = s_C     / total
                m_fused_R     = s_R     / total
                m_fused_theta = s_theta / total

        # ── Step 5: verdict by argmax — no tuned threshold ───────────────
        v_C   = m_fused_C
        v_R   = m_fused_R
        v_NEI = m_fused_theta            # already contains K

        if   v_C >= v_R and v_C >= v_NEI:  decision = "CONFIRMED"
        elif v_R >= v_C and v_R >= v_NEI:  decision = "REJECTED"
        else:                               decision = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"

        explanation = self._generate_dst_explanation(
            m_fused_C, m_fused_R, m_fused_theta, K, decision, scored_triples
        )
        return {
            "m_confirmed": m_fused_C,
            "m_refuted":   m_fused_R,
            "m_ignorance": m_fused_theta,
            "conflict":    K,
            "decision":    decision,
            "explanation": explanation,
        }

    def _generate_dst_explanation(
        self,
        m_C: float,
        m_R: float,
        m_theta: float,
        K: float,
        decision: str,
        scored_triples: List[Dict[str, Any]],
    ) -> str:
        lines = []
        lines.append("[DST Evidential Opinion Fusion — Yager's rule]\n")
        lines.append(f"  Fused belief in Confirmed  m({{C}})   = {m_C:.4f}\n")
        lines.append(f"  Fused belief in Refuted    m({{R}})   = {m_R:.4f}\n")
        lines.append(f"  Ignorance mass             m({{C,R}}) = {m_theta:.4f}  (includes conflict K)\n")
        lines.append(f"  Conflict mass              K         = {K:.4f}\n\n")

        if decision == "CONFIRMED":
            lines.append("Decision: CONFIRMED\n\n")
        elif decision == "REJECTED":
            lines.append("Decision: REJECTED\n\n")
        else:
            lines.append("Decision: INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE  (high uncertainty or conflict)\n\n")

        lines.append("Individual triple contributions (sorted by strength desc):\n")
        for i, td in enumerate(scored_triples[:6]):
            triple = td["triple"]
            E_i   = td.get("score", 0.0)
            C_i   = td.get("strength", 0.5)
            m_C_i     = (max(E_i,  0.0) / 2.0) * C_i
            m_R_i     = (max(-E_i, 0.0) / 2.0) * C_i
            m_theta_i = 1.0 - m_C_i - m_R_i
            lines.append(
                f"  {i+1}. ({triple['subject']}, {triple['predicate']}, {triple['object']})\n"
                f"      polarity={td.get('polarity','?')}, score={E_i:.1f}, strength={C_i:.2f} "
                f"→ m(C)={m_C_i:.3f}, m(R)={m_R_i:.3f}, m(Θ)={m_theta_i:.3f}\n"
            )
            if "source" in triple:
                lines.append(f"      Source: {triple['source']}\n")

        return "".join(lines)

    # ------------------------------------------------------------------
    # Bayesian baseline — sequential log-likelihood-ratio odds updating
    # ------------------------------------------------------------------
    def verify_claim_bayesian(self, scored_triples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Verify a claim using sequential Bayesian updating of the odds that the
        claim is true, ported from the claim_verifier_baysian_baseline.py
        baseline. Kept as an alternative to verify_claim_dst so the two fusion
        strategies can be compared on the same scored triples.

        Each triple contributes a likelihood ratio exp(score * strength); the
        prior odds (0.5 / 0.5 = 1.0) are multiplied by every likelihood ratio
        in turn, and the resulting posterior odds are converted back to a
        posterior probability to decide CONFIRMED (>0.8) / REJECTED (<0.2) /
        INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE (otherwise).
        """
        prior_probability = 0.5
        if not scored_triples:
            return {
                "prior_probability": prior_probability,
                "posterior_probability": prior_probability,
                "decision": "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE",
                "explanation": "No scored triples available for Bayesian fusion.",
            }

        prior_odds = prior_probability / (1 - prior_probability)
        posterior_odds = prior_odds

        for triple_data in scored_triples:
            score = triple_data.get("score", 0.0)
            strength = triple_data.get("strength", 0.5)
            log_likelihood_ratio = score * strength
            likelihood_ratio = math.exp(log_likelihood_ratio)

            triple_data["likelihood_ratio"] = likelihood_ratio
            triple_data["log_likelihood_ratio"] = log_likelihood_ratio

            posterior_odds *= likelihood_ratio

        posterior_probability = posterior_odds / (1 + posterior_odds)

        if posterior_probability > 0.8:
            decision = "CONFIRMED"
        elif posterior_probability < 0.2:
            decision = "REJECTED"
        else:
            decision = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"

        sorted_triples = sorted(scored_triples, key=lambda x: abs(x["log_likelihood_ratio"]), reverse=True)
        explanation = self._generate_bayesian_explanation(
            prior_probability, posterior_probability, decision, sorted_triples
        )

        return {
            "prior_probability":     prior_probability,
            "posterior_probability": posterior_probability,
            "decision":              decision,
            "explanation":           explanation,
        }

    def _generate_bayesian_explanation(
        self,
        prior_probability: float,
        posterior_probability: float,
        decision: str,
        sorted_triples: List[Dict[str, Any]],
    ) -> str:
        lines = [f"Starting with a prior probability of {prior_probability * 100:.1f}% that the claim is true, "
                 f"after considering all evidence, the probability is now {posterior_probability * 100:.1f}%.\n\n"]

        if decision == "CONFIRMED":
            lines.append("Decision: CONFIRMED (>80% probability)\n\n")
        elif decision == "REJECTED":
            lines.append("Decision: REJECTED (<20% probability)\n\n")
        else:
            lines.append("Decision: INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE (20-80% probability)\n\n")

        lines.append("Evidence contributions (sorted by influence desc):\n")
        for i, td in enumerate(sorted_triples[:6]):
            log_lr = td["log_likelihood_ratio"]
            if abs(log_lr) < 0.01:
                continue
            triple = td["triple"]
            if log_lr > 0:
                relation = "supports"
            elif log_lr < 0:
                relation = "refutes"
            else:
                relation = "is neutral for"
            lines.append(
                f"  {i+1}. ({triple['subject']}, {triple['predicate']}, {triple['object']}) "
                f"- {relation} the claim (strength: {abs(log_lr):.2f})\n"
            )
            if "source" in triple:
                lines.append(f"      Source: {triple['source']}\n")

        return "".join(lines)

    def fuse_scored_triples(self, scored_triples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Run the currently selected fusion_method (dst or bayesian) over already-scored
        triples. Exposed directly so scores loaded via load_scored_triples_csv can be
        re-fused under a different fusion_method without re-scoring triples via the LLM.
        """
        if self.fusion_method == "bayesian":
            return self.verify_claim_bayesian(scored_triples)
        if self.fusion_method == "dst":
            return self.verify_claim_dst(
                scored_triples,
                bba_power=self.bba_power,
                combination_rule=self.combination_rule,
            )
        raise ValueError(
            f"fuse_scored_triples doesn't support fusion_method='{self.fusion_method}' — "
            "llm_direct calls the LLM directly on claim+triples via verify_with_kg_direct "
            "and has no per-triple scores to fuse."
        )

    def verify_scored_triples(
        self,
        scored_triples: List[Dict[str, Any]],
        analysis: str = "",
        stepped_analysis: str = "",
        full_response: str = "",
    ) -> Dict[str, Any]:
        """
        Fuse already-scored triples into a verdict, in the same output shape as
        verify_with_kg. This is the entry point for comparing fusion methods against
        stored scores (see load_scored_triples_csv) without re-scoring triples.
        """
        verification_result = self.fuse_scored_triples(scored_triples)
        combined_analysis = (analysis + "\n\n" if analysis else "") + verification_result["explanation"]
        if stepped_analysis:
            combined_analysis += "\n\nStepped Analysis:\n" + stepped_analysis

        return {
            "analysis":            combined_analysis,
            "scored_triples":      scored_triples,
            "verification_result": verification_result,
            "verdict":             verification_result["decision"],
            "full_response":       full_response,
        }

    def save_scored_triples_csv(self, scores_by_claim: Dict[str, List[Dict[str, Any]]], scores_file: str) -> None:
        """
        Persist per-triple polarity/score/strength (pre-fusion) to CSV, so different
        fusion methods can be compared later via load_scored_triples_csv +
        verify_scored_triples without re-scoring triples through the LLM.
        """
        out_dir = os.path.dirname(scores_file)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(scores_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=SCORED_TRIPLES_CSV_FIELDS)
            writer.writeheader()
            for claim_id, scored_triples in scores_by_claim.items():
                for td in scored_triples:
                    triple = td.get("triple", {})
                    writer.writerow({
                        "claim_id":  claim_id,
                        "subject":   triple.get("subject", ""),
                        "predicate": triple.get("predicate", ""),
                        "object":    triple.get("object", ""),
                        "polarity":  td.get("polarity", "NEUTRAL"),
                        "score":     td.get("score", 0.0),
                        "strength":  td.get("strength", 0.5),
                        "reasoning": td.get("reasoning", ""),
                    })

    def load_scored_triples_csv(self, scores_file: str) -> Dict[str, List[Dict[str, Any]]]:
        """
        Load per-triple scores previously written by save_scored_triples_csv, keyed by
        claim_id, ready to hand to verify_scored_triples / fuse_scored_triples.
        """
        scores_by_claim: Dict[str, List[Dict[str, Any]]] = {}
        try:
            with open(scores_file, 'r', newline='') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    claim_id = row["claim_id"]
                    scored_triple = {
                        "triple": {
                            "subject":   row.get("subject", ""),
                            "predicate": row.get("predicate", ""),
                            "object":    row.get("object", ""),
                        },
                        "polarity":  row.get("polarity", "NEUTRAL"),
                        "score":     float(row.get("score") or 0.0),
                        "strength":  float(row.get("strength") or 0.5),
                        "reasoning": row.get("reasoning", ""),
                    }
                    scores_by_claim.setdefault(claim_id, []).append(scored_triple)
        except Exception as e:
            print(f"Error loading scored triples from {scores_file}: {e}")
        return scores_by_claim

    def save_scored_ew_json(self, scores_by_claim: Dict[str, List[Dict[str, Any]]], json_path: str) -> None:
        """
        Write a lightweight JSON cache of just (E_i=score, W_i=strength) per retrieved
        triple, keyed by claim_id, as a sibling of the full save_scored_triples_csv
        output. Meant for offline ablation across fusion baselines (dst/bayesian/...)
        without re-invoking the LLM: the full CSV remains the source of truth (it also
        has polarity/reasoning/subject/predicate/object), this is a smaller derived
        view for scripts that only care about the two numeric scores.
        """
        out_dir = os.path.dirname(json_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        cache = {
            claim_id: [
                {
                    "subject":   td.get("triple", {}).get("subject", ""),
                    "predicate": td.get("triple", {}).get("predicate", ""),
                    "object":    td.get("triple", {}).get("object", ""),
                    "E": td.get("score", 0.0),
                    "W": td.get("strength", 0.5),
                }
                for td in scored_triples
            ]
            for claim_id, scored_triples in scores_by_claim.items()
        }
        with open(json_path, 'w') as f:
            json.dump(cache, f, indent=2)

    def load_scored_ew_json(self, json_path: str) -> Dict[str, List[Dict[str, Any]]]:
        """Load a (E_i, W_i) cache previously written by save_scored_ew_json."""
        try:
            with open(json_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading E/W score cache from {json_path}: {e}")
            return {}

    def _select_triples_for_prompt(self, claim: str, triples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Shared triple-selection step used before formatting triples into any prompt."""
        if self._config_flag("filter_relevant_triples_by_nli") and self.nli_pipeline_model is not None:
            return self.filter_relevant_triples(claim, triples)
        if self._config_flag("filter_relevant_triples_by_llm"):
            return self.filter_relevant_triples_by_llm(claim, triples)
        return triples

    def verify_with_kg_direct(self, claim: str, triples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        LLM-as-judge baseline: give the LLM the same (filtered) triples used for
        per-triple scoring, plus the claim, and ask it to judge CONFIRMED / REJECTED /
        INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE directly in a single call — no per-triple scoring, no
        DST/Bayesian fusion. Used when fusion_method == "llm_direct".
        """
        filtered_triples = self._select_triples_for_prompt(claim, triples)
        formatted_triples = self.format_triples_for_prompt(filtered_triples)

        prompt = f"""
        You are an expert at evaluating evidence for claims. Your task is to judge whether a claim
        is true or false based on the knowledge graph triples below.

        Claim: {claim}

        Reference knowledge graph:
        {formatted_triples}

        Based on this evidence as a whole, determine if the claim is CONFIRMED, REJECTED, or if the
        evidence is conflicting or insufficient to decide (INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE).

        Format your response as follows:

        Analysis:
        [Your analysis of how the evidence as a whole relates to the claim]

        Verdict: [CONFIRMED/REJECTED/INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE]
        """

        try:
            response = self._call_llm(prompt, purpose="verify_with_kg_direct")
            analysis = ""
            verdict  = "ERROR"

            if "Analysis:" in response and "Verdict:" in response:
                analysis = response.split("Analysis:")[1].split("Verdict:")[0].strip()

            if "Verdict:" in response:
                verdict_line = response.split("Verdict:")[1].split("\n")[0].strip().upper()
                if "CONFIRMED"             in verdict_line: verdict = "CONFIRMED"
                elif "REJECTED"            in verdict_line: verdict = "REJECTED"
                elif "INSUFFICIENT_EVIDENCE" in verdict_line: verdict = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"
                elif "CONFLICTING_EVIDENCE"  in verdict_line: verdict = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"

            return {
                "analysis":            analysis,
                "scored_triples":      [],
                "verification_result": {"decision": verdict, "explanation": analysis},
                "verdict":             verdict,
                "full_response":       response,
            }

        except Exception as e:
            print(f"Error calling LLM for direct KG verdict: {e}")
            return {
                "analysis":            "Error occurred during analysis.",
                "scored_triples":      [],
                "verification_result": {"decision": "ERROR", "explanation": f"An error occurred: {str(e)}"},
                "verdict":             "ERROR",
                "full_response":       "",
            }

    def score_triples_with_kg(self, claim: str, triples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Score each triple's polarity/strength toward the claim via one LLM call.
        Split out from verify_with_kg so the (expensive) scoring step can be run once,
        persisted with save_scored_triples_csv, and re-fused later under different
        fusion methods without paying for the LLM call again.
        """
        filtered_triples = self._select_triples_for_prompt(claim, triples)

        formatted_triples = self.format_triples_for_prompt(filtered_triples)

        prompt = f"""
        You are an expert at evaluating evidence for claims. Your task is to determine if knowledge graph triples support or refute a claim.
        
        Claim: {claim}
        
        Reference knowledge graph:
        {formatted_triples}
        
        For each triple, analyze whether it supports or refutes the claim. Classify each triple as one of:
        - SUPPORTS_directly: The triple provides direct evidence that strongly supports the claim (polarity score: 2)
        - SUPPORTS_but_indirectly: The triple provides indirect evidence that partially supports the claim (polarity score: 1)
        - NEUTRAL: The triple neither supports nor refutes the claim (polarity score: 0)
        - REFUTES_but_indirectly: The triple provides indirect evidence that partially refutes the claim (polarity score: -1)
        - REFUTES_directly: The triple provides direct evidence that strongly refutes the claim (polarity score: -2)
        Score is polarity score as defined above between -2 and 2.
        Additionally, provide a strength level between 0 and 1 indicating how strongly it supports or refutes the claim (1 = very strongly, 0 = weakly).
        
        Format your response as follows:
        
        Analysis:
        [Your analysis of how each triple relates to the claim]
        
        Triple 1:
        Classification: [CLASSIFICATION]
        Score: [SCORE]
        Strength: [STRENGTH]
        
        Triple 2:
        Classification: [CLASSIFICATION]
        Score: [SCORE]
        Strength: [STRENGTH]
        
        ... and so on for each triple.
        """

        try:
            response = self._call_llm(prompt, purpose="score_triples_with_kg")

            analysis        = ""
            stepped_analysis = ""
            scored_triples  = []

            if "Analysis:" in response and "Triple" in response:
                analysis = response.split("Analysis:")[1].split("Triple")[0].strip()
            elif "Analysis:" in response:
                analysis = response.split("Analysis:")[1].strip()

            triple_sections = re.findall(r'Triple \d+:(.*?)(?=Triple \d+:|$)', response, re.DOTALL)

            for i, section in enumerate(triple_sections):
                if i >= len(filtered_triples):
                    break

                classification = "NEUTRAL"
                score          = 0.0
                strength       = 0.5

                class_match = re.search(r'Classification:\s*(.*?)(?:\n|$)', section)
                if class_match:
                    classification = class_match.group(1).strip()

                score_match = re.search(r'Score:\s*([-+]?[0-9.-]+)', section)
                if score_match:
                    try:
                        score = float(score_match.group(1))
                    except ValueError:
                        pass

                strength_match = re.search(r'Strength:\s*([-+]?\d*\.\d+|\d+)', section)
                if strength_match:
                    try:
                        strength = float(strength_match.group(1))
                    except ValueError:
                        pass

                scored_triple = {
                    "triple":    filtered_triples[i],
                    "polarity":  classification,
                    "score":     score,
                    "strength":  strength,
                    "reasoning": section.strip()
                }
                stepped_analysis += f"Triple {i+1}: score={score}, strength={strength}, section={section.strip()}\n"
                scored_triples.append(scored_triple)

            return {
                "analysis":         analysis,
                "scored_triples":   scored_triples,
                "stepped_analysis": stepped_analysis,
                "full_response":    response,
            }

        except Exception as e:
            print(f"Error calling LLM for verification with KG: {e}")
            return {
                "analysis":         "Error occurred during analysis.",
                "scored_triples":   [],
                "stepped_analysis": "",
                "full_response":    "",
            }

    def verify_with_kg(self, claim: str, triples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Score triples via the LLM (score_triples_with_kg) and fuse them into a verdict
        (verify_scored_triples) in one call. Prefer calling the two steps separately
        when you want to persist scores for reuse across fusion methods.

        If fusion_method == "llm_direct", per-triple scoring/fusion is skipped
        entirely in favor of a single LLM-as-judge verdict (verify_with_kg_direct).
        """
        if self.fusion_method == "llm_direct":
            return self.verify_with_kg_direct(claim, triples)

        scoring = self.score_triples_with_kg(claim, triples)
        return self.verify_scored_triples(
            scoring["scored_triples"],
            analysis=scoring["analysis"],
            stepped_analysis=scoring["stepped_analysis"],
            full_response=scoring["full_response"],
        )

    def get_answer_verdict(self, claim: str, answer: str) -> Dict[str, Any]:
        print(f"Getting answer verdict for claim: {claim}")
        prompt = f"""
        You are an expert at evaluating claims based on reference facts. Your task is to determine if a claim is true or false based on provided reference answer.
        
        Claim: {claim}
        
        Reference Answer: {answer}

        Given the claim and Answer, determine if the claim is true, false, or if the Reference answer is insufficient to make a CONFIRMED/REJECTED deduction.
        
        Format your response as follows:
        
        Analysis:
        [Your analysis of the claim based on your knowledge]
        
        Verdict: [CONFIRMED/REJECTED/INSUFFICIENT_EVIDENCE]
        """
        try:
            response = self._call_llm(prompt, purpose="get_answer_verdict")
            analysis = ""
            verdict  = "ERROR"

            if "Analysis:" in response and "Verdict:" in response:
                analysis = response.split("Analysis:")[1].split("Verdict:")[0].strip()

            if "Verdict:" in response:
                verdict_line = response.split("Verdict:")[1].split("\n")[0].strip().upper()
                if "CONFIRMED"             in verdict_line: verdict = "CONFIRMED"
                elif "REJECTED"            in verdict_line: verdict = "REJECTED"
                elif "INSUFFICIENT_EVIDENCE" in verdict_line: verdict = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"
                elif "CONFLICTING_EVIDENCE" in verdict_line: verdict = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"

            return {"analysis": analysis, "verdict": verdict, "full_response": response}

        except Exception as e:
            print(f"Error calling LLM for answer verdict: {e}")
            return {"analysis": "Error occurred.", "verdict": "ERROR", "full_response": ""}

    def verify_without_kg(self, claim: str) -> Dict[str, Any]:
        prompt = f"""
        You are an expert at evaluating claims. Your task is to determine if a claim is true or false based on your knowledge.
        
        Claim: {claim}
        
        Based on your knowledge, determine if the claim is true, false, or if you don't have enough information.
        
        Format your response as follows:
        
        Verdict: [CONFIRMED/REJECTED/INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE]
        """
        try:
            response = self._call_llm(prompt, purpose="verify_without_kg")
            analysis = ""
            verdict  = "ERROR"

            if "Analysis:" in response and "Verdict:" in response:
                analysis = response.split("Analysis:")[1].split("Verdict:")[0].strip()

            if "Verdict:" in response:
                verdict_line = response.split("Verdict:")[1].split("\n")[0].strip().upper()
                if "CONFIRMED"             in verdict_line: verdict = "CONFIRMED"
                elif "REJECTED"            in verdict_line: verdict = "REJECTED"
                elif "INSUFFICIENT_EVIDENCE" in verdict_line: verdict = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"
                elif "CONFLICTING_EVIDENCE" in verdict_line: verdict = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"


            return {"analysis": analysis, "verdict": verdict, "full_response": response}

        except Exception as e:
            print(f"Error calling LLM for verification without KG: {e}")
            return {"analysis": "Error occurred.", "verdict": "ERROR", "full_response": ""}

    def compare_with_answer(self, result: Dict[str, Any], answer_verdict: str) -> Dict[str, Any]:
        # Deterministic cross-check alongside the LLM's nuanced judgment below --
        # this is the ONLY place in the pipeline that asks an LLM to judge verdict
        # equality (elsewhere it's plain `==` on already-canonical verdict strings),
        # so both are logged/saved side by side (see run_experiment) for comparison.
        direct_match = str(result.get("verdict", "")).strip().upper() == str(answer_verdict).strip().upper()

        prompt = f"""
        You are an expert at evaluating the accuracy of claim verification systems. Your task is to determine if a system's verdict matches the correct answer.
        
        System's Verdict: {result["verdict"]}
        
        Correct reference Verdict: {answer_verdict}
        
        Determine if the system's verdict matches the correct answer. Consider the nuances in the language and the overall meaning, not just exact word matches.
        
        The Correct answer is one of "CONFIRMED" "REJECTED" or "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE".
        Format your response as follows:
        Accuracy: [0 indicating the verdicts do not match, 1 indicating they match]
        """
        try:
            response = self._call_llm(prompt, purpose="compare_with_answer")
            accuracy = 0.0

            if "Accuracy:" in response:
                accuracy_line = response.split("Accuracy:")[1].split("\n")[0].strip()
                try:
                    accuracy = float(accuracy_line)
                except ValueError:
                    accuracy_match = re.search(r'(\d+\.\d+|\d+)', accuracy_line)
                    if accuracy_match:
                        accuracy = float(accuracy_match.group(1))

            return {"accuracy": accuracy, "direct_match": direct_match, "full_response": response}

        except Exception as e:
            print(f"Error calling LLM for comparison: {e}")
            return {"accuracy": 0, "direct_match": direct_match, "explanation": str(e), "full_response": ""}

    def run_experiment(
        self,
        config_path: str,
        use_stored_scores: Optional[bool] = None,
        scores_file: Optional[str] = None,
        output_dir: Optional[str] = None,
        topics: Optional[str] = None,
        without_kg_cache_file: Optional[str] = None,
        with_kg_llm_direct_cache_file: Optional[str] = None,
    ):
        config = self.load_config(config_path)
        if not config:
            print(f"Error loading config from {config_path}")
            return

        claims_dir   = config.get("source_triples_dir") or config.get("claims_dir")
        # Reference answers (expected_answer_<id>.txt) live alongside claims by default;
        # answers_dir/answers_file override for setups where they're in a different folder.
        answers_dir  = config.get("answers_dir") or config.get("answers_file") or claims_dir
        triples_dir  = config.get("triples_dir") or config.get("matched_triples_dir")
        # An explicit constructor/CLI arg wins over the config's output_dir — lets you
        # write a rerun's results/report/stats elsewhere without editing the config
        # (e.g. reusing --scores-file from a different output_dir's prior run).
        output_dir   = output_dir or config.get("output_dir")
        # Same precedence rule for topics: an explicit constructor/CLI arg wins
        # over the config's "topics", so you can restrict a run to a small subset
        # (e.g. "0-19") for smoke tests without editing YAML.
        topics_str   = topics if topics is not None else config.get("topics")
        max_triples  = config.get("max_triples")

        # An explicit constructor/CLI arg wins over the config's use_stored_scores/scores_file.
        if use_stored_scores is None:
            use_stored_scores = str(config.get("use_stored_scores", False)).strip().lower() in ("true", "1", "yes")
        scores_file = scores_file or config.get("scores_file") or os.path.join(output_dir, f"scored_triples_{self.mode}.csv")

        if use_stored_scores and self.fusion_method == "llm_direct":
            print("use_stored_scores is incompatible with fusion_method='llm_direct' — "
                  "llm_direct asks the LLM for one verdict over claim+triples directly and has "
                  "no per-triple scores to reuse.")
            return

        # Load human evaluations if available. human_eval.csv has no header and no
        # claim_id column — it's one AVeriTeC-style label per line, in claim_id order.
        # human_eval_data is keyed by the SAME string claim_id used everywhere else
        # (row i -> claim_id str(i)), with values normalized to our CONFIRMED/REJECTED/
        # INSUFFICIENT_EVIDENCE vocabulary via HUMAN_EVAL_LABEL_MAP.
        # human_eval_file config key overrides the default <output_dir>/human_eval.csv
        # lookup — the file doesn't have to live inside output_dir (and, on disk here,
        # never has: it lives at src/pipeline/m3_fact_check/human_eval.csv).
        human_eval_file = config.get("human_eval_file") or os.path.join(output_dir, "human_eval.csv")
        human_eval_data = {}
        if os.path.exists(human_eval_file):
            print(f"Found human evaluation file: {human_eval_file}")
            try:
                with open(human_eval_file, 'r', newline='') as f:
                    for i, row in enumerate(csv.reader(f)):
                        if not row or not row[0].strip():
                            continue
                        raw_label = row[0].strip()
                        normalized = HUMAN_EVAL_LABEL_MAP.get(raw_label.lower())
                        if normalized is None:
                            print(f"  Unrecognized human-eval label '{raw_label}' at row {i}, skipping")
                            continue
                        human_eval_data[str(i)] = normalized
                print(f"Loaded {len(human_eval_data)} human evaluations")
            except Exception as e:
                print(f"Error loading human evaluation file: {e}")
        else:
            print(f"No human evaluation file found at {human_eval_file} — "
                  f"vs. human_verdict stats will show 0 claims with a label.")

        # Parse topics range
        topics_range = []
        if topics_str:
            if '-' in topics_str:
                start, end = map(int, topics_str.split('-'))
                topics_range = list(range(start, end + 1))
            else:
                topics_range = [int(t) for t in topics_str.split(',')]

        os.makedirs(output_dir, exist_ok=True)

        claims  = self.load_claims(claims_dir)
        answers = self.load_answers(answers_dir)

        if not claims:
            print(f"No claims found in {claims_dir}")
            return
        if not answers:
            print(f"No answers found in {answers_dir}")
            return

        # Claims we expect to evaluate: the requested topics range if given, else
        # whatever claim/answer files were actually found. Anything expected but
        # missing a claim file is recorded as skipped right away — it never enters
        # `claims`, so the main loop below would otherwise never see it at all.
        if topics_range:
            expected_ids = sorted({str(i) for i in topics_range}, key=int)
        else:
            expected_ids = sorted(set(claims.keys()) | set(answers.keys()), key=int)

        skipped_claims: Dict[str, str] = {}
        execution_report = []
        for cid in expected_ids:
            if cid not in claims:
                skipped_claims[cid] = "missing claim file"
                execution_report.append(f"Claim {cid}: SKIPPED - missing claim file")

        if topics_range:
            claims  = {k: v for k, v in claims.items()  if int(k) in topics_range}
            answers = {k: v for k, v in answers.items() if int(k) in topics_range}

        stored_scores_by_claim = {}
        if use_stored_scores:
            stored_scores_by_claim = self.load_scored_triples_csv(scores_file)
            if not stored_scores_by_claim:
                print(f"use_stored_scores is set but no scores could be loaded from {scores_file}")
                return
            print(f"Loaded stored scores for {len(stored_scores_by_claim)} claims from {scores_file}")
            execution_report.append(f"Loaded stored scores for {len(stored_scores_by_claim)} claims from {scores_file}")

        scores_by_claim = {}
        results         = {}
        start_time      = time.time()

        # Reset per-experiment LLM call/token tracking (see _call_llm). Fresh for
        # every run_experiment() call, even if this verifier instance is reused.
        self._llm_stats = {"total_calls": 0, "total_prompt_tokens": 0, "total_completion_tokens": 0, "by_purpose": {}}

        # ------------------------------------------------------------------
        # LLM-verdict caches — persistent across runs, save one LLM call per
        # claim (verify_without_kg) or per (claim, mode) tuple (verify_with_kg
        # under fusion_method=llm_direct) each time a run reuses the same
        # claim id. Same JSON schema as answer_verdicts.json — one entry per
        # claim id, keyed by string id, with the extracted verdict, the
        # source text (claim for both caches), model name and timestamp.
        #
        # If the caller doesn't pass cache files, we skip loading/saving
        # entirely — completely backwards compatible with the pre-cache flow.
        # ------------------------------------------------------------------
        without_kg_cache: Dict[str, Dict[str, Any]] = {}
        if without_kg_cache_file and os.path.exists(without_kg_cache_file):
            try:
                with open(without_kg_cache_file) as f:
                    without_kg_cache = json.load(f)
                print(f"Loaded without_kg verdicts for {len(without_kg_cache)} claims from {without_kg_cache_file}")
                execution_report.append(f"Loaded without_kg verdicts for {len(without_kg_cache)} claims from {without_kg_cache_file}")
            except Exception as e:
                print(f"Warning: could not load without_kg cache {without_kg_cache_file}: {e}")

        with_kg_llm_direct_cache: Dict[str, Dict[str, Any]] = {}
        if with_kg_llm_direct_cache_file and os.path.exists(with_kg_llm_direct_cache_file):
            try:
                with open(with_kg_llm_direct_cache_file) as f:
                    with_kg_llm_direct_cache = json.load(f)
                print(f"Loaded with_kg (llm_direct) verdicts for {len(with_kg_llm_direct_cache)} claims from {with_kg_llm_direct_cache_file}")
                execution_report.append(f"Loaded with_kg (llm_direct) verdicts for {len(with_kg_llm_direct_cache)} claims from {with_kg_llm_direct_cache_file}")
            except Exception as e:
                print(f"Warning: could not load with_kg cache {with_kg_llm_direct_cache_file}: {e}")

        def _save_cache_to_disk(cache: Dict, path: Optional[str]) -> None:
            if not path:
                return
            try:
                os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                with open(path, "w") as f:
                    json.dump(cache, f, indent=2, sort_keys=True)
            except Exception as e:
                print(f"Warning: could not save cache to {path}: {e}")

        # Output paths are decided up front (not after the loop) so every checkpoint
        # write during the run reuses the SAME filenames rather than each one getting
        # its own end-of-run timestamp -- the point is one, progressively more complete
        # set of files you can inspect (or recover from) at any time, including mid-crash.
        timestamp     = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file  = os.path.join(output_dir, f"kg_comparison_result_{self.mode}_{self.fusion_method}_{timestamp}.csv")
        report_file   = os.path.join(output_dir, f"kg_comparison_report_{self.mode}_{self.fusion_method}_{timestamp}.txt")
        stats_file    = os.path.join(output_dir, f"kg_comparison_stats_{self.mode}_{self.fusion_method}_{timestamp}.txt")
        skipped_file  = os.path.join(output_dir, f"kg_comparison_skipped_{self.mode}_{self.fusion_method}_{timestamp}.csv")
        llm_usage_file = os.path.join(output_dir, f"kg_comparison_llm_usage_{self.mode}_{self.fusion_method}_{timestamp}.txt")

        result_fieldnames = [
            'claim_id', 'claim', 'answer', 'answer_verdict', 'human_verdict',
            'without_kg_verdict', 'with_kg_verdict',
            'with_kg_explanation', 'logical_explanation',
            'without_kg_vs_answer_is_correct', 'with_kg_vs_answer_is_correct',
            'without_kg_vs_human_is_correct', 'with_kg_vs_human_is_correct',
            'without_kg_llm_accuracy', 'with_kg_llm_accuracy',
            'without_kg_direct_match', 'with_kg_direct_match',
            'without_kg_llm_agrees_with_direct', 'with_kg_llm_agrees_with_direct',
            'kg_helps', 'kg_helps_direct'
        ]

        def _write_checkpoint(is_final: bool):
            """
            Write results/report/stats/skipped (+ scores, if scoring fresh) to disk from
            whatever has been accumulated so far. Called after every claim, not just once
            at the end, so a crash (LLM timeout, network drop, unhandled exception, a hard
            kill) leaves the last checkpoint's files as a real, inspectable snapshot instead
            of nothing at all.
            """
            total_expected  = len(expected_ids)
            total_evaluated = len(results)
            total_skipped   = len(skipped_claims)
            skipped_pct     = (total_skipped / total_expected * 100) if total_expected > 0 else 0
            skipped_by_reason = Counter(reason.split(":")[0] for reason in skipped_claims.values())

            kg_helps_count = sum(1 for r in results.values() if r.get("kg_helps", False))
            kg_helps_pct   = (kg_helps_count / total_evaluated * 100) if total_evaluated > 0 else 0

            # Same "does with-KG beat without-KG" question, but using the deterministic
            # direct_match instead of compare_with_answer's LLM-judged accuracy -- lets
            # you see how much the LLM's nuanced judgment changes this vs. plain string
            # equality (see compare_with_answer).
            kg_helps_direct_count = sum(1 for r in results.values() if r.get("kg_helps_direct", False))
            kg_helps_direct_pct   = (kg_helps_direct_count / total_evaluated * 100) if total_evaluated > 0 else 0

            # Agreement rate between compare_with_answer's LLM judgment and the
            # deterministic direct_match, per comparison call (with-KG and without-KG
            # each contribute one row/observation per evaluated claim). This is the
            # number that answers "is compare_with_answer's non-determinism actually a
            # source of run-to-run drift, or not": >=95% means it mostly isn't.
            with_kg_agree_count    = sum(1 for r in results.values() if r.get("with_kg_llm_agrees_with_direct", False))
            without_kg_agree_count = sum(1 for r in results.values() if r.get("without_kg_llm_agrees_with_direct", False))
            total_comparisons = total_evaluated * 2
            total_agree       = with_kg_agree_count + without_kg_agree_count
            agreement_rate_pct        = (total_agree / total_comparisons * 100) if total_comparisons > 0 else 0
            with_kg_agreement_pct    = (with_kg_agree_count    / total_evaluated * 100) if total_evaluated > 0 else 0
            without_kg_agreement_pct = (without_kg_agree_count / total_evaluated * 100) if total_evaluated > 0 else 0

            with_kg_correct    = sum(1 for r in results.values() if r["with_kg_vs_answer_is_correct"])
            without_kg_correct = sum(1 for r in results.values() if r["without_kg_vs_answer_is_correct"])
            with_kg_pct        = (with_kg_correct    / total_evaluated * 100) if total_evaluated > 0 else 0
            without_kg_pct     = (without_kg_correct / total_evaluated * 100) if total_evaluated > 0 else 0

            results_with_human       = {k: v for k, v in results.items()
                                         if v["with_kg_vs_human_is_correct"] is not None}
            total_with_human         = len(results_with_human)
            with_kg_human_correct    = sum(1 for r in results_with_human.values() if r["with_kg_vs_human_is_correct"])
            without_kg_human_correct = sum(1 for r in results_with_human.values() if r["without_kg_vs_human_is_correct"])
            with_kg_human_pct        = (with_kg_human_correct    / total_with_human * 100) if total_with_human > 0 else 0
            without_kg_human_pct     = (without_kg_human_correct / total_with_human * 100) if total_with_human > 0 else 0

            claim_ids_int = [int(cid) for cid in expected_ids] if expected_ids else [0]
            claim_range   = f"{min(claim_ids_int)}-{max(claim_ids_int)}"

            attempted = total_evaluated + total_skipped
            status_line = ("RUN STATUS: COMPLETE" if is_final else
                            f"RUN STATUS: IN PROGRESS -- checkpoint after {attempted}/{total_expected} claims attempted")

            stats_report = [
                "STATISTICS SUMMARY",
                "=================",
                status_line,
                f"Elapsed time: {time.time() - start_time:.2f} seconds",
                f"Claim ID range: {claim_range}",
                f"Claims expected: {total_expected}",
                f"Claims evaluated: {total_evaluated}",
                f"Claims skipped/errored: {total_skipped} ({skipped_pct:.2f}%)",
            ]
            if use_stored_scores:
                stats_report.append(f"Scores loaded from: {scores_file} ({len(stored_scores_by_claim)} claims)")
            elif scores_by_claim:
                ew_json_file = os.path.splitext(scores_file)[0] + ".json"
                stats_report.append(f"Scores saved to: {scores_file} (+ {ew_json_file})")
            for reason, count in sorted(skipped_by_reason.items(), key=lambda kv: -kv[1]):
                stats_report.append(f"  - {reason}: {count}")
            stats_report += [
                f"Percentage correct WITHOUT KG (vs. answer_verdict): {without_kg_pct:.2f}%",
                f"Percentage correct WITH KG    (vs. answer_verdict): {with_kg_pct:.2f}%",
                f"Number of evaluated claims with a human_eval.csv label: {total_with_human} (out of {total_evaluated} evaluated)",
                f"Percentage correct WITHOUT KG (vs. human_verdict):  {without_kg_human_pct:.2f}%",
                f"Percentage correct WITH KG    (vs. human_verdict):  {with_kg_human_pct:.2f}%",
                f"KG helps (LLM-judged accuracy)  in {kg_helps_count}/{total_evaluated} evaluated claims ({kg_helps_pct:.2f}%)",
                f"KG helps (direct verdict match) in {kg_helps_direct_count}/{total_evaluated} evaluated claims ({kg_helps_direct_pct:.2f}%)",
                f"LLM-vs-direct agreement rate (compare_with_answer): {agreement_rate_pct:.2f}% "
                f"({total_agree}/{total_comparisons} comparisons)",
                f"  - with-KG comparisons:    {with_kg_agreement_pct:.2f}% ({with_kg_agree_count}/{total_evaluated})",
                f"  - without-KG comparisons: {without_kg_agreement_pct:.2f}% ({without_kg_agree_count}/{total_evaluated})",
                (f"  -> >=95%: compare_with_answer's LLM judgment is NOT a significant source "
                 f"of run-to-run drift" if agreement_rate_pct >= 95 else
                 f"  -> <95%: compare_with_answer's LLM judgment COULD be contributing "
                 f"meaningfully to run-to-run drift"),
            ]

            # LLM call-count / token-usage summary (see _call_llm). Written to its own
            # report file, recomputed fresh on every checkpoint just like stats_report.
            #
            # The paper reports token cost per pipeline: GBF's fusion-based reasoning
            # is a fundamentally different cost profile from the LLM-as-judge baseline
            # (one direct call vs. one-per-triple scoring calls). We split the totals
            # into two disjoint groups so the paper's cost table can quote them
            # separately without mental arithmetic:
            #
            #   LLM-AS-JUDGE PURPOSES  — the direct-verdict call issued only when
            #                            fusion_method == "llm_direct". Absent from
            #                            every GBF/Bayesian/Dempster run.
            #   OTHER PURPOSES         — everything else in the pipeline: per-triple
            #                            scoring, filtering, without-KG verdict,
            #                            reference-verdict extraction, LLM-judged
            #                            answer comparison.
            stats = self._llm_stats
            LLM_AS_JUDGE_PURPOSES = {"verify_with_kg_direct"}

            def _sum_group(purposes):
                calls = sum(p["calls"] for name, p in stats["by_purpose"].items() if name in purposes)
                pt    = sum(p["prompt_tokens"] for name, p in stats["by_purpose"].items() if name in purposes)
                ct    = sum(p["completion_tokens"] for name, p in stats["by_purpose"].items() if name in purposes)
                return calls, pt, ct

            j_calls, j_prompt, j_completion = _sum_group(LLM_AS_JUDGE_PURPOSES)
            all_purposes = set(stats["by_purpose"].keys())
            other_purposes = all_purposes - LLM_AS_JUDGE_PURPOSES
            o_calls, o_prompt, o_completion = _sum_group(other_purposes)

            total_llm_tokens = stats["total_prompt_tokens"] + stats["total_completion_tokens"]

            llm_usage_report = [
                "LLM USAGE SUMMARY",
                "=================",
                status_line,
                f"Elapsed time: {time.time() - start_time:.2f} seconds",
                f"Total LLM calls: {stats['total_calls']}",
                f"Total tokens (estimated): {total_llm_tokens}  "
                f"(prompt: {stats['total_prompt_tokens']}, completion: {stats['total_completion_tokens']})",
                "Token counts are ESTIMATES (tiktoken cl100k_base applied locally to prompt/response "
                "text) -- not exact API billing tokens, since the backend doesn't expose real usage.",
                "",
                # New disjoint split — matches the paper's cost table decomposition.
                "By group (disjoint):",
                f"  LLM-as-judge (fusion_method=llm_direct only):",
                f"    calls={j_calls:<6}  prompt_tokens={j_prompt:<8}  "
                f"completion_tokens={j_completion:<8}  total_tokens={j_prompt + j_completion}",
                f"  Everything else (score/filter/without-KG/reference/compare):",
                f"    calls={o_calls:<6}  prompt_tokens={o_prompt:<8}  "
                f"completion_tokens={o_completion:<8}  total_tokens={o_prompt + o_completion}",
                "",
                "By purpose (detailed):",
            ]
            for purpose, p_stats in sorted(stats["by_purpose"].items(), key=lambda kv: -kv[1]["calls"]):
                p_total = p_stats["prompt_tokens"] + p_stats["completion_tokens"]
                group_tag = " [llm_as_judge]" if purpose in LLM_AS_JUDGE_PURPOSES else ""
                llm_usage_report.append(
                    f"  {purpose:<28} calls={p_stats['calls']:<6} "
                    f"prompt_tokens={p_stats['prompt_tokens']:<8} "
                    f"completion_tokens={p_stats['completion_tokens']:<8} "
                    f"total_tokens={p_total}{group_tag}"
                )

            if not use_stored_scores and scores_by_claim:
                self.save_scored_triples_csv(scores_by_claim, scores_file)
                ew_json_file = os.path.splitext(scores_file)[0] + ".json"
                self.save_scored_ew_json(scores_by_claim, ew_json_file)

            # Compose report.txt fresh each time from the (permanently growing) execution
            # log plus a fresh stats/skipped snapshot, without mutating execution_report
            # itself -- so repeated checkpoints never duplicate the summary.
            report_lines = list(execution_report)
            report_lines.append("\n" + "\n".join(stats_report))
            if skipped_claims:
                report_lines.append("\nSkipped claims:")
                for cid in sorted(skipped_claims.keys(), key=int):
                    report_lines.append(f"  {cid}: {skipped_claims[cid]}")

            with open(results_file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=result_fieldnames)
                writer.writeheader()
                for claim_id, result in results.items():
                    writer.writerow({
                        'claim_id':                          claim_id,
                        'claim':                             result['claim'],
                        'answer':                            result['answer'],
                        'answer_verdict':                    result.get('answer_verdict', 'ERROR'),
                        'human_verdict':                     result.get('human_verdict', ''),
                        'without_kg_verdict':                result.get('without_kg_verdict', 'ERROR'),
                        'with_kg_verdict':                   result.get('with_kg_verdict', 'ERROR'),
                        'with_kg_explanation':                result.get('with_kg_explanation', 'ERROR'),
                        'logical_explanation':                result.get('logical_explanation', ''),
                        'without_kg_vs_answer_is_correct':    result.get('without_kg_vs_answer_is_correct', 'ERROR'),
                        'with_kg_vs_answer_is_correct':       result.get('with_kg_vs_answer_is_correct', 'ERROR'),
                        'without_kg_vs_human_is_correct':     result.get('without_kg_vs_human_is_correct', ''),
                        'with_kg_vs_human_is_correct':        result.get('with_kg_vs_human_is_correct', ''),
                        'without_kg_llm_accuracy':            result.get('without_kg_llm_accuracy', ''),
                        'with_kg_llm_accuracy':               result.get('with_kg_llm_accuracy', ''),
                        'without_kg_direct_match':            result.get('without_kg_direct_match', ''),
                        'with_kg_direct_match':               result.get('with_kg_direct_match', ''),
                        'without_kg_llm_agrees_with_direct':  result.get('without_kg_llm_agrees_with_direct', ''),
                        'with_kg_llm_agrees_with_direct':     result.get('with_kg_llm_agrees_with_direct', ''),
                        'kg_helps':                           result['kg_helps'],
                        'kg_helps_direct':                    result.get('kg_helps_direct', '')
                    })

            with open(report_file, 'w') as f:
                f.write("\n".join(report_lines))
            with open(stats_file, 'w') as f:
                f.write("\n".join(stats_report))
            with open(skipped_file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['claim_id', 'reason'])
                writer.writeheader()
                for cid in sorted(skipped_claims.keys(), key=int):
                    writer.writerow({'claim_id': cid, 'reason': skipped_claims[cid]})
            with open(llm_usage_file, 'w') as f:
                f.write("\n".join(llm_usage_report))

            if is_final:
                print(f"Results saved to {results_file}")
                print(f"Report  saved to {report_file}")
                print(f"Stats   saved to {stats_file}")
                print(f"Skipped claims ({total_skipped}) saved to {skipped_file}")
                print(f"LLM usage ({stats['total_calls']} calls, ~{total_llm_tokens} tokens) saved to {llm_usage_file}")

        for claim_id, claim_text in claims.items():
            try:
                print(f"Processing claim {claim_id}: {claim_text}")
                execution_report.append(f"Claim {claim_id}: {claim_text}")

                answer = answers.get(claim_id, None)
                if answer is None:
                    print(f"No answer found for claim {claim_id}, skipping")
                    execution_report.append("  Skipped: missing answer file")
                    skipped_claims[claim_id] = "missing answer file"
                    continue

                answer_        = self.get_answer_verdict(claim_text, answer)
                answer_verdict = answer_['verdict']
                print(f"Answer verdict: {answer_verdict}")

                # human_verdict is the real human-eval label for this claim, if any (None
                # otherwise) — kept separate from answer_verdict (the LLM's own judgment of
                # claim vs. reference answer) so both can be compared against independently.
                human_verdict = human_eval_data.get(claim_id)
                if human_verdict is not None:
                    execution_report.append(f"  Human evaluation verdict: {human_verdict}")

                if use_stored_scores:
                    stored_triples_for_claim = stored_scores_by_claim.get(claim_id)
                    if not stored_triples_for_claim:
                        print(f"No stored scores found for claim {claim_id}")
                        execution_report.append("  Skipped: missing stored scores")
                        skipped_claims[claim_id] = "missing stored scores"
                        continue
                else:
                    triples_filename = TRIPLES_FILENAME_TEMPLATES[self.mode].format(claim_id=claim_id)
                    triples_file = os.path.join(triples_dir, triples_filename)

                    if not os.path.exists(triples_file):
                        print(f"No triples file found for claim {claim_id}")
                        execution_report.append("  Skipped: missing triples file")
                        skipped_claims[claim_id] = "missing triples file"
                        continue

                    triples = self.load_triples_from_nt_file(triples_file)

                    if not triples:
                        print(f"No triples found in {triples_file}")
                        execution_report.append("  Skipped: empty triples file")
                        skipped_claims[claim_id] = "empty triples file"
                        continue

                    if max_triples and len(triples) > max_triples:
                        print(f"Limiting to {max_triples} triples out of {len(triples)}")
                        execution_report.append(f"  Limiting to {max_triples} triples out of {len(triples)}")
                        triples = triples[:max_triples]

                # ── with KG ──────────────────────────────────────────────────
                try:
                    if use_stored_scores:
                        with_kg_result = self.verify_scored_triples(stored_triples_for_claim)
                    else:
                        # llm_direct is a pure-LLM verdict on (claim + raw triples),
                        # so it's the only fusion whose "with_kg" result is an LLM
                        # call that can be reused across identical (claim, mode)
                        # tuples. The DST / Bayesian / etc. paths *score* triples
                        # per-run (LLM per-triple, produces per_triple_scores that
                        # are already cached via --scores-file), so we don't touch
                        # them here — they already reuse cached scores when
                        # use_stored_scores is set.
                        cache_key = str(claim_id)
                        cached_entry = (
                            with_kg_llm_direct_cache.get(cache_key)
                            if self.fusion_method == "llm_direct" else None
                        )
                        if cached_entry is not None:
                            # verify_with_kg_direct's canonical output shape:
                            # {"verdict": ..., "analysis": ..., "scored_triples": []}
                            with_kg_result = {
                                "verdict":         cached_entry["verdict"],
                                "analysis":        cached_entry.get("analysis", ""),
                                "scored_triples":  [],
                            }
                            print(f"With KG verdict (cached, llm_direct): {with_kg_result['verdict']}")
                        else:
                            with_kg_result = self.verify_with_kg(claim_text, triples)
                            if self.fusion_method == "llm_direct":
                                with_kg_llm_direct_cache[cache_key] = {
                                    "verdict":   with_kg_result["verdict"],
                                    "analysis":  with_kg_result.get("analysis", ""),
                                    "claim":     claim_text,
                                    "model":     getattr(self, "llm_name", ""),
                                    "timestamp": datetime.now().isoformat(),
                                }
                        if with_kg_result["scored_triples"]:
                            # llm_direct produces no per-triple scores; nothing to persist for it.
                            scores_by_claim[claim_id] = with_kg_result["scored_triples"]

                    selected_analysis = with_kg_result['analysis']
                    print(f"With KG verdict: {with_kg_result['verdict']}")
                    execution_report.append(f"  With KG - Verdict: {with_kg_result['verdict']}")

                    with_kg_comparison = self.compare_with_answer(with_kg_result, answer_verdict)
                    execution_report.append(
                        f"  With KG - LLM Accuracy: {with_kg_comparison['accuracy']:.2f}  "
                        f"Direct Match (verdict.strip().upper() == answer_verdict.strip().upper()): {with_kg_comparison['direct_match']}"
                    )

                except Exception as e:
                    print(f"Error verifying claim {claim_id} with KG: {e}")
                    execution_report.append(f"  Skipped: with-KG verification error: {e}")
                    skipped_claims[claim_id] = f"with-KG error: {e}"
                    continue

                # ── without KG ───────────────────────────────────────────────
                try:
                    # without_kg is purely (claim -> verdict) — no triples, no
                    # mode dependence. One LLM call per unique claim id; every
                    # ablation with the same claim id gets the same answer, so
                    # the cache is safe across modes and fusion methods.
                    cache_key = str(claim_id)
                    cached_entry = without_kg_cache.get(cache_key)
                    if cached_entry is not None:
                        without_kg_result = {
                            "verdict":   cached_entry["verdict"],
                            "analysis":  cached_entry.get("analysis", ""),
                        }
                        print(f"Without KG verdict (cached): {without_kg_result['verdict']}")
                    else:
                        without_kg_result = self.verify_without_kg(claim_text)
                        without_kg_cache[cache_key] = {
                            "verdict":   without_kg_result["verdict"],
                            "analysis":  without_kg_result.get("analysis", ""),
                            "claim":     claim_text,
                            "model":     getattr(self, "llm_name", ""),
                            "timestamp": datetime.now().isoformat(),
                        }
                        print(f"Without KG verdict: {without_kg_result['verdict']}")
                    execution_report.append(f"  Without KG - Verdict: {without_kg_result['verdict']}")

                    without_kg_comparison = self.compare_with_answer(without_kg_result, answer_verdict)
                    execution_report.append(
                        f"  Without KG - LLM Accuracy: {without_kg_comparison['accuracy']:.2f}  "
                        f"Direct Match (verdict.strip().upper() == answer_verdict.strip().upper()): {without_kg_comparison['direct_match']}"
                    )

                except Exception as e:
                    print(f"Error verifying claim {claim_id} without KG: {e}")
                    execution_report.append(f"  Skipped: without-KG verification error: {e}")
                    skipped_claims[claim_id] = f"without-KG error: {e}"
                    continue

                # ── correctness flags — both ground truths, tracked independently ──
                with_kg_vs_answer_is_correct    = with_kg_result["verdict"]    == answer_verdict
                without_kg_vs_answer_is_correct = without_kg_result["verdict"] == answer_verdict

                with_kg_vs_human_is_correct    = (with_kg_result["verdict"]    == human_verdict) if human_verdict is not None else None
                without_kg_vs_human_is_correct = (without_kg_result["verdict"] == human_verdict) if human_verdict is not None else None

                # kg_helps: LLM-judged nuanced accuracy comparison (compare_with_answer).
                # kg_helps_direct: same comparison but using the deterministic direct_match
                # instead -- lets you see how much the LLM's "nuance" judgment changes the
                # answer versus plain string equality.
                kg_helps        = with_kg_comparison["accuracy"] > without_kg_comparison["accuracy"]
                kg_helps_direct = with_kg_comparison["direct_match"] and not without_kg_comparison["direct_match"]

                # Per-row agreement between compare_with_answer's LLM judgment and the
                # deterministic direct_match, for the aggregate agreement-rate stat below.
                # accuracy is asked of the LLM as 0 or 1; >=0.5 treats it as a match/no-match
                # call so a slightly malformed response (e.g. "0.7") still resolves sanely.
                with_kg_llm_agrees_with_direct    = (with_kg_comparison["accuracy"]    >= 0.5) == with_kg_comparison["direct_match"]
                without_kg_llm_agrees_with_direct = (without_kg_comparison["accuracy"] >= 0.5) == without_kg_comparison["direct_match"]

                results[claim_id] = {
                    "claim":                         claim_text,
                    "answer":                        answer,
                    "answer_verdict":                answer_verdict,
                    "human_verdict":                 human_verdict if human_verdict is not None else "",
                    "with_kg_verdict":               with_kg_result["verdict"],
                    "without_kg_verdict":            without_kg_result["verdict"],
                    "with_kg_vs_answer_is_correct":  with_kg_vs_answer_is_correct,
                    "without_kg_vs_answer_is_correct": without_kg_vs_answer_is_correct,
                    "with_kg_vs_human_is_correct":   with_kg_vs_human_is_correct,
                    "without_kg_vs_human_is_correct": without_kg_vs_human_is_correct,
                    "with_kg_llm_accuracy":          with_kg_comparison["accuracy"],
                    "without_kg_llm_accuracy":       without_kg_comparison["accuracy"],
                    "with_kg_direct_match":          with_kg_comparison["direct_match"],
                    "without_kg_direct_match":       without_kg_comparison["direct_match"],
                    "kg_helps":                      kg_helps,
                    "kg_helps_direct":               kg_helps_direct,
                    "with_kg_llm_agrees_with_direct":    with_kg_llm_agrees_with_direct,
                    "without_kg_llm_agrees_with_direct": without_kg_llm_agrees_with_direct,
                    "with_kg_explanation":           selected_analysis,
                    "logical_explanation":           with_kg_result.get("verification_result", {}).get("explanation", "")
                }
            finally:
                # Runs after every claim regardless of how it exited (continue, normal
                # completion, or an exception) -- see _write_checkpoint's docstring.
                _write_checkpoint(is_final=False)
                # Persist LLM caches on the same cadence so a crash mid-run
                # never loses the calls we've already paid for.
                _save_cache_to_disk(without_kg_cache, without_kg_cache_file)
                _save_cache_to_disk(with_kg_llm_direct_cache, with_kg_llm_direct_cache_file)

        _write_checkpoint(is_final=True)
        _save_cache_to_disk(without_kg_cache, without_kg_cache_file)
        _save_cache_to_disk(with_kg_llm_direct_cache, with_kg_llm_direct_cache_file)

        return results, execution_report


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run the KG comparison experiment")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--mode", type=str, default="docs", choices=list(TRIPLES_FILENAME_TEMPLATES),
                        help="Which triples/output naming convention to use")
    parser.add_argument("--fusion", type=str, default="dst", choices=list(FUSION_METHODS),
                        help="Evidence fusion method: 'dst' (Yager's rule, default) or 'bayesian' (baseline)")
    parser.add_argument("--use-stored-scores", action="store_true",
                        help="Skip LLM triple scoring; fuse scores previously saved to --scores-file / scores_file")
    parser.add_argument("--scores-file", type=str, default=None,
                        help="Scored-triples CSV to read (with --use-stored-scores) or write to; "
                             "defaults to <output_dir>/scored_triples_<mode>.csv. A sibling "
                             "<same-name>.json cache with just the (E_i, W_i) scores is always "
                             "written alongside it too")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Where to write results/report/stats (and scored_triples_<mode>.csv/.json, "
                             "unless --scores-file points elsewhere); overrides the config's output_dir")
    parser.add_argument("--topics", type=str, default=None,
                        help="Claim id subset to process, overriding the config's 'topics'. "
                             "Range like '0-19' (inclusive) or comma-separated list like '0,1,5,10'. "
                             "Useful for smoke-testing on a handful of claims without editing YAML.")
    parser.add_argument("--without-kg-cache", type=str, default=None,
                        help="JSON file caching verify_without_kg verdicts keyed by claim id. "
                             "verify_without_kg is one LLM call per claim and mode-independent, "
                             "so a single cache is safe to reuse across every ablation and every "
                             "retrieval mode. Loaded on start; written after every claim.")
    parser.add_argument("--with-kg-cache", type=str, default=None,
                        help="JSON file caching verify_with_kg_direct verdicts keyed by claim id, "
                             "used only when --fusion=llm_direct. Because llm_direct's LLM sees "
                             "the raw triples (mode-dependent input), you should give a DIFFERENT "
                             "cache file per mode. Ignored by non-llm_direct fusion methods.")
    parser.add_argument("--bba-power", type=int, default=1, choices=[1, 2],
                        help="BBA construction norm (DST fusion only): 1 = L1 linear (paper default; "
                             "mass = |E|/2 * W), 2 = L2 energy/Fisher (mass = (|E|/2)^2 * W). "
                             "L2 enforces Fisher-information additivity for independent evidence.")
    parser.add_argument("--combination-rule", type=str, default="yager", choices=["yager", "softmax"],
                        help="DST combination rule: 'yager' (paper default; absorbs conflict K into "
                             "ignorance) or 'softmax' (L1-normalise the raw s_C/s_R/s_theta products "
                             "into a proper probability distribution over {C, R, NEI}). Only affects "
                             "--fusion=dst.")
    args = parser.parse_args()
    verifier = KGComparisonVerifier(config_path=args.config, mode=args.mode, fusion_method=args.fusion)
    verifier.bba_power        = args.bba_power
    verifier.combination_rule = args.combination_rule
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