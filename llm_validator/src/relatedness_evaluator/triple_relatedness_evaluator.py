
# NLI-based Triple Relatedness Evaluator
#
# Uses roberta-large-mnli (trained on entailment, contradiction, neutral) to evaluate
# the relatedness of an evidence triple to a claim triple, in terms of:
#   - entailment   (the evidence supports the claim)
#   - contradiction (the evidence contradicts the claim)
#   - neutrality   (the evidence is unrelated / neither supports nor contradicts)
#
# Input:
#   claim_triple    : (head, relation, tail) concatenated as a string
#   evidence_triple : (head, relation, tail) concatenated as a string
#
# Output:
#   Polarity  = (Pe - Pc) # removed sign() to preserve magnitude of support/contradiction
#               +1  if the evidence entails   the claim  (Pe > Pc)
#               -1  if the evidence contradicts the claim (Pc > Pe)
#                0  if neutral / tied
#   Strength  = max(Pe, Pc)
#               confidence of the support or contradiction
#
# Notation:
#   Pe = P(entailment)
#   Pc = P(contradiction)
#   Pn = P(neutral)
#
#   Strength(t) = max(Pe, Pc)
#   Polarity(t) = (Pe - Pc)

from typing import Tuple, Dict
import math


###############################################################################
# MODEL LOADING
###############################################################################

def load_nli_model(model_name: str = "roberta-large-mnli"):
    """
    Load the HuggingFace NLI pipeline for the given model.

    Args:
        model_name: HuggingFace model identifier.
                    Default: 'roberta-large-mnli'
                    (trained on MNLI: entailment / contradiction / neutral)

    Returns:
        A transformers zero-shot-classification (or text-classification) pipeline.
    """
    from transformers import pipeline

    # roberta-large-mnli exposes three labels: ENTAILMENT, CONTRADICTION, NEUTRAL
    nli_pipeline = pipeline(
        task="text-classification",
        model=model_name,
        top_k=None,          # return scores for all labels
        device=-1            # -1 = CPU; set to 0 for GPU
    )
    return nli_pipeline


###############################################################################
# TRIPLE → STRING CONVERSION
###############################################################################

def triple_to_string(head: str, relation: str, tail: str) -> str:
    """
    Concatenate a (head, relation, tail) triple into a natural-language-like string.

    Example:
        ("Barack Obama", "born_in", "Hawaii")
        → "Barack Obama born in Hawaii"

    Args:
        head     : subject entity
        relation : predicate / relation label
        tail     : object entity

    Returns:
        A single string representing the triple.
    """
    # Replace underscores with spaces for more natural phrasing
    relation_text = relation.replace("_", " ")
    return f"{head} {relation_text} {tail}"


###############################################################################
# CORE NLI SCORING
###############################################################################

def score_triple_relatedness(
    claim_triple: Tuple[str, str, str],
    evidence_triple: Tuple[str, str, str],
    nli_pipeline=None,
    model_name: str = "roberta-large-mnli"
) -> Dict[str, float]:
    """
    Evaluate the relatedness of an evidence triple to a claim triple using NLI.

    The claim triple is treated as the *premise* and the evidence triple as the
    *hypothesis* fed into the NLI model.

    NLI probabilities:
        Pe = P(entailment)    – evidence supports the claim
        Pc = P(contradiction) – evidence contradicts the claim
        Pn = P(neutral)       – evidence is unrelated

    Derived scores:
        Strength(t) = max(Pe, Pc)
            Confidence of the support or contradiction signal.

        Polarity(t) = (Pe - Pc) # removed sign() to preserve magnitude of support/contradiction
            +1  → evidence supports   the claim  (Pe > Pc)
            -1  → evidence contradicts the claim  (Pc > Pe)
             0  → neutral / tied                  (Pe == Pc)

    Args:
        claim_triple    : (head, relation, tail) of the claim
        evidence_triple : (head, relation, tail) of the evidence
        nli_pipeline    : pre-loaded transformers pipeline (optional).
                          If None, the model is loaded from `model_name`.
        model_name      : HuggingFace model name used when nli_pipeline is None.

    Returns:
        A dict with keys:
            'Pe'       – P(entailment)
            'Pc'       – P(contradiction)
            'Pn'       – P(neutral)
            'strength' – max(Pe, Pc)
            'polarity' – (Pe - Pc)  ∈ (-1, 0, +1)
    """
    # ── 1. Load model if not provided ────────────────────────────────────────
    if nli_pipeline is None:
        nli_pipeline = load_nli_model(model_name)

    # ── 2. Convert triples to strings ────────────────────────────────────────
    premise    = triple_to_string(*claim_triple)
    hypothesis = triple_to_string(*evidence_triple)

    # ── 3. Run NLI model ─────────────────────────────────────────────────────
    # roberta-large-mnli returns labels: ENTAILMENT, CONTRADICTION, NEUTRAL
    raw_output = nli_pipeline(f"{premise} [SEP] {hypothesis}")

    # raw_output is a list of lists (top_k=None):  [[{label, score}, ...]]
    label_scores = raw_output[0] if isinstance(raw_output[0], list) else raw_output

    # ── 4. Extract Pe, Pc, Pn ────────────────────────────────────────────────
    Pe = 0.0
    Pc = 0.0
    Pn = 0.0

    for item in label_scores:
        label = item["label"].upper()
        score = float(item["score"])
        if label == "ENTAILMENT":
            Pe = score
        elif label == "CONTRADICTION":
            Pc = score
        elif label == "NEUTRAL":
            Pn = score

    # ── 5. Compute Strength and Polarity ─────────────────────────────────────
    # Strength(t) = max(Pe, Pc)
    strength = max(Pe, Pc)

    # Polarity(t) = (Pe - Pc) # removed sign() to preserve magnitude of support/contradiction
    diff = Pe - Pc
    #if diff > 0:
    #    polarity = 1
    #elif diff < 0:
    #    polarity = -1
    #else:
    #    polarity = 0
    polarity = diff

    return {
        "Pe":       Pe,
        "Pc":       Pc,
        "Pn":       Pn,
        "strength": strength,   # max(Pe, Pc)
        "polarity": polarity    # sign(Pe - Pc)
    }


def score_triple_relatedness_str(
    claim_triple: str ,# Tuple[str, str, str],
    evidence_triple: str, # Tuple[str, str, str],
    nli_pipeline=None,
    model_name: str = "roberta-large-mnli"
) -> Dict[str, float]:
    """
    Evaluate the relatedness of an evidence triple to a claim triple using NLI.

    The claim triple is treated as the *premise* and the evidence triple as the
    *hypothesis* fed into the NLI model.

    NLI probabilities:
        Pe = P(entailment)    – evidence supports the claim
        Pc = P(contradiction) – evidence contradicts the claim
        Pn = P(neutral)       – evidence is unrelated

    Derived scores:
        Strength(t) = max(Pe, Pc)
            Confidence of the support or contradiction signal.

        Polarity(t) = (Pe - Pc) # removed sign() to preserve magnitude of support/contradiction
            +1  → evidence supports   the claim  (Pe > Pc)
            -1  → evidence contradicts the claim  (Pc > Pe)
             0  → neutral / tied                  (Pe == Pc)

    Args:
        claim_triple    : (head, relation, tail) of the claim
        evidence_triple : (head, relation, tail) of the evidence
        nli_pipeline    : pre-loaded transformers pipeline (optional).
                          If None, the model is loaded from `model_name`.
        model_name      : HuggingFace model name used when nli_pipeline is None.

    Returns:
        A dict with keys:
            'Pe'       – P(entailment)
            'Pc'       – P(contradiction)
            'Pn'       – P(neutral)
            'strength' – max(Pe, Pc)
            'polarity' – (Pe - Pc)  ∈ (-1, 0, +1)
    """
    # ── 1. Load model if not provided ────────────────────────────────────────
    if nli_pipeline is None:
        nli_pipeline = load_nli_model(model_name)

    # ── 2. Convert triples to strings ────────────────────────────────────────
    premise    = claim_triple # triple_to_string(*claim_triple)
    hypothesis = evidence_triple# triple_to_string(*evidence_triple)

    # ── 3. Run NLI model ─────────────────────────────────────────────────────
    # roberta-large-mnli returns labels: ENTAILMENT, CONTRADICTION, NEUTRAL
    raw_output = nli_pipeline(f"{premise} [SEP] {hypothesis}")

    # raw_output is a list of lists (top_k=None):  [[{label, score}, ...]]
    label_scores = raw_output[0] if isinstance(raw_output[0], list) else raw_output

    # ── 4. Extract Pe, Pc, Pn ────────────────────────────────────────────────
    Pe = 0.0
    Pc = 0.0
    Pn = 0.0

    for item in label_scores:
        label = item["label"].upper()
        score = float(item["score"])
        if label == "ENTAILMENT":
            Pe = score
        elif label == "CONTRADICTION":
            Pc = score
        elif label == "NEUTRAL":
            Pn = score

    # ── 5. Compute Strength and Polarity ─────────────────────────────────────
    # Strength(t) = max(Pe, Pc)
    strength = max(Pe, Pc)

    # Polarity(t) = (Pe - Pc) # removed sign() to preserve magnitude of support/contradiction
    diff = Pe - Pc
    #if diff > 0:
    #    polarity = 1
    #elif diff < 0:
    #    polarity = -1
    #else:
    #    polarity = 0
    polarity = diff

    return {
        "Pe":       Pe,
        "Pc":       Pc,
        "Pn":       Pn,
        "strength": strength,   # max(Pe, Pc)
        "polarity": polarity    # sign(Pe - Pc)
    }

###############################################################################
# BATCH EVALUATION
###############################################################################

def evaluate_evidence_triples(
    claim_triple: Tuple[str, str, str],
    evidence_triples: list,
    nli_pipeline=None,
    model_name: str = "microsoft/deberta-v3-large-mnli" 
) -> list:
    """
    Evaluate a list of evidence triples against a single claim triple.

    Args:
        claim_triple     : (head, relation, tail) of the claim
        evidence_triples : list of (head, relation, tail) evidence triples
        nli_pipeline     : pre-loaded transformers pipeline (optional)
        model_name       : HuggingFace model name used when nli_pipeline is None

    Returns:
        A list of result dicts, one per evidence triple, each containing:
            'evidence_triple' – the input triple
            'Pe'              – P(entailment)
            'Pc'              – P(contradiction)
            'Pn'              – P(neutral)
            'informativeness' – max(Pe, Pc)
            'polarity'        – sign(Pe - Pc)
    """
    # Load model once for all triples
    if nli_pipeline is None:
        nli_pipeline = load_nli_model(model_name)

    results = []
    for ev_triple in evidence_triples:
        scores = score_triple_relatedness(
            claim_triple=claim_triple,
            evidence_triple=ev_triple,
            nli_pipeline=nli_pipeline
        )
        scores["evidence_triple"] = ev_triple
        results.append(scores)

    return results


def evaluate_evidence_triples_str(
    claim_triple: str,
    evidence_triples: list,
    nli_pipeline=None,
    model_name: str = "microsoft/deberta-v3-large-mnli" 
) -> list:
    """
    Evaluate a list of evidence triples against a single claim triple.

    Args:
        claim_triple     : (head, relation, tail) of the claim
        evidence_triples : list of (head, relation, tail) evidence triples
        nli_pipeline     : pre-loaded transformers pipeline (optional)
        model_name       : HuggingFace model name used when nli_pipeline is None

    Returns:
        A list of result dicts, one per evidence triple, each containing:
            'evidence_triple' – the input triple
            'Pe'              – P(entailment)
            'Pc'              – P(contradiction)
            'Pn'              – P(neutral)
            'informativeness' – max(Pe, Pc)
            'polarity'        – sign(Pe - Pc)
    """
    # Load model once for all triples
    if nli_pipeline is None:
        nli_pipeline = load_nli_model(model_name)

    results = []
    for ev_triple in evidence_triples:
        scores = score_triple_relatedness_str(
            claim_triple=claim_triple,
            evidence_triple=ev_triple,
            nli_pipeline=nli_pipeline
        )
        scores["evidence_triple"] = ev_triple
        results.append(scores)

    return results
###############################################################################
# TOP-K RANKING BY STRENGTH
###############################################################################

def top_k_by_informativeness(
    claim_triple: Tuple[str, str, str],
    evidence_triples: list,
    k: int = 3,
    nli_pipeline=None,
    model_name: str = "roberta-large-mnli"
) -> list:
    """
    Score all evidence triples against the claim triple and return the top-k
    triples ranked by descending Strength(t) = max(Pe, Pc).

    Triples with higher strength have a stronger NLI signal (either strong
    support or strong contradiction) and are therefore the most informative
    for claim verification.

    Args:
        claim_triple     : (head, relation, tail) of the claim
        evidence_triples : list of (head, relation, tail) evidence triples
        k                : number of top triples to return (default: 3)
        nli_pipeline     : pre-loaded transformers pipeline (optional)
        model_name       : HuggingFace model name used when nli_pipeline is None

    Returns:
        A list of up to k result dicts sorted by 'strength' descending.
        Each dict contains:
            'evidence_triple' – the input triple
            'Pe'              – P(entailment)
            'Pc'              – P(contradiction)
            'Pn'              – P(neutral)
            'strength'        – max(Pe, Pc)   ← ranking key
            'polarity'        – sign(Pe - Pc)
            'rank'            – rank position (1 = strongest)
    """
    # Load model once
    if nli_pipeline is None:
        nli_pipeline = load_nli_model(model_name)

    # Score all evidence triples
    all_results = evaluate_evidence_triples(
        claim_triple=claim_triple,
        evidence_triples=evidence_triples,
        nli_pipeline=nli_pipeline
    )

    # Sort by strength descending
    ranked = sorted(all_results, key=lambda r: r["strength"], reverse=True)

    # Attach rank and return top-k
    top_k = ranked[:k]
    for i, item in enumerate(top_k):
        item["rank"] = i + 1

    return top_k


def top_k_by_informativeness_str(
    claim_triple: str,
    evidence_triples: list,
    k: int = 3,
    nli_pipeline=None,
    model_name: str = "roberta-large-mnli"
) -> list:
    """
    Score all evidence triples against the claim triple and return the top-k
    triples ranked by descending Strength(t) = max(Pe, Pc).

    Triples with higher strength have a stronger NLI signal (either strong
    support or strong contradiction) and are therefore the most informative
    for claim verification.

    Args:
        claim_triple     : (head, relation, tail) of the claim
        evidence_triples : list of (head, relation, tail) evidence triples
        k                : number of top triples to return (default: 3)
        nli_pipeline     : pre-loaded transformers pipeline (optional)
        model_name       : HuggingFace model name used when nli_pipeline is None

    Returns:
        A list of up to k result dicts sorted by 'strength' descending.
        Each dict contains:
            'evidence_triple' – the input triple
            'Pe'              – P(entailment)
            'Pc'              – P(contradiction)
            'Pn'              – P(neutral)
            'strength'        – max(Pe, Pc)   ← ranking key
            'polarity'        – sign(Pe - Pc)
            'rank'            – rank position (1 = strongest)
    """
    # Load model once
    if nli_pipeline is None:
        nli_pipeline = load_nli_model(model_name)

    # Score all evidence triples
    all_results = evaluate_evidence_triples_str(
        claim_triple=claim_triple,
        evidence_triples=evidence_triples,
        nli_pipeline=nli_pipeline
    )

    # Sort by strength descending
    ranked = sorted(all_results, key=lambda r: r["strength"], reverse=True)

    # Attach rank and return top-k
    top_k = ranked[:k]
    for i, item in enumerate(top_k):
        item["rank"] = i + 1

    return top_k

###############################################################################
# EXAMPLE USAGE
###############################################################################

if __name__ == "__main__":

    # Example claim triple
    claim = ("Barack Obama", "born_in", "Hawaii")

    # Example evidence triples
    evidence_list = [
        ("Barack Obama", "born_in", "Hawaii"),          # should entail
        ("Barack Obama", "born_in", "Kenya"),           # should contradict
        ("Barack Obama", "born_in", "USA"),             # should entail indirectly.
        ("Elon Musk",    "founded", "SpaceX"),          # should be neutral
    ]

    # Load model once
    pipeline_model = load_nli_model("roberta-large-mnli")# # roberta-large-mnli  facebook/bart-large-mnli microsoft/deberta-v3-large-mnli

    print(f"Claim triple : {triple_to_string(*claim)}\n")
    print(f"{'Evidence Triple':<45} {'Pe':>6} {'Pc':>6} {'Pn':>6} {'Strength':>9} {'Polarity':>9}")
    print("-" * 85)

    for ev in evidence_list:
        result = score_triple_relatedness(
            claim_triple=claim,
            evidence_triple=ev,
            nli_pipeline=pipeline_model
        )
        ev_str = triple_to_string(*ev)
        print(
            f"{ev_str:<45} "
            f"{result['Pe']:>6.3f} "
            f"{result['Pc']:>6.3f} "
            f"{result['Pn']:>6.3f} "
            f"{result['strength']:>9.3f} "
            f"{result['polarity']:>+9.3f}"
        )

    # ── Top-k ranking example ─────────────────────────────────────────────────
    # Rank all evidence triples by informativeness Strength(t) = max(Pe, Pc) and return top-2.
    # This is useful to select the most informative triples for claim verification
    # before passing them to a downstream verifier (e.g. DST fusion).

    k = 2
    print(f"\n{'='*85}")
    print(f"Top-{k} evidence triples ranked by informativeness (most informative first):")
    print(f"{'='*85}")
    print(f"{'Rank':<6} {'Evidence Triple':<45} {'Strength':>9} {'Polarity':>9}")
    print("-" * 75)

    top_results = top_k_by_informativeness(
        claim_triple=claim,
        evidence_triples=evidence_list,
        k=k,
        nli_pipeline=pipeline_model
    )

    for item in top_results:
        ev_str = triple_to_string(*item["evidence_triple"])
        print(
            f"#{item['rank']:<5} "
            f"{ev_str:<45} "
            f"{item['strength']:>9.3f} "
            f"{item['polarity']:>+9.3f}"
        )
