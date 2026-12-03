#!/usr/bin/env python3
"""
hgbf_dst.py
-----------
Hierarchical GBF-DST — Evidential DAG over KG triples for claim verification.

The paper's flat GBF (Hybrid) pipeline uses Yager's rule over independent
per-triple BBAs, which is a degenerate case of a valuation network (Shenoy
1989; Shenoy & Shafer 1990): a single-level tree with all triples as
children of the claim root. H-GBF-DST generalises this to a DAG where
internal nodes carry COMPOUND PROPOSITIONS produced by type-specific
compositional operators, then propagates mass upward to the root claim
node.

Structure
    Level 0 (leaves)      atomic triples t_1, ..., t_k
                          each with an L2 BBA on {C, R, Θ}
                          derived from (E_i, W_i)

    Level 1 (compounds)   φ_1, ..., φ_m
                          each has children ⊆ triples ∪ earlier compounds
                          each has a type ∈ {conjunction, chain,
                                             temporal, aggregation,
                                             negation_by_absence}
                          BBA computed by type-specific operator

    Level 2 (root)        the claim
                          BBA = Yager over Level-1 compound BBAs + any
                          orphan Level-0 triples not consumed by a compound

Compositional operators
    Conjunction        m_φ(C) = ∏ m_i(C)
                       m_φ(R) = 1 − ∏ (1 − m_i(R))
    Chain              m_φ(C) = min m_i(C)
                       m_φ(R) = max m_i(R)
    Temporal           m_φ(C) = 𝟙[T_i ∘ T_j] · min m_i(C)
    Aggregation        m_φ(C) = threshold_soft(Σ 𝟙[t_i.polar_positive])
    NegationByAbsence  m_φ(R) = 1 − max_i m_i(supports)

Each operator's output is a valid BBA on {C, R, Θ}. Yager's rule at the
root remains the paper's existing L2 combination operator, so the paper's
notation is fully preserved — H-GBF-DST is a strict generalisation.

CRITICAL: This module contains ONLY the mathematics — no LLM calls, no
I/O. The `group_identifier.py` module produces the DAG structure; this
module evaluates it. All operators are pure functions.

Usage:
    from hgbf_dst import EvidentialDAG, TripleLeaf, ConjunctionNode

    triples = [TripleLeaf(id="0", E=1.5, W=0.8, subject=..., predicate=..., object=...),
               TripleLeaf(id="1", E=1.2, W=0.7, ...)]
    compound = ConjunctionNode(id="c0", children=["0", "1"],
                               rationale="both establish the temporal claim",
                               confidence=0.9)
    dag = EvidentialDAG(claim_id="123", claim_text="X did Z at time T",
                        leaves=triples, compounds=[compound])
    verdict, mass = dag.evaluate()
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

NEI = "INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE"
CLASSES = ("CONFIRMED", "REJECTED", NEI)


# ------------------------------------------------------------------
# BBA construction — exactly the paper's L2 BBA (kept verbatim so the
# leaf-level math matches the flat pipeline byte-for-byte)
# ------------------------------------------------------------------
def bba_l2(E: float, W: float) -> Tuple[float, float, float]:
    """Same L2 BBA as the paper's flat GBF.

    m(C)    = ((max(E, 0)/2)^2) * W
    m(R)    = ((max(-E, 0)/2)^2) * W
    m(Θ)    = 1 - m(C) - m(R)
    """
    E = max(-2.0, min(2.0, float(E)))
    W = max(0.0,  min(1.0, float(W)))
    m_C = ((max(E,  0.0) / 2.0) ** 2) * W
    m_R = ((max(-E, 0.0) / 2.0) ** 2) * W
    return m_C, m_R, 1.0 - m_C - m_R


def yager(bbas: List[Tuple[float, float, float]]) -> Dict[str, float]:
    """Yager's combination rule with conflict K absorbed into m(Θ).
    Identical to the paper's flat GBF implementation."""
    if not bbas:
        return {"m_C": 0.0, "m_R": 0.0, "m_theta": 1.0}
    s_C = s_R = s_th = 1.0
    for m_C, m_R, m_theta in bbas:
        s_C  *= (m_C + m_theta)
        s_R  *= (m_R + m_theta)
        s_th *= m_theta
    K = 1.0 - s_C - s_R + s_th
    return {"m_C": s_C - s_th, "m_R": s_R - s_th, "m_theta": s_th + K}


def decide(fused: Dict[str, float], nei_gamma: float = 1.0) -> str:
    """arg-max decision with optional NEI-abstention threshold γ.

    Standard argmax when nei_gamma=1.0 (default, paper's rule).
    With nei_gamma > 1.0: NEI wins only if m_theta > gamma * max(m_C, m_R),
    making the model less eager to abstain and recovering NEI recall at a
    small accuracy cost.
    """
    v_C, v_R, v_NEI = fused["m_C"], fused["m_R"], fused["m_theta"]
    if nei_gamma != 1.0:
        # Modified rule: NEI requires m_theta > gamma * max(m_C, m_R)
        if v_NEI > nei_gamma * max(v_C, v_R):
            return NEI
        if v_C >= v_R:
            return "CONFIRMED"
        return "REJECTED"
    # Standard argmax
    if v_C >= v_R and v_C >= v_NEI: return "CONFIRMED"
    if v_R >= v_C and v_R >= v_NEI: return "REJECTED"
    return NEI


def shafer_discount(bba: Tuple[float, float, float],
                    alpha: float) -> Tuple[float, float, float]:
    """Shafer's discounting operator with reliability α ∈ [0, 1].

    m_α(A) = α · m(A) for A ⊂ Θ
    m_α(Θ) = 1 − α · (1 − m(Θ))

    Used to wrap compound BBAs by the LLM's confidence in the group
    identification step, so error in DAG construction doesn't propagate
    upward with full strength.
    """
    m_C, m_R, m_theta = bba
    alpha = max(0.0, min(1.0, float(alpha)))
    return (alpha * m_C, alpha * m_R, 1.0 - alpha * (1.0 - m_theta))


# ------------------------------------------------------------------
# Nodes
# ------------------------------------------------------------------
@dataclass
class TripleLeaf:
    """Level-0 atomic triple. BBA derived from (E, W) via L2 construction."""
    id: str
    E: float
    W: float
    subject: str = ""
    predicate: str = ""
    object: str = ""
    polarity: str = ""     # from primary scorer (SUPPORTS_directly, ...)
    reasoning: str = ""    # LLM rationale from primary scorer

    def bba(self) -> Tuple[float, float, float]:
        return bba_l2(self.E, self.W)


@dataclass
class CompoundNode:
    """Level-1 compound proposition. Children are triple IDs and/or
    earlier compound IDs. Compound mass comes from the LLM's direct
    compositional score (E_compound, W_compound); the type-specific
    operator applies a CONSISTENCY BOUND against children's BBAs so
    the LLM can't overshoot what the atomic evidence permits.

    Fields:
        E_compound, W_compound  : LLM's compositional score for the group.
                                  L2 BBA constructed from these is the
                                  compound's primary mass source. Enables
                                  compositional reasoning even when children
                                  are individually neutral (E=0).
        type                    : conjunction | chain | temporal |
                                  aggregation | negation_by_absence.
                                  Governs the consistency bound applied to
                                  the compound BBA.
        confidence              : Shafer discounting factor for the compound
                                  as a whole; small if the LLM was unsure
                                  the group is valid at all.
    """
    id: str
    type: str
    children: List[str]
    rationale: str = ""
    confidence: float = 1.0
    polarity_hint: str = ""
    # LLM-emitted compositional score — the PRIMARY mass source for the
    # compound. Interpretation matches the per-triple (E, W) contract of
    # the primary scorer: E ∈ [-2, 2] (signed polarity), W ∈ [0, 1] (strength).
    E_compound: float = 0.0
    W_compound: float = 0.0
    # Optional type-specific parameters (used only for negation_by_absence
    # coverage estimation; other types no longer need these):
    temporal_relation: str = ""
    temporal_holds: bool = True
    aggregation_threshold: int = 1
    absence_topical_mass: float = 0.0


# ------------------------------------------------------------------
# Compositional operators — pure functions on children's BBAs
# ------------------------------------------------------------------
def _rescale_polar(m_C: float, m_R: float) -> Tuple[float, float, float]:
    """Return a valid BBA on {C, R, Θ}, rescaling the polar masses
    proportionally if their sum exceeds 1.

    For leaf inputs (single-sided L2 BBAs, either m(C)=0 or m(R)=0) this
    is a no-op. It matters when the children are themselves compounds
    whose BBAs carry both polar masses; a noisy-AND/noisy-OR
    combination can then produce m(C) + m(R) > 1 (an invalid BBA with
    negative ignorance). We rescale proportionally so
    m(C) + m(R) + m(Θ) = 1 exactly, matching the general rule stated in
    the paper.
    """
    s = m_C + m_R
    if s > 1.0:
        m_C = m_C / s
        m_R = m_R / s
    return (m_C, m_R, max(0.0, 1.0 - m_C - m_R))


def _op_conjunction(children_bbas: List[Tuple[float, float, float]],
                    polarity_hint: str = "") -> Tuple[float, float, float]:
    """AND-composition: proposition holds iff all children are supportive.

    m(C) = ∏ m_i(C)                (noisy-AND: all must support)
    m(R) = 1 − ∏ (1 − m_i(R))       (noisy-OR: any refutation breaks it)
    m(Θ) = 1 − m(C) − m(R)          (via _rescale_polar; needed when
                                     children are themselves compounds)
    """
    if not children_bbas:
        return (0.0, 0.0, 1.0)
    prod_C = 1.0
    prod_notR = 1.0
    for m_C, m_R, _ in children_bbas:
        prod_C    *= max(0.0, m_C)
        prod_notR *= max(0.0, 1.0 - m_R)
    return _rescale_polar(prod_C, 1.0 - prod_notR)


def _op_chain(children_bbas: List[Tuple[float, float, float]],
              polarity_hint: str = "") -> Tuple[float, float, float]:
    """Chain-composition: the proposition is only as strong as the
    weakest positive link; a single refutation breaks the chain.

    m(C) = min m_i(C)
    m(R) = max m_i(R)
    m(Θ) = 1 − m(C) − m(R)     (via _rescale_polar; needed when
                                children are themselves compounds)
    """
    if not children_bbas:
        return (0.0, 0.0, 1.0)
    m_C = min(b[0] for b in children_bbas)
    m_R = max(b[1] for b in children_bbas)
    return _rescale_polar(m_C, m_R)


def _op_temporal(children_bbas: List[Tuple[float, float, float]],
                 polarity_hint: str = "supports",
                 holds: bool = True) -> Tuple[float, float, float]:
    """Temporal comparison: proposition holds iff the temporal relation
    (before / after / overlaps) between children evaluates true.

    If holds:  m(C or R depending on polarity_hint) = min m_i(supporting side)
    If !holds: m(R or C, flipped)                   = min m_i(supporting side)

    The temporal relation itself is evaluated by the LLM at group
    identification time and stored on the CompoundNode; this operator
    only routes mass based on the boolean.
    """
    if not children_bbas:
        return (0.0, 0.0, 1.0)
    strength = min(b[0] + b[1] for b in children_bbas)  # min combined polar mass
    # Polarity: which side of the frame does the temporal comparison support?
    positive_side = (polarity_hint or "supports").lower().startswith("support")
    if holds:
        if positive_side:
            return (strength, 0.0, 1.0 - strength)
        return (0.0, strength, 1.0 - strength)
    # Relation does NOT hold — flip the polarity
    if positive_side:
        return (0.0, strength, 1.0 - strength)
    return (strength, 0.0, 1.0 - strength)


def _safe_sigmoid(x: float) -> float:
    """Numerically-stable sigmoid: 1 / (1 + exp(-x)).

    The exponent argument is clipped to [-500, 500] so that pathological
    LLM emissions (e.g. an aggregation_threshold of 10000 when s ≈ 0)
    cannot blow past sys.float_info.max. exp(500) ≈ 1.4e217 which stays
    within Python float range; the sigmoid at ±500 is indistinguishable
    from 0 or 1 to double precision, so clipping loses nothing.
    """
    x = max(-500.0, min(500.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def _op_aggregation(children_bbas: List[Tuple[float, float, float]],
                    polarity_hint: str = "supports",
                    threshold: int = 1) -> Tuple[float, float, float]:
    """Aggregation: proposition holds when a soft-thresholded count of
    supporting children exceeds `threshold`.

    Let s = Σ_i m_i(C) (for a support-oriented compound).
    Then m_φ(C) = sigmoid(2 · (s − threshold)), clipped to [0, 1].
    Soft threshold so partial evidence still contributes; overflow-safe
    via _safe_sigmoid (clips exponent to prevent math.exp overflow when
    the LLM emits a wildly-scaled threshold).
    """
    if not children_bbas:
        return (0.0, 0.0, 1.0)
    positive_side = (polarity_hint or "supports").lower().startswith("support")
    n = max(len(children_bbas), 1)
    if positive_side:
        s = sum(b[0] for b in children_bbas)
        opp = sum(b[1] for b in children_bbas) / n
    else:
        s = sum(b[1] for b in children_bbas)
        opp = sum(b[0] for b in children_bbas) / n
    # Clamp the threshold to a sane range too — the LLM may emit any
    # integer, but for BBA-mass sums an effective threshold above n is
    # meaningless (no cluster can ever satisfy it).
    thr = max(0.0, min(float(threshold), float(n)))
    activation = _safe_sigmoid(2.0 * (s - thr))
    activation = max(0.0, min(1.0, activation))
    # The noisy-OR form (activation + opp*(1-activation) = 1-(1-a)(1-o))
    # is bounded by 1 when opp ∈ [0,1] and activation ∈ [0,1]; opp is a
    # mean so opp ∈ [0,1]. We still route through _rescale_polar for
    # parity with the other operators, so the paper's general rule
    # (all compound BBAs pass through proportional rescaling) holds
    # uniformly.
    if positive_side:
        return _rescale_polar(activation, opp * (1.0 - activation))
    return _rescale_polar(opp * (1.0 - activation), activation)


def _op_negation_by_absence(
    children_bbas: List[Tuple[float, float, float]],
    polarity_hint: str = "refutes",
    absence_topical_mass: float = 0.0,
) -> Tuple[float, float, float]:
    """Closed-world local reasoning (LLM-κ variant, default).

    The claim is REFUTED because the KG has many triples about the topic
    but none support the specific assertion.

    m(R) = 1 − max_i m_i(C)     (refutation strength = 1 − maximum
                                 support any child gave)
    m(Θ) = max_i m_i(C)
    Additional damping from `absence_topical_mass` (=κ_LLM) which
    represents "we know we have good coverage of this topic in the KG";
    if coverage is low, the negation-by-absence argument is weak.

    Note: this operator is dangerous under sparse retrieval; it should
    fire only when the LLM has determined the retrieved subgraph gives
    genuine coverage of the topic. The density-κ variant below computes
    the same κ from a retrieval-density statistic instead.
    """
    if not children_bbas:
        return (0.0, 0.0, 1.0)
    max_C = max(b[0] for b in children_bbas)
    coverage = max(0.0, min(1.0, absence_topical_mass))
    # Only emit refutation mass proportional to coverage strength
    m_R = coverage * (1.0 - max_C)
    return (0.0, m_R, 1.0 - m_R)


def _op_negation_by_absence_density(
    children_bbas: List[Tuple[float, float, float]],
    polarity_hint: str = "refutes",
    absence_topical_mass: float = 0.0,   # ignored — kept for signature symmetry
    n_children_retrieved: Optional[int] = None,
    n_ref: float = 38.0,
) -> Tuple[float, float, float]:
    """Closed-world local reasoning (density-κ variant, alternative).

    Same functional form as `_op_negation_by_absence`, but κ is computed
    from a retrieval-density statistic instead of the LLM's
    `absence_topical_mass`:

        κ_density = min(1.0, n_children_retrieved / n_ref)

    where `n_children_retrieved` defaults to `len(children_bbas)` (the
    number of retrieved triples the compound consumed) and `n_ref` is a
    reference count for "well-covered topic" (dev-set 95th percentile).

    Advantages: deterministic, extractor-agnostic, no LLM call. Concern:
    measures topical volume, not claim-specific coverage. See
    evaluation_scripts/kappa_retrieval_density_proxy.md for empirical
    calibration and per-benchmark comparison.

    Registered under the operator key `negation_by_absence_density`; use
    it by dispatching that key from the DAG, or by monkey-patching
    `_OPERATORS["negation_by_absence"] = _op_negation_by_absence_density`
    for a global swap.
    """
    if not children_bbas:
        return (0.0, 0.0, 1.0)
    max_C = max(b[0] for b in children_bbas)
    n = n_children_retrieved if n_children_retrieved is not None \
        else len(children_bbas)
    coverage = max(0.0, min(1.0, n / n_ref)) if n_ref > 0 else 0.0
    m_R = coverage * (1.0 - max_C)
    return (0.0, m_R, 1.0 - m_R)


_OPERATORS = {
    "conjunction":                  _op_conjunction,
    "chain":                        _op_chain,
    "temporal":                     _op_temporal,
    "aggregation":                  _op_aggregation,
    # LLM-κ variant is the deployed default.
    "negation_by_absence":          _op_negation_by_absence,
    # Density-κ variant is an alternative; not called by the default
    # dispatch. Consumers who want density-κ either register a compound
    # of type "negation_by_absence_density" from the DAG builder, or
    # monkey-patch _OPERATORS["negation_by_absence"] at run time.
    "negation_by_absence_density":  _op_negation_by_absence_density,
}


# ------------------------------------------------------------------
# EvidentialDAG — the top-level structure
# ------------------------------------------------------------------
@dataclass
class EvidentialDAG:
    """Full DAG for one claim.

    leaves     : list of TripleLeaf, indexed by .id
    compounds  : list of CompoundNode, indexed by .id
    """
    claim_id: str
    claim_text: str
    leaves: List[TripleLeaf] = field(default_factory=list)
    compounds: List[CompoundNode] = field(default_factory=list)
    apply_compound_discount: bool = True   # for ablation

    def _leaves_by_id(self) -> Dict[str, TripleLeaf]:
        return {t.id: t for t in self.leaves}

    def _compounds_by_id(self) -> Dict[str, CompoundNode]:
        return {c.id: c for c in self.compounds}

    def _consumed_leaf_ids(self) -> set:
        """IDs of leaves referenced by at least one compound (directly
        or transitively). Orphan leaves — those not consumed by any
        compound — become direct children of the root."""
        L = self._leaves_by_id()
        C = self._compounds_by_id()
        consumed = set()
        def recurse(child_id: str):
            if child_id in L:
                consumed.add(child_id)
                return
            if child_id in C:
                for gc in C[child_id].children:
                    recurse(gc)
        for c in self.compounds:
            for child_id in c.children:
                recurse(child_id)
        return consumed

    def _eval_node(self, node_id: str,
                   memo: Dict[str, Tuple[float, float, float]]
                   ) -> Tuple[float, float, float]:
        """Recursive bottom-up evaluation of any node (leaf or compound).
        Memoized so shared subtrees are computed once."""
        if node_id in memo:
            return memo[node_id]

        L = self._leaves_by_id()
        C = self._compounds_by_id()

        if node_id in L:
            bba = L[node_id].bba()
            memo[node_id] = bba
            return bba

        if node_id not in C:
            # Unknown node ID — treat as full ignorance to fail safely
            memo[node_id] = (0.0, 0.0, 1.0)
            return memo[node_id]

        comp = C[node_id]
        children_bbas = [self._eval_node(cid, memo) for cid in comp.children]

        # 1) PRIMARY mass source: LLM's compositional score for the group.
        #    L2 BBA on (E_compound, W_compound) — same construction as the
        #    per-triple scorer, so the compound BBA is directly comparable
        #    with atomic-triple BBAs at the Yager root.
        llm_bba = bba_l2(comp.E_compound, comp.W_compound)

        # 2) CONSISTENCY BOUND: apply the type's compositional operator to
        #    children's BBAs. The bound represents "what the atomic
        #    evidence alone would support". A strict clip (min) is wrong
        #    for compositional reasoning: the whole point is that the
        #    compound proposition asserts something no single triple
        #    asserts. For example, three neutral triples about "sex ed
        #    content" jointly imply the specific claim is unsupported —
        #    the LLM's negation-by-absence inference must survive even
        #    though each atomic child has m(C)=m(R)=0.
        op = _OPERATORS.get(comp.type, _op_conjunction)
        op_kwargs: Dict = {"polarity_hint": comp.polarity_hint}
        if comp.type == "temporal":
            op_kwargs["holds"] = comp.temporal_holds
        elif comp.type == "aggregation":
            op_kwargs["threshold"] = comp.aggregation_threshold
        elif comp.type == "negation_by_absence":
            op_kwargs["absence_topical_mass"] = comp.absence_topical_mass
        bound_bba = op(children_bbas, **op_kwargs) if children_bbas else (0.0, 0.0, 1.0)

        # 3) ADAPTIVE-CONFIDENCE MIXTURE of LLM estimate and atomic bound.
        #
        #    The mixture weight α depends on TWO factors:
        #      - comp.confidence  : LLM's confidence in the group ID
        #      - bound_bba[2]     : m(Θ) of the atomic bound. When
        #                           bound_bba[2] ≈ 1 (children are
        #                           all-neutral, no atomic signal), the
        #                           atomic bound carries no information —
        #                           the LLM's compositional inference
        #                           should dominate. When bound_bba[2] is
        #                           low (atomic evidence already
        #                           polar-heavy), the LLM should defer
        #                           to what the atomic pipeline already
        #                           knows, preventing "compound overrides
        #                           correct atomic verdict" errors that
        #                           degrade Hybrid accuracy.
        #
        #    α_adaptive = confidence · bound_bba[2]
        #
        #    Chain remains a strict-min operation — transitive derivation
        #    is a hard constraint (a broken link cannot be overridden
        #    however confident the LLM is that the chain exists).
        alpha_conf = max(0.0, min(1.0, float(comp.confidence)))
        bound_ignorance = bound_bba[2] if children_bbas else 1.0
        alpha_adaptive = alpha_conf * bound_ignorance
        if comp.type == "chain":
            m_C = min(llm_bba[0], bound_bba[0])
            m_R = min(llm_bba[1], bound_bba[1])
        else:
            m_C = alpha_adaptive * llm_bba[0] + (1.0 - alpha_adaptive) * bound_bba[0]
            m_R = alpha_adaptive * llm_bba[1] + (1.0 - alpha_adaptive) * bound_bba[1]
        # Preserve BBA validity if a rounding edge causes m_C + m_R > 1
        total = m_C + m_R
        if total > 1.0:
            m_C /= total; m_R /= total
        m_theta = max(0.0, 1.0 - m_C - m_R)
        raw = (m_C, m_R, m_theta)

        # 4) Shafer-discount by the LLM's confidence in the group ID.
        #    Rationale: even under high alpha, a low-confidence group ID
        #    still shouldn't emit strong polar mass — the compound might
        #    have been mis-identified entirely.
        if not self.apply_compound_discount:
            discounted = raw
        else:
            discounted = shafer_discount(raw, comp.confidence)
        memo[node_id] = discounted
        return discounted

    def evaluate(self, nei_gamma: float = 1.0,
                 root_topk: int = 0) -> Tuple[str, Dict[str, float]]:
        """Bottom-up evaluation ending at the root claim node.

        Args:
            nei_gamma: NEI-abstention threshold γ (default 1.0 = standard argmax).
                       Values > 1.0 make the model less eager to abstain as NEI,
                       recovering NEI recall at a small accuracy cost.
            root_topk: If > 0, post-filter root-level BBAs (compound BBAs +
                       orphan leaf BBAs) to keep only the top-k sources by
                       m(C) and top-k by m(R) before Yager fusion.  This
                       suppresses count-inflation from many weak same-direction
                       sources while preserving the hierarchy's compositional
                       reasoning.  0 (default) = no filtering, use all sources.

        Returns (verdict, mass_dict) where verdict is one of
        {CONFIRMED, REJECTED, INSUFFICIENT_EVIDENCE-CONFLICTING_EVIDENCE}
        and mass_dict has {m_C, m_R, m_theta}.
        """
        memo: Dict[str, Tuple[float, float, float]] = {}

        # Level-1 BBAs (compound nodes only, evaluated in declaration order)
        compound_bbas: List[Tuple[float, float, float]] = []
        for c in self.compounds:
            compound_bbas.append(self._eval_node(c.id, memo))

        # Orphan leaves — not referenced by any compound — contribute
        # directly as extra Yager sources at the root
        consumed = self._consumed_leaf_ids()
        orphan_bbas: List[Tuple[float, float, float]] = []
        for t in self.leaves:
            if t.id in consumed:
                continue
            orphan_bbas.append(self._eval_node(t.id, memo))

        # Root: Yager over ALL top-level sources (or top-k filtered)
        root_children = compound_bbas + orphan_bbas

        if root_topk > 0 and len(root_children) > 0:
            # Post-filter: keep top-k supporters (highest m_C)
            # and top-k refuters (highest m_R), deduplicated
            by_C = sorted(root_children, key=lambda b: b[0], reverse=True)
            by_R = sorted(root_children, key=lambda b: b[1], reverse=True)
            selected: set = set()
            for bba in by_C[:root_topk]:
                selected.add(bba)
            for bba in by_R[:root_topk]:
                selected.add(bba)
            root_children = list(selected)

        fused = yager(root_children)
        return decide(fused, nei_gamma=nei_gamma), fused

    def describe(self) -> str:
        """Return a human-readable dump of the DAG structure and per-node
        BBAs. Useful for validation and for the paper's example figure.
        """
        memo: Dict[str, Tuple[float, float, float]] = {}
        lines = [f"DAG for claim {self.claim_id}: \"{self.claim_text[:80]}\""]
        lines.append(f"  Leaves ({len(self.leaves)}):")
        for t in self.leaves:
            m_C, m_R, m_th = t.bba()
            lines.append(
                f"    [{t.id}] E={t.E:+.2f} W={t.W:.2f}   m=(C:{m_C:.3f}, R:{m_R:.3f}, Θ:{m_th:.3f})"
                f"   ({t.subject[:20]},{t.predicate[:20]},{t.object[:20]})"
            )
        lines.append(f"  Compounds ({len(self.compounds)}):")
        for c in self.compounds:
            m_C, m_R, m_th = self._eval_node(c.id, memo)
            lines.append(
                f"    [{c.id}] type={c.type:20s} children={c.children}   "
                f"E_c={c.E_compound:+.2f} W_c={c.W_compound:.2f} conf={c.confidence:.2f}  "
                f"m=(C:{m_C:.3f}, R:{m_R:.3f}, Θ:{m_th:.3f})"
            )
            if c.rationale:
                lines.append(f"        rationale: {c.rationale[:120]}")
        verdict, root_mass = self.evaluate()
        lines.append(
            f"  ROOT   verdict={verdict}   "
            f"m=(C:{root_mass['m_C']:.3f}, R:{root_mass['m_R']:.3f}, Θ:{root_mass['m_theta']:.3f})"
        )
        return "\n".join(lines)


# ------------------------------------------------------------------
# Sanity check — run when executed directly
# ------------------------------------------------------------------
def _self_test():
    """Small regression test. Two triples + one conjunction compound.
    Under conjunction, both must fire strongly for the compound to fire.
    """
    # Two supporting triples
    t1 = TripleLeaf(id="0", E=1.5, W=0.8, subject="X", predicate="born", object="1950")
    t2 = TripleLeaf(id="1", E=1.5, W=0.8, subject="Y", predicate="born", object="1960")
    # Conjunction: LLM emits compound score directly for the pair
    c1 = CompoundNode(id="c0", type="conjunction", children=["0", "1"],
                      rationale="both birth years together support the age comparison",
                      confidence=0.95, polarity_hint="supports",
                      E_compound=1.8, W_compound=0.85)
    dag = EvidentialDAG(claim_id="test", claim_text="X was born before Y",
                        leaves=[t1, t2], compounds=[c1])
    print(dag.describe())

    # Compare with flat Yager over the same two triples (paper's default)
    flat = yager([t1.bba(), t2.bba()])
    print(f"\n  FLAT Yager: m=(C:{flat['m_C']:.3f}, R:{flat['m_R']:.3f}, Θ:{flat['m_theta']:.3f})   verdict={decide(flat)}")

    # A chain example — the weakest link dominates
    t3 = TripleLeaf(id="2", E=1.8, W=0.9)   # strong support
    t4 = TripleLeaf(id="3", E=0.4, W=0.5)   # weak support
    c2 = CompoundNode(id="c1", type="chain", children=["2", "3"],
                      rationale="two-step derivation via intermediate entity",
                      confidence=0.9, polarity_hint="supports",
                      E_compound=1.2, W_compound=0.7)
    dag2 = EvidentialDAG(claim_id="test2", claim_text="X is grandmother of Y",
                         leaves=[t3, t4], compounds=[c2])
    print("\n" + dag2.describe())

    # Negation-by-absence example — many topical triples, none polar
    ts = [TripleLeaf(id=str(i), E=0.0, W=0.3) for i in range(4)]
    c3 = CompoundNode(id="c2", type="negation_by_absence",
                      children=[t.id for t in ts],
                      rationale="topic is well-covered but no supporting evidence found",
                      confidence=0.85, polarity_hint="refutes",
                      E_compound=-1.4, W_compound=0.7,
                      absence_topical_mass=0.8)
    dag3 = EvidentialDAG(claim_id="test3", claim_text="X did Y",
                         leaves=ts, compounds=[c3])
    print("\n" + dag3.describe())


if __name__ == "__main__":
    _self_test()
