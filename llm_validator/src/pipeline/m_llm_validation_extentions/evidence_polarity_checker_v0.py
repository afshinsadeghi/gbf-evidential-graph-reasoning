"""
KG-based Evidence Polarity Classification for Claims
This approach uses structural properties of KGs to determine 
whether triples support or refute a claim.
"""

from typing import List, Tuple, Dict
from enum import Enum

class EvidencePolarity(Enum):
    STRONGLY_SUPPORTS = 2
    WEAKLY_SUPPORTS = 1
    NEUTRAL = 0
    WEAKLY_REFUTES = -1
    STRONGLY_REFUTES = -2

class Triple:
    def __init__(self, subject: str, predicate: str, obj: str):
        self.subject = subject
        self.predicate = predicate
        self.object = obj
    
    def __repr__(self):
        return f"({self.subject}, {self.predicate}, {self.object})"

class ClaimVerifier:
    """
    Verifies claims using KG structure and semantic relationships
    """
    
    # Predicate patterns that indicate negation/refutation
    REFUTING_PREDICATES = {
        'not', 'denies', 'refutes', 'contradicts', 'opposes',
        'lost_to', 'defeated_by', 'failed', 'rejected'
    }
    
    # Predicate patterns that indicate support
    SUPPORTING_PREDICATES = {
        'is', 'won', 'achieved', 'confirmed', 'verified',
        'elected_as', 'received', 'obtained'
    }
    
    def __init__(self):
        self.contradiction_rules = self._load_contradiction_rules()
    
    def _load_contradiction_rules(self) -> Dict:
        """
        Define logical contradiction patterns
        These represent mutually exclusive states
        """
        return {
            'election_winner': {
                'predicates': ['won_election', 'elected_as_president'],
                'logic': 'only_one_winner'  # Only one entity can win
            },
            'binary_state': {
                'predicates': ['is_alive', 'is_dead'],
                'logic': 'mutually_exclusive'
            },
            'temporal_order': {
                'predicates': ['happened_before', 'happened_after'],
                'logic': 'temporal_consistency'
            }
        }
    
    def compute_triple_polarity(
        self, 
        claim_triple: Triple, 
        evidence_triple: Triple,
        embedding_similarity: float = None
    ) -> Tuple[EvidencePolarity, float, str]:
        """
        Determines if evidence triple supports or refutes claim
        
        Returns:
            - Polarity enum
            - Confidence score (0-1)
            - Explanation string
        """
        
        # 1. Direct match - strongest support
        if self._is_direct_match(claim_triple, evidence_triple):
            return (
                EvidencePolarity.STRONGLY_SUPPORTS, 
                0.95,
                f"Direct match: {evidence_triple}"
            )
        
        # 2. Contradiction detection - strongest refutation
        contradiction = self._detect_contradiction(claim_triple, evidence_triple)
        if contradiction:
            return (
                EvidencePolarity.STRONGLY_REFUTES,
                contradiction['confidence'],
                f"Contradiction: {contradiction['reason']}"
            )
        
        # 3. Predicate-based classification
        if self._has_refuting_predicate(evidence_triple):
            return (
                EvidencePolarity.WEAKLY_REFUTES,
                0.6,
                f"Refuting predicate: {evidence_triple.predicate}"
            )
        
        if self._has_supporting_predicate(evidence_triple):
            return (
                EvidencePolarity.WEAKLY_SUPPORTS,
                0.6,
                f"Supporting predicate: {evidence_triple.predicate}"
            )
        
        # 4. Entity overlap - neutral but relevant
        if embedding_similarity and embedding_similarity > 0.7:
            return (
                EvidencePolarity.NEUTRAL,
                embedding_similarity,
                "High entity similarity but no clear polarity"
            )
        
        return (EvidencePolarity.NEUTRAL, 0.3, "Low relevance")
    
    def _is_direct_match(self, claim: Triple, evidence: Triple) -> bool:
        """Check if triples are semantically equivalent"""
        return (
            self._entities_match(claim.subject, evidence.subject) and
            self._predicates_match(claim.predicate, evidence.predicate) and
            self._entities_match(claim.object, evidence.object)
        )
    
    def _detect_contradiction(
        self, 
        claim: Triple, 
        evidence: Triple
    ) -> Dict:
        """
        Detect logical contradictions using KG structure
        This is where KGs excel over unstructured text
        """
        
        # Same subject, same predicate type, different objects
        if (self._entities_match(claim.subject, evidence.subject) and
            self._predicates_similar(claim.predicate, evidence.predicate)):
            
            # Check if objects are mutually exclusive
            if self._are_mutually_exclusive(
                claim.object, 
                evidence.object,
                claim.predicate
            ):
                return {
                    'confidence': 0.9,
                    'reason': f"{claim.subject} cannot both {claim.predicate} "
                             f"{claim.object} and {evidence.object}"
                }
        
        # Negation in predicate
        if self._is_negation(evidence.predicate, claim.predicate):
            return {
                'confidence': 0.85,
                'reason': f"Predicate negation: {evidence.predicate} "
                         f"contradicts {claim.predicate}"
            }
        
        return None
    
    def _are_mutually_exclusive(
        self, 
        obj1: str, 
        obj2: str, 
        predicate: str
    ) -> bool:
        """
        Determine if two objects are mutually exclusive 
        for a given predicate
        
        Example: For 'won_election', only one candidate can win
        """
        # This could use your KG embeddings to check semantic exclusivity
        # Or use predefined rules from contradiction_rules
        
        for rule_type, rule in self.contradiction_rules.items():
            if any(pred in predicate for pred in rule['predicates']):
                if rule['logic'] == 'only_one_winner':
                    return obj1 != obj2
                elif rule['logic'] == 'mutually_exclusive':
                    return True
        
        return False
    
    def _has_refuting_predicate(self, triple: Triple) -> bool:
        """Check if predicate indicates refutation"""
        return any(
            neg in triple.predicate.lower() 
            for neg in self.REFUTING_PREDICATES
        )
    
    def _has_supporting_predicate(self, triple: Triple) -> bool:
        """Check if predicate indicates support"""
        return any(
            sup in triple.predicate.lower() 
            for sup in self.SUPPORTING_PREDICATES
        )
    
    def _entities_match(self, e1: str, e2: str) -> bool:
        """Entity matching (can use your entity embeddings here)"""
        # Simplified - in practice use embedding similarity
        return e1.lower() == e2.lower()
    
    def _predicates_match(self, p1: str, p2: str) -> bool:
        """Predicate matching"""
        return p1.lower() == p2.lower()
    
    def _predicates_similar(self, p1: str, p2: str) -> bool:
        """Check if predicates are similar in meaning"""
        # Could use predicate embeddings here
        return p1.lower() in p2.lower() or p2.lower() in p1.lower()
    
    def _is_negation(self, p1: str, p2: str) -> bool:
        """Check if one predicate negates another"""
        negations = {'not', 'isnt', 'didnt', 'wasnt', 'never'}
        return any(neg in p1.lower() for neg in negations)


# Example usage demonstrating the spectrum
def demonstrate_polarity_spectrum():
    """
    Shows how evidence can be classified along a spectrum
    """
    verifier = ClaimVerifier()
    
    # Claim to verify
    claim = Triple("Donald_Trump", "won", "2024_election")
    
    # Various evidence triples from KG
    evidence_triples = [
        Triple("Donald_Trump", "won", "2024_election"),  # Direct support
        Triple("Donald_Trump", "defeated", "Kamala_Harris"),  # Strong support
        Triple("Donald_Trump", "received", "312_electoral_votes"),  # Support
        Triple("Donald_Trump", "participated_in", "2024_election"),  # Neutral
        Triple("Kamala_Harris", "won", "California"),  # Weak refute
        Triple("Kamala_Harris", "defeated", "Donald_Trump"),  # Strong refute
        Triple("Donald_Trump", "lost", "2024_election"),  # Direct refute
    ]
    
    print("EVIDENCE POLARITY SPECTRUM")
    print("=" * 60)
    
    # Classify each piece of evidence
    results = []
    for evidence in evidence_triples:
        polarity, confidence, explanation = verifier.compute_triple_polarity(
            claim, evidence
        )
        results.append((polarity, confidence, evidence, explanation))
    
    # Sort by polarity value
    results.sort(key=lambda x: x[0].value, reverse=True)
    
    # Display spectrum
    for polarity, confidence, triple, explanation in results:
        print(f"\n{polarity.name} (confidence: {confidence:.2f})")
        print(f"  Triple: {triple}")
        print(f"  Reason: {explanation}")

if __name__ == "__main__":
    demonstrate_polarity_spectrum()