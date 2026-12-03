"""
Multi-hop Path-based Reasoning for Claim Verification

This demonstrates how to use graph paths to determine polarity,
and what "path coherence" means in practice.
"""

from typing import List, Tuple, Dict, Set
from dataclasses import dataclass
from collections import defaultdict
import math

@dataclass
class Triple:
    subject: str
    predicate: str
    object: str
    
    def __repr__(self):
        return f"({self.subject}, {self.predicate}, {self.object})"

@dataclass 
class Path:
    """A sequence of connected triples"""
    triples: List[Triple]
    
    def __len__(self):
        return len(self.triples)
    
    def entities(self) -> List[str]:
        """All entities in the path"""
        entities = [self.triples[0].subject]
        for triple in self.triples:
            entities.append(triple.object)
        return entities
    
    def predicates(self) -> List[str]:
        """All predicates in the path"""
        return [t.predicate for t in self.triples]
    
    def __repr__(self):
        return " → ".join([str(t) for t in self.triples])


class KnowledgeGraph:
    """Simple KG representation for path finding"""
    
    def __init__(self):
        # Adjacency list: entity -> [(predicate, target_entity, triple)]
        self.graph = defaultdict(list)
        self.triples = []
    
    def add_triple(self, triple: Triple):
        self.triples.append(triple)
        self.graph[triple.subject].append((triple.predicate, triple.object, triple))
    
    def find_paths(
        self, 
        start: str, 
        end: str, 
        max_hops: int = 3
    ) -> List[Path]:
        """
        Find all paths from start entity to end entity
        within max_hops steps
        """
        paths = []
        
        def dfs(current: str, target: str, path: List[Triple], visited: Set[str], hops: int):
            if hops > max_hops:
                return
            
            if current == target and len(path) > 0:
                paths.append(Path(path.copy()))
                return
            
            if current in visited:
                return
            
            visited.add(current)
            
            for predicate, next_entity, triple in self.graph.get(current, []):
                path.append(triple)
                dfs(next_entity, target, path, visited.copy(), hops + 1)
                path.pop()
        
        dfs(start, end, [], set(), 0)
        return paths


class PathCoherenceScorer:
    """
    Computes how "coherent" a path is for supporting/refuting a claim
    
    COHERENCE = How well the path forms a logical chain of reasoning
    """
    
    def compute_path_polarity(
        self,
        claim_triple: Triple,
        path: Path,
        predicate_embeddings: Dict[str, List[float]] = None
    ) -> Tuple[float, float, Dict]:
        """
        Returns: (polarity_score, confidence, explanation)
        
        Polarity score: -1 (refutes) to +1 (supports)
        Confidence: 0 to 1 (how coherent/reliable the path is)
        """
        
        # Component scores
        path_length_penalty = self._length_penalty(path)
        semantic_coherence = self._semantic_coherence(path, predicate_embeddings)
        direction_consistency = self._direction_consistency(claim_triple, path)
        endpoint_match = self._endpoint_match(claim_triple, path)
        
        # Aggregate confidence (how reliable is this path?)
        confidence = (
            0.3 * path_length_penalty +      # Shorter paths more reliable
            0.3 * semantic_coherence +        # Semantically related predicates
            0.2 * direction_consistency +     # Consistent support/refute direction
            0.2 * endpoint_match              # Ends at claim's target
        )
        
        # Determine polarity based on path characteristics
        polarity = self._determine_polarity(claim_triple, path)
        
        explanation = {
            'path_length': len(path),
            'length_penalty': path_length_penalty,
            'semantic_coherence': semantic_coherence,
            'direction_consistency': direction_consistency,
            'endpoint_match': endpoint_match,
            'reasoning': self._explain_path(claim_triple, path, polarity)
        }
        
        return polarity, confidence, explanation
    
    def _length_penalty(self, path: Path) -> float:
        """
        Shorter paths are more reliable
        1-hop: 1.0
        2-hop: 0.8
        3-hop: 0.6
        4+hop: 0.4
        """
        length = len(path)
        if length == 1:
            return 1.0
        elif length == 2:
            return 0.8
        elif length == 3:
            return 0.6
        else:
            return 0.4
    
    def _semantic_coherence(
        self, 
        path: Path, 
        predicate_embeddings: Dict = None
    ) -> float:
        """
        Measures if predicates in path are semantically related
        
        COHERENCE = Predicates form a logical chain
        
        Example of HIGH coherence:
        "born_in" → "located_in" → "country"
        (person born in city, city in country)
        
        Example of LOW coherence:
        "likes_food" → "capital_of" → "population"
        (random, unrelated predicates)
        """
        if len(path) == 1:
            return 1.0
        
        if predicate_embeddings is None:
            # Simple heuristic: check for semantic relatedness
            return self._heuristic_coherence(path)
        
        # Compute average cosine similarity between consecutive predicates
        predicates = path.predicates()
        similarities = []
        
        for i in range(len(predicates) - 1):
            sim = self._cosine_similarity(
                predicate_embeddings[predicates[i]],
                predicate_embeddings[predicates[i + 1]]
            )
            similarities.append(sim)
        
        return sum(similarities) / len(similarities) if similarities else 0.5
    
    def _heuristic_coherence(self, path: Path) -> float:
        """
        Simple rule-based coherence when embeddings not available
        """
        predicates = path.predicates()
        
        # Related predicate families
        location_preds = {'born_in', 'located_in', 'capital_of', 'part_of'}
        org_preds = {'works_for', 'ceo_of', 'founded', 'owns'}
        family_preds = {'parent_of', 'spouse_of', 'sibling_of', 'child_of'}
        
        families = [location_preds, org_preds, family_preds]
        
        # Check if all predicates belong to same family
        for family in families:
            if all(any(p in pred for p in family) for pred in predicates):
                return 0.9  # High coherence
        
        # Check if at least adjacent predicates are related
        if self._has_adjacent_relation(predicates, families):
            return 0.6  # Medium coherence
        
        return 0.3  # Low coherence (random predicates)
    
    def _has_adjacent_relation(self, predicates: List[str], families: List[Set]) -> bool:
        """Check if consecutive predicates are in same family"""
        for i in range(len(predicates) - 1):
            for family in families:
                if (any(p in predicates[i] for p in family) and 
                    any(p in predicates[i+1] for p in family)):
                    return True
        return False
    
    def _direction_consistency(self, claim_triple: Triple, path: Path) -> float:
        """
        Does the path consistently support OR refute the claim?
        Or does it give mixed signals?
        
        Example claim: "Person A is president"
        
        HIGH consistency path (all support):
        - (Person_A, won, election)
        - (election, type, presidential_election)  
        - (presidential_election, winner_becomes, president)
        
        LOW consistency path (mixed):
        - (Person_A, ran_for, president)  [supports]
        - (Person_A, lost_to, Person_B)   [refutes]
        - (Person_B, became, president)   [refutes]
        """
        # This is simplified - in practice you'd classify each triple
        # For now, check if all predicates are positive or all negative
        
        positive_preds = {'won', 'is', 'became', 'achieved', 'confirmed'}
        negative_preds = {'lost', 'failed', 'denied', 'not', 'defeated_by'}
        
        positive_count = sum(
            1 for t in path.triples 
            if any(pos in t.predicate.lower() for pos in positive_preds)
        )
        negative_count = sum(
            1 for t in path.triples
            if any(neg in t.predicate.lower() for neg in negative_preds)
        )
        
        total = len(path.triples)
        
        # High consistency if all same direction
        if positive_count == total or negative_count == total:
            return 1.0
        
        # Medium if mostly one direction
        if positive_count / total > 0.7 or negative_count / total > 0.7:
            return 0.6
        
        # Low if mixed
        return 0.3
    
    def _endpoint_match(self, claim_triple: Triple, path: Path) -> float:
        """
        Does the path end at the claim's object?
        If yes, stronger evidence
        """
        path_end = path.triples[-1].object
        claim_target = claim_triple.object
        
        # Simple string match (in practice use entity embeddings)
        if path_end.lower() == claim_target.lower():
            return 1.0
        
        # Partial match
        if claim_target.lower() in path_end.lower() or path_end.lower() in claim_target.lower():
            return 0.7
        
        return 0.2
    
    def _determine_polarity(self, claim_triple: Triple, path: Path) -> float:
        """
        Determine if path supports (+) or refutes (-) claim
        Returns: -1.0 to +1.0
        """
        # Check final triple in path
        final_triple = path.triples[-1]
        
        # If final triple matches claim exactly
        if (final_triple.subject.lower() == claim_triple.subject.lower() and
            final_triple.predicate.lower() == claim_triple.predicate.lower() and
            final_triple.object.lower() == claim_triple.object.lower()):
            return 1.0  # Strong support
        
        # If final triple contradicts claim
        if (final_triple.subject.lower() == claim_triple.subject.lower() and
            self._are_opposite_predicates(final_triple.predicate, claim_triple.predicate)):
            return -1.0  # Strong refutation
        
        # Check for negation in path
        has_negation = any('not' in t.predicate.lower() or 'failed' in t.predicate.lower() 
                          for t in path.triples)
        
        if has_negation:
            return -0.6  # Weak refutation
        
        # Default: weak support (path connects entities but doesn't prove claim)
        return 0.4
    
    def _are_opposite_predicates(self, pred1: str, pred2: str) -> bool:
        """Check if predicates are opposites"""
        opposites = [
            ('won', 'lost'),
            ('is', 'is_not'),
            ('supports', 'opposes'),
            ('true', 'false')
        ]
        
        pred1_lower = pred1.lower()
        pred2_lower = pred2.lower()
        
        for p1, p2 in opposites:
            if (p1 in pred1_lower and p2 in pred2_lower) or (p2 in pred1_lower and p1 in pred2_lower):
                return True
        return False
    
    def _explain_path(self, claim_triple: Triple, path: Path, polarity: float) -> str:
        """Generate human-readable explanation"""
        path_str = " → ".join([f"{t.predicate}" for t in path.triples])
        
        if polarity > 0.7:
            return f"Path strongly supports claim via: {path_str}"
        elif polarity > 0.3:
            return