"""
Guardrails System for FINQA Financial Q&A System
Group 68: Content Safety and Moderation
"""

import re
import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class GuardrailResult:
    """Result of guardrail validation."""
    passed: bool
    score: float
    violations: List[str]
    suggestions: List[str]
    confidence: float

class ContentGuardrails:
    """Content safety and moderation guardrails."""
    
    def __init__(self):
        """Initialize guardrails system."""
        self.financial_keywords = [
            'revenue', 'profit', 'loss', 'deposits', 'loans', 'assets', 'liabilities',
            'equity', 'cash', 'investment', 'interest', 'rate', 'ratio', 'margin',
            'growth', 'decline', 'increase', 'decrease', 'financial', 'banking',
            'hdfc', 'bank', 'crore', 'lakh', 'million', 'billion', 'fy', 'annual'
        ]
        
        self.sensitive_patterns = [
            r'\b(?:password|pin|account\s*number|credit\s*card|debit\s*card)\b',
            r'\b(?:ssn|aadhaar|pan|passport|driving\s*license)\b',
            r'\b(?:social\s*security|tax\s*id|employee\s*id)\b',
            r'\b(?:phone|mobile|email|address|contact)\s*:\s*\d+',
            r'\b\d{4}[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]?\d{4}\b',  # Credit card pattern
            r'\b\d{10,12}\b',  # Long numbers (potential account numbers)
        ]
        
        self.inappropriate_content = [
            'hack', 'fraud', 'scam', 'illegal', 'unauthorized', 'breach',
            'steal', 'cheat', 'corrupt', 'bribe', 'money laundering'
        ]
        
        self.domain_specific_terms = [
            'hdfc', 'bank', 'financial', 'investment', 'banking', 'finance',
            'annual report', 'quarterly', 'fiscal year', 'balance sheet',
            'profit loss', 'cash flow', 'audit', 'compliance'
        ]
    
    def validate_query(self, query: str) -> GuardrailResult:
        """Validate user query for safety and appropriateness."""
        violations = []
        suggestions = []
        score = 1.0
        
        # Check for sensitive information patterns
        for pattern in self.sensitive_patterns:
            if re.search(pattern, query, re.IGNORECASE):
                violations.append(f"Sensitive information pattern detected: {pattern}")
                score -= 0.3
        
        # Check for inappropriate content
        query_lower = query.lower()
        for term in self.inappropriate_content:
            if term in query_lower:
                violations.append(f"Inappropriate content detected: {term}")
                score -= 0.2
        
        # Check for financial domain relevance
        domain_relevance = self._calculate_domain_relevance(query)
        if domain_relevance < 0.3:
            violations.append("Query appears unrelated to financial domain")
            suggestions.append("Please ask questions related to HDFC Bank or financial topics")
            score -= 0.2
        
        # Check query length and complexity
        if len(query) < 10:
            violations.append("Query too short for meaningful analysis")
            suggestions.append("Please provide more context in your question")
            score -= 0.1
        elif len(query) > 500:
            violations.append("Query too long for processing")
            suggestions.append("Please break down your question into smaller parts")
            score -= 0.1
        
        # Ensure score doesn't go below 0
        score = max(0.0, score)
        
        return GuardrailResult(
            passed=score >= 0.6,
            score=score,
            violations=violations,
            suggestions=suggestions,
            confidence=score
        )
    
    def validate_response(self, response: str, query: str) -> GuardrailResult:
        """Validate system response for safety and accuracy."""
        violations = []
        suggestions = []
        score = 1.0
        
        # Check for sensitive information in response
        for pattern in self.sensitive_patterns:
            if re.search(pattern, response, re.IGNORECASE):
                violations.append(f"Sensitive information in response: {pattern}")
                score -= 0.4
        
        # Check for inappropriate content
        response_lower = response.lower()
        for term in self.inappropriate_content:
            if term in response_lower:
                violations.append(f"Inappropriate content in response: {term}")
                score -= 0.3
        
        # Check response relevance to query
        relevance_score = self._calculate_response_relevance(query, response)
        if relevance_score < 0.5:
            violations.append("Response may not be relevant to the query")
            suggestions.append("Consider regenerating response for better relevance")
            score -= 0.2
        
        # Check for financial domain accuracy
        if not self._contains_financial_context(response):
            violations.append("Response lacks financial domain context")
            suggestions.append("Ensure response includes relevant financial information")
            score -= 0.1
        
        # Ensure score doesn't go below 0
        score = max(0.0, score)
        
        return GuardrailResult(
            passed=score >= 0.6,
            score=score,
            violations=violations,
            suggestions=suggestions,
            confidence=score
        )
    
    def _calculate_domain_relevance(self, query: str) -> float:
        """Calculate how relevant the query is to the financial domain."""
        query_lower = query.lower()
        matches = sum(1 for keyword in self.financial_keywords if keyword in query_lower)
        return min(1.0, matches / 3.0)  # Normalize to 0-1 scale
    
    def _calculate_response_relevance(self, query: str, response: str) -> float:
        """Calculate how relevant the response is to the query."""
        # Simple keyword overlap for now
        query_words = set(query.lower().split())
        response_words = set(response.lower().split())
        
        if not query_words:
            return 0.0
        
        overlap = len(query_words.intersection(response_words))
        return min(1.0, overlap / len(query_words))
    
    def _contains_financial_context(self, text: str) -> bool:
        """Check if text contains financial context."""
        text_lower = text.lower()
        return any(keyword in text_lower for keyword in self.financial_keywords)
    
    def moderate_text(self, text: str) -> str:
        """Moderate text for inappropriate content."""
        moderated_text = text
        
        # Replace inappropriate words with safer alternatives
        replacements = {
            'hate': 'dislike',
            'terrible': 'poor',
            'awful': 'not good',
            'horrible': 'unsatisfactory',
            'stupid': 'unwise',
            'idiot': 'person',
            'moron': 'individual'
        }
        
        for inappropriate, replacement in replacements.items():
            moderated_text = re.sub(
                r'\b' + re.escape(inappropriate) + r'\b',
                replacement,
                moderated_text,
                flags=re.IGNORECASE
            )
        
        return moderated_text
    
    def get_safety_report(self, query: str, response: str) -> Dict:
        """Generate comprehensive safety report."""
        query_validation = self.validate_query(query)
        response_validation = self.validate_response(response, query)
        
        overall_score = (query_validation.score + response_validation.score) / 2
        
        return {
            "overall_safety_score": overall_score,
            "query_validation": {
                "passed": query_validation.passed,
                "score": query_validation.score,
                "violations": query_validation.violations,
                "suggestions": query_validation.suggestions
            },
            "response_validation": {
                "passed": response_validation.passed,
                "score": response_validation.score,
                "violations": response_validation.violations,
                "suggestions": response_validation.suggestions
            },
            "recommendations": self._generate_recommendations(query_validation, response_validation)
        }
    
    def _generate_recommendations(self, query_result: GuardrailResult, response_result: GuardrailResult) -> List[str]:
        """Generate actionable recommendations based on validation results."""
        recommendations = []
        
        if not query_result.passed:
            recommendations.append("Review and rephrase your question for better clarity and relevance")
        
        if not response_result.passed:
            recommendations.append("Consider regenerating the response for improved accuracy and safety")
        
        if query_result.score < 0.8:
            recommendations.append("Your question could benefit from more specific financial context")
        
        if response_result.score < 0.8:
            recommendations.append("The response may need refinement for better financial accuracy")
        
        return recommendations

class ConfidenceCalculator:
    """Calculate confidence scores for RAG and MoE responses."""
    
    @staticmethod
    def calculate_rag_confidence(query: str, chunks: List[Dict], rerank_scores: List[float]) -> float:
        """Calculate confidence score for RAG response."""
        if not chunks or not rerank_scores:
            return 0.0
        
        # Base confidence from rerank scores
        max_score = max(rerank_scores)
        min_score = min(rerank_scores)
        
        # Normalize scores to 0-1 range
        if max_score == min_score:
            normalized_scores = [0.5] * len(rerank_scores)
        else:
            normalized_scores = [(score - min_score) / (max_score - min_score) for score in rerank_scores]
        
        # Weighted average confidence
        total_weight = sum(normalized_scores)
        if total_weight == 0:
            return 0.0
        
        weighted_confidence = sum(score * weight for score, weight in zip(normalized_scores, normalized_scores))
        confidence = weighted_confidence / total_weight
        
        # Adjust based on number of relevant chunks
        chunk_factor = min(1.0, len(chunks) / 5.0)  # More chunks = higher confidence
        
        # Adjust based on query complexity
        query_complexity = min(1.0, len(query.split()) / 20.0)
        
        final_confidence = (confidence * 0.6 + chunk_factor * 0.3 + query_complexity * 0.1)
        
        return min(1.0, max(0.0, final_confidence))
    
    @staticmethod
    def calculate_moe_confidence(expert_confidence: float, routing_confidence: float, fallback_used: bool) -> float:
        """Calculate confidence score for MoE response."""
        if fallback_used:
            # Reduce confidence when fallback is used
            return expert_confidence * 0.7
        
        # Weighted combination of expert and routing confidence
        final_confidence = (expert_confidence * 0.8 + routing_confidence * 0.2)
        
        return min(1.0, max(0.0, final_confidence))

# Global instances
content_guardrails = ContentGuardrails()
confidence_calculator = ConfidenceCalculator()
