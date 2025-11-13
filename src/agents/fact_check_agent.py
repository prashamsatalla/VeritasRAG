"""
Fact-Check Agent
Validates generated answers against source documents
"""
from typing import Dict, Any, List
import logging
import json

from langchain_core.prompts import ChatPromptTemplate

from ..utils.config import Config
from ..utils.misc import parse_json
from ..utils.llm_factory import LLMFactory

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FactCheckAgent:
    """
    Agent responsible for fact-checking generated answers against source documents
    """
    
    def __init__(self):
        # Initialize LLM for fact-checking using factory
        # PLACEHOLDER: Experiment with different models
        self.llm = LLMFactory.create_scoring_llm()
        
        # Fact-checking prompt
        self.fact_check_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a meticulous fact-checker. Your task is to verify if a generated answer is factually consistent with the provided source documents.

Evaluate the answer on these criteria:

1. **Factual Accuracy** (0.0-1.0): Are all facts in the answer supported by the sources?
2. **Hallucination Check** (0.0-1.0): Does the answer contain information NOT in the sources?
3. **Source Attribution** (0.0-1.0): Are claims properly linked to sources?
4. **Completeness** (0.0-1.0): Does the answer address the query adequately?

Overall Consistency Score (0.0-1.0):
- 0.0-0.4: Major inconsistencies or hallucinations
- 0.5-0.6: Some unsupported claims
- 0.7-0.8: Mostly consistent with minor issues
- 0.9-1.0: Fully consistent and well-supported

Return ONLY a JSON object:
{{
    "overall_score": <float>,
    "factual_accuracy": <float>,
    "hallucination_score": <float>,
    "source_attribution": <float>,
    "completeness": <float>,
    "issues_found": [<list of specific issues>],
    "verdict": "<pass/warning/fail>",
    "reasoning": "<explanation>"
}}"""),
            ("user", """Source Documents:
{context}

---

Generated Answer to Check:
{answer}

---

Original Query: {query}

Perform a thorough fact-check:""")
        ])
    
    def fact_check(
        self,
        answer: str,
        context: str,
        query: str,
    ) -> Dict[str, Any]:
        """
        Perform fact-checking on generated answer
        
        Args:
            answer: Generated answer to check
            context: Source documents/context used
            query: Original user query
            
        Returns:
            Dictionary containing fact-check results
        """
        logger.info("Starting fact-check process...")
        
        try:
            # Check for empty inputs
            if not answer or not context:
                logger.warning("Empty answer or context provided for fact-checking")
                return {
                    "overall_score": 0.0,
                    "verdict": "fail",
                    "reasoning": "Cannot fact-check: empty answer or context",
                    "status": "invalid_input",
                }
            
            # Create prompt
            messages = self.fact_check_prompt.format_messages(
                context=context[:8000],  # Limit context size
                answer=answer[:4000],    # Limit answer size
                query=query,
            )
            
            # Get LLM response
            response = self.llm.invoke(messages)
            
            # Parse JSON response
            try:
                result = json.loads(response.content)
            except Exception as parse_err:
                result = parse_json(response.content)
            
            # Validate and normalize scores
            result["overall_score"] = max(0.0, min(1.0, float(result.get("overall_score", 0.0))))
            result["factual_accuracy"] = max(0.0, min(1.0, float(result.get("factual_accuracy", 0.0))))
            result["hallucination_score"] = max(0.0, min(1.0, float(result.get("hallucination_score", 0.0))))
            result["source_attribution"] = max(0.0, min(1.0, float(result.get("source_attribution", 0.0))))
            result["completeness"] = max(0.0, min(1.0, float(result.get("completeness", 0.0))))
            
            # Ensure verdict exists
            if "verdict" not in result:
                result["verdict"] = self._determine_verdict(result["overall_score"])
            
            result["status"] = "success"
            result["query"] = query
            
            logger.info(
                f"Fact-check complete - Score: {result['overall_score']:.2f}, "
                f"Verdict: {result['verdict']}"
            )
            
            return result
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse fact-check response: {str(e)}")
            return self._create_error_result(query, "json_parse_error")
            
        except Exception as e:
            logger.error(f"Error during fact-checking: {str(e)}")
            return self._create_error_result(query, str(e))
    
    def _determine_verdict(self, score: float) -> str:
        """Determine verdict based on score"""
        if score >= Config.FACT_CHECK_THRESHOLD:
            return "pass"
        elif score >= 0.6:
            return "warning"
        else:
            return "fail"
    
    def _create_error_result(self, query: str, error_msg: str) -> Dict[str, Any]:
        """Create error result for fact-check"""
        return {
            "overall_score": 0.0,
            "factual_accuracy": 0.0,
            "hallucination_score": 0.0,
            "source_attribution": 0.0,
            "completeness": 0.0,
            "issues_found": [f"Fact-check error: {error_msg}"],
            "verdict": "error",
            "reasoning": f"Unable to complete fact-check: {error_msg}",
            "status": "error",
            "query": query,
        }
    
    def verify_claims(
        self,
        answer: str,
        context: str,
    ) -> List[Dict[str, Any]]:
        """
        Extract and verify individual claims from the answer
        
        Args:
            answer: Generated answer
            context: Source context
            
        Returns:
            List of claims with verification status
        """
        logger.info("Extracting and verifying individual claims...")
        
        try:
            claim_extraction_prompt = f"""Extract all factual claims from this answer:

{answer}

Return a JSON array of claims:
[{{"claim": "<claim text>", "type": "<fact/opinion/inference>"}}]"""
            
            messages = [
                {"role": "system", "content": "Extract factual claims from text."},
                {"role": "user", "content": claim_extraction_prompt},
            ]
            
            response = self.llm.invoke(messages)
            try:
                claims = json.loads(response.content)
            except Exception as parse_err:
                claims = parse_json(response.content)
            
            # Verify each claim against context
            verified_claims = []
            for claim_obj in claims:
                claim = claim_obj.get("claim", "")
                
                verification_prompt = f"""Source Context:
{context}

Claim to verify: "{claim}"

Is this claim supported by the context? Return JSON:
{{"supported": true/false, "evidence": "<supporting text or explanation>"}}"""
                
                verification_response = self.llm.invoke([
                    {"role": "user", "content": verification_prompt}
                ])
                try:
                    verification = json.loads(verification_response.content)
                except Exception as parse_err:
                    verification = parse_json(verification_response.content)
                
                verified_claims.append({
                    "claim": claim,
                    "type": claim_obj.get("type", "unknown"),
                    "supported": verification.get("supported", False),
                    "evidence": verification.get("evidence", ""),
                })
            
            logger.info(f"Verified {len(verified_claims)} claims")
            return verified_claims
            
        except Exception as e:
            logger.error(f"Error verifying claims: {str(e)}")
            return []
    
    def generate_fact_check_report(
        self,
        fact_check_result: Dict[str, Any],
        answer: str,
    ) -> str:
        """
        Generate a human-readable fact-check report
        
        Args:
            fact_check_result: Results from fact_check method
            answer: The checked answer
            
        Returns:
            Formatted report string
        """
        report_lines = [
            "=" * 60,
            "FACT-CHECK REPORT",
            "=" * 60,
            "",
            f"Overall Consistency Score: {fact_check_result.get('overall_score', 0):.2f}/1.00",
            f"Verdict: {fact_check_result.get('verdict', 'unknown').upper()}",
            "",
            "Detailed Scores:",
            f"  • Factual Accuracy: {fact_check_result.get('factual_accuracy', 0):.2f}",
            f"  • Hallucination Check: {fact_check_result.get('hallucination_score', 0):.2f}",
            f"  • Source Attribution: {fact_check_result.get('source_attribution', 0):.2f}",
            f"  • Completeness: {fact_check_result.get('completeness', 0):.2f}",
            "",
        ]
        
        # Add issues if found
        issues = fact_check_result.get('issues_found', [])
        if issues:
            report_lines.append("Issues Identified:")
            for issue in issues:
                report_lines.append(f"  ⚠ {issue}")
            report_lines.append("")
        
        # Add reasoning
        reasoning = fact_check_result.get('reasoning', 'No reasoning provided')
        report_lines.extend([
            "Analysis:",
            reasoning,
            "",
            "=" * 60,
        ])
        
        return "\n".join(report_lines)
    
    def should_regenerate(
        self,
        fact_check_result: Dict[str, Any],
        threshold: float = None,
    ) -> bool:
        """
        Determine if answer should be regenerated based on fact-check
        
        Args:
            fact_check_result: Results from fact_check method
            threshold: Minimum acceptable score
            
        Returns:
            True if regeneration is recommended
        """
        threshold = threshold or Config.FACT_CHECK_THRESHOLD
        score = fact_check_result.get("overall_score", 0.0)
        
        should_regen = score < threshold
        
        if should_regen:
            logger.warning(
                f"Recommending regeneration: score {score:.2f} below threshold {threshold}"
            )
        
        return should_regen