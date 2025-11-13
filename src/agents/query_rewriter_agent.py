"""
Query Rewriter Agent
Rewrites user queries for better retrieval performance
"""
from typing import Dict, Any, List
import logging
import json
import re

from langchain_core.prompts import ChatPromptTemplate

from ..utils.config import Config
from ..utils.misc import parse_json
from ..utils.llm_factory import LLMFactory

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QueryRewriterAgent:
    """
    Agent responsible for rewriting queries to improve retrieval
    Handles query expansion, clarification, and optimization
    """
    
    def __init__(self):
        # Initialize LLM for query rewriting
        # PLACEHOLDER: Experiment with different models
        self.llm = LLMFactory.create_scoring_llm()
        
        # Query rewriting prompt
        self.rewrite_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a query optimization expert. Your task is to rewrite user queries to improve document retrieval in a RAG system.

Your goals:
1. **Expand abbreviations and acronyms** - Make them explicit
2. **Add context** - Include relevant synonyms and related terms
3. **Clarify ambiguity** - Make the intent crystal clear
4. **Optimize for search** - Use keywords likely to appear in documents
5. **Preserve intent** - Don't change what the user is asking
6. **Generate variations** - Create 2-3 versions for comprehensive retrieval

Return a JSON object with this exact format:
{{
    "original_query": "<original query>",
    "primary_rewrite": "<best optimized version>",
    "alternative_rewrites": ["<version 2>", "<version 3>"],
    "key_terms": ["<important term 1>", "<important term 2>", ...],
    "search_strategy": "<brief explanation of optimization approach>"
}}

Examples:

Original: "What's ML?"
{{
    "original_query": "What's ML?",
    "primary_rewrite": "What is machine learning and how does it work?",
    "alternative_rewrites": [
        "Explain machine learning concepts and applications",
        "Define ML artificial intelligence algorithms"
    ],
    "key_terms": ["machine learning", "ML", "artificial intelligence", "algorithms"],
    "search_strategy": "Expanded abbreviation, added context about definition and mechanisms"
}}

Original: "benefits of exercise"
{{
    "original_query": "benefits of exercise",
    "primary_rewrite": "What are the health benefits of physical exercise and fitness activities?",
    "alternative_rewrites": [
        "Physical fitness exercise advantages for health and wellness",
        "How does regular exercise improve health outcomes"
    ],
    "key_terms": ["exercise", "physical fitness", "health benefits", "wellness", "physical activity"],
    "search_strategy": "Added health context, included synonyms for comprehensive search"
}}"""),
            ("user", "Rewrite this query for optimal document retrieval:\n\n{query}")
        ])
        
        # Multi-query generation prompt for advanced retrieval
        self.multi_query_prompt = ChatPromptTemplate.from_messages([
            ("system", """Generate multiple search queries from different perspectives to ensure comprehensive retrieval.

Create 3-5 related queries that:
- Approach the question from different angles
- Use different terminology
- Break down complex questions into sub-questions
- Cover different aspects of the topic

Return ONLY a JSON array of query strings:
["query 1", "query 2", "query 3", ...]"""),
            ("user", "Generate multiple search queries for:\n\n{query}")
        ])
    
    def rewrite_query(self, query: str) -> Dict[str, Any]:
        """
        Rewrite a single query for better retrieval
        
        Args:
            query: Original user query
            
        Returns:
            Dictionary containing rewritten queries and metadata
        """
        logger.info(f"Rewriting query: {query[:100]}...")
        
        try:
            # Create the prompt
            messages = self.rewrite_prompt.format_messages(query=query)
            
            # Get LLM response
            response = self.llm.invoke(messages)
            
            # Parse JSON response
            try:
                result = json.loads(response.content)
            except Exception as parse_err:
                result = parse_json(response.content)
            
            # Add processing metadata
            result["status"] = "success"
            result["num_variations"] = 1 + len(result.get("alternative_rewrites", []))
            
            logger.info(
                f"Query rewritten successfully: "
                f"{result['num_variations']} variations generated"
            )
            
            return result
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse rewrite response: {str(e)}")
            # Fallback to original query
            return self._create_fallback_result(query, "json_parse_error")
            
        except Exception as e:
            logger.error(f"Error rewriting query: {str(e)}")
            return self._create_fallback_result(query, str(e))
    
    def generate_multi_queries(self, query: str) -> List[str]:
        """
        Generate multiple query variations for comprehensive retrieval
        
        Args:
            query: Original user query
            
        Returns:
            List of query variations
        """
        logger.info(f"Generating multi-queries for: {query[:100]}...")
        
        try:
            # Create the prompt
            messages = self.multi_query_prompt.format_messages(query=query)
            
            # Get LLM response
            response = self.llm.invoke(messages)
            
            # Parse JSON array
            try:
                queries = json.loads(response.content)
            except Exception as parse_err:
                queries = self.parse_json(response.content)
            
            # Always include original query
            if query not in queries:
                queries.insert(0, query)
            
            logger.info(f"Generated {len(queries)} query variations")
            return queries
            
        except Exception as e:
            logger.error(f"Error generating multi-queries: {str(e)}")
            # Fallback to original query only
            return [query]
    
    def _create_fallback_result(self, query: str, error: str) -> Dict[str, Any]:
        """
        Create a fallback result when rewriting fails
        
        Args:
            query: Original query
            error: Error message
            
        Returns:
            Fallback result dictionary
        """
        return {
            "original_query": query,
            "primary_rewrite": query,
            "alternative_rewrites": [],
            "key_terms": query.split(),
            "search_strategy": "Fallback: Using original query due to error",
            "status": "fallback",
            "error": error,
            "num_variations": 1,
        }
    
    def extract_key_terms(self, query: str) -> List[str]:
        """
        Extract key search terms from a query
        
        Args:
            query: User query
            
        Returns:
            List of key terms
        """
        # Quick extraction without LLM call
        # Remove common words and extract meaningful terms
        stop_words = {
            'what', 'is', 'are', 'the', 'a', 'an', 'how', 'why', 'where', 
            'when', 'who', 'which', 'do', 'does', 'can', 'could', 'would',
            'should', 'will', 'about', 'of', 'in', 'on', 'at', 'to', 'for'
        }
        
        words = query.lower().split()
        key_terms = [w for w in words if w not in stop_words and len(w) > 2]
        
        return key_terms if key_terms else words
    
    def get_all_query_variations(
        self,
        query: str,
        use_multi_query: bool = True,
    ) -> List[str]:
        """
        Get all query variations for retrieval
        
        Args:
            query: Original query
            use_multi_query: Whether to generate multiple perspectives
            
        Returns:
            List of all query variations to use for retrieval
        """
        all_queries = [query]  # Always include original
        
        try:
            # Get rewritten versions
            rewrite_result = self.rewrite_query(query)
            
            if rewrite_result["status"] == "success":
                # Add primary rewrite
                primary = rewrite_result.get("primary_rewrite")
                if primary and primary != query:
                    all_queries.append(primary)
                
                # Add alternatives
                alternatives = rewrite_result.get("alternative_rewrites", [])
                all_queries.extend(alternatives)
            
            # Optionally add multi-query variations
            if use_multi_query:
                multi_queries = self.generate_multi_queries(query)
                # Add unique queries only
                for mq in multi_queries:
                    if mq not in all_queries:
                        all_queries.append(mq)
            
            # Remove duplicates while preserving order
            seen = set()
            unique_queries = []
            for q in all_queries:
                if q.lower() not in seen:
                    seen.add(q.lower())
                    unique_queries.append(q)
            
            logger.info(f"Generated {len(unique_queries)} unique query variations")
            return unique_queries
            
        except Exception as e:
            logger.error(f"Error getting query variations: {str(e)}")
            return [query]  # Fallback to original
    
    def optimize_for_domain(
        self,
        query: str,
        domain_hints: List[str] = None,
    ) -> str:
        """
        Optimize query for a specific domain
        
        Args:
            query: Original query
            domain_hints: List of domain-specific terms or context
            
        Returns:
            Domain-optimized query
        """
        if not domain_hints:
            return query
        
        try:
            domain_context = ", ".join(domain_hints)
            
            optimization_prompt = f"""Optimize this query for a domain with these characteristics: {domain_context}

Original query: {query}

Return an optimized query that incorporates relevant domain terminology:"""
            
            response = self.llm.invoke(optimization_prompt)
            optimized = response.content.strip()
            
            logger.info(f"Domain-optimized query: {optimized}")
            return optimized
            
        except Exception as e:
            logger.error(f"Error in domain optimization: {str(e)}")
            return query
    
    def analyze_query_complexity(self, query: str) -> Dict[str, Any]:
        """
        Analyze query complexity and characteristics
        
        Args:
            query: User query
            
        Returns:
            Dictionary with complexity analysis
        """
        words = query.split()
        
        analysis = {
            "word_count": len(words),
            "char_count": len(query),
            "has_question_words": any(
                qw in query.lower() 
                for qw in ['what', 'why', 'how', 'when', 'where', 'who', 'which']
            ),
            "is_question": query.strip().endswith('?'),
            "complexity": "simple" if len(words) <= 5 else "moderate" if len(words) <= 10 else "complex",
            "needs_expansion": len(words) <= 3,
            "has_abbreviations": any(w.isupper() and len(w) <= 5 for w in words),
        }
        
        return analysis
    
    def get_rewrite_strategy(self, query: str) -> str:
        """
        Determine the best rewriting strategy for a query
        
        Args:
            query: User query
            
        Returns:
            Strategy name
        """
        analysis = self.analyze_query_complexity(query)
        
        if analysis["needs_expansion"]:
            return "expand"
        elif analysis["has_abbreviations"]:
            return "clarify_abbreviations"
        elif analysis["complexity"] == "complex":
            return "decompose"
        else:
            return "enhance"
        

if __name__ == "__main__":
    # Simple test
    agent = QueryRewriterAgent()
    test_query = "Benefits of AI in healthcare"
    result = agent.rewrite_query(test_query)
    print(json.dumps(result, indent=2))
    variations = agent.get_all_query_variations(test_query)
    print("All Query Variations:")
    for v in variations:
        print(f"- {v}")
    key_terms = agent.extract_key_terms(test_query)
    print(f"Key Terms: {key_terms}")