"""
Generator Agent
Generates answers using retrieved context
"""
from typing import Dict, Any, List
import logging

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage

from ..utils.config import Config
from ..utils.llm_factory import LLMFactory

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GeneratorAgent:
    """
    Agent responsible for generating answers based on retrieved context
    """
    
    def __init__(self):
        # Initialize LLM for generation using factory
        # PLACEHOLDER: Experiment with different models and parameters
        self.llm = LLMFactory.create_generation_llm()
        
        # Generation prompt template
        self.generation_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful AI assistant that answers questions based on the provided context.

Your guidelines:
1. Answer ONLY based on the information in the provided context
2. If the context doesn't contain enough information to answer the question, clearly state this
3. Be concise but comprehensive
4. Cite which sources you used by referring to [Source N] numbers
5. If there are conflicting information in sources, acknowledge this
6. Do not make up information or use knowledge outside the provided context
7. Structure your answer clearly with appropriate formatting

Remember: Accuracy and honesty are more important than providing an answer."""),
            ("user", """Context from relevant documents:

{context}

---

Question: {query}

Please provide a comprehensive answer based on the context above:""")
        ])
    
    def generate_answer(
        self,
        query: str,
        context: str,
        additional_instructions: str = None,
    ) -> Dict[str, Any]:
        """
        Generate an answer based on query and context
        
        Args:
            query: User's question
            context: Retrieved and filtered context
            additional_instructions: Optional additional instructions for generation
            
        Returns:
            Dictionary containing the generated answer and metadata
        """
        logger.info(f"Generating answer for query: {query[:100]}...")
        
        try:
            # Check if context is empty
            if not context or context.strip() == "":
                logger.warning("No context provided for generation")
                return {
                    "answer": "I don't have enough information in the provided documents to answer this question.",
                    "status": "no_context",
                    "query": query,
                    "context_used": False,
                    "sources_cited": [],
                }
            
            # Prepare the prompt
            messages = self.generation_prompt.format_messages(
                query=query,
                context=context,
            )
            
            # Add additional instructions if provided
            if additional_instructions:
                messages.append(HumanMessage(content=f"\nAdditional instructions: {additional_instructions}"))
            
            # Generate answer
            response = self.llm.invoke(messages)
            answer = response.content
            
            # Extract cited sources from answer
            sources_cited = self._extract_cited_sources(answer)
            
            result = {
                "answer": answer,
                "status": "success",
                "query": query,
                "context_used": True,
                "sources_cited": sources_cited,
                "model_used": Config.get_active_llm_model(),
            }
            
            logger.info(f"Answer generated successfully (length: {len(answer)} chars)")
            return result
            
        except Exception as e:
            logger.error(f"Error generating answer: {str(e)}")
            return {
                "answer": f"An error occurred while generating the answer: {str(e)}",
                "status": "error",
                "query": query,
                "context_used": False,
                "sources_cited": [],
            }
    
    def _extract_cited_sources(self, answer: str) -> List[int]:
        """
        Extract source numbers cited in the answer
        
        Args:
            answer: Generated answer text
            
        Returns:
            List of source numbers cited
        """
        import re
        
        # Pattern to match [Source N] or [Source N]
        pattern = r'\[Source\s+(\d+)\]'
        matches = re.findall(pattern, answer, re.IGNORECASE)
        
        # Convert to integers and remove duplicates
        sources = sorted(set(int(m) for m in matches))
        
        logger.debug(f"Extracted {len(sources)} cited sources: {sources}")
        return sources
    
    def generate_with_fallback(
        self,
        query: str,
        context: str,
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        """
        Generate answer with retry logic
        
        Args:
            query: User's question
            context: Retrieved context
            max_retries: Maximum number of retry attempts
            
        Returns:
            Dictionary containing the generated answer
        """
        for attempt in range(max_retries + 1):
            try:
                result = self.generate_answer(query, context)
                
                if result["status"] == "success":
                    return result
                
                logger.warning(f"Generation attempt {attempt + 1} failed: {result['status']}")
                
            except Exception as e:
                logger.error(f"Generation attempt {attempt + 1} error: {str(e)}")
                
                if attempt == max_retries:
                    return {
                        "answer": "I encountered an error while trying to generate an answer. Please try again.",
                        "status": "error_max_retries",
                        "query": query,
                        "context_used": False,
                        "sources_cited": [],
                    }
        
        return {
            "answer": "Unable to generate an answer after multiple attempts.",
            "status": "failed",
            "query": query,
            "context_used": False,
            "sources_cited": [],
        }
    
    def refine_answer(
        self,
        original_answer: str,
        query: str,
        feedback: str,
        context: str,
    ) -> Dict[str, Any]:
        """
        Refine an answer based on feedback
        
        Args:
            original_answer: Previously generated answer
            query: Original query
            feedback: Feedback or correction instructions
            context: Original context
            
        Returns:
            Dictionary containing the refined answer
        """
        logger.info("Refining answer based on feedback")
        
        try:
            refinement_prompt = f"""Original Question: {query}

Your Previous Answer:
{original_answer}

Context:
{context}

Feedback/Correction Request:
{feedback}

Please provide a refined answer that addresses the feedback while staying true to the context:"""
            
            messages = [
                SystemMessage(content="You are refining a previous answer based on feedback. Maintain accuracy and cite sources."),
                HumanMessage(content=refinement_prompt),
            ]
            
            response = self.llm.invoke(messages)
            refined_answer = response.content
            
            sources_cited = self._extract_cited_sources(refined_answer)
            
            result = {
                "answer": refined_answer,
                "status": "refined",
                "query": query,
                "context_used": True,
                "sources_cited": sources_cited,
                "refinement_applied": True,
            }
            
            logger.info("Answer refined successfully")
            return result
            
        except Exception as e:
            logger.error(f"Error refining answer: {str(e)}")
            return {
                "answer": original_answer,
                "status": "refinement_failed",
                "query": query,
                "sources_cited": [],
                "refinement_applied": False,
            }