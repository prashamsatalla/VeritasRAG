"""
Relevance Agent
Retrieves and scores relevant information from the vector database
"""
from typing import List, Dict, Any, Tuple
import logging
import json
import re
import traceback

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

from ..utils.config import Config
from ..utils.misc import parse_json
from ..utils.llm_factory import LLMFactory
from ..vectorstore.vector_manager import VectorStoreManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RelevanceAgent:
    """
    Agent responsible for retrieving and scoring document relevance
    """
    
    def __init__(self, vector_manager: VectorStoreManager):
        self.vector_manager = vector_manager
        
        # Initialize LLM for relevance scoring using factory
        # PLACEHOLDER: Experiment with different models and temperatures
        self.llm = LLMFactory.create_scoring_llm()
        
        # Relevance scoring prompt
        self.relevance_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a relevance scoring expert. Your task is to evaluate how relevant a document chunk is to a given query.

Score the relevance on a scale of 0.0 to 1.0:
- 0.0-0.3: Not relevant - document is off-topic or unrelated
- 0.4-0.6: Somewhat relevant - document contains related information but may not directly answer the query
- 0.7-0.9: Highly relevant - document contains information that directly addresses the query
- 1.0: Perfect match - document precisely answers the query

Return ONLY a JSON object with this format:
{{"relevance_score": <float>, "reasoning": "<brief explanation>"}}"""),
            ("user", """Query: {query}

Document Chunk:
{document}

Evaluate the relevance:""")
        ])
    
    def retrieve_documents(
        self,
        query: str,
        k: int = None,
    ) -> List[Document]:
        """
        Retrieve documents from vector store
        
        Args:
            query: User query
            k: Number of documents to retrieve
            
        Returns:
            List of retrieved documents
        """
        k = k or Config.TOP_K_RETRIEVAL
        
        try:
            # Perform similarity search with scores
            results_with_scores = self.vector_manager.similarity_search_with_score(
                query=query,
                k=k,
            )
            
            if not results_with_scores:
                logger.warning("No documents retrieved from vector store")
                return []
            
            # Extract documents and log scores
            documents = []
            for doc, score in results_with_scores:
                doc.metadata["similarity_score"] = float(score)
                documents.append(doc)
                logger.debug(f"Retrieved doc with similarity score: {score:.4f}")
            
            logger.info(f"Retrieved {len(documents)} documents")
            return documents
            
        except Exception as e:
            logger.error(f"Error retrieving documents: {str(e)}")
            return []
    
    def score_relevance(
        self,
        query: str,
        document: Document,
    ) -> Tuple[float, str]:
        """
        Score the relevance of a document to a query using LLM
        
        Args:
            query: User query
            document: Document to score
            
        Returns:
            Tuple of (relevance_score, reasoning)
        """
        try:
            # Create the prompt
            messages = self.relevance_prompt.format_messages(
                query=query,
                document=document.page_content,  # Limit for context
            )
            
            # #print("\n\n",document.page_content,"\n\n")
            # Get LLM response
            response = self.llm.invoke(messages)
            #print("\n",response.content,"\n")
            # Parse JSON response
            try:
                result = json.loads(response.content)
            except Exception as parse_err:
                result = parse_json(response.content)
                
            relevance_score = float(result.get("relevance_score", 0.0))
            reasoning = result.get("reasoning", "No reasoning provided")
            
            # Validate score range
            relevance_score = max(0.0, min(1.0, relevance_score))
            
            logger.debug(f"Relevance score: {relevance_score:.4f}")
            return relevance_score, reasoning
            
        except Exception as e:
            logger.error(f"Error scoring relevance: {str(e)}")
            # Return low score on error
            return 0.0, f"Error during scoring: {str(e)}"
    
    def filter_by_relevance(
        self,
        query: str,
        documents: List[Document],
        threshold: float = None,
    ) -> List[Dict[str, Any]]:
        """
        Filter documents by relevance score
        
        Args:
            query: User query
            documents: List of documents to filter
            threshold: Minimum relevance score (default from config)
            
        Returns:
            List of relevant documents with scores
        """
        threshold = threshold or Config.RELEVANCE_THRESHOLD
        
        relevant_docs = []
        
        for doc in documents:
            # Score the document
            relevance_score, reasoning = self.score_relevance(query, doc)
            
            # Add score to metadata
            doc.metadata["relevance_score"] = relevance_score
            doc.metadata["relevance_reasoning"] = reasoning
            
            # Filter by threshold
            if relevance_score >= threshold:
                relevant_docs.append({
                    "document": doc,
                    "relevance_score": relevance_score,
                    "reasoning": reasoning,
                })
                logger.info(f"Document passed relevance filter: {relevance_score:.4f}")
            else:
                logger.debug(f"Document filtered out: {relevance_score:.4f} < {threshold}")
        
        # Sort by relevance score (descending)
        relevant_docs.sort(key=lambda x: x["relevance_score"], reverse=True)
        
        logger.info(f"Filtered to {len(relevant_docs)} relevant documents")
        return relevant_docs
    
    def retrieve_and_score(
        self,
        query: str,
        k: int = None,
        threshold: float = None,
    ) -> Dict[str, Any]:
        """
        Complete retrieval and scoring pipeline
        
        Args:
            query: User query
            k: Number of documents to retrieve
            threshold: Minimum relevance score
            
        Returns:
            Dictionary containing relevant documents and metadata
        """
        logger.info(f"Starting retrieval for query: {query[:100]}...")
        
        # Step 1: Retrieve documents
        documents = self.retrieve_documents(query, k=k)
        
        if not documents:
            return {
                "query": query,
                "relevant_documents": [],
                "total_retrieved": 0,
                "total_relevant": 0,
                "status": "no_documents_found",
            }
        
        # Step 2: Score and filter by relevance
        relevant_docs = self.filter_by_relevance(
            query=query,
            documents=documents,
            threshold=threshold,
        )
        
        # Prepare response
        result = {
            "query": query,
            "relevant_documents": relevant_docs,
            "total_retrieved": len(documents),
            "total_relevant": len(relevant_docs),
            "status": "success" if relevant_docs else "no_relevant_documents",
            "threshold_used": threshold or Config.RELEVANCE_THRESHOLD,
        }
        
        logger.info(
            f"Retrieval complete: {result['total_retrieved']} retrieved, "
            f"{result['total_relevant']} relevant"
        )
        
        return result
    
    def get_context_for_generation(self, relevant_docs: List[Dict[str, Any]]) -> str:
        """
        Format relevant documents into context for generation
        
        Args:
            relevant_docs: List of relevant documents with scores
            
        Returns:
            Formatted context string
        """
        if not relevant_docs:
            return ""
        
        context_parts = []
        for idx, doc_info in enumerate(relevant_docs, 1):
            doc = doc_info["document"]
            score = doc_info["relevance_score"]
            
            context_parts.append(
                f"[Source {idx}] (Relevance: {score:.2f})\n{doc.page_content}\n"
            )
        
        context = "\n---\n".join(context_parts)
        logger.debug(f"Generated context with {len(relevant_docs)} sources")
        
        return context
    

if __name__ == "__main__":
    # Example usage (requires proper setup of VectorStoreManager and LLM)
    vector_manager = VectorStoreManager()  # Placeholder initialization
    relevance_agent = RelevanceAgent(vector_manager)
    
    sample_query = "What are the benefits of using renewable energy?"
    result = relevance_agent.retrieve_and_score(sample_query)
    
    #print(json.dumps(result, indent=2))