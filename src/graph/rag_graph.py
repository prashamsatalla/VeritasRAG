"""
Self-Correcting RAG Graph
Orchestrates the RAG pipeline using LangGraph with query rewriting
"""
from typing import Dict, Any, List, TypedDict
import logging

from langgraph.graph import StateGraph, END
from langchain_core.documents import Document

from ..agents.query_rewriter_agent import QueryRewriterAgent
from ..agents.relevance_agent import RelevanceAgent
from ..agents.generator_agent import GeneratorAgent
from ..agents.fact_check_agent import FactCheckAgent
from ..vectorstore.vector_manager import VectorStoreManager
from ..utils.config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Define the state for our graph
class RAGState(TypedDict):
    """State object for the RAG pipeline"""
    query: str
    original_query: str
    rewritten_query: str
    query_variations: List[str]
    retrieved_documents: List[Document]
    relevant_documents: List[Dict[str, Any]]
    context: str
    answer: str
    fact_check_result: Dict[str, Any]
    iteration: int
    max_iterations: int
    status: str
    metadata: Dict[str, Any]


class SelfCorrectingRAGGraph:
    """
    Orchestrates the self-correcting RAG pipeline using LangGraph
    """
    
    def __init__(self, vector_manager: VectorStoreManager):
        self.vector_manager = vector_manager
        
        # Initialize agents
        self.relevance_agent = RelevanceAgent(vector_manager)
        self.generator_agent = GeneratorAgent()
        self.fact_check_agent = FactCheckAgent()
        
        # Build the graph
        self.graph = self._build_graph()
        
        self.llm_model_name = Config.get_llm_config()["model"]

        logger.info("Self-Correcting RAG Graph initialized")
    
    def _build_graph(self) -> StateGraph:
        """
        Build the LangGraph workflow
        """
        # Create state graph
        workflow = StateGraph(RAGState)
        
        # Add nodes
        workflow.add_node("rewrite_query", self._rewrite_query_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("generate", self._generate_node)
        workflow.add_node("fact_check", self._fact_check_node)
        workflow.add_node("finalize", self._finalize_node)
        
        # Define edges
        workflow.set_entry_point("rewrite_query")

        # From rewrite_query to retrieve
        workflow.add_edge("rewrite_query", "retrieve")
        
        # From retrieve to generate
        workflow.add_edge("retrieve", "generate")
        
        # From generate to fact_check
        workflow.add_edge("generate", "fact_check")
        
        # From fact_check, decide whether to retry or finalize
        workflow.add_conditional_edges(
            "fact_check",
            self._should_retry,
            {
                "retry": "retrieve",  # Go back to retrieve for retry
                "finalize": "finalize",  # Proceed to finalize
            }
        )
        
        # From finalize to end
        workflow.add_edge("finalize", END)
        
        return workflow.compile()
    
    def _retrieve_node(self, state: RAGState) -> RAGState:
        """
        Retrieval node: Get relevant documents with query rewriting
        """
        logger.info(f"[RETRIEVE] Iteration {state.get('iteration', 1)}")
        
        try:
            # Retrieve and score documents (with query rewriting)
            retrieval_result = self.relevance_agent.retrieve_and_score(
                query=state["query"],
                k=Config.TOP_K_RETRIEVAL,
                threshold=Config.RELEVANCE_THRESHOLD
            )
            
            state["relevant_documents"] = retrieval_result["relevant_documents"]
            state["metadata"]["retrieval_stats"] = {
                "total_retrieved": retrieval_result["total_retrieved"],
                "total_relevant": retrieval_result["total_relevant"],
                "threshold": retrieval_result["threshold_used"],
                "query_rewrite_used": retrieval_result.get("query_rewrite_used", False),
            }
            
            # Generate context for generation
            state["context"] = self.relevance_agent.get_context_for_generation(
                state["relevant_documents"]
            )
            
            if not state["relevant_documents"]:
                state["status"] = "no_relevant_documents"
                logger.warning("No relevant documents found")
            else:
                state["status"] = "documents_retrieved"
                logger.info(
                    f"Retrieved {len(state['relevant_documents'])} relevant documents "
                    f"(Query rewrite: {retrieval_result.get('query_rewrite_used', False)})"
                )
            
        except Exception as e:
            logger.error(f"Error in retrieve node: {str(e)}")
            state["status"] = "retrieval_error"
            state["metadata"]["error"] = str(e)
        
        return state
    
    def _generate_node(self, state: RAGState) -> RAGState:
        """
        Generation node: Generate answer from context
        """
        logger.info("[GENERATE] Generating answer")
        
        try:
            # Check if we have context
            if not state["context"]:
                logger.warning("No context available for generation")
                state["answer"] = "I don't have enough relevant information to answer this question."
                state["status"] = "no_context"
                return state
            
            # Generate answer
            generation_result = self.generator_agent.generate_answer(
                query=state["query"],
                context=state["context"],
            )
            
            state["answer"] = generation_result["answer"]
            state["metadata"]["generation_stats"] = {
                "status": generation_result["status"],
                "sources_cited": generation_result["sources_cited"],
                "model_used": generation_result.get("model_used", self.llm_model_name),
            }
            
            if generation_result["status"] == "success":
                state["status"] = "answer_generated"
                logger.info("Answer generated successfully")
            else:
                state["status"] = "generation_error"
                logger.warning(f"Generation issue: {generation_result['status']}")
            
        except Exception as e:
            logger.error(f"Error in generate node: {str(e)}")
            state["answer"] = f"Error generating answer: {str(e)}"
            state["status"] = "generation_error"
            state["metadata"]["error"] = str(e)
        
        return state
    
    def _fact_check_node(self, state: RAGState) -> RAGState:
        """
        Fact-check node: Verify answer against sources
        """
        logger.info("[FACT_CHECK] Verifying answer")
        
        try:
            # Perform fact-check
            fact_check_result = self.fact_check_agent.fact_check(
                answer=state["answer"],
                context=state["context"],
                query=state["query"],
            )
            
            state["fact_check_result"] = fact_check_result
            state["metadata"]["fact_check_stats"] = {
                "overall_score": fact_check_result.get("overall_score", 0.0),
                "verdict": fact_check_result.get("verdict", "unknown"),
                "iteration": state.get("iteration", 1),
            }
            
            score = fact_check_result.get("overall_score", 0.0)
            verdict = fact_check_result.get("verdict", "unknown")
            
            logger.info(f"Fact-check complete - Score: {score:.2f}, Verdict: {verdict}")
            
            # Update status based on fact-check result
            if verdict == "pass":
                state["status"] = "fact_check_passed"
            elif verdict == "warning":
                state["status"] = "fact_check_warning"
            else:
                state["status"] = "fact_check_failed"
            
        except Exception as e:
            logger.error(f"Error in fact_check node: {str(e)}")
            state["fact_check_result"] = {
                "overall_score": 0.0,
                "verdict": "error",
                "reasoning": str(e),
            }
            state["status"] = "fact_check_error"
        
        return state
    
    def _rewrite_query_node(self, state: RAGState) -> RAGState:
        """
        Query Rewriting node: Rewrite the user query for better retrieval
        """
        logger.info("[REWRITE_QUERY] Rewriting query")
        
        try:
            # Initialize Query Rewriter Agent
            query_rewriter = QueryRewriterAgent()
            
            # Rewrite the query
            rewritten_query = query_rewriter.rewrite_query(state["query"])
            state["rewritten_query"] = rewritten_query.get("primary_rewrite", state["query"])
            state["query_variations"] = rewritten_query.get("alternative_rewrites", [state["rewritten_query"]])
            # Update the query in state for retrieval
            state["query"] = state["rewritten_query"]
            
            logger.info(f"Query rewritten to: {rewritten_query}")
            
        except Exception as e:
            logger.error(f"Error in rewrite_query node: {str(e)}")
            state["rewritten_query"] = state["query"]  # Fallback to original query
            state["metadata"]["error"] = str(e)
        
        return state

    def _should_retry(self, state: RAGState) -> str:
        """
        Decision function: Should we retry or finalize?
        """
        iteration = state.get("iteration", 1)
        max_iterations = state.get("max_iterations", Config.MAX_RETRIEVAL_ATTEMPTS)
        
        # Check if we've exceeded max iterations
        if iteration >= max_iterations:
            logger.info(f"Max iterations ({max_iterations}) reached, finalizing")
            return "finalize"
        
        # Check fact-check result
        fact_check_result = state.get("fact_check_result", {})
        score = fact_check_result.get("overall_score", 0.0)
        
        # PLACEHOLDER: Adjust retry logic based on your needs
        if score < Config.FACT_CHECK_THRESHOLD:
            logger.info(f"Score {score:.2f} below threshold, retrying (iteration {iteration + 1})")
            if state["query_variations"]:
                # Use next query variation if available
                next_variation = state["query_variations"].pop(0)
                state["query"] = next_variation
                logger.info(f"Using next query variation for retry: {next_variation}")
            state["iteration"] = iteration + 1
            return "retry"
        
        logger.info(f"Score {score:.2f} acceptable, finalizing")
        return "finalize"
    
    def _finalize_node(self, state: RAGState) -> RAGState:
        """
        Finalize node: Prepare final response
        """
        logger.info("[FINALIZE] Preparing final response")
        
        try:
            # Generate fact-check report if available
            if state.get("fact_check_result"):
                report = self.fact_check_agent.generate_fact_check_report(
                    fact_check_result=state["fact_check_result"],
                    answer=state["answer"],
                )
                state["metadata"]["fact_check_report"] = report
            
            # Mark as complete
            state["status"] = "complete"
            
            # Log final statistics
            logger.info(
                f"Pipeline complete - Iterations: {state.get('iteration', 1)}, "
                f"Final score: {state.get('fact_check_result', {}).get('overall_score', 0):.2f}"
            )
            
        except Exception as e:
            logger.error(f"Error in finalize node: {str(e)}")
            state["status"] = "finalization_error"
        
        return state
    
    def run(
        self,
        query: str,
        max_iterations: int = None,
    ) -> Dict[str, Any]:
        """
        Run the complete self-correcting RAG pipeline
        
        Args:
            query: User's question
            max_iterations: Maximum retry attempts
            
        Returns:
            Dictionary containing the final answer and metadata
        """
        logger.info(f"Starting RAG pipeline for query: {query[:100]}...")
        
        # Initialize state
        initial_state: RAGState = {
            "query": query,
            "original_query": query,
            "rewritten_query": "",
            "query_variations": [],
            "retrieved_documents": [],
            "relevant_documents": [],
            "context": "",
            "answer": "",
            "fact_check_result": {},
            "iteration": 1,
            "max_iterations": max_iterations or Config.MAX_RETRIEVAL_ATTEMPTS,
            "status": "initialized",
            "metadata": {},
        }
        
        try:
            # Run the graph
            final_state = self.graph.invoke(initial_state)
            
            # Prepare response
            response = {
                "query": query,
                "answer": final_state.get("answer", "No answer generated"),
                "status": final_state.get("status", "unknown"),
                "iterations": final_state.get("iteration", 1),
                "relevant_documents": final_state.get("relevant_documents", []),
                "fact_check_result": final_state.get("fact_check_result", {}),
                "metadata": final_state.get("metadata", {}),
            }
            
            logger.info("RAG pipeline completed successfully")
            return response
            
        except Exception as e:
            logger.error(f"Error running RAG pipeline: {str(e)}")
            return {
                "query": query,
                "answer": f"An error occurred: {str(e)}",
                "status": "error",
                "iterations": 0,
                "relevant_documents": [],
                "fact_check_result": {},
                "metadata": {"error": str(e)},
            }