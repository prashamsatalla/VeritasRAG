"""
RAG Evaluation Module
Evaluates retrieval, generation, and fact-checking performance
"""
import os
import logging
from typing import List, Dict, Any
import json
from pathlib import Path
import time

from langchain_google_genai import ChatGoogleGenerativeAI
from ..utils.config import Config

# DeepEval imports (optional - fallback to basic metrics if not available)
try:
    from deepeval import evaluate
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        FaithfulnessMetric,
        ContextualRelevancyMetric,
        HallucinationMetric,
    )
    from deepeval.test_case import LLMTestCase
    from deepeval.models import CustomLLM

    DEEPEVAL_AVAILABLE = True
except ImportError:
    DEEPEVAL_AVAILABLE = False
    logging.warning("DeepEval not available. Using basic metrics only.")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGEvaluator:
    """
    Comprehensive RAG evaluation using DeepEval and custom metrics
    """
    
    def __init__(
        self,
        rag_graph,
        use_deepeval: bool = True,
    ):
        """
        Initialize evaluator
        
        Args:
            rag_graph: The RAG graph instance to evaluate
            use_deepeval: Whether to use DeepEval metrics (requires deepeval package)
        """
        self.rag_graph = rag_graph
        self.use_deepeval = use_deepeval and DEEPEVAL_AVAILABLE
        
        if self.use_deepeval:
            logger.info("✅ DeepEval metrics enabled")
            self._init_deepeval_metrics()
            self.llm_judge = self._init_llm_judge()
            
        else:
            logger.info("📊 Using basic metrics only")
    
    def _init_deepeval_metrics(self):
        """Initialize DeepEval metrics"""
        try:
            # PLACEHOLDER: Adjust thresholds based on your requirements
            self.deepeval_metrics = {
                'answer_relevancy': AnswerRelevancyMetric(threshold=0.7, model = self.gemini_responder),
                'faithfulness': FaithfulnessMetric(threshold=0.8, model = self.gemini_responder),
                'contextual_relevancy': ContextualRelevancyMetric(threshold=0.7, model = self.gemini_responder),
                'hallucination': HallucinationMetric(threshold=0.3, model=self.gemini_responder),  # Lower is better
            }
            logger.info("Initialized DeepEval metrics")
        except Exception as e:
            logger.error(f"Error initializing DeepEval: {str(e)}")
            self.use_deepeval = False

    def _init_llm_judge(self) -> Any:
        """Create a custom LLM wrapper for DeepEval scoring"""
        try:
            eval_llm = Config.DEEPEVAL_LLM
            llm = ChatGoogleGenerativeAI(
                    model=eval_llm,
                    temperature= Config.TEMPERATURE,
                    max_tokens=Config.MAX_TOKENS,
                    google_api_key=Config.GOOGLE_API_KEY,
                )
            logger.info("✅ Created custom LLM for DeepEval scoring")
            return llm
        except Exception as e:
            logger.error(f"Error creating LLM for DeepEval: {str(e)}")
            raise
    
    def gemini_responder(self,prompt: str) -> str:
        response = self.llm_judge.invoke(prompt)
        return response.content
    
    def evaluate_single_query(
        self,
        query: str,
        expected_answer: str = None,
        ground_truth_context: List[str] = None,
        test_case: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate a single query through the RAG pipeline
        
        Args:
            query: User query
            expected_answer: Ground truth answer (optional)
            ground_truth_context: Ground truth relevant documents (optional)
            
        Returns:
            Dictionary with evaluation metrics
        """
        start_time = time.time()
        
        # Run query through RAG
        result = self.rag_graph.run(query)
        
        latency = time.time() - start_time
        
        # Extract components
        answer = result.get('answer', '')
        retrieved_docs = result.get('relevant_documents', [])
        fact_check_result = result.get('fact_check_result', {})
        
        # Prepare context
        context = [doc['document'].page_content for doc in retrieved_docs] if retrieved_docs else []
        relevance_ids = [doc['document'].metadata.get('doc_id', '') for doc in retrieved_docs] if retrieved_docs else []
        # Calculate metrics
        metrics = {
            'query_id': test_case.get('query_id') if test_case else None,
            'query': query,
            'answer': answer,
            'latency_seconds': latency,
            'iterations': result.get('iterations', 0),
            'status': result.get('status', 'unknown'),
        }
        
        # Retrieval metrics
        metrics['retrieval'] = {
            'num_docs_retrieved': len(retrieved_docs),
            'avg_relevance_score': self._avg_relevance_score(retrieved_docs),
            'retrieved_doc_ids': relevance_ids,
            'expected_doc_ids': test_case.get('relevant_doc_ids') if test_case else None,
        }
        
        # Fact-check metrics (from VeritasRAG)
        metrics['fact_check'] = {
            'overall_score': fact_check_result.get('overall_score', 0.0),
            'factual_accuracy': fact_check_result.get('factual_accuracy', 0.0),
            'hallucination_score': fact_check_result.get('hallucination_score', 0.0),
            'verdict': fact_check_result.get('verdict', 'unknown'),
        }
        
        # DeepEval metrics (if available and ground truth provided)
        if self.use_deepeval and expected_answer:
            deepeval_scores = self._evaluate_with_deepeval(
                query=query,
                answer=answer,
                expected_answer=expected_answer,
                context=context,
            )
            metrics['deepeval'] = deepeval_scores
        
        return metrics
    
    def _evaluate_with_deepeval(
        self,
        query: str,
        answer: str,
        expected_answer: str,
        context: List[str],
    ) -> Dict[str, float]:
        """
        Evaluate using DeepEval metrics
        
        Args:
            query: User query
            answer: Generated answer
            expected_answer: Ground truth answer
            context: Retrieved context
            
        Returns:
            Dictionary of DeepEval scores
        """
        try:
            # Create test case
            test_case = LLMTestCase(
                input=query,
                actual_output=answer,
                expected_output=expected_answer,
                retrieval_context=context,
            )
            
            scores = {}
            
            # Evaluate each metric
            for metric_name, metric in self.deepeval_metrics.items():
                try:
                    metric.measure(test_case)
                    scores[metric_name] = metric.score
                    scores[f"{metric_name}_pass"] = metric.is_successful()
                except Exception as e:
                    logger.warning(f"Failed to compute {metric_name}: {str(e)}")
                    scores[metric_name] = 0.0
                    scores[f"{metric_name}_pass"] = False
            print("\n\n",scores,"\n\n")
            return scores
            
        except Exception as e:
            logger.error(f"DeepEval evaluation failed: {str(e)}")
            return {}
    
    def evaluate_dataset(
        self,
        test_cases: List[Dict[str, Any]],
        output_file: str = None,
    ) -> Dict[str, Any]:
        """
        Evaluate multiple test cases
        
        Args:
            test_cases: List of test cases, each with:
                - query: str
                - expected_answer: str (optional)
                - ground_truth_context: List[str] (optional)
            output_file: Path to save results JSON
            
        Returns:
            Aggregated evaluation results
        """
        logger.info(f"Evaluating {len(test_cases)} test cases...")
        
        results = []
        with open('individual_results.json','r') as f:
            # json.dump({},f,indent=2)
            out_json = json.load(f)
        with open('individual_results.json', "w", encoding="utf-8") as f:

            for idx, test_case in enumerate(test_cases):
                logger.info(f"Evaluating {idx + 1}/{len(test_cases)}")
                
                try:
                    result = self.evaluate_single_query(
                        query=test_case['query'],
                        expected_answer=test_case.get('expected_answer'),
                        ground_truth_context=test_case.get('ground_truth_context'),
                        test_case = test_case
                    )
                    results.append(result)
                    # line = json.dumps(result, ensure_ascii=False)
                    f.write(out_json["individual_results"].append(result))
                    f.flush()
                    os.fsync(f.fileno())
                except Exception as e:
                    logger.error(f"Failed to evaluate test case {idx}: {str(e)}")
                    continue
        
        # Aggregate metrics
        aggregated = self._aggregate_results(results)
        
        # Save to file
        if output_file:
            self._save_results(results, aggregated, output_file)
        
        return aggregated
    
    def _aggregate_results(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate results from multiple test cases"""
        if not results:
            return {}
        
        aggregated = {
            'total_queries': len(results),
            'avg_latency': sum(r['latency_seconds'] for r in results) / len(results),
            'avg_iterations': sum(r['iterations'] for r in results) / len(results),
        }
        
        # Retrieval metrics
        aggregated['retrieval'] = {
            'avg_docs_retrieved': sum(r['retrieval']['num_docs_retrieved'] for r in results) / len(results),
            'avg_relevance_score': sum(r['retrieval']['avg_relevance_score'] for r in results) / len(results),
        }
        
        # Fact-check metrics
        aggregated['fact_check'] = {
            'avg_overall_score': sum(r['fact_check']['overall_score'] for r in results) / len(results),
            'avg_factual_accuracy': sum(r['fact_check']['factual_accuracy'] for r in results) / len(results),
            'avg_hallucination_score': sum(r['fact_check']['hallucination_score'] for r in results) / len(results),
            'pass_rate': sum(1 for r in results if r['fact_check']['verdict'] == 'pass') / len(results),
        }
        
        # DeepEval metrics (if available)
        if self.use_deepeval and 'deepeval' in results[0]:
            deepeval_agg = {}
            for metric_name in self.deepeval_metrics.keys():
                if metric_name in results[0]['deepeval']:
                    deepeval_agg[f'avg_{metric_name}'] = sum(
                        r['deepeval'].get(metric_name, 0) for r in results
                    ) / len(results)
                    deepeval_agg[f'{metric_name}_pass_rate'] = sum(
                        1 for r in results if r['deepeval'].get(f'{metric_name}_pass', False)
                    ) / len(results)
            aggregated['deepeval'] = deepeval_agg
        
        return aggregated
    
    def _avg_relevance_score(self, retrieved_docs: List[Dict]) -> float:
        """Calculate average relevance score from retrieved documents"""
        if not retrieved_docs:
            return 0.0
        scores = [doc.get('relevance_score', 0.0) for doc in retrieved_docs]
        return sum(scores) / len(scores) if scores else 0.0
    
    def _save_results(
        self,
        results: List[Dict],
        aggregated: Dict,
        output_file: str,
    ):
        """Save evaluation results to JSON file"""
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        output_data = {
            'aggregated_metrics': aggregated,
            'individual_results': results,
        }
        
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        logger.info(f"✅ Results saved to {output_file}")
    
    def print_summary(self, aggregated: Dict[str, Any]):
        """Print a formatted summary of evaluation results"""
        print("\n" + "=" * 60)
        print("RAG EVALUATION SUMMARY")
        print("=" * 60)
        
        print(f"\n📊 Overall Metrics:")
        print(f"  Total Queries: {aggregated['total_queries']}")
        print(f"  Avg Latency: {aggregated['avg_latency']:.2f}s")
        print(f"  Avg Iterations: {aggregated['avg_iterations']:.1f}")
        
        print(f"\n🔍 Retrieval Metrics:")
        print(f"  Avg Docs Retrieved: {aggregated['retrieval']['avg_docs_retrieved']:.1f}")
        print(f"  Avg Relevance Score: {aggregated['retrieval']['avg_relevance_score']:.2f}")
        
        print(f"\n✅ Fact-Check Metrics:")
        print(f"  Avg Overall Score: {aggregated['fact_check']['avg_overall_score']:.2f}")
        print(f"  Avg Factual Accuracy: {aggregated['fact_check']['avg_factual_accuracy']:.2f}")
        print(f"  Avg Hallucination Score: {aggregated['fact_check']['avg_hallucination_score']:.2f}")
        print(f"  Pass Rate: {aggregated['fact_check']['pass_rate']:.1%}")
        
        if 'deepeval' in aggregated:
            print(f"\n🤖 DeepEval Metrics:")
            for key, value in aggregated['deepeval'].items():
                if 'pass_rate' in key:
                    print(f"  {key}: {value:.1%}")
                else:
                    print(f"  {key}: {value:.2f}")
        
        print("\n" + "=" * 60)