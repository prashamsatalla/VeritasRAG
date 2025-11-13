"""
Easy-to-run RAG Evaluation Script
Run this directly: python evaluate_rag.py
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.evaluation.rag_evaluator import RAGEvaluator
from src.graph.rag_graph import SelfCorrectingRAGGraph
from src.vectorstore.vector_manager import VectorStoreManager
from src.utils.document_processor import DocumentProcessor
from src.utils.config import Config
from langchain_core.documents import Document

import random
from beir import util
from beir.datasets.data_loader import GenericDataLoader

# Sample test cases (BEIR SciFact subset)
SAMPLE_TEST_CASES = [
    {
        "query": "What is the effect of vitamin D on COVID-19?",
        "expected_answer": "Vitamin D supplementation may reduce COVID-19 severity and mortality rates.",
    },
    {
        "query": "How does machine learning improve medical diagnosis?",
        "expected_answer": "Machine learning algorithms can analyze medical images and patient data to assist in early disease detection.",
    },
    {
        "query": "What are the benefits of exercise on mental health?",
        "expected_answer": "Regular exercise reduces symptoms of depression and anxiety by releasing endorphins and improving mood.",
    },
    {
        "query": "How do vaccines work?",
        "expected_answer": "Vaccines train the immune system by introducing weakened or inactive pathogens to build immunity.",
    },
    {
        "query": "What causes climate change?",
        "expected_answer": "Climate change is primarily caused by greenhouse gas emissions from human activities like burning fossil fuels.",
    },
]

def sample_dataset(data_path: str, query_sample_size: int = 20, total_doc_size: int = 5200):
    corpus, queries, qrels = GenericDataLoader(data_path).load(split="test")

    # sampled_query_ids = random.sample(list(queries.keys()), min(query_sample_size, len(queries)))
    sampled_query_ids = list(queries.keys())[5:query_sample_size]
    relevant_doc_ids = set()
    filtered_qrels = {}
    for qid in sampled_query_ids:
        if qid in qrels:
            filtered_qrels[qid] = qrels[qid]
            relevant_doc_ids.update(qrels[qid].keys())

    all_doc_ids = set(corpus.keys())
    final_doc_ids = all_doc_ids.copy()
    # non_relevant_docs = list(all_doc_ids - relevant_doc_ids)
    # extra_docs_needed = min(total_doc_size, len(all_doc_ids)) - len(relevant_doc_ids)
    # sampled_non_relevant = random.sample(non_relevant_docs, min(extra_docs_needed, len(non_relevant_docs)))

    # final_doc_ids = relevant_doc_ids | set(sampled_non_relevant)

    # Filter corpus
    filtered_corpus = {doc_id: corpus[doc_id] for doc_id in final_doc_ids}
    filtered_queries = {qid: queries[qid] for qid in sampled_query_ids}

    return filtered_corpus, filtered_queries, filtered_qrels

def load_test_dataset(dataset_name: str = "sample"):
    """
    Load test dataset
    
    Options:
    - "sample": Use built-in sample questions (no download needed)
    - "beir": Download BEIR SciFact (requires internet)
    - "custom": Load from custom JSON file
    """
    if dataset_name == "sample":
        print("📦 Using sample test cases (5 queries)")
        return SAMPLE_TEST_CASES, None
    
    elif dataset_name == "beir":
        print("📥 Loading BEIR SciFact dataset...")
        try:
            
            # Download SciFact
            dataset = "scifact"
            url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip"
            data_path = util.download_and_unzip(url, "datasets")
            
            # Load data
            corpus, queries, qrels = sample_dataset(data_path)
            
            print(f"📚 Loaded {len(corpus)} documents and {len(queries)} queries")
            
            # Convert corpus to documents for indexing
            corpus_docs = []
            for doc_id, doc_content in list(corpus.items()):  # Use first 100 docs
                doc = Document(
                    page_content=doc_content.get('title', '') + '\n\n' + doc_content.get('text', ''),
                    metadata={
                        'doc_id': doc_id,
                        'title': doc_content.get('title', ''),
                        'source': 'beir_scifact'
                    }
                )
                corpus_docs.append(doc)
            
            # Convert queries to test cases (use first 10)
            test_cases = []
            for query_id in list(queries.keys()):
                # Get relevant doc IDs for this query
                relevant_doc_ids = qrels.get(query_id, {})
                
                test_cases.append({
                    "query": queries[query_id],
                    "query_id": query_id,
                    "relevant_doc_ids": list(relevant_doc_ids.keys()),
                    "num_relevant": len(relevant_doc_ids),
                })
            
            print(f"✅ Prepared {len(test_cases)} test cases and {len(corpus_docs)} documents")
            return test_cases, corpus_docs
            
        except ImportError:
            print("❌ BEIR package not installed. Run: pip install beir")
            print("📦 Falling back to sample test cases")
            return SAMPLE_TEST_CASES, None
    
    elif dataset_name == "custom":
        print("📂 Loading custom test cases from test_cases.json...")
        import json
        try:
            with open("test_cases.json", "r") as f:
                test_cases = json.load(f)
            print(f"✅ Loaded {len(test_cases)} test cases")
            return test_cases, None
        except FileNotFoundError:
            print("❌ test_cases.json not found. Using sample instead.")
            return SAMPLE_TEST_CASES, None
    
    else:
        print(f"❌ Unknown dataset: {dataset_name}. Using sample.")
        return SAMPLE_TEST_CASES, None

def create_vector_store_from_corpus(corpus_docs, vector_manager):
    """Create vector store from BEIR corpus documents"""
    print("\n📋 Creating vector store from corpus...")
    
    processor = DocumentProcessor(
        use_semantic_chunking=Config.USE_SEMANTIC_CHUNKING
    )
    
    # Chunk the corpus documents
    print("  Chunking documents...")
    chunks = processor.chunk_documents(corpus_docs)
    
    # Generate questions if enabled
    if Config.USE_QUESTION_GENERATION:
        print("  Generating questions for chunks...")
        chunks = processor.question_generator.generate_questions_batch(chunks)
    
    # Create vector store
    print("  Creating vector store...")
    vector_manager.create_vectorstore(chunks, collection_name="beir_scifact_eval")
    
    print(f"✅ Vector store created with {len(chunks)} chunks")

def main():
    """Run RAG evaluation"""
    
    print("\n" + "="*60)
    print("🛡️  VeritasRAG Evaluation")
    print("="*60 + "\n")
     # Step 1: Load test dataset
    print("📋 Step 1: Loading test dataset...")
    print("Options: 'sample' (default), 'beir', 'custom'")
    
    # CHANGE THIS to use different datasets
    dataset_name = "beir"  # Change to "beir" or "custom"
    test_cases, corpus_docs = load_test_dataset(dataset_name)
    
    # Step 2: Setup vector store
    print("\n📋 Step 2: Setting up vector store...")
    vector_manager = VectorStoreManager()
    
    if not corpus_docs:
        # Create vector store from BEIR corpus
        create_vector_store_from_corpus(corpus_docs, vector_manager)
    else:
        # Load existing vector store
        existing_store = vector_manager.load_vectorstore(collection_name="beir_scifact_eval")
        if not existing_store:
            print("\n⚠️  WARNING: No documents found in vector store!")
            print("Options:")
            print("  1. Use 'beir' dataset (will create vector store automatically)")
            print("  2. Upload documents via Streamlit UI first:")
            print("     python -m streamlit run src/ui/streamlit_app.py")
            print("  3. Change dataset_name to 'beir' in this script (line 128)")
            return
        print("✅ Vector store loaded")
    
    # Step 3: Initialize RAG system
    print("\n📋 Step 3: Initializing RAG system...")
    rag_graph = SelfCorrectingRAGGraph(vector_manager)
    print("✅ RAG system ready")
    
    # Step 4: Initialize evaluator
    print("\n📋 Step 4: Initializing evaluator...")
    evaluator = RAGEvaluator(
        rag_graph=rag_graph,
        use_deepeval=True,  # Set True only if you have GPT-4 API access
    )
    print("✅ Evaluator ready")
    
    # Step 5: Run evaluation
    print("\n📋 Step 5: Running evaluation...")
    print(f"Evaluating {len(test_cases)} queries...\n")
    
    results = evaluator.evaluate_dataset(
        test_cases=test_cases,
        output_file="evaluation_results.json"
    )
    
    # Step 6: Print summary
    evaluator.print_summary(results)
    
    print("\n💾 Detailed results saved to: evaluation_results.json")
    print("\n✅ Evaluation complete!\n")
    
    # Explain metrics
    # print("\n" + "="*60)
    # print("📊 METRICS EXPLAINED")
    # print("="*60)
    # print("\n🔍 Retrieval Metrics (Built-in):")
    # print("  - Based on VeritasRAG's relevance scoring")
    # print("  - LLM scores each retrieved doc's relevance")
    # print("  - No ground truth needed")
    
    # print("\n✅ Fact-Check Metrics (Built-in):")
    # print("  - VeritasRAG's automatic fact-checking")
    # print("  - Compares answer vs source documents")
    # print("  - Multi-dimensional scoring (accuracy, hallucination, attribution)")
    # print("  - No ground truth needed - self-validated!")
    
    # print("\n🤖 DeepEval Metrics (Optional - Disabled):")
    # print("  - Requires GPT-4 API access (~$0.01/query)")
    # print("  - Set use_deepeval=True to enable (line 141)")
    # print("  - Provides: Answer Relevancy, Faithfulness, etc.")
    # print("  - Uses ground truth answers when available")
    # print("\n" + "="*60)


if __name__ == "__main__":
    main()