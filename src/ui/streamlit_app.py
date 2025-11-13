"""
Streamlit UI for Self-Correcting RAG Pipeline
"""
import streamlit as st
from pathlib import Path
import sys
import logging
from typing import List
import json

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.utils.config import Config
from src.utils.document_processor import DocumentProcessor
from src.vectorstore.vector_manager import VectorStoreManager
from src.graph.rag_graph import SelfCorrectingRAGGraph

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title=Config.STREAMLIT_PAGE_TITLE,
    page_icon=Config.STREAMLIT_PAGE_ICON,
    layout=Config.STREAMLIT_LAYOUT,
)

# Initialize session state
if "vector_manager" not in st.session_state:
    st.session_state.vector_manager = None
if "rag_graph" not in st.session_state:
    st.session_state.rag_graph = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "documents_loaded" not in st.session_state:
    st.session_state.documents_loaded = False


def initialize_system():
    """Initialize the RAG system"""
    try:
        if st.session_state.vector_manager is None:
            st.session_state.vector_manager = VectorStoreManager()
            
            # Try to load existing vector store
            existing_store = st.session_state.vector_manager.load_vectorstore()
            if existing_store:
                st.session_state.documents_loaded = True
                logger.info("Loaded existing vector store")
        
        if st.session_state.rag_graph is None:
            st.session_state.rag_graph = SelfCorrectingRAGGraph(
                st.session_state.vector_manager
            )
            logger.info("Initialized RAG graph")
        
        return True
    except Exception as e:
        st.error(f"Error initializing system: {str(e)}")
        logger.error(f"Initialization error: {str(e)}")
        return False


def process_uploaded_files(uploaded_files: List) -> bool:
    """Process uploaded documents"""
    try:
        processor = DocumentProcessor()
        
        # Save uploaded files
        file_paths = []
        for uploaded_file in uploaded_files:
            file_path = Config.UPLOADS_DIR / uploaded_file.name
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            file_paths.append(file_path)
            logger.info(f"Saved file: {file_path.name}")
        
        # Process documents
        with st.spinner("Processing documents..."):
            chunks = processor.process_multiple_files(file_paths)
            
            if not chunks:
                st.error("No content extracted from documents")
                return False
            
            # Create/update vector store
            if st.session_state.vector_manager.vectorstore is None:
                st.session_state.vector_manager.create_vectorstore(chunks)
            else:
                st.session_state.vector_manager.add_documents(chunks)
            
            st.session_state.documents_loaded = True
            st.success(f"✅ Processed {len(uploaded_files)} files ({len(chunks)} chunks)")
            logger.info(f"Processed {len(file_paths)} files, {len(chunks)} chunks")
        
        return True
        
    except Exception as e:
        st.error(f"Error processing files: {str(e)}")
        logger.error(f"File processing error: {str(e)}")
        return False


def run_query(query: str):
    """Run a query through the RAG pipeline"""
    try:
        with st.spinner("🤖 Processing your question..."):
            # Run the RAG pipeline
            result = st.session_state.rag_graph.run(
                query=query,
                max_iterations=Config.MAX_RETRIEVAL_ATTEMPTS,
            )
            
            # Add to chat history
            st.session_state.chat_history.append({
                "query": query,
                "result": result,
            })
            
            return result
            
    except Exception as e:
        st.error(f"Error running query: {str(e)}")
        logger.error(f"Query error: {str(e)}")
        return None


def display_fact_check_metrics(fact_check_result: dict):
    """Display fact-check metrics in a clean format"""
    if not fact_check_result:
        return
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        score = fact_check_result.get("overall_score", 0.0)
        st.metric("Overall Score", f"{score:.2f}")
    
    with col2:
        accuracy = fact_check_result.get("factual_accuracy", 0.0)
        st.metric("Accuracy", f"{accuracy:.2f}")
    
    with col3:
        hallucination = fact_check_result.get("hallucination_score", 0.0)
        st.metric("Hallucination", f"{hallucination:.2f}")
    
    with col4:
        attribution = fact_check_result.get("source_attribution", 0.0)
        st.metric("Attribution", f"{attribution:.2f}")
    
    with col5:
        completeness = fact_check_result.get("completeness", 0.0)
        st.metric("Completeness", f"{completeness:.2f}")
    
    # Verdict badge
    verdict = fact_check_result.get("verdict", "unknown").upper()
    if verdict == "PASS":
        st.success(f"✅ Verdict: {verdict}")
    elif verdict == "WARNING":
        st.warning(f"⚠️ Verdict: {verdict}")
    else:
        st.error(f"❌ Verdict: {verdict}")


def main():
    """Main Streamlit application"""
    
    # Header
    st.title("🛡️ VeritasRAG")
    st.markdown("*Truth-Verified Retrieval-Augmented Generation with Automatic Fact-Checking*")
    
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Document upload
        st.subheader("📄 Document Upload")
        uploaded_files = st.file_uploader(
            "Upload documents",
            type=DocumentProcessor.get_supported_extensions(),
            accept_multiple_files=True,
            help="Supported formats: PDF, TXT, DOCX, MD",
        )
        
        if uploaded_files:
            if st.button("Process Documents", type="primary"):
                if initialize_system():
                    process_uploaded_files(uploaded_files)
        
        # Vector store management
        st.subheader("🗄️ Vector Store")
        
        if st.session_state.documents_loaded:
            st.success("✅ Documents loaded")
            
            if st.session_state.vector_manager:
                stats = st.session_state.vector_manager.get_stats()
                st.json(stats)
        else:
            st.info("📤 Upload documents to get started")
        
        if st.button("Clear Vector Store", type="secondary"):
            if st.session_state.vector_manager:
                st.session_state.vector_manager.delete_collection()
                st.session_state.documents_loaded = False
                st.session_state.chat_history = []
                st.success("Vector store cleared")
                st.rerun()
        
        # Settings
        st.subheader("⚙️ Pipeline Settings")
        
        max_iterations = st.slider(
            "Max Iterations",
            min_value=1,
            max_value=5,
            value=Config.MAX_RETRIEVAL_ATTEMPTS,
            help="Maximum retry attempts for self-correction",
        )
        
        Config.MAX_RETRIEVAL_ATTEMPTS = max_iterations
        
        # Show active models
        st.subheader("🤖 Active Models")
        model_info = Config.get_active_model_info()
        st.caption(f"LLM: {model_info['llm_provider']} / {model_info['llm_model']}")
        st.caption(f"Embeddings: {model_info['embedding_provider']} / {model_info['embedding_model']}")
        
        # Query optimization settings
        st.subheader("🔧 Query Optimization")
        use_query_rewrite = st.checkbox(
            "Enable Query Rewriting",
            value=Config.USE_QUERY_REWRITE,
            help="Rewrite queries for better retrieval performance"
        )
        Config.USE_QUERY_REWRITE = use_query_rewrite
        
        # Advanced retrieval settings
        st.subheader("🎯 Advanced Retrieval")
        use_semantic_chunking = st.checkbox(
            "Use Semantic Chunking",
            value=Config.USE_SEMANTIC_CHUNKING,
            help="Chunk by meaning instead of fixed size (slower but better quality)"
        )
        Config.USE_SEMANTIC_CHUNKING = use_semantic_chunking
        
        use_question_generation = st.checkbox(
            "Enable Question-Based Search",
            value=Config.USE_QUESTION_GENERATION,
            help="Generate questions for chunks and search queries against questions (+30-40% accuracy)"
        )
        Config.USE_QUESTION_GENERATION = use_question_generation
        
        if use_question_generation:
            st.caption("📌 Questions will be generated during document processing")
        
        st.markdown("---")
        st.caption(f"Vector Store: {Config.VECTOR_STORE_TYPE}")
    
    # Main content area
    tabs = st.tabs(["💬 Chat", "📊 Analytics", "ℹ️ About"])
    
    # Chat Tab
    with tabs[0]:
        # Initialize system
        if not initialize_system():
            st.error("Failed to initialize system. Check your API keys.")
            return
        
        # Check if documents are loaded
        if not st.session_state.documents_loaded:
            st.warning("⚠️ Please upload and process documents first using the sidebar.")
            return
        
        # Display chat history
        for idx, chat in enumerate(st.session_state.chat_history):
            with st.container():
                st.markdown(f"**Q{idx + 1}:** {chat['query']}")
                
                result = chat['result']
                
                # Display answer
                st.markdown("**Answer:**")
                st.info(result.get('answer', 'No answer available'))
                
                # Expandable details
                with st.expander("🔍 View Details"):
                    # Query rewriting info (if used)
                    if result.get('rewritten_query') and result['rewritten_query'] != result.get('original_query'):
                        st.subheader("🔄 Query Optimization")
                        st.write("**Original Query:**")
                        st.code(result.get('original_query', ''))
                        st.write("**Optimized Query:**")
                        st.code(result.get('rewritten_query', ''))
                        
                        query_rewriting = result.get('metadata', {}).get('query_rewriting', {})
                        if query_rewriting:
                            col1, col2 = st.columns(2)
                            with col1:
                                st.metric("Query Variations", query_rewriting.get('num_variations', 0))
                            with col2:
                                st.write("**Key Terms:**")
                                st.caption(", ".join(query_rewriting.get('key_terms', [])[:5]))
                            
                            if query_rewriting.get('strategy'):
                                st.info(f"**Strategy:** {query_rewriting['strategy']}")
                        st.markdown("---")
                    
                    # Fact-check metrics
                    st.subheader("Fact-Check Results")
                    fact_check = result.get('fact_check_result', {})
                    display_fact_check_metrics(fact_check)
                    
                    if fact_check.get('reasoning'):
                        st.markdown("**Analysis:**")
                        st.write(fact_check['reasoning'])
                    
                    # Pipeline metadata
                    st.subheader("Pipeline Metadata")
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Iterations", result.get('iterations', 0))
                    with col2:
                        st.metric("Status", result.get('status', 'unknown'))
                    with col3:
                        relevant_docs = result.get('relevant_documents', [])
                        st.metric("Relevant Docs", len(relevant_docs))
                    
                    # Query rewriting status
                    query_rewriting = result.get('metadata', {}).get('query_rewriting', {})
                    if query_rewriting:
                        st.success(f"🔄 Query rewriting enabled (Iteration: {query_rewriting.get('iteration', 1)})")
                    else:
                        if Config.USE_QUERY_REWRITE:
                            st.info("📝 Query rewriting attempted but not needed")
                        else:
                            st.info("📝 Query rewriting disabled")
                    
                    # Source documents
                    if relevant_docs:
                        st.subheader("📚 Source Documents")
                        for i, doc_info in enumerate(relevant_docs[:3], 1):
                            with st.container():
                                doc = doc_info.get('document')
                                score = doc_info.get('relevance_score', 0)
                                st.markdown(f"**Source {i}** (Relevance: {score:.2f})")
                                st.text(doc.page_content[:300] + "...")
                
                st.markdown("---")
        
        # Query input
        query = st.text_input(
            "Ask a question about your documents:",
            placeholder="What is this document about?",
            key="query_input",
        )
        
        col1, col2 = st.columns([1, 5])
        with col1:
            submit_button = st.button("Ask", type="primary", use_container_width=True)
        with col2:
            clear_button = st.button("Clear History", use_container_width=True)
        
        if submit_button and query:
            result = run_query(query)
            if result:
                st.rerun()
        
        if clear_button:
            st.session_state.chat_history = []
            st.rerun()
    
    # Analytics Tab
    with tabs[1]:
        st.header("📊 Pipeline Analytics")
        
        if not st.session_state.chat_history:
            st.info("No queries yet. Start chatting to see analytics!")
        else:
            # Overall statistics
            total_queries = len(st.session_state.chat_history)
            
            avg_iterations = sum(
                chat['result'].get('iterations', 0)
                for chat in st.session_state.chat_history
            ) / total_queries
            
            avg_fact_check_score = sum(
                chat['result'].get('fact_check_result', {}).get('overall_score', 0)
                for chat in st.session_state.chat_history
            ) / total_queries
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Queries", total_queries)
            with col2:
                st.metric("Avg Iterations", f"{avg_iterations:.1f}")
            with col3:
                st.metric("Avg Fact-Check Score", f"{avg_fact_check_score:.2f}")
            
            # Query history table
            st.subheader("Query History")
            
            history_data = []
            for idx, chat in enumerate(st.session_state.chat_history, 1):
                result = chat['result']
                history_data.append({
                    "ID": idx,
                    "Query": chat['query'][:50] + "...",
                    "Iterations": result.get('iterations', 0),
                    "Score": f"{result.get('fact_check_result', {}).get('overall_score', 0):.2f}",
                    "Status": result.get('status', 'unknown'),
                })
            
            st.table(history_data)
            
    # About Tab
    with tabs[2]:
        st.header("ℹ️ About This System")
        
        st.markdown("""
        ### VeritasRAG - Truth-Verified RAG Pipeline
        
        This system implements a sophisticated Retrieval-Augmented Generation (RAG) pipeline with automatic fact-checking and self-correction capabilities.
        
        **"Veritas" (Latin for "truth")** - emphasizing our focus on factual accuracy and truth verification.
        
        #### 🔄 Pipeline Stages:
        
        1. **Relevance Agent** 🎯
           - Retrieves relevant documents from the vector database
           - Scores each document's relevance to the query
           - Filters out low-relevance content
        
        2. **Generator Agent** ✍️
           - Generates answers based on relevant context
           - Cites sources appropriately
           - Maintains factual accuracy
        
        3. **Fact-Check Agent** ✅
           - Validates generated answers against source documents
           - Scores factual consistency
           - Detects hallucinations and unsupported claims
        
        4. **Self-Correction Loop** 🔁
           - Automatically retries if fact-check score is low
           - Iteratively improves answer quality
           - Ensures high factual accuracy
        
        #### 🛠️ Technology Stack:
        - **LangChain**: Document processing and LLM orchestration
        - **LangGraph**: Workflow management and state control
        - **LlamaIndex**: Alternative indexing and retrieval
        - **OpenAI**: Language model and embeddings
        - **ChromaDB/FAISS**: Vector storage
        - **Streamlit**: Interactive UI
        
        #### 📝 Supported Document Formats:
        - PDF (.pdf)
        - Text (.txt)
        - Word (.docx, .doc)
        - Markdown (.md)
        
        #### ⚙️ Configuration:
        See `src/utils/config.py` for tunable parameters:
        - Chunk size and overlap
        - Relevance thresholds
        - Fact-check thresholds
        - Max iterations
        - Model selection
        
        ---
        
        *Built with ❤️ using Python, LangChain, LangGraph, and LlamaIndex*
        """)


if __name__ == "__main__":
    main()